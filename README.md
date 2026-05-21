# StepGEMM — GEMM优化从入门到cuBLAS

从逐元素矩阵乘法开始，逐步优化到接近甚至超越 cuBLAS 性能的完整过程。

核心目标：**FP16 半精度矩阵乘法 C = A × B，使用 NVIDIA Tensor Cores。**

---

## 第一阶段：CUDA Cores 优化（不使用 Tensor Cores）

### 优化 1：Naive GEMM（最基础版本）

**文件：** `hgemm_naive_f16`

**做法：** 每个线程只计算 C 矩阵中的一个元素。直接从全局内存逐元素读取 A 和 B，直接写回全局内存 C。

**问题：** 每个线程都要反复从全局内存读取整行/整列数据（访存量极大），完全没有数据复用，极慢，完全受限于显存带宽。每读 2K 次内存只做 2K 次乘加。

### 优化 2：Block Tile + K Tile + Shared Memory

**文件：** `hgemm_sliced_k_f16` (BM=32, BN=32, BK=32)

**做法：**
- Block Tile：将 C 矩阵分成多个 32×32 的小块，每个线程块（block）负责一块
- K Tile：将 K 维度分成 BK=32 的小段，每次只加载一小段到共享内存
- 共享内存（`s_a[32][32]`, `s_b[32][32]`）：将 A 和 B 的当前小块放进共享内存，同一个 block 内的 32×32 个线程都从共享内存读数据进行计算

**效果：** 全局内存访问量大幅减少，因为每个 block 内的所有线程复用了共享内存中的数据。

**关键思维：** 把大矩阵切成小块，一次搬一块到共享内存，大家共享复用。

### 优化 3：Thread Tile 8×8（每个线程算 8×8 个元素）

**文件：** `hgemm_t_8x8_sliced_k_f16x4` (TM=8, TN=8, BM=128, BN=128, BK=8)

**做法：** 每个线程不再只算 1 个元素，而是算 8×8=64 个元素。Block 有 16×16=256 线程，每个 block 负责 128×128 的 C 块。

**效果：** 增加了每个线程的计算密度（64 次乘加 vs 1 次），让计算指令更多，掩盖内存访问延迟。

**关键思维：** 让每个线程做更多计算，提高"计算/访存"比值。

### 优化 4：128-bit 打包读写（Pack LDST）

**文件：** `hgemm_t_8x8_sliced_k_f16x4_pack` (LDST64BITS / LDST128BITS)

**做法：** 不逐元素读写，而是用 `float4`（128 位）一次读写 8 个 half 值。`__hfma` 内置函数：半精度融合乘加（硬件指令，比单独的乘+加更快）。

**效果：** 减少 Load/Store 指令数量，提高内存带宽利用率。

### 优化 5：减少 Bank Conflict — A 矩阵列主序存储

**文件：** `hgemm_t_8x8_sliced_k_f16x4_bcf`

**做法：** A 矩阵数据从全局内存读进来后，以列主序（column major）方式存到共享内存。原来 `s_a[BM][BK]` 是行主序——同一行的元素在同一个 bank，warp 内多线程读同一行不同列时会产生 bank conflict。改成列主序 `s_a[BK][BM]` 后，连续线程访问不同地址时分散到了不同 bank。

**背景知识：**
- 共享内存有 32 个 bank，每个 bank 每周期只能服务一个地址
- 如果 warp 内多个线程访问同一个 bank 的不同地址 → bank conflict → 串行化
- 如果所有线程访问同一个地址 → broadcast（不冲突）

### 优化 6：SMEM Padding（共享内存填充）

**文件：** `hgemm_t_8x8_sliced_k_f16x4_pack_bcf` (OFFSET=4/8)

**做法：** 在共享内存数组的列维度上添加额外的填充元素。例如 `s_a[BK][BM + OFFSET]`，多出来的 OFFSET 列打乱了 bank 映射，使原来冲突的访问落在不同 bank 上。

**效果：** 进一步缓解 bank conflict（但不能完全消除）。

### 优化 7：128-bit 全面铺开

**文件：** `hgemm_t_8x8_sliced_k_f16x8_pack_bcf`

**做法：** 从共享内存读取和写回时都使用 LDST128BITS（`float4`=128位），配合 OFFSET=8 的 padding。

### 优化 8：双缓冲（Double Buffering）

**文件：** `hgemm_t_8x8_sliced_k_f16x8_pack_bcf_dbuf`

**做法：**
- 分配两份共享内存：`s_a[2][BK][BM+OFFSET]`, `s_b[2][BK][BN+OFFSET]`
- 流水线设计：
  1. 循环前：预加载第 0 块 BK 数据到 buffer[0]
  2. 循环中（bk=1 开始）：使用 buffer[0] 做计算，同时加载下一块 BK 数据到 buffer[1]，只需要一次 `__syncthreads()`
  3. 循环后：计算最后一块 BK
- 切换技巧：`smem_sel = (bk-1) & 1`, `smem_sel_next = bk & 1`（位运算切换 0/1）
- 关键细节：GPU 不能乱序执行，需要先在循环中 LDG 加载数据到寄存器，再写共享内存，这样 LDG（全局加载指令）的执行不会阻塞后续 HFMA（计算指令）的发射

**效果：**
- 计算和数据加载重叠（隐藏访存延迟）
- 相比非双缓冲，节省了约 `(K/BK)-1` 次 `__syncthreads()` 同步操作

### 优化 9：增大 BK（K 维度 Tile）

**文件：** `hgemm_t_8x8_sliced_k16_f16x8_pack_dbuf` (BK=16) → `hgemm_t_8x8_sliced_k32_f16x8_pack_dbuf` (BK=32)

**做法：** BK 从 8 增加到 16，再到 32。每个线程加载更多 half。

**效果：** 每次搬运更大的 K 块，减少 K 维度循环次数，增加计算密度。

### 优化 10：cp.async（异步拷贝指令）

**文件：** `hgemm_t_8x8_sliced_k16_f16x8_pack_dbuf_async` / k32 版本

**做法：** 用 PTX 指令 `cp.async` 替代传统 LDG + STR（寄存器中转）的方式，直接将数据从全局内存异步拷贝到共享内存。
- `cp.async.cg`：绕过 L1 缓存，直接写入 L2 缓存和共享内存（16 字节对齐）
- `cp.async.ca`：同时缓存到 L1 和 L2
- `CP_ASYNC_COMMIT_GROUP()` / `CP_ASYNC_WAIT_GROUP(n)`：管理异步拷贝批次

**效果：** 数据拷贝和计算真正并行（硬件自动完成，不需要线程参与），配合双缓冲更好地隐藏全局内存访问延迟。

### 优化 11：TM=16, TN=8（更大的 Thread Tile）

**文件：** `hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf`

**做法：** 每个线程计算 16×8=128 个元素（之前 TM=8, TN=8 算 64 个）。Block 变为 16×8=128 线程（而非 256 线程）。

**效果：** 进一步提高计算访存比，但寄存器压力增大，需要平衡。

---

## 第二阶段：使用 Tensor Cores — WMMA API

### 优化 12：WMMA 最基础版本（m16n16k16）

**文件：** `hgemm_wmma_m16n16k16_naive`

**做法：** 使用 CUDA WMMA API（`wmma::load_matrix_sync` / `mma_sync` / `store_matrix_sync`）。每个 warp（32 线程）协作完成一个 m16n16k16 的矩阵乘法。数据直接从全局内存加载，每个 block 只有 1 个 warp。

**效果：** Tensor Cores 开始介入，相比 CUDA Cores 版本有质的飞跃。

**关键思维：** Tensor Cores 有专用的矩阵乘法硬件（HMMA 指令），每个时钟周期能完成比 CUDA Cores FMA 多很多倍的乘加运算。WMMA 是比 MMA PTX 高一级的 API。

### 优化 13：WMMA Tile MMA（多 warp 协作）

**文件：** `hgemm_wmma_m16n16k16_mma4x2`

**做法：** Block 内同时做 4×2=8 个 WMMA 操作（8 个 warp，256 线程）。BM=64, BN=32，用共享内存做数据复用。

**效果：** 多个 warp 协作覆盖更大的输出块，共享内存复用 A/B 数据。

### 优化 14：WMMA Warp Tiling（每个 warp 做更多 MMA）

**文件：** `hgemm_wmma_m16n16k16_mma4x2_warp2x4` (128×128 输出块)

**做法：** 每个 warp 不只做 1 个 WMMA 操作，而是 2×4=8 个 WMMA m16n16k16 操作。`C_frag[2][4]` 数组：每个 warp 累积 2×4 个 WMMA 的结果 fragment。

**效果：** 增大每个 block 的输出块 → 减少 grid 总数 → 减少 block 调度开销。每个 warp 做更多计算 → 更好地隐藏延迟。

### 优化 15：WMMA + Double Buffers + cp.async + Padding

**文件：** `hgemm_wmma_m16n16k16_mma4x2_warp2x4_dbuf_async`

**做法：** 将双缓冲、cp.async、SMEM padding 集成到 WMMA 版本中。`s_a[2][BM][BK+8]` 和 `s_b[2][BK][BN+8]`。

### 优化 16：WMMA m32n8k16（替代 tile 形状）

**文件：** `hgemm_wmma_m32n8k16_mma2x4_warp2x4_dbuf_async`

**做法：** 使用不同的 WMMA tile 形状 m32n8k16 替代 m16n16k16，针对不同 GPU 架构可能有不同的最优形状。

---

## 第三阶段：使用 Tensor Cores — MMA PTX 汇编级优化

### 优化 17：MMA PTX 基础版（m16n8k16，直接写 PTX 汇编）

**文件：** `hgemm_mma_m16n8k16_naive`

**做法：** 使用 PTX `mma` 指令（HMMA16816 宏），不再用 WMMA 高层 API。配合 `ldmatrix` 指令从共享内存加载数据到寄存器（这些指令是 WMMA 不暴露的）。1 个 warp per block。

**背景：**
- WMMA 是高层 API，内部封装了 ldmatrix、mma 等 PTX 指令
- 直接用 MMA PTX 可以更精细地控制数据流和寄存器分配
- m16n8k16 比 WMMA 的 m16n16k16 更灵活（M:N 不对称）

**关键思维：** 高层 API 方便但性能有开销；PTX 汇编层可直接控制硬件，性能更优。

### 优化 18：MMA + Warp Tiling（mma2x4, warp4x4）

**文件：** `hgemm_mma_m16n8k16_mma2x4_warp4x4`

**做法：** 类似 WMMA 的 warp tiling，每个 warp 计算 4×4 个 MMA m16n8k16 操作。

### 优化 19：多级流水线 Multi-Stage（Software Pipelining）

**文件：** `*_stages` 系列 (K_STAGE=2/3/4/5)

**做法：** 将共享内存分配为多个"阶段"（stages）。
- 2 阶段 = 双缓冲
- 3 阶段 = 同时有 3 批数据在流水线中（2 批在等待计算，1 批在加载）
- 4 阶段 = 4 批数据同时 inflight

使用 `cp.async` 异步加载 + `CP_ASYNC_WAIT_GROUP` 来管理各阶段。

**效果：** 更深的流水线 → 更好地隐藏全局内存延迟。但占用更多共享内存。

**关键思维：** 本质上是"软件流水线"，让数据加载跑在计算前面，保证 Tensor Cores 始终有数据可算。

### 优化 20：动态共享内存（Dynamic Shared Memory）

**文件：** `*_stages_dsmem` 系列

**做法：** 当 stage 数较大时（如 stage=3 需要 ~26KB，stage=4 需要 ~34KB，stage=5 需要 ~43KB），使用 `extern __shared__ half smem[]` + 手动计算偏移来分配共享内存。超过 48KB 时必须使用动态共享内存并通过 `cudaFuncSetAttribute` 设置最大动态共享内存（如 98304 字节 = 96KB）。

### 优化 21：Double Warp Tiling（warp4x4x2, K 维度加倍 ~ BK=32）

**文件：** `*_warp4x4x2_stages_dsmem` 系列

**做法：** BK=32（即 BK = MMA_K * 2），每个 warp 在 K 方向处理 2 个 block。

**效果：** 更大的 K tile，减少 K 循环次数。

### 优化 22：Register Reuse / Collective Store

**文件：** `*_dsmem_rr`（"rr" = Register Reuse）

**做法：** 利用 warp shuffle（`__shfl_sync`）做 collective store。计算完成后不同线程的结果汇合，一次性写回全局内存。

**效果：** 减少写 C 矩阵的代价，优化寄存器使用。

### 优化 23：x4 展开（更激进的循环展开）

**文件：** `*_dsmem_x4`

**做法：** 在 MMA 计算循环中做更深层次的展开（x4 unrolling），增加指令级并行度（ILP），让 warp scheduler 能更好地填充执行槽。

### 优化 24：Thread Block Swizzle（线程块重排序，优化 L2 缓存）

**做法：** 通过 `grid.z` 维度来控制 block 的调度顺序。
- 正常顺序：`bx = blockIdx.x`
- 加 swizzle：`bx = blockIdx.z * gridDim.x + blockIdx.x`

将原本按 N 方向顺序处理的 block 重新排列，让相邻 block 在 K 维度上也相邻，从而更好地利用 L2 缓存（L2 Cache Locality）。

**效果：** 提高 L2 Cache 命中率，在大矩阵时有显著提升。

**关键思维：** 正常 Grid 调度可能导致相邻 block 访问不连续的内存，通过 remapping 使相邻 block 访问相近内存 → L2 友好。

### 优化 25：SMEM Swizzle（共享内存异或重映射，彻底消除 Bank Conflict）

**文件：** `*_swizzle` 系列

**做法：** 在写共享内存时，用异或（XOR）运算对列索引进行重映射：
```
permuted_j = ((j / 8) ^ (i / 4)) % (stride / 8) * 8
```
打乱了行-列 → bank 的映射关系，从源头上消除 bank conflict。

**效果：** 相比 SMEM Padding（只能减轻冲突），SMEM Swizzle 能完全消除 bank conflict。但需要在每次读写时计算正确的物理地址。

**关键思维：** Padding 是在数据旁边加"空列"来错开 bank（治标）；Swizzle 是直接重新排列数据到 bank 的方式（治本），彻底消除冲突。

### 优化 26：TN Layout（矩阵 B 列主序存储）

**文件：** `*_tn` / `*_tn_swizzle*` 系列

**做法：** A 保持行主序 [M,K]，B 使用列主序（即转置的行主序）[N,K] 存储。`ldmatrix` 的 `.trans` 模式从共享内存加载 B 数据。TN = A(RowMajor) × B(ColMajor)。

**效果：**
- B 的列主序存储使得从全局内存加载 B 时更加连续（Coalesced Access）
- `ldmatrix.trans` 可以直接生成 MMA 需要的数据排列（无需额外转置操作）
- SMEM Swizzle 在 TN 布局上效果最好（可完全消除 bank conflict）

> 注意：对于 NN layout，使用 SMEM Padding 缓解 bank conflicts；对于 TN layout，用 SMEM Swizzle 消除 bank conflicts。

### 优化 27：TN + SMEM Swizzle x4（终极组合优化）

**文件：** `*_tn_swizzle_x4`

**做法：** 整合 TN 布局 + 多级流水线 + SMEM Swizzle + x4 展开。

---

## 第四阶段：使用 CUTLASS CuTe

### 优化 28：CuTe API + Block Swizzle + SMEM Swizzle + TN

**文件：** `hgemm_mma_stages_block_swizzle_tn_cute.cu` (cute_tn)

**做法：** 使用 NVIDIA 官方的 CUTLASS CuTe 库来自动管理 SMEM Swizzle。CuTe 是 CUTLASS 的模板元编程框架，可以在编译期自动计算最优的 Swizzle 模式（参数如 `<3, 3, 3>` 定义 XOR 位宽），同时整合了 Block Swizzle（L2 Cache 友好）和 Multi-Stage（2~4）。

**效果：** 最终极的性能，在 RTX4090 上达到 156~157 TFLOPS，约 cuBLAS 的 97%~99%+。很多 case 甚至超过 cuBLAS。

**关键思维：** CuTe 把 SMEM Swizzle 的复杂地址计算抽象成了类型系统的一部分，在编译期完成所有计算，运行时无额外开销。

---

## 优化路径总览

### CUDA Cores 优化线（第一阶段，不使用 Tensor Cores）

```
naive → Block Tile(共享内存) → Thread Tile(每线程算多个元素) →
Pack LDST(128bit打包读写) → BCF(列主序减少bank conflict) →
Padding(填充缓解bank conflict) → Double Buffers(双缓冲计算加载重叠) →
BK↑(增大K tile 8→16→32) → cp.async(硬件异步拷贝) → TM↑(16×8)
```

### WMMA API 优化线（第二阶段，使用 Tensor Cores 高层 API）

```
WMMA naive → Tile MMA(多warp协作) → Warp Tiling(每warp做更多MMA) →
DBuf+Async+Padding(整合优化) → m32n8k16(探索不同tile形状)
```

### MMA PTX 优化线（第三阶段，使用 Tensor Cores 汇编级控制）

```
MMA naive → Tile+Warp → Multi-Stage(多级流水线2~4级) →
Dynamic SMEM(动态共享内存) → Double Warp Tiling(warp4x4x2) →
Reg Reuse(寄存器复用+collective store) → x4 Unroll(深度展开) →
Block Swizzle(L2缓存优化) → SMEM Swizzle(消除bank conflict) →
TN Layout(B列主序) → TN+Swizzle+x4(终极组合)
```

### CuTe 之路（终点站）

```
CuTe + Stage + Block Swizzle + SMEM Swizzle + TN
```

---

## 关键技术概念速查表

| # | 概念 | 说明 |
|---|------|------|
| 1 | Block Tile | 把大矩阵切成小块，每个 block 独立计算一块 |
| 2 | Thread Tile | 每个线程算多个元素（而非 1 个），提高计算密度 |
| 3 | K Tile | K 维度分小段，每次加载一段到共享内存 |
| 4 | Shared Memory | GPU 片上高速缓存，block 内所有线程共享 |
| 5 | Pack LDST | 用 128-bit 指令（float4）一次读写 8 个 half |
| 6 | Bank Conflict | 共享内存 32 bank 的并行访问冲突（同一 bank 不同地址） |
| 7 | SMEM Padding | 加填充列改变数据到 bank 的映射，缓解 bank conflict |
| 8 | Double Buffers | 双缓冲区交替使用，让计算和数据加载重叠 |
| 9 | cp.async | 异步拷贝 PTX 指令，硬件自动搬运数据到共享内存 |
| 10 | Multi-Stage | 多级流水线（2~6 级），更深地隐藏访存延迟 |
| 11 | Dynamic SMEM | 动态共享内存，超过 48KB 时必须使用 |
| 12 | Block Swizzle | 线程块重排序（grid.z remapping），提升 L2 缓存命中率 |
| 13 | SMEM Swizzle | 共享内存地址异或映射，从源头消除 bank conflict |
| 14 | TN Layout | B 矩阵列主序存储，更好的内存合并访问 |
| 15 | Warp Tiling | 每个 warp 做多个 MMA/WMMA 操作 |
| 16 | WMMA | CUDA 高层 Tensor Core API（m16n16k16/m32n8k16） |
| 17 | MMA PTX | PTX 汇编级 Tensor Core 操作（m16n8k16），更灵活可控 |
| 18 | ldmatrix | PTX 指令：从共享内存加载矩阵数据到寄存器（支持 .trans） |
| 19 | CuTe | CUTLASS 模板元编程框架，编译期自动优化 Swizzle 等 |
| 20 | Register Reuse | 寄存器复用 + warp shuffle 集体写回结果 |
| 21 | ILP | 指令级并行（循环展开让 warp scheduler 有更多指令可调度） |
| 22 | `__hfma` | 半精度融合乘加硬件指令（Fused Multiply-Add） |
| 23 | Coalesced Access | 合并内存访问（一个 warp 32 线程访问连续地址 → 1 次事务） |

---

## 性能梯队

> 测试平台：NVIDIA RTX 4090，理论 Tensor Core FP16 峰值 165 TFLOPS

| 系列 | 性能 | 备注 |
|------|------|------|
| CUDA Cores 系列 | < 53 TFLOPS | 不使用 Tensor Cores |
| WMMA API 系列 | 138-145 TFLOPS | 约 95%~98% cuBLAS |
| MMA PTX 系列 | ~150 TFLOPS | 超越部分 cuBLAS case |
| CuTe TN + Swizzle | 156~157 TFLOPS | 约 97%~99%+ cuBLAS，最优 |

---

## 性能对比要点

- **NVIDIA RTX 4090：** WMMA(m16n16k16) 比 MMA(m16n8k16) 更好，大矩阵 WMMA 更优
- **NN layout：** 使用 SMEM Padding 缓解 bank conflicts
- **TN layout：** 通过 CUTLASS/CuTe 的 SMEM Swizzle 消除 bank conflicts
- C++ 二进制测试比 Python 测试性能略高（PyTorch Python 绑定有额外开销）
