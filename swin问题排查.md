
### 三、当前 LLVM IR 中发现的其他主要性能问题（按影响排序）

1. **【严重】大量 2-byte 标量 LDS 读（`load half`）+ 严重 Bank Conflict**
   - **现象**：FWD 有 **244 次** `load half, ptr addrspace(3)`（例如 [L171-L245](file:///home/xushilong/.gemini/antigravity/brain/a4babb89-f6a4-419d-80b0-5eda6126a034/scratch/swinv2_after/swinv2_fused_fwd_v3-fcmpcvyf/kernel.ll#L171-L245)、[L3970-L4030](file:///home/xushilong/.gemini/antigravity/brain/a4babb89-f6a4-419d-80b0-5eda6126a034/scratch/swinv2_after/swinv2_fused_fwd_v3-fcmpcvyf/kernel.ll#L3970-L4030)）；BWD 有 **568 次** `load half` + **144 次** `store half`（LDS）。
   - **根因**：`K`/`V`/`QT`/`VT`/`DO` 等 `f16` 矩阵的 LDS buffer 未进入 `SharedMemoryPlan`（日志显示仅对 `64x64xf32` / `64x16xf32` 做了 swizzle，所有 `f16` 矩阵均无 swizzle 和向量化矩阵读），读入 `v_mmac` 时按 **128B 跨步逐个 `load half` 再 `insertelement <4 x half>`**；不仅 LDS 指令数膨胀 **4×**，且 128B = 32 个 4B bank，相邻 lane 落在相同 bank 造成严重 bank conflict。
   - **同时在 BWD**：12 个真实（非零）的 `weft.convert_layout_frag`（主要是 `zs[0/1]`、`pds[0/1]` 同时作为 `dQ` 的 A 与 `dK/dV` 的 B，以及 `dk0 + dkt` 布局差异）回退到 LDS scratch，产生 14 个额外 scratch buffer，且写回 scratch 时是 **16 次连续 2B 标量 `store half`**（如 [BWD L6001-L6031](file:///home/xushilong/.gemini/antigravity/brain/a4babb89-f6a4-419d-80b0-5eda6126a034/scratch/swinv2_after/swinv2_fused_bwd_v3-6tltcib0/kernel.ll#L6001-L6031)），未合并成 `<4 x half>` / `<8 x half>` 向量写，并引入额外 24+ 次 `s.barrier`（如 [L6033-L6045](file:///home/xushilong/.gemini/antigravity/brain/a4babb89-f6a4-419d-80b0-5eda6126a034/scratch/swinv2_after/swinv2_fused_bwd_v3-6tltcib0/kernel.ll#L6033-L6045) 仅隔 4 条向量读就连续两次 barrier）。

2. **【严重】LDS 峰值超 32 KB，直接把 CU 并发度压到 1 WG/CU**
   - **FWD（43,008 B）**：峰值出现在 `t=158`，由 `V0(8 KB) + V1(2 KB) + Bias0(16 KB) + Mask0(16 KB)` 同时存活造成。`Bias` 和 `Mask` 均无跨线程复用，仅用于逐元素加到 `dot`；若直接走全局向量读进寄存器（或先消费完 `Bias0` 再载入 `Mask0` 错开生命周期），LDS 峰值可从 **43 KB 降至 ≤ 26.6 KB（甚至 ~18 KB）**，64 KB LDS 下并发度直接翻倍到 **2 WG/CU**。
   - **BWD（52,036 B，55 个 buffer）**：除了上述 `Bias`/`Mask` 与 14 个 scratch buffer 外，`AnalyzeShmLiveness` 把 `PipelinedFor` 循环体内 40 个 buffer 的生命周期全粗粒度压成 `live [47, 47]`（总和 125 KB），仅靠后端 `SharedExecutionPlan` 压缩到 52 KB。

3. **【严重】全局内存非合并 2-byte 标量访存（转置视图 `KT`/`VT`/`QT`/`DOT` 与写回 `DK`/`DV`）**
   - **FWD**：20 次跨步标量 `load half`（`KT` 视图 stride=`3*H*64`）；
   - **BWD**：**80 次标量 `load half` + 100 次标量 `store half`（`DK`/`DV`，见 [BWD L13278-L13335](file:///home/xushilong/.gemini/antigravity/brain/a4babb89-f6a4-419d-80b0-5eda6126a034/scratch/swinv2_after/swinv2_fused_bwd_v3-6tltcib0/kernel.ll#L13278-L13335)）+ 33 次标量 `store float`（`DR`/`DS`）**。
   - 根因是 `weft.buffer_view` 丢失转置 stride 信息，未能沿物理连续的 `D` 维（64 个 half = 128B）向量化 `<8 x half>` 合并读写并在 LDS 中转置；`DK`/`DV` 的 100 次 2B 标量全局写会导致严重的写事务放大。

4. **【高】Philox Dropout 膨胀占 31%~50% 代码体积，且单次 10 轮只取 1/4 输出**
   - **FWD**：41 个完全展开的 `.lr.ph*` Philox 块，共 **4,451 行 LLVM IR（占全函数 49.6%）**；
   - **BWD**：42 个 Philox 块，共 **4,528 行 LLVM IR（占全函数 30.8%）**；
   - 即使 `drop_p == 0`，统一条件 `%drop_p > 0` 被拆成 41/42 次逐元素分支与偏移计算，且巨量代码膨胀严重挤占 I-Cache；此外每次 10 轮 Philox 产出 4 个 `u32`，当前每个元素单独算 10 轮只取 `x`（4× 冗余算力）。若用 block 级 `scf.if (%drop_p > 0)` 包裹整块或单次 Philox 产出 4 个元素，可大幅缩减指令缓存压力和 dropout 开销。

5. **【中高】冗余同步屏障、`1×1` 标量 `Scale` 走异步 DMA+LDS、与 1D 行规约强走 LDS**
   - **1×1 标量 `Scale`（4 字节）**：FWD（[L29](file:///home/xushilong/.gemini/antigravity/brain/a4babb89-f6a4-419d-80b0-5eda6126a034/scratch/swinv2_after/swinv2_fused_fwd_v3-fcmpcvyf/kernel.ll#L29)）和 BWD（[L59](file:///home/xushilong/.gemini/antigravity/brain/a4babb89-f6a4-419d-80b0-5eda6126a034/scratch/swinv2_after/swinv2_fused_bwd_v3-6tltcib0/kernel.ll#L59)）开头都用 `global.load.async.lds(..., 4)` + `s_waitcnt vmcnt(0)` + `s.barrier` 搬运 1 个 float，改为直接标量 `memref.load` 即可省去全套 DMA + barrier。
   - **大量 1D `dim = 1` 行规约仍分配 1D LDS + `s.barrier`**（FWD 12 个 1D LDS alloc，总计仍残余 25 个 `s.barrier`；BWD 残余 71 个 `s.barrier`），在 `block_warps=(4,1)` 下行规约完全是 wave64 内寄存器 shuffle，无需 LDS 和 workgroup barrier。

6. **【中】Async DMA 覆盖率极低 & 16 行尾块 4-wave 冗余计算**
   - Async DMA 仅覆盖极少数 tile（FWD `3 direct`、BWD `2 direct`），主力 `Q`/`K`/`V`/`DO` 均未走 `buffer_load_dwordx4 ... lds` 异步搬运与计算重叠。
   - `N=72` 拆成 `64 + 16` 后，16 行尾块仍由全部 4 个 wave 复制执行（仅 wave 0 写回），浪费 75% 尾块算力。