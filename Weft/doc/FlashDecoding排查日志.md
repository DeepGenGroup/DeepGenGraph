

结合 [flash_decoding_mha_causal.py](file:///data2/xsl/DeepGenGraph/Weft/python/examples/flash_decoding_mha_causal.py)、实测日志 [flashdecode.log](file:///data2/xsl/DeepGenGraph/Weft/doc/flashdecode.log) 以及编译器生成的日志与 LLVM IR（[FlashDecodeSplit/block-to-llvm.log](file:///data2/xsl/DeepGenGraph/Weft/build/python-kernels/FlashDecodeSplit-w03chanp/block-to-llvm.log)、[FlashDecodeMerge/block-to-llvm.log](file:///data2/xsl/DeepGenGraph/Weft/build/python-kernels/FlashDecodeMerge-2vigiqgn/block-to-llvm.log)），短 `seqLen` 下加速比很低的本质是：**Weft 实现存在约 115–120 μs 的极高固定底噪耗时，而短序列下 FA 单 kernel 只需 ~72 μs**。

先看 [flashdecode.log](file:///data2/xsl/DeepGenGraph/Weft/doc/flashdecode.log) 的耗时曲线（`B=1, H=32, S_q=1, D=128, SPLIT=512`）：

| `S_kv` | `splits` | Split 总 WG（1-wave） | Weft（Split+Merge） | FA Baseline | 加速比 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1025..1028` | 3（2 满 + 1 尾） | 96 | **0.119 ~ 0.122 ms** | **0.072 ms** | **0.59× ~ 0.61×** |
| `2049..2052` | 5（4 满 + 1 尾） | 160 | **0.120 ~ 0.125 ms** | **0.125 ~ 0.128 ms** | **1.01× ~ 1.06×** |
| `4097..4100` | 9（8 满 + 1 尾） | 288 | **0.146 ~ 0.151 ms** | **0.308 ~ 0.350 ms** | **2.11× ~ 2.38×** |

注意：`S_kv` 从 `1025` 翻倍到 `2049` 时，Weft 耗时几乎没变（`0.120 ms → 0.124 ms`，仅 +4 μs）；而 FA（单 kernel 仅 32 个 WG 沿 KV 串行扫描）耗时近似线性飙升（`72 μs → 127 μs → 348 μs`）。直到 `S_kv` 很大把 FA 拖慢，沿 KV 并行的收益才盖过这 ~120 μs 的底噪。

造成短 `seqLen` 底噪极高、加速比低的原因分为**编译器代码生成退化（最核心）**和**算法/分块设计限制**两层：

---

### 一、核心主因：Weft 针对 Attention 的关键编译优化在 `FlashDecodeSplit` 上几乎全线失效

用最新 `weftc` 重新编译确认，以下问题在当前工作区仍然全部存在（对比 [mha_causal_dynshape_tileD/block-to-llvm.log](file:///data2/xsl/DeepGenGraph/Weft/build/python-kernels/mha_causal_dynshape_tileD-rzel9_n0/block-to-llvm.log) 一目了然）：

1. **无双缓冲、无流水线、无跨迭代预取，12 个 LDS buffer 全挤在 4KB 里串行等 `vmcnt(0)` + `barrier`**
   - 日志实锤：`FlashDecodeSplit` 中 `MultiVersionBuffer`、`AutoPipeline`、`Cross BN K0 plan` 全部未触发，虽然配置了 `shm_max_budget=16384`，实际仅分配了 `LDS=4096, buffers=12, handoff-barriers=11`。
   - 每次 `k0` 迭代（64 tokens）内部必须串行执行 4 片 K + 4 片 V 的同步拷贝，包含 **11 次 `handoff-barriers` + 8 次 `s_waitcnt vmcnt(0)`**；一个 512-token 的满 split 跑 8 轮就是 **88 次 barrier + 64 次全停顿等待**。
   - Decoding 是典型的**访存延迟敏感型**算子，加上 `block=(64, 1, 1)` 单 WG 只有 1 个 wave，没有多 wave 隐藏延迟，每次 4KB 搬运的显存延迟都直接裸露在关键路径上。
   - **触发根因有两条**：
     - **循环下界卡死了尾块剥离**：[CheckedGlobalIO.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/WeftToBase/CheckedGlobalIO.cpp#L500-L511) 中 `nonnegativeAlignedLower()` 要求 `lowerBoundMap` 中至少含有一个非负常量表达式（如 `0` 或 `max(0, ...)`），而 `FlashDecodeSplit` 的下界是 `start = part * 512`（`affine_map<(d0) -> (d0 * 512)>`，无常量项），直接返回 `false`。结果 `PeelMaskedLoopTailsPass` 跳过（`Masked loop tails: 0 iterations peeled`），主循环与尾块未分离，`SpecializeBlockIOPass` 在循环内给每个拷贝套上 `scf.if`（`tail-branches=5, masks-removed=0, score-padding-folded=0`），直接阻断了 `MultiVersionBuffer` 与 `AutoPipeline`。
     - **沿用旧式自动切分而非显式双缓冲**：代码使用 `attention_tiles=(32, 32)` + `"dma-pack": "legacy"`，未像 [mha_causal_dynshape_tileD.py](file:///data2/xsl/DeepGenGraph/Weft/python/examples/mha_causal_dynshape_tileD.py#L51-L120) 那样采用 `attention_tiles=False` + 显式 `PipelinedFor(SPLIT_D, num_stages=2)`。

2. **循环不变的 `Q` 未驻留寄存器，每轮 `k0` 迭代被反复从 Global 重载进 LDS 4 次**
   - 日志实锤：`Invariant block inputs: 0 guarded tiles retained; budget 0 words/thread`、`RetainInvariantFragments: 0 operand tiles retained`。
   - 因为动态边界循环既无法证明 `nonempty(loop)` 也没有 `weft.peeled_tail`，[RetainInvariantFragments.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/WeftToBase/RetainInvariantFragments.cpp#L440-L445) 直接跳过；DSL 里也没有显式调用 `wl.to_register(wl.mul(q, scale))`。
   - 在 [FlashDecodeSplit/kernel.ll](file:///data2/xsl/DeepGenGraph/Weft/build/python-kernels/FlashDecodeSplit-w03chanp/kernel.ll#L162-L260) 中可以看到：`k0` 循环体内每个 D 分片都会重新 `Global load Q → 写 @shm_0 → s_barrier → 读 @shm_0 → fmul scale → s_barrier → 被 K 覆盖`。原本只需读一次的 256 字节 Q 向量，在一个 512-token split 中被反复重载了 **8 轮 × 4 片 = 32 次**，白白多出大量全局访存和 barrier。

3. **缺少 `alignment=16` 声明，导致 `Partial tile DMA = 0`，尾块退化为 128 次标量 `load half` + 分支**
   - [flash_decoding_mha_causal.py](file:///data2/xsl/DeepGenGraph/Weft/python/examples/flash_decoding_mha_causal.py#L29-L33) 定义 `QType / KType / VType` 时未加 `alignment=16`（对比 [mha_causal_dynshape_tileD.py](file:///data2/xsl/DeepGenGraph/Weft/python/examples/mha_causal_dynshape_tileD.py#L34-L42)），使 `tileOriginAlignment().guaranteed` 退化为 2 字节（`< 16`），导致 [CheckedGlobalIO.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/WeftToBase/CheckedGlobalIO.cpp#L855) 的 `prefixAxis()` 直接拒绝，**完全无法生成前缀向量化 DMA**。
   - 而测试点 `S_kv = 1025, 2049, 4097` 恰好都是 `512 的整数倍 + 1`，最后一个 split（仅 1~4 个有效 token）全数撞进 K 尾块标量慢路径：在 [FlashDecodeSplit/kernel.ll](file:///data2/xsl/DeepGenGraph/Weft/build/python-kernels/FlashDecodeSplit-w03chanp/kernel.ll#L509-L650) 中展开了 **4 片 × 32 次 = 128 次标量 `load half` + `store half` + 条件分支**（整个 kernel 共 136 次标量 `load half`、181 条 `br i1`）；同时满块入口也保留了运行期 `ptr % 16 == 0` 判断和含 `sdiv i64`（全 kernel 共 13 处 64 位整除）的标量 fallback 循环。
   - 此外，12-18 测试日志所用版本还带有 `Dynamic DMA windows: rebased=16, capacity-guarded=16`（额外运行期 `ballot` 守卫，最新 `weftc` 已消为 `0`）。

4. **Attention 主循环微架构级优化全部未命中**
   - 日志显示 `Attention loop: addresses=0 qk-init=0 defer-max=0 pv-packs=0`、`MaskAddBypassBlock: 0`、`Relative mask immediates: 0`、`HoistWaveInvariants: 0 LDS bases`。
   - 另外因为 `FlashDecodeSplit` 必须写出 `Max` 供 Merge 使用，running max 逃逸循环，导致 `Block lazy softmax base: skipped`（每轮迭代都要做完整 softmax rescale）。

---

### 二、算法与分块超参数在短 `seqLen` 下的固有开销

即便修完编译器退化，以下结构性开销在 `S_kv` 较小时也会显著拉低相对 FA 的加速比：

1. **固定大 `SPLIT = 512` 锁死了关键路径下限，短序列并行度不足且负载不均**
   - 只要 `S_kv > 512`，满块 WG 就被固定锁死在 `512 / 64 = 8` 轮串行迭代，无法通过更小 `SPLIT`（如 `128 / 256`）把单 WG 耗时压低。
   - `S_kv = 1025` 时仅 `splits = 3`（共 `96` 个单-wave WG，其中 `part=2` 的 32 个 WG 仅算 **1 个 token**，有效工作 WG 仅 64 个），在 DCU 上远未打满全卡 CU 与显存带宽（整个 `S_kv=1025` 的 KV 总量仅 `1×32×1025×128×2×2B ≈ 16 MB`）。
   - 若 `S_kv <= 512`，`splits = 1`，完全没有 KV 并行度，却仍多付出一次写回中间结果 + Merge kernel 的成本。

2. **双 Kernel 架构 + `FlashDecodeMerge` 的固定开销在短序列无法摊销**
   - 计时涵盖 `launch_split()` + `launch_merge()` 两次启动、中间全局同步以及 `Partial / Sum / Max` 的全球写回与再读取；而 FA 是单 kernel 完成。
   - [FlashDecodeMerge](file:///data2/xsl/DeepGenGraph/Weft/python/examples/flash_decoding_mha_causal.py#L97-L125) 的 `grid=(1, 32, 1)` 仅 32 个单-wave WG，即便 `parts = 3` 也固定走 `BM=16, BP=16` 的 `v_mmac` 矩阵乘、三段 LDS 搬运、`10` 次 `s_barrier`（见 [FlashDecodeMerge/kernel.ll](file:///data2/xsl/DeepGenGraph/Weft/build/python-kernels/FlashDecodeMerge-2vigiqgn/kernel.ll#L720-L1038)），且 `parts < 4` 时 `Sum / Max` 全部落入逐元素标量 `load float` 分支。在总耗时仅几十微秒的短序列场景下，这部分固定开销占比很高。

3. **`S_q = 1` 强制 Padding 到 `BM = 16`**
   - 为凑 `16x16x16` MMAC，`BM = 16` 中 15 行都是 0 填充（有效算力占比仅 1/16），Split 里的 `online_softmax / reduce` 和 Merge 里的 `16x16` 计算都带着 15 行冗余空转。

---

### 三、建议优化优先级

1. **先打通 `FlashDecodeSplit` 的编译优化链路（收益最大，直接压低 120 μs 底噪）**：
   - 给 `QType / KType / VType` 加上 `alignment=16`，参考 [mha_causal_dynshape_tileD.py](file:///data2/xsl/DeepGenGraph/Weft/python/examples/mha_causal_dynshape_tileD.py#L106-L120) 改为 `attention_tiles=False` + 循环外 `wl.to_register(wl.mul(q, scale))` + 内层显式 `PipelinedFor(SPLIT_D, num_stages=2)`，移除 `"dma-pack": "legacy"`。
   - 放宽 [CheckedGlobalIO.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/WeftToBase/CheckedGlobalIO.cpp#L500-L511) 的 `nonnegativeAlignedLower()`（允许可证明非负且对齐的下界，如 `block_id_x * 512`），使 `PeelMaskedLoopTails` → `Partial tile DMA` → `MultiVersionBuffer` / `AutoPipeline` 全部生效。
2. **针对短 `S_kv` 调整分片与两阶段策略**：
   - 减小 `SPLIT`（或根据 `B * H` 与 `S_kv` 动态选择 `SPLIT`，例如短序列用 `128` 或 `256`）以提高 `B=1` 短序列时的并行 WG 数、缩短单 WG 串行长度；
   - 当 `splits == 1`（`S_kv <= SPLIT`）时直接跳过 `FlashDecodeMerge`（单 kernel 直写 `O`）；
   - 轻量化 `FlashDecodeMerge`（或减少其中的 barrier / 避免对极少 `parts` 做重型 16×16 MMAC + 标量加载）。
3. **目标机定位验证**：在 DCU 上分别对 `launch_split()` 和 `launch_merge()` 单独计时，并补测 `S_kv = 1024`（对齐、无 1-token 尾块）与 `S_kv = 1025`（触发尾块）的对比，即可直接量化尾块标量退化与 Merge 各自的精确占比。