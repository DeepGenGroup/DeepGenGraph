# 大 Batch Attention 性能优化与来源分析（`19b5bbc6` 至今）

- **基准版本**：`19b5bbc6f661f59b7e1cde01fa3322ba89171ead`（2026-12-18，对应 [dsl测试结果.md](file:///data2/xsl/DeepGenGraph/Weft/doc/dsl测试结果.md)）
- **覆盖范围**：`19b5bbc6` 之后的两次核心提交（`660dba1a`、`38da13f0`）以及当前工作区（2026-12-21 ~ 2026-12-22）尚未提交的编译器与 DSL 优化改动。

---

## 1. 基准问题回顾（`19b5bbc6` 下的大 Batch 瓶颈）

根据 [dsl测试结果.md](file:///data2/xsl/DeepGenGraph/Weft/doc/dsl测试结果.md)，在 `19b5bbc6` 版本（FP16、`H=32`、`D=128`、`BM=BN=128`）下，`B=1` 与 `B=8` 存在显著落差：

| 算子 | `B=1` 领先组数 | `B=8` 领先组数 | `B=8` 典型落后区间（相对 FA 加速比） |
| --- | ---: | ---: | --- |
| MHA-tileD（causal） | 5/7 | 1/7 | `S=1000` (`0.6812×`)、`1024` (`0.9116×`)、`2048` (`0.9387×`)、`4096` (`0.9713×`)、`4100` (`0.9667×`)、`8192` (`0.9783×`) |
| GQA（causal, `H_kv=8`） | 4/7 | 1/7 | `S=1000` (`0.6700×`)、`1024` (`0.8540×`)、`2048` (`0.8841×`)、`4096` (`0.9445×`)、`4100` (`0.9389×`)、`8192` (`0.9754×`) |
| MHA-tileD（noncausal） | 7/7 | 6/7 | 仅 `S=1000` (`0.9680×`) 略慢 |
| SWA（causal, `window=512`） | 7/7 | 6/7 | 仅 `S=1000` (`0.9632×`) 略慢 |

核心矛盾集中在两类场景：
1. **非对齐序列长度（尤以 `B=8, S=1000` 为最）**：`S` 从 `1024` 减到 `1000` 时 KV tile 数完全相同（每 head 均为 36 个），但 DSL 耗时反增 `29.92%`，暴露出严重的尾块慢路径与寄存器溢出问题。
2. **大 Batch 满载执行下的全局调度与稳态主循环效率（`B=8, S=1024~8192`）**：总 Workgroup 数随 `B` 放大 8 倍（`B=8, H=32` 达 2048 ~ 16384 个 WG），硬件进入持续饱和态后，任何 **Workgroup 尾波负载均衡问题、L2 Cache 局部性损失、以及 KV 主循环内的指令气泡与同步等待** 都会直接反映为与 FA 的端到端差距。

---

## 2. 优化总览与性能来源映射

从 `19b5bbc6` 至今，带来大 Batch 性能改善的优化可归纳为**四个核心来源**：

| 编号 | 优化方向 | 代码归属（Commit / 工作区） | 核心性能来源（微架构与调度机制） | 主要受益场景（`B=8`） |
| :---: | --- | --- | --- | --- |
| **一** | **1D 自适应 Workgroup 调度重排** | `38da13f0`（MHA）<br>工作区未提交（GQA/SWA、`CheckedGlobalIO`） | 修复 `G=16` 在中短序列下单组退化导致的 **Causal 尾波重块拖尾**；统一 `batch` 展平与 L2 分组局部性；用位移+乘减消除 Prologue 64 位软件除法 | `S=1000 / 1024 / 2048` 改善最显著；GQA/SWA 在 `B=8` 全长度受益 |
| **二** | **尾块前缀向量化 DMA、尾块双缓冲流水线与跨循环预取** | `660dba1a`（初期 PartialDMA）<br>工作区未提交（前移提升 + 尾块 AutoPipeline + Cross-loop DMA + 联合边界证明） | 消除 K 尾块 **64 次标量加载与 64 组 EXEC 分支**；尾块 4 个 D 分片进入双缓冲流水线；主循环最后一次迭代空闲槽位直接预取尾块 `K0`，静态 `s_barrier` 减半 | `S=1000`、`S=4100` 等所有非对齐序列长度（`B=8` 下 256 个最重 WG 直接脱困） |
| **三** | **尾块 Causal + Padding Mask 简化与全函数立即数折叠** | `660dba1a` + 工作区未提交（`AttentionLoop` 补全） | 静态消除冗余 padding / 行级合并截断阈值 `lastValidKey` + 全函数立即数折叠，彻底消除 **141 次 SGPR spill**（`v_writelane/readlane` 归零） | 非对齐长度（`S=1000 / 4100`）尾块计算与寄存器压力大幅下降 |
| **四** | **KV 主循环稳态调度与延迟隐藏** | 工作区未提交（2026-12-22 `AttentionLoop.cpp`） | 全窗口 `P` packing 与 `V1 DMA / PV0 MMAC` 交织（消除 32 条 `exp2` 纯 VALU 气泡）；零开销锁定 HCU 矩阵读顺序避免 `lgkmcnt` 退化；外提双缓冲第二槽位 `PV1/PV3` LDS 地址；标量化 `delayMax` ballot 谓词 | `S=1024 / 2048 / 4096 / 8192` 大 Batch 稳态主循环吞吐全面提升 |

---

## 3. 各优化项技术原理与性能来源详解

### 3.1 优化一：1D 自适应 Workgroup 调度重排（消除大 Batch 尾波拖尾 + 提升 L2 复用）

#### 改动内容
- **已提交（`38da13f0`）**：
  - [attention.causal.pipeline.json](file:///data2/xsl/DeepGenGraph/Weft/python/examples/attention.causal.pipeline.json)：默认 `workgroup-group-size` 从 `16` 调整为 `4`。
  - [mha_causal_dynshape_tileD.py](file:///data2/xsl/DeepGenGraph/Weft/python/examples/mha_causal_dynshape_tileD.py)：改为 1D launch grid `(cdiv(SQ, BM) * H * B, 1, 1)`，关闭后端自动重排（`workgroup-group-size=0`），在 DSL 内直接手写 `bx -> (q_bid, by, bz)` 映射，按 `num_q = cdiv(qLen, BM)` 无分支分档选择 `group_size`。
  - [compiler.py](file:///data2/xsl/DeepGenGraph/Weft/python/weft/language/compiler.py) & [ops.py](file:///data2/xsl/DeepGenGraph/Weft/python/weft/language/ops.py)：新增 `wl.min`、`wl.umin`、`wl.udiv`、`wl.in_bounds`、`wl.select` 及 `%`、`<<`、`>>` 索引运算与顶层仿射符号追踪。
- **当前工作区未提交（2026-12-22）**：
  - [gqa_attention_causal_dynshape.py](file:///data2/xsl/DeepGenGraph/Weft/python/examples/gqa_attention_causal_dynshape.py)、[gqa_attention_causal_dynshape_tileD.py](file:///data2/xsl/DeepGenGraph/Weft/python/examples/gqa_attention_causal_dynshape_tileD.py)、[swa_attention_causal_dynshape.py](file:///data2/xsl/DeepGenGraph/Weft/python/examples/swa_attention_causal_dynshape.py)、[swa_attention_causal_dynshape_tileD.py](file:///data2/xsl/DeepGenGraph/Weft/python/examples/swa_attention_causal_dynshape_tileD.py)：全部同步迁移到上述 1D 自适应分组映射。
  - [CheckedGlobalIO.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/WeftToBase/CheckedGlobalIO.cpp)：扩展 `CopyBounds`（支持 `SelectOp`、`CeilDivSIOp`、`RemUIOp`、`MinSIOp`、`MinUIOp`、`SubIOp` 及 `isPositiveBufferDim`）与 `boundedByLength`，使 DSL 中 `wl.in_bounds` / `hb % H` 计算出的逻辑坐标仍能通过静态越界证明，不引入额外的访存 mask 回退。

#### 性能来源分析（为何在大 Batch 下收益尤为突出）

1. **修复固定 `group_size=16` 在 `S=1000/1024/2048` 下的单组退化与 Causal 尾波拖尾**：
   - 在 `19b5bbc6` 中，MHA/GQA 固定使用 `workgroup-group-size = 16` + `workgroup-reverse = true`。
   - 当 `S=1000/1024`（`num_q = 8`）或 `S=2048`（`num_q = 16`）时，由于 `group_size >= num_q`，整个 grid **退化为仅有 1 个组**。在 `B=8, H=32`（共 256 个 `(b, h)` 流）下，硬件按 `hb = 0..255` 顺序依次派发每个 `(b, h)` 的全部 `q_bid = num_q-1 .. 0`。
   - 这导致 **`workgroup-reverse` 原本追求的 LPT（最长任务优先）调度完全失效**：直到整个 kernel 末尾（`hb = 255`），硬件仍在派发最重的 `q_bid = 7`（8 个 KV tile）或 `q_bid = 15`（16 个 KV tile）工作组。在尾波（Tail Wave）阶段，部分 CU 已被轻任务释放、空转等待这批最后才启动的重工作组收尾，大 Batch 下尾波绝对损失显著放大。
   - 新版按 `num_q` 分 4 档自适应选择 `group_size = 1 << group_shift`：

     | 序列长度区间 | `num_q` | `group_shift` | `group_size` | 调度效果 |
     | --- | --- | ---: | ---: | --- |
     | `qLen <= 512` | `<= 4` | `0` | `1` | 短序列不分组，优先铺满全卡所有 head/batch，完全按 LPT 从重到轻派发 |
     | `512 < qLen <= 2048` | `<= 16` | `2` | `4` | `S=1024` 分为 2 组、`S=2048` 分为 4 组：重 Q 块全部先发、最后一组仅剩最轻的 `1~4` tile 块收尾，同时同组 4 个 Q 块维持 K/V L2 复用 |
     | `2048 < qLen < 4096` | `< 32` | `3` | `8` | 中长序列过渡档位，平衡 L2 复用与分组粒度 |
     | `qLen >= 4096` | `>= 32` | `4` | `16` | 长序列本身已具备 `>= 2` 组（`S=4096` 为 2 组、`S=8192` 为 4 组），单头 K/V 体积大，扩大组宽以最大化 L2 命中率 |

2. **补齐 GQA 与 SWA 在大 Batch 下的 Batch 展平与 L2 局部性**：
   - 在 `19b5bbc6` 中，[gqa.pipeline.json](file:///data2/xsl/DeepGenGraph/Weft/python/examples/gqa.pipeline.json) 缺少 `workgroup-flatten-batch: true`（`B=1` 无感知，但 `B=8` 下各 batch 无法跨 batch 协同做全局 LPT 排序），且同受 `group_size=16` 单组退化影响；新版 1D 映射在 `batch` 展平后，同一组内相邻 `by`（每 4 个连续 Q head 共享同一 `kv_head = by // 4`）进一步放大了 K/V 的 L2 命中率。
   - [attention.swa.pipeline.json](file:///data2/xsl/DeepGenGraph/Weft/python/examples/attention.swa.pipeline.json) 在 `19b5bbc6` 中完全未启用 workgroup 分组；新版启用 1D 自适应分组后，同 head 相邻滑动窗口（`[q0-512, q0+128)`）高度重叠的 K/V 块可在 L2 中直接复用。

3. **降低 Prologue 地址映射的 64 位整数除法开销**：
   - 利用 `H = 32 = 2^5` 与 `group_size = 2^group_shift`，用 `bx >> (group_shift + 5)` 替代除以 `H * group_size`，并用 `within_group = bx - group_id * group_span`、`q_in_group = within_group - hb * group_width` 替代 `urem`。对比早期草稿版（`nhzbily2`，`sdiv i64 = 4, urem i64 = 2`），最终版（`rzel9_n0`）降至 `udiv i64 = 2, sdiv i64 = 1, urem i64 = 0`，避免每个工作组在入口展开多套 64 位软件除法。

---

### 3.2 优化二：尾块前缀向量化 DMA、尾块双缓冲流水线与跨循环边界预取

#### 改动内容
- **阶段 A — 已提交（`660dba1a`）**：
  - 新增 [PartialDMA.h](file:///data2/xsl/DeepGenGraph/Weft/include/Dialect/Weft/IR/PartialDMA.h)（`weft.partial_shape`），配合 [CheckedGlobalIO.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/WeftToBase/CheckedGlobalIO.cpp)（`completeMaskAxis`、`completePhysicalAxis`、`promotePartialTileIO`）、[LowerWeftAsyncCopy.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/ConvertToLLVM/LowerWeftAsyncCopy.cpp)、[LivelinessAnalyze.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Analysis/LivelinessAnalyze.cpp)、[ShmDataIODesc.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Analysis/ShmDataIODesc.cpp)、[PackSharedMemory.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/WeftToBase/PackSharedMemory.cpp) 和 [WeftOps.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Dialect/Weft/IR/WeftOps.cpp)。
  - 对带 `mem_mask` 且零填充的 GM→LDS 拷贝做轴完整性分析：只要物理连续轴（D 轴，`BD=32` 对齐 16 字节）在 mask 和物理张量上均完整、另一轴（序列轴）为非负前缀，就不再回退到标量循环，而是构造裁剪后的 `memref.subview` 携带动态有效长度 `valid`；每个 lane 仅需比较一次 `srcIndices[partial] < valid`，有效则发射一条 128-bit `buffer_load_dwordx4 ... lds` 直达 LDS，越界则直接向对应 LDS 位置写入零向量。
- **阶段 B — 当前工作区未提交（2026-12-21）**：
  1. **前缀 DMA 提升前移 + 尾块完整 AutoPipeline**：
     - 改动 [PromoteGlobalToSharedAsync.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/WeftToBase/PromoteGlobalToSharedAsync.cpp)、[CheckedGlobalIO.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/WeftToBase/CheckedGlobalIO.cpp)（`prefixAxis` / `buildPrefixSource`）、[MultiVersionBuffer.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Pipeline/MultiVersionBuffer.cpp)、[SharedMemoryPlan.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Analysis/SharedMemoryPlan.cpp)、[LowerWeftAsyncCopy.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/ConvertToLLVM/LowerWeftAsyncCopy.cpp)。
     - 在 `660dba1a` 中，`promotePartialTileIO` 运行在 `AutoPipeline` 之后，因此 `SpecializeBlockIOPass` 仍把每个尾块分片拆成满块/尾块两条 `scf.if` 分支（`tail-branches=16`），且尾块内部 4 个 D 分片（`K0..K3`、`V0..V3`）无法进入 `AutoPipeline` 和双缓冲。
     - 工作区改动让 `SpecializeBlockIOPass` 跳过可证明前缀拷贝的分支拆分（`tail-branches` 从 **`16 → 4`**），并在 `PromoteGlobalToSharedAsyncPass` 就直接提升为带 `weft.partial_shape` 的 `async_copy_gm_to_shm`——**使剥离出的尾块循环内部 4 个 D 分片首次获得与主循环同等级的 `AutoPipeline` 4 级流水与 16 KiB 双缓冲**（尾块内额外省去 `3 + 3 = 6` 个 `barrier`，DMA 窗口实例从 `66` 降回 `44`）。
  2. **跨循环边界 DMA 预取（`Cross-loop DMA`）**：
     - 改动 [SharedMemorySchedule.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Analysis/SharedMemorySchedule.cpp)（`collectSuccessor`、`atMostOneIteration`、`materializeCrossIteration`）、[SharedMemoryPlan.h](file:///data2/xsl/DeepGenGraph/Weft/include/Analysis/SharedMemoryPlan.h)、[ThreadScheduleUtils.h](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/ConvertToLLVM/ThreadScheduleUtils.h)。
     - 主 KV 循环原本存在跨迭代 `K0` 预取（`Cross BN K0`），但在主循环**最后一次迭代**（`!hasNext`）时，预取槽位处于空置状态；退出主循环进入尾块循环时又需同步发射尾块的 `K0` DMA 并等待。
     - 新机制自动证明紧随主循环的后继尾块循环至多执行 1 次、且其开头 `K0` 拷贝复用同一个环形 LDS 槽位（`buffer=4 -> 12`），于是在主循环末轮（或主循环 0-trip 时的 prologue）直接提前发射尾块 `K0` DMA，与主循环末轮 `PV` 计算并行重叠，并由主循环已有的退出 `wait_buffer_ready` 发布，直接删去尾块开头的 `issue`、`wait` 以及循环交接处的额外 `barrier`。
  3. **多线性项联合边界证明（保持 32-bit 紧凑 DMA 偏移）**：
     - 改动 [TranslateToLLVM.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/ConvertToLLVM/TranslateToLLVM.cpp)（`threadOffsetBounds(ArrayRef<OffsetTerm>, ...)` 与 `boundedDMAWindow`）。
     - 当谓词化前缀拷贝叠加 XOR Swizzle 后，LLVM 重结合可能把负的 Swizzle 修正项拆入独立 GEP，导致逐项非负检查失败。新求解器在完整 workgroup 线程域上联合验证多项和落入 `[0, UINT32_MAX - width]`，确保所有 44 处 DMA 均维持 `rebased=44, capacity-guarded=0`，不回退到高开销的容量守卫寻址。

#### 性能来源分析
- 在 `19b5bbc6` 中（详见 [问题分析.md](file:///data2/xsl/DeepGenGraph/问题分析.md)），`S=1000` 尾块有效行数达 `104/128`（`81.25%`），K 尾块 4 个 D 分片全部退化为标量加载，共生成 **64 次 `global_load_ushort` + 64 次 `ds_write_b16` + 64 组 `s_and_saveexec_b64 / s_cbranch_execz`**（静态汇编 1576 条指令），且全部 64 组都会实际执行。
- 在 `B=8` 下，共有 `8 × 32 = 256` 个工作组进入该最重 Q 块的慢路径（同时承担 Q/K/V 尾块加载、O 尾块写回和更多 barrier）。
- 经过前缀 DMA 向量化 + 尾块双缓冲流水线 + 跨循环 `K0` 预取后：
  - 汇编实测 `global_load_ushort`：**`64 → 0`**，`ds_write_b16`：**`64 → 0`**；
  - 整个 kernel 静态 `s_barrier` 总数从 **`46 → 23`（减半）**，静态 `s_waitcnt vmcnt(0)` 从 `21`（`660dba1a` 一度为 `33`）降至 **`20`**；
  - 尾块与主循环的执行形态完全对齐，消除了非对齐序列下最重工作组拖垮全局耗时的根源。

---

### 3.3 优化三：尾块 Score Mask 表达式简化与全函数立即数折叠（消除 141 次 SGPR Spill）

#### 改动内容
- **已提交（`660dba1a`）**：
  - [CheckedGlobalIO.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/WeftToBase/CheckedGlobalIO.cpp)：`foldCompleteScorePadding` 新增 `impliedPadding`，当区间分析证明 `end < limit` 时直接在 `or` 中消除冗余的 `kj >= kvLen` padding 比较。
  - [CausalMaskLowering.h](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/WeftToBase/CausalMaskLowering.h) & [WeftBaseToTheadlevelIR.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/WeftToBase/WeftBaseToTheadlevelIR.cpp)：对于无法静态消除 padding 的对齐 2 的幂尾块，预计算块内唯一截止列 `lastValidKey = min(BN, kvLen - min(kv0, kvLen)) - 1`，每行只做一次 `boundary = min_si(boundary, lastValidKey)`，将 causal 与 padding 合并为单条局部相对比较 `c > boundary`。
  - [AttentionLoop.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/ConvertToLLVM/AttentionLoop.cpp)：扩展 `clippedRows` 识别 `smin(..., validKeys - 1)` 截断；并将 `foldRelativeMaskImmediates` 的扫描范围从“仅最内层循环”扩展到**整个函数**（覆盖循环外的 peeled tail 块）。
- **当前工作区未提交（2026-12-22）**：
  - [AttentionLoop.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/ConvertToLLVM/AttentionLoop.cpp)：增强 `columnBase`（兼容 `identity("=v,0,i")` 与 SLP 向量 `AND` 掩码）及 `sameColumnIndex`（识别 `lshr(zext(tid), k)` 与 `zext(lshr(tid, k))` 低位等价），保证 Swizzle + PRE + SLP 后的所有相对掩码比较都能稳定折叠为小立即数比较。

#### 性能来源分析
- 在 `19b5bbc6` 中，尾块 causal + padding mask 无法折叠，汇编膨胀至 **764 条静态指令**（完整块仅 142 条），导致寄存器分配器在该区域产生 **141 次 SGPR spill**（`v_writelane_b32` 138 次、`v_readlane_b32` 138 次），直接拉高尾块延迟与指令发射压力。
- 优化后，`Relative mask immediates` 从 `2` 提升到 **`4`**（主循环与尾块均命中）；2026-12-22 实测汇编（[kernel.amdgcn.bad.log](file:///data2/xsl/DeepGenGraph/kernel.amdgcn.bad.log)）中：
  - `sgpr_spill_count`：**`141 → 0`**；
  - `v_writelane_b32 / v_readlane_b32`：**`138 / 138 → 0 / 0`**；
  - `sgpr_count`：**`100 → 91`**。

---

### 3.4 优化四：KV 主循环稳态指令级调度与延迟隐藏（直接缩小 `B=8` 长序列核心差距）

对于 `B=8, S=1024/2048/4096/8192`，完整 KV 块占计算量的绝对主体（例如 `S=4096` 每 head 528 个 KV tile 中 527 个是完整块）。2026-12-22 工作区未提交的 [AttentionLoop.cpp](file:///data2/xsl/DeepGenGraph/Weft/src/Conversion/ConvertToLLVM/AttentionLoop.cpp) 针对稳态主循环新增了 **4 项微架构级优化**：

1. **全窗口 `P` Packing 与 `V1 DMA / PV0 MMAC` 交织（Full-Window `interleavePVPacks`）**：
   - **旧版瓶颈**：`19b5bbc6` 的 `interleavePVPacks` 仅在后半段 `packs[8..15]` 交织；主循环每次迭代需先串行执行 **32 条 `exp2`**（期间 0 条 MMAC），然后才 `wait(V0)` 并发射 **`V1 DMA`**，直到第 **36 条 `exp2`** 后才发射首条 `PV0 MMAC`（对应 [2026-12-15-mha-b8-schedule.md](file:///data2/xsl/DeepGenGraph/docs/benchmarks/2026-12-15-mha-b8-schedule.md) 记录的 VALU/TRANS 气泡）。
   - **优化机制**：将行前半 `packs[k]` 与行后半 `packs[8+k]` 按 `k-slice` 配对，把 `wait(V0) + barrier + V1 DMA + reads[0]` **整体前移到 packing 窗口最前端（首条 `exp2` 之前）**，排布为：
     `[wait..reads[0]] -> (slice[0], slice[8]) -> (reads[1], PV0[0..3], slice[1], slice[9]) -> ... -> (reads[7], PV0[24..27], slice[7], slice[15])`
     同时严格保持每行浮点累加顺序不变。
   - **性能来源（LLVM IR 实测，对比 `nhzbily2` 与 `rzel9_n0`）**：
     - `V0 wait` 之前的 `exp2` 数：**`32 → 0`**；
     - **`V1 DMA` 发射之前的 `exp2` 数：`32 → 0`**——`V1` 从 HBM/L2 的加载延迟被整段 64 条 `exp2` + 28 条 `PV0 MMAC` 充分掩盖；
     - **首条 `PV0 MMAC` 之前的 `exp2` 数：`36 → 8`**——消除长达 32 条 `exp2` 的零 MMAC 气泡，让 TRANS (`exp2`)、LDS Read (`V0`) 与 HCU/MFMA (`PV0`) 在整个窗口内并发执行。

2. **锁定连续 HCU 矩阵读发射顺序（`pinMatrixReadBurstOrder`）**：
   - 在连续的 `MatrixReadM32x16` 突发读之间插入 `llvm.amdgcn.sched.barrier(1030)`（mask = `VALU|SALU|TRANS`，**不产生任何额外硬件 ISA 指令**，静态 `sched.barrier(1030)` 由 `512` 增至 `533`）。
   - **性能来源**：防止 AMDGPU 机器调度器把后序 `k-slice` 的 LDS 读提到 `k=0` 之前，避免硬件等待计数器从只需等待前序返回的 `lgkmcnt(7)` 退化为几乎串行等待的 `lgkmcnt(1)`。

3. **双缓冲第二槽位（`PV1/PV3`）LDS 地址外提与共享（`shareAddresses`）**：
   - 扩展 `MatrixReadM32x16` 地址解锁逻辑以识别带偏移的共享内存基址（`@shm_0 + 8192`）与链式 GEP，并跨循环所有基本块解锁循环不变的 `workitem.id.x` 恒等包装，使 LICM/CSE 将 `PV1`、`PV3` 的 16 次第二槽位读折叠并外提到循环外的 8 个共享 LDS 地址。
   - 同时支持 XOR Swizzle 产生的 `SelectInst` 作为循环不变 DMA 基址，并对跨循环尾块预取中的孤立谓词化 DMA 块单独预算（`isolatedBases`），防止其挤占主循环稳态 DMA 地址外提额度。
   - **性能来源**：日志 `Attention loop: addresses` 从 **`24 → 40`**（新增 16 处地址计算移出 KV 主循环），降低每轮迭代的 VALU 地址开销。

4. **Lazy Softmax `delayMax` Ballot 谓词标量化**：
   - 将 `(<2 x i1> -> bitcast i2 -> icmp ne 0)` 改写为链式标量 OR `((threshold || row0Became) || row1Became)` 直接送入 ballot，防止 `SLPVectorizer` 重新打包（IR 中 `bitcast <2 x i1> to i2` 由 **`1 → 0`**），减少主循环快路径的向量/标量谓词转换开销。

---

## 4. 编译日志、IR 与汇编级指标演进（`mha_causal_dynshape_tileD`）

以下数据来自仓库实测编译产物（`Weft/build/python-kernels/`）及汇编日志（[问题分析.md](file:///data2/xsl/DeepGenGraph/问题分析.md) 与 [kernel.amdgcn.bad.log](file:///data2/xsl/DeepGenGraph/kernel.amdgcn.bad.log)）：

| 观测指标 | `19b5bbc6` 基准<br>(`j0ghxv0_` / 旧汇编) | `660dba1a`<br>(`qljezrip`, 12-21) | 工作区前半<br>(`nhzbily2` / 12-22 13:00 汇编) | 工作区最新<br>(`rzel9_n0`, 12-22 13:57) | 变化说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| `Block IO: tail-branches` | 16 | 16 | **4** | **4** | 消除 12 个 Q/K/V 满/尾双分支 |
| `Partial tile DMA` | 0 | 12 (晚提升) | **12 (早提升)** | **12 (早提升)** | 前移至 `AutoPipeline` 之前 |
| `AutoPipeline` / 双缓冲组数 | 2 / 2 | 2 / 2 | **4 / 4** | **4 / 4** | 尾块 4 个 D 分片首次获得双缓冲流水 |
| `Cross-loop DMA` | 无 | 无 | **`4 -> 12`** | **`4 -> 12`** | 主循环末轮预取尾块 `K0` |
| 静态 `s_barrier` (IR) | 46 | 46 | **23** | **23** | 同步点数量减半 |
| 静态 `s_waitcnt vmcnt(0)` (IR) | 21 | 33 | **20** | **20** | 消除拆分分支造成的冗余等待 |
| `Dynamic DMA windows` (`rebased`) | 42 | 66 | **44** | **44** | 全程 `capacity-guarded=0` |
| 尾块 K `global_load_ushort` / `ds_write_b16` | 64 / 64 | — | **0 / 0** | — | 彻底消除逐元素标量回退 |
| `Relative mask immediates` | 2 | **4** | **4** | **4** | 主循环 + 尾块全部命中 |
| `sgpr_spill_count` (`writelane/readlane`) | **141** (138/138) | — | **0** (0/0) | — | 尾块 SGPR spill 清零 |
| `sgpr_count` | 100 | — | **91** | — | SGPR 占用下降 |
| `Attention loop: addresses` | 24¹ | 24 | 24 | **40** | 第二槽位 `PV1/PV3` 地址外提 (+16) |
| `sched.barrier(1030)` (IR) | 512 | 512 | 512 | **533** | +21 处锁定连续矩阵读顺序 |
| `V0 wait` / `V1 DMA` 前的 `exp2` 数 | 32 / 32 | 32 / 32 | 32 / 32 | **0 / 0** | `V1 DMA` 提前 32 个 `exp2` 发射 |
| 首条 `PV0 MMAC` 前的 `exp2` 数 | 36 | 36 | 36 | **8** | 消除 32 条 `exp2` 零 MMAC 气泡 |
| `delayMax` `bitcast <2 x i1> to i2` | 1 | 1 | 1 | **0** | 标量化 ballot 谓词 |
| Prologue `udiv/sdiv/urem i64` | 2 / 0 / 0 | 2 / 0 / 0 | 0 / 4 / 2 | **2 / 1 / 0** | 1D 映射改用位移+乘减 |

> ¹ 注：`j0ghxv0_` 构建于 `19b5bbc6` 提交前约两小时，日志为 `addresses=13`；`19b5bbc6` 正式提交本身已引入 `invariantDMABase` 将其提升至 `24`，因此 `19b5bbc6` 之后的净增量为 `24 -> 40`。

---

## 5. 各算子当前覆盖状态与工程注意事项

| 算子示例 | 1D 自适应 Workgroup 映射 | 早提升 PartialDMA + 尾块流水线 | `Cross-loop DMA` | 全窗口 `interleavePVPacks` & `addresses` 外提 | 当前代码状态 |
| --- | :---: | :---: | :---: | :---: | --- |
| `mha_causal_dynshape_tileD.py` | 已启用 | 已启用 (12) | 已启用 (`4->12`) | 已启用 (`addresses=40, pv-packs=1`) | 1D 映射在 `38da13f0`；编译器后半部分在工作区 |
| `gqa_attention_causal_dynshape[_tileD].py` | 已启用（工作区） | 已启用 (12) | 已启用 (`4->12`) | `addresses=40`，但 `pv-packs=0`² | 全部在当前工作区未提交 |
| `swa_attention_causal_dynshape[_tileD].py` | 已启用（工作区） | 已启用 (4) | 未触发（SWA 边界不同） | 已启用 (`addresses=35, pv-packs=1`) | 全部在当前工作区未提交 |
| `mha_noncausal_dynshape[_tileD].py` | 未改（仍用后端 `group-size=32`） | 编译器通用生效 | 编译器通用生效 | 编译器通用生效 | 示例脚本未改动 |

> ² 注：[gqa.pipeline.json](file:///data2/xsl/DeepGenGraph/Weft/python/examples/gqa.pipeline.json) 当前配置为 `"softmax-fragments": "pv"`（区别于 MHA/SWA 的 `"fragment"`），导致最新日志 `gqa_dynshape-fz6hnv5k` 中 `pv-packs=0`，未触发 `interleavePVPacks` 全窗口交织。若后续进一步压榨 GQA 大 Batch 性能，可重点评估将 GQA 切至 `"softmax-fragments": "fragment"` 的实机收益。

---

## 6. 不属于大 Batch GPU 内核加速主因的并行改动（归因边界）

为保证归因清晰，以下同期改动**并非** GPU event 测得的大 Batch kernel 加速来源：
- **Host 侧模块复用**（`38da13f0`，[runtime.py](file:///data2/xsl/DeepGenGraph/Weft/python/weft/runtime.py) 中的 `Launcher.reuse_modules`）：避免重复 `hipModuleLoad / hipModuleUnload`，仅降低 Python/Host 侧多次调用与 benchmark 调度开销，不改变单次 GPU kernel 执行耗时。
- **SwinV2 Attention 示例**（`660dba1a`、`38da13f0`，`swinv2_attn.py` 等）：新增算子适配，与 MHA/GQA/SWA 性能无关。
- **早于 `19b5bbc6` 的旧本地未提交改动**：工作区中部分文件（如 `TuneAttention.py`、`SoftmaxCvtPack.cpp`、`pmc_test.log` 等）修改时间在 `2026-12-18 14:32 ~ 16:10`，早于基准提交 `19b5bbc6`（`18:11:55`），不计入本阶段优化。
