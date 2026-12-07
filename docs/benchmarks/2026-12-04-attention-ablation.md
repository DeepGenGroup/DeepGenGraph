# Attention 累计消融的性能来源

实验在同一张 BW1000 上测量 FP16 non-causal online Attention。固定 `B=1, H=32, D=128`、分块 `BM/BN/BK=128/128/32` 和每个 workgroup 256 线程，改变序列长度 `S=1024/2048/4096`。每个配置预热 20 次，记录 100 次 GPU kernel 延迟并取中位数。累计实验的 27 个配置均通过 PyTorch SDPA 校验。八组全关时，仍保留固定分块、布局推导、必要的 lowering 和同步，以及各组共用的 LLVM 优化设置。[累计实验图](../../generated_ir/attention_ablation/cumulative-Dqswsb/cumulative-ablation.pdf) · [累计数据](../../generated_ir/attention_ablation/cumulative-Dqswsb/cumulative-results.csv) · [运行脚本](../../generated_ir/attention_ablation/cumulative-Dqswsb/run_cumulative.py)

数据使用基于 `55aa8f04` 并叠加消融开关的编译器采集。图表、原始日志和运行脚本保存在实验机器的 `generated_ir/` 目录。

| 启用顺序 | S=1024 延迟下降 | S=2048 延迟下降 | S=4096 延迟下降 | 从 Full 移除后的延迟比 |
| --- | ---: | ---: | ---: | ---: |
| 1. Block 计算结构 | 2.08% | 1.81% | 1.86% | 1.046–1.064× |
| 2. Block LDS 布局搜索 | 32.61% | 36.04% | 37.68% | 1.186–1.207×（同步 Full） |
| 3. Block 搬运与矩阵读 | −8.65% | −12.65% | −14.82% | 1.485–1.679×（联合对照） |
| 4. Block 调度 | 24.21% | 27.28% | 29.08% | 0.966–1.001× |
| 5. Fragment 调度 | 16.89% | 17.43% | 16.52% | 1.261–1.274× |
| 6. Fragment 累加融合 | 0.83% | 1.02% | 1.24% | 1.008–1.014× |
| 7. Thread 调度 | 4.73% | 5.14% | 5.61% | 1.042–1.050× |
| 8. Thread 算术与同步 | 4.29% | 2.19% | 0.81% | 1.008–1.045× |

前三个数值列比较相邻阶段，按 `1 − 当前阶段延迟 / 上一阶段延迟` 计算。最后一列来自独立的单组消融，以同一序列长度的 Full 为分母，范围覆盖三个序列长度。累计顺序和 Full 环境下的组间依赖会改变每项增量。这两组实验的延迟都是一次 benchmark 的中位数。下文的指令、VGPR 和 LDS 数字取自 `S=4096` 的静态汇编和资源元数据。实验未采集动态分支命中率、L2 命中率、LDS bank conflict 次数或 stall cycle 等硬件计数器。[单组消融数据](../../generated_ir/attention_ablation/grouped-EVjGBW/grouped-results.csv)

## 1. Block 计算结构

`FriskOpFuse` 将满足浮点重结合条件的 GEMM 和后续加法改成带显式累加初值的 GEMM，省去适用路径上的中间 tile 加法。Lazy softmax 延迟更新 online softmax 的指数基准，使一部分迭代可以沿用已有基准，减少对已累积状态的重缩放。阶段 01 的日志记录了 5 个缩放状态，阈值为 8。Block mask/add bypass 在本次 non-causal 输入上命中 0 次。该组相邻阶段约 2% 的降幅来自融合和延迟重缩放所在的计算路径，日志没有给出任一变换的独立耗时或重缩放分支的动态命中率。[Block 融合源码](../../Frisk/src/Dialect/Frisk/Transforms/FriskOpFuse.cpp#L67) · [Lazy softmax 源码](../../Frisk/src/Conversion/FriskToBase/BlockLazySoftmaxBase.cpp#L337) · [阶段 01 日志](../../generated_ir/attention_ablation/cumulative-Dqswsb/S4096/01/lowering.log)

## 2. Block LDS 布局搜索

布局搜索按 wave 的访问坐标枚举 LDS 打包、成对读取和适用的 swizzle 候选，综合比较估算的 bank cost、DMA 和 LDS 指令数、地址计算开销。此时仍走同步搬运。阶段 01 → 02 的 `ds_read_u16` 静态指令数从 512 降到 0，出现成对 LDS 读取。`v_perm_b32` 从 256 降到 32，`s_waitcnt` 从 329 降到 147。仍使用 8 KiB 静态 LDS。汇编直接表明访存变宽且重排指令更少，对应 32.6%–37.7% 的降幅。搜索考虑了 bank conflict，实际冲突次数没有单独测量。[布局搜索源码](../../Frisk/src/Analysis/SharedMemoryPlan.cpp#L574) · [阶段 01 汇编](../../generated_ir/attention_ablation/cumulative-Dqswsb/S4096/01/kernel.hsaco.amdgcn) · [阶段 02 汇编](../../generated_ir/attention_ablation/cumulative-Dqswsb/S4096/02/kernel.hsaco.amdgcn)

## 3. Block 搬运与矩阵读

异步搬运允许 global → LDS 直接发起，矩阵读让 wave 以矩阵布局从 LDS 取 operand fragment。阶段 02 → 03 出现 `buffer_load_dwordx2/x4 ... lds` 和 32 条 `ds_read_m32x16_b16`，原先显式的 `ds_write_b128` 从 16 条降到 0。此时 Block 和 Fragment 调度尚未开启，原来的 DMA 发起与等待仍可能落在同一条关键路径上。实际延迟增加 8.7%–14.8%，VGPR 也从 209 增到 222。静态汇编确认了指令路径切换，回退在 DMA 等待、指令吞吐和寄存器压力之间的分摊尚未测量。

在 Full 上移除这组时，编译器同时关闭依赖异步搬运的循环流水线，并走同步搬运和普通 LDS 读取。因此 Full 对照的 `1.485–1.679×` 表示整条路径的联合影响。[分组开关源码](../../Frisk/src/main.cpp#L886) · [阶段 03 汇编](../../generated_ir/attention_ablation/cumulative-Dqswsb/S4096/03/kernel.hsaco.amdgcn)

## 4. Block 调度

`ReorderWorkgroups` 改写物理 block ID 到 query tile 和 head 的映射，增加相邻派发的 workgroup 复用同一 head 的 K/V 数据的机会。`AutoPipeline` 与共享缓冲区版本化尝试在当前 tile 的计算期间提前搬运下一 tile。阶段 04 的日志出现 workgroup 重排和跨迭代搬运计划，并记录了 4 个不变 operand tile 被保留。随后的物理 LDS 规划因循环生命周期或槽位限制拒绝了该跨迭代计划。因此 24.2%–29.1% 的降幅对应当时的 workgroup 映射与数据保留等变化，具体的 L2 收益未测量。Fragment 调度开启后，该跨迭代计划才落地。

在 Full 的另一组对照中，开关两侧均保留 4 个不变 operand tile。关闭 Block 调度在 1K 基本持平，在 2K 和 4K 分别快约 1.7% 和 3.4%。这组数据反映了剩余优化都开启时的边际表现。[Workgroup 重排源码](../../Frisk/src/Conversion/FriskToBase/ReorderWorkgroups.cpp#L1) · [阶段 04 日志](../../generated_ir/attention_ablation/cumulative-Dqswsb/S4096/04/lowering.log) · [4K Full 单组对照](../../generated_ir/attention_ablation/grouped-EVjGBW/S4096/async/block-scheduling/lowering.log)

## 5. Fragment 调度

这一组在寄存器级指令生成前处理相邻 fragment 循环、简化小循环控制、预取 LDS fragment，以及移动有依赖证明的 DMA 发起和等待。阶段 05 的日志记录了 16 个展开循环和 56 个提前移动的 LDS read。上阶段被拒绝的跨迭代计划在此阶段落地，静态 LDS 从 8 KiB 增到 16 KiB，`s_barrier` 从 24 条降到 15 条。配合预取，这些变化缩短了搬运、同步和计算的串行路径。开启该组后延迟下降 16.5%–17.4%。此阶段的 `DeferLaneSum` 命中 0 个状态，归约延后在下一阶段才触发。[Fragment 调度流水线](../../Frisk/src/Pipeline/FragmentScheduling.cpp#L30) · [物理 LDS 调度](../../Frisk/src/Conversion/FriskToBase/FriskFragIRReorder.cpp#L1102) · [阶段 05 日志](../../generated_ir/attention_ablation/cumulative-Dqswsb/S4096/05/lowering.log)

## 6. Fragment 累加融合

这个 pass 的目标是在每个 fragment 产出后立刻完成累加，减少整块临时结果同时存活的时间。它保留 GEMM 内部归约的初值及顺序。阶段 06 的 IR 有变化，但融合后的快照未见 `frisk.accumulator_fused` 或 `frisk.fragment_accumulate` 标记。下游 `DeferLaneSum` 则由 0 个状态变为 2 个状态、4 个被延后的 loop shuffle。该组包含运行前的 fragment 规范化，实测的 0.8%–1.2% 降幅不能直接分配给累加融合本身。4K 的静态 VGPR 仍为 236，也没有观察到 spill 变化。[累加融合与规范化源码](../../Frisk/src/Conversion/ConvertToLLVM/FuseFragmentAccumulator.cpp#L254) · [阶段 06 日志](../../generated_ir/attention_ablation/cumulative-Dqswsb/S4096/06/lowering.log)

## 7. Thread 调度

ThreadIR 重排把独立访存与算术交错，MMA 交错同时推进多个独立累加链，softmax 分片调度把适用计算安排到 PV 消费点附近。阶段 07 的日志记录了 4 个 MMA 交错区域、宽度为 4，以及 16 个被重排的 softmax fragment。普通 global packet 预取移动了 0 个 packet。4K 的 VGPR 从 236 降到 222，静态指令数从 2813 降到 2750，延迟在三个长度上下降 4.7%–5.6%。最明确的实际命中是 MMA 和 softmax 调度。寄存器数下降可能影响并发驻留能力，实验没有单独测量 occupancy。[Thread 调度入口](../../Frisk/src/main.cpp#L1644) · [阶段 07 日志](../../generated_ir/attention_ablation/cumulative-Dqswsb/S4096/07/lowering.log)

## 8. Thread 算术与同步

近似数学变换将同分母的 FP32 除法改成共享倒数乘法，局部归约重组缩短依赖链，回边 barrier 消除去掉可以证明冗余的同步。阶段 08 的日志记录了 16 次倒数改写、2 个共享倒数，4 组局部归约以及每次迭代少 1 个回边 barrier。4K 的 `v_div_scale_f32` 静态指令数从 128 降到 4，`v_div_fixup_f32` 从 64 降到 2。该阶段的延迟降幅由 1K 的 4.3% 缩小到 4K 的 0.8%。这与部分被优化工作位于循环外或尾部、在长序列中被更多 tile 迭代摊薄相符，现有数据未单独计量每个子 pass 的耗时。[倒数共享源码](../../Frisk/src/Conversion/ConvertToLLVM/ApproximateThreadMath.cpp#L37) · [阶段 08 日志](../../generated_ir/attention_ablation/cumulative-Dqswsb/S4096/08/lowering.log) · [阶段 08 汇编](../../generated_ir/attention_ablation/cumulative-Dqswsb/S4096/08/kernel.hsaco.amdgcn)

三个长度的全关 → 全开延迟分别为 **0.450 → 0.184 ms、1.354 → 0.528 ms、4.666 → 1.794 ms**，对应 **2.45×、2.56×、2.60×**。最显著的可核查变化来自 LDS 数据布局和访存打包，以及跨 Block/Fragment 阶段实现的搬运重叠。累计图里的 Block 搬运回退和单组消融里的 Block 调度回退共同表明，合适的布局、发起时机和 LDS 生命周期需要配合评估。[累计柱状图](../../generated_ir/attention_ablation/cumulative-Dqswsb/cumulative-ablation.pdf)
