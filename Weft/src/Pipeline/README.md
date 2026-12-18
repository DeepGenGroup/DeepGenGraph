# Pipeline 模块（FA3 风格软件流水）

## 独立的规范化、存储与调度 Pass

默认启发式主流程按顺序运行三个独立 Pass：

1. `weft-prepare-pipeline`：展开有 `weft.loopUnrollFull=true` 的有界内层循环，
   先规范化旧式 vector copy 的迭代依赖。上限为单循环 64 次、累计新增
   65536 个操作；已有 hint 或显式调度拥有的循环保持原样。
2. `weft-multiversion-buffer`：建立存储版本或存储契约，不提前 copy/wait。
3. `weft-auto-pipeline`：消费存储结果，只决定发射、等待和依赖关系。
   不分配或增加 buffer 版本，不选择 V/K0 槽位，不展开内层循环。

普通 copy 到 `async_copy_gm_to_shm + wait_buffer_ready` 的转换由独立的
`weft-promote-gm-to-shm-async` Pass 在上述步骤之前完成，不检查 pipeline hint。
主程序通过 `WEFT_GM_TO_SHM_MODE=async` 启用它。`legacy` 跳过 promotion；
已有的显式 async 操作仍可调度，但 pipeline hint 不再把普通 copy 隐式转为 async。
promotion 单独运行时保持 issue 后立即 wait，不建立多缓冲或提前预取。

循环存储 Pass 使用 `weft.pipeline_hint=N` 或 `weft.buffer_slots=N`，
`slots=N` 可以覆盖槽数；没有标记的循环不处理。它分配 N 个版本并建立
`pipeline.buffer_family`、`pipeline_slot` 和基于迭代序号的选择器，保留原
bounds、step、iter_args、copy/wait 顺序及显式读者释放。同步 copy 仍为同步。
原 hint 保留给后续调度，`pipeline.buffer_versioned` 仅阻止重复版本化。

调度 Pass 的 `prefetch-distance=D` 默认使用 hint-1；只有 buffer_slots 时
默认 D=0。D=0 保留输入，D>0 校验已有存储后生成序言、未来地址、task FIFO
及退出 drain。当前发射顺序要求 N>D。它使用存储访问器按逻辑数据版本访问
已有 family，而不是识别任意 memref 别名。缺失或损坏的 family/选择器、容量
不足或不可提前计算的地址会保留存储结果并输出 remark。

```bash
# 单独版本化；可保存输出后，再用另一个进程调度。
build/test/ThreadTilingTest input.mlir \
  --weft-multiversion-buffer='slots=4' -o storage.mlir
build/test/ThreadTilingTest storage.mlir \
  --weft-auto-pipeline='prefetch-distance=1' -o scheduled.mlir

# V 流与跨轮 K0：每个阶段可单独调用、检查和保存。
build/test/ThreadTilingTest input.mlir --weft-prepare-pipeline \
  --weft-multiversion-buffer='double-buffer=true cross-iteration=true' \
  --weft-auto-pipeline='double-buffer=true cross-iteration=true'
```

旧的 `weft-auto-pipeline buffer-slots` 选项移至存储 Pass 的 `slots`。
MyTest 外部参数保持兼容：`--auto-pipeline-slots` 传给存储 Pass，
`--auto-pipeline-distance` 传给调度 Pass。
`weftc` 默认启用 `--pipeline-optimize=true`。PreparePipeline 先展开符合条件的内循环，
随后存储、调度和物理执行阶段分别检查双缓冲和跨轮预取的适用性。
`--pipeline-optimize=false` 同时关闭这两项优化，保留动态循环 hint 的版本化与调度。
命令行也接受 `1/0`。CP-SAT 路径跳过这三个启发式 Pass。

## 寄存器常驻与预取

常规编译由各 Pass 查询 [SchedulingBudget.h](../../include/Analysis/SchedulingBudget.h)。
wave64 的初始启发式为每线程持久状态和预读数据预留 128 个 32 位字。
BlockIR 将整块向量按线程数分摊，FragmentIR 与 ThreadIR 按每线程向量计。
模型只估算外层循环携带的数据和 `weft.retained_words`，实际 VGPR 由后端分配。

- 常驻预算最多 32 字，给 LDS 和全局读取分别留出 16 字和 8 字。已有常驻记录的循环不重复保留。
- LDS 提前距离以 8 条独立 MMA 为目标，按每条新增一个操作数和最宽操作数估算。归约边界窗口减半，最终移动仍需通过依赖检查。
- 全局预取最多 8 字，在 exp2 处按剩余空间收紧。没有合适的读取时不移动指令。

分别使用 `--ablate=fragment-retention`、`--ablate=lds-prefetch` 和
`--ablate=global-prefetch` 做消融。可重复指定不同组。CP-SAT 路径不自动插入这些优化。
为复现历史实验，驱动仍接受旧的显式调试参数。指定任一 LDS 距离时，另一个未指定的距离保持为零。

## V 流与跨轮存储契约

V 流存储在每个 DMA 上记录
`weft.shared_buffer_plan = array<i64: member, count, slots, slot>`。
当前选择一个合法的末尾流，使用两槽交替；保留独立逻辑 allocation 和串行
顺序，等待物理验证。调度另外记录
`weft.shared_pipeline_plan = array<i64: stage, count, issueAfter>`，不含槽号。
`issueAfter=-1` 允许首 DMA 继续进行普通的依赖安全提前发射。

跨轮 K0 存储记录 `weft.cross_iteration_buffer = array<i64: 1, 0>`，表达
读者释放后复用同一槽。调度通过 `weft.cross_iteration_plan` 标记外层循环，
`weft.cross_iteration_issue` / `weft.cross_iteration_anchor` 标记首 DMA 和
末片 DMA。精确 readiness 通过各自的 task 恢复，不以相邻 wait 猜测。

后端 SharedMemoryPlan.execution 同时校验独立的存储与调度契约，再依据真实
DMA、读者、循环生命周期及 LDS 预算落实物理布局与发射。任何验证失败都
保留串行路径。存储 Pass 的逻辑槽声明不等同于已完成物理 packing。

共享安全分析在 `LoopBufferPlan.cpp`；循环存储物化、family 校验和版本访问器
在 `LoopBufferStorage.cpp`；循环预取只消费既有版本。单独版本化仍保留同步，
不会自动删除 barrier，也不保证性能提升。

回归：`check_pipeline_pass_split.py` 验证独立调用、序列化后组合、拒绝和幂等；
`check_multiversion_buffer.py`、`check_auto_pipeline.py` 通过延迟 DMA 的 CPU
运行验证边界、版本轮转和 task FIFO；V/K0 早期契约与物理执行另有对应测试。

## 流水线清理 Pass 与共享内存复用

两个清理 Pass 独立于 attention 的尺寸、函数名和 Q/K/V 命名：

* `weft-simplify-loop-control`：对 `affine.for` / `scf.for` 的静态小循环
  完整展开，然后折叠 IV、slot 取模、条件分支、selector 和地址表达式。
  默认只处理带 `pipeline.scheduled` 或 `{weft.simplify_loop}` 的循环。
  `only-marked=false` 可用于其他小循环；默认 `max-trip-count=8`、
  `max-expanded-ops=2048`（每个函数的展开操作总预算）。动态/unsigned
  bounds、末次增量溢出及超预算循环不展开。保留迭代顺序与 iter_args。
  在 MyTest 中运行于 **FinalizeThreadTiling 之后、LowerWeftFragments
  的 physical packing 和共享内存生命周期规划之前**。过早展开会破坏旧
  layout inference 对循环 carrier 的假设，过晚则会错过存储复用。
* `weft-coalesce-waits-and-barriers`：在 named readiness 已降为
  `rocdl.wait.asyncmark 0` 和 `gpu.barrier` 后，合并同一 block 中重复的
  wait-all/publication。可以跨越无副作用、可推测执行的普通索引/算术操作，
  不跨越任何内存读写、调用、不透明 asm、新 async group、未知 target op、
  partial wait、region 或 CFG 边界。不同任务 token 的 `weft.wait_buffer_ready`
  **不会**在 Base 层被视为等价。单独的 `barrier; wait-all; barrier` 也不会
  错删后一个 publication barrier。MyTest 的 secondLowering 在同一次 Pass 调用中
  先合并重复同步，再按跨线程内存依赖删除 barrier。CP-SAT 保序路径始终只合并重复同步。
  独立命令 `weft-coalesce-waits-and-barriers` 默认只合并重复同步，
  `barrier-optimize` 仍可单独执行依赖分析。

重复同步合并始终执行，旧构建参数中的开关不再改变行为。循环简化仍可独立配置。

```bash
--simplify-loop-control=1
# 单独测同步合并：
--simplify-loop-control=0
```

独立执行：

```bash
build/test/ThreadTilingTest input.mlir \
  --weft-simplify-loop-control='only-marked=true max-trip-count=8 max-expanded-ops=2048'
build/test/ThreadTilingTest lowered.mlir --weft-coalesce-waits-and-barriers
build/test/ThreadTilingTest lowered.mlir --weft-coalesce-waits-and-barriers='analyze-dependencies=true'
python3 test/check_pipeline_cleanup.py build/test/ThreadTilingTest
python3 test/check_pipeline_cleanup_attention.py --mytest build/test/MyTest
```

原有共享内存复用的限制在 `lib/Analysis/LivelinessAnalyze.cpp`：
`hasLocalCompletion` 只接受同一 block 内、同一 descriptor 的 issue→wait；
`findIterationLocalLoops` 对多个 alias 保留整个循环的生命周期。环形流水线的
prologue/guard/下一轮 wait 和 selector 不满足这些证明条件，所以 Q/K 槽被
标记为 `unsupported or escaping use: weft.async_copy_gm_to_shm`，V 单独池化。
这不是 `PackSharedMemory`（物理布局变换）没做地址合并，也不是只需要调整
buffer 大小。循环展开后，固定槽位、发射、等待和最后读者可以落入同一
顺序 block，让现有 `reuseSharedMemory` 重新证明异步完成和不重叠的生命周期。
没有放宽动态流水线的安全条件，也没有依赖 `pipeline.scheduled` 属性直接
假定存储可以复用。动态或超预算循环仍可能保守保留独立缓冲。

`test_input_spidD.mlir`、QK32/VO32、2 stages 的导出验证结果（每个 key tile、
每个 workgroup 的 CPU 模型动态指令次数；不是汇编静态条数或 GPU 性能）：

| 配置 | 静态 LDS | wait-all | block barrier |
|---|---:|---:|---:|
| 原始 pipeline | 40 KiB | 12 | 20 |
| 仅合并等待 | 40 KiB | 8 | 16 |
| 仅简化循环 | 32 KiB | 12 | 16 |
| 两项同时开启 | 32 KiB | 8 | 12 |

CPU 延迟 DMA 模型检查所有异步写在 wait 前不可读取/覆盖，并覆盖首个、
第二个和最后一个 query block 的数值。它不能证明独立 wave 时序或实际 GPU
性能；用相同编译选项和 launch 参数对四份导出做上机 A/B。

## 自动 tile 预取：`weft-auto-pipeline`

Python DSL 中由用户显式设置循环属性，无需修改生成的 IR：

```python
with fr.affine_for(0, k, step=32, iter_args=(acc_init,),
                   attrs={"weft.pipeline_hint": 2}) as loop:
    ...
```

`attrs` 支持同时指定 `weft.buffer_slots` 等其他循环属性。
`None` 发出 unit 标记，表示默认 2 stages。提示开启合法性分析；不支持的
依赖、别名或控制流仍保留串行执行。

动态 masked 循环在 `SpecializeBlockIO` 之前按运行时上界剥离尾块。对于
非负、步长对齐的下界，主循环上界为 `floor(max(end, lower)/step)*step`，
尾循环最多一次，显式接收主循环的全部迭代状态；空循环和不足一块的情况也保留。
此分析不再要求 attention 的 `seq_len_args`，也不会因为用户的 pipeline hint
跳过剥离；尾循环不继承预取请求。已排定 stage/order 的循环仍不改写。

`SpecializeBlockIO` 对 hinted 循环把可证明与 IV 无关的完整块条件提出循环，
生成完整块流水分支和 masked 回退分支。动态物理尺寸使用 kernel signature
中的维度绑定证明，不能仅凭逻辑 mask 猜测。对于具有单位步长轴的布局，还生成指针、offset、
行跨度及起点的 16-byte 对齐检查。仅受检查保护的 copy 获得 DMA 对齐属性；
动态跨度的 DMA lowering 逐 packet 证明未知跨度轴坐标不变及已知部分连续。

`gemm.pipeline.json` 的 `WEFT_GM_TO_SHM_MODE=async` 先提升符合条件的 copy，
并保留运行时证明的 `weft.dynamic_stride_alignment`。
`gemm_dyn_shape.py` 的 `weft.pipeline_hint=2` 再生成 A/B 各两槽、预取距离 1
的流水线，K 尾块和 M/N 边缘保持 checked IO。当前该例总 LDS 为 48 KiB
（双缓冲 32 KiB，加保留的回退存储 16 KiB）；没有据此声称 GPU 性能提升。
可运行 `python3 Weft/src/test/unittest/check_dynamic_gemm_pipeline.py` 编译并验证
导出 LLVM 的数值、边界和轮换；GPU 时序与性能仍需上机验证。

对应的 MLIR 循环也可以手写：

```mlir
%result = scf.for %dk = %c0 to %cD step %cBK
    iter_args(%acc = %zero) -> tensor<128x128xf32> {
  // block_load Q/K、计算并更新 acc
  ...
  scf.yield %next : tensor<128x128xf32>
} {weft.pipeline_hint = 2 : i64}
```

`weft.pipeline_hint`是循环上的整数属性，值是 `num_stages`。
裸标记 `{weft.pipeline_hint}` 兼容为 2；1 表示禁用；0、负数和非整数报错。
没有标记时不尝试优化。当前代码生成预算最多 64 stages，超过时保留原循环并输出
remark。SCF→affine 和 tensor→Weft 的转换会保留该标记。

kernel 可设置 `@kernel_global(shm_max_budget=16384)`，生成函数属性
`weft.shm_max_budget = 16384 : i64`，单位为字节。`weftc` 自动调度路径先深拷贝
module，尝试版本化和预取，再经过物理 lowering、liveness 分析和 LDS pooling 后
检查实际分配量（包括未参与 pooling 的 buffer 及 alignment）。超预算则恢复整个
module，依次尝试不带循环 hint 的 stream/K0 调度、串行存储；每次重新建立分析。
满足预算时丢弃备份；最终仍超预算或无法确定物理占用时编译报错。
事务内部通过 `weft.defer_shared_budget` 暂缓早期保守检查，结束后移除此内部标记。
独立运行 storage/schedule pass 没有完整 lowering 回退边界，因此仍采用早期总量估算。
未设置时维持现有行为；允许非负 signed i64，0 仅允许最终不使用 LDS 的 kernel。

逻辑 stream/K0 规划、物理执行规划和 ThreadIR 回边 barrier 消除均支持 uniform
`scf.if` 下的外层计算循环。
仍通过实际控制依赖证明 workgroup uniformity；lane-dependent 分支、内层循环和
已有手动 schedule 的所有权不变。Lazy softmax 支持同一 alpha 的多个等价表达式及
零初值的显式 QK GEMM 累加链；有额外 partial-score/alpha 使用者时保守拒绝。

新 Pass 在 **Weft Base、thread tiling 和物理 packing 之前**运行。存储版本化支持
完整 tile 的 global→shared `weft.copy` 或 `weft.async_copy_gm_to_shm`；
预取调度只接受已有的 `weft.async_copy_gm_to_shm` 和匹配的 wait，
分析地址依赖和内存副作用；不依赖函数名、attention 模式、矩阵尺寸或 GEMM 数量。
`MyTest` 已自动接入，hint 本身就是开关，不受旧的命令行 `pipeline:0|1`
控制；那个参数仍只控制手工 `pipeline.stage/order` 调度。

对于 N stages，每个加载目标分配 N 份 shared buffer，预取距离为 N−1：

```text
prologue: 有效时加载 tile 0 ... N-2
for tile i（原来的 bounds、step、iter_args）:
    wait 当前槽 i % N
    block barrier，确保旧读者已完成
    若 tile i+N-1 存在:
        async load tile i+N-1 -> (i+N-1) % N
    用当前槽计算 tile i，按原顺序更新累加器
```

因此 N=2 是“加载 i+1、计算 i”；N=3 是“加载 i+2、计算 i”。
所有序言/未来加载都有 guard，零次循环不加载，短循环不越界。保留原消费循环，
尾部通过 guard 自然排空，不再单独克隆计算 epilogue。边界检查先比较剩余距离，
再构造未来 IV，避免排空时加法溢出。等待放在未来加载**之前**，因为当前后端
可以将 readiness 降为 wait-all；实际性能仍取决于拷贝布局和目标后端。

成功后移除 hint，在消费循环上设置 `pipeline.scheduled`、`pipeline.num_stages`
及 `pipeline.slots`，重复运行不重复变换。无法证明安全则输出
`automatic pipeline skipped: ...`，保留原循环。当前支持范围：

* Base 层的 `affine.for`，常量正步长，静态或动态 affine 上下界；
  bounds 和外围控制流必须能证明 block-uniform。
* 完整、同形状/元素类型、静态大小的 global tile，目标是循环内独占的
  `weft.alloc_buffer`；存储版本化支持同步 copy 的 destination-alias 返回句柄，
  要预取则先运行独立 promotion。未提升的同步加载使预取规划保留串行执行。
* scalar/vector 累加器和多个 iter_args，多个独立带标记的循环。
* 预取地址不能依赖本循环累加器或内存读取。存在未知副作用、外部写入、
  未支持的同步、目标 buffer 别名/逃逸/额外写入、memref iter_args 等情况会跳过。
* 已有手工 pipeline scheme 不叠加自动调度；standalone Pass 不直接转换
  tensor/SCF IR，应先运行既有前端 lowering。

循环出口对 FIFO 的全部 task 结果保留显式 `wait_buffer_ready`，与循环内对
队首 task 的等待共同构成跨迭代完成证明。即使边界 guard 通常已将末尾 task
替换为 completed token，存储分析也不需要猜测这组算术条件。少一个出口等待、
缺失循环内等待或 token 逃逸时，仍保守拒绝复用；跨迭代 buffer 也不会被误判为
迭代局部。完成证明闭合后，流水开始前已读完的缓冲区可以与轮换槽共享物理空间，
分配器在首次覆盖前插入 block 交接屏障。各个同时存活的轮换槽保持互不重叠。

`check_auto_pipeline_shm_reuse.py` 检查真实自动流水生成结果的 2/3/4 stages，
包括前置缓冲复用、交接屏障、逐一删除出口等待、后续读导致的真实冲突，以及
零次、短循环、非零/负起点和多轮 slot 轮换的延迟 DMA CPU 执行。
该模型不模拟独立 wave 时序或 GPU 性能。

所选槽位沿用完整 shared alias group 的布局约束；最大宽度 DMA 对整组规划，
统一修改所有槽位，防止 prologue/steady 两次规划改变 consumer width 或 kpack。

使用和回归（仓库根目录）：

```bash
cmake --build 3rd/build --target MyTest ThreadTilingTest -j2
# 单独处理 Weft Base IR：
3rd/build/test/ThreadTilingTest base.mlir \
  --weft-auto-pipeline --verify-each

python 3rd/test/check_auto_pipeline.py
OPENBLAS_NUM_THREADS=1 python \
  3rd/test/check_auto_pipeline_attention.py
```

第一项执行 CPU 递推/轮换验证和拒绝路径验证，覆盖 2/3/4 stages、动态/负下界、
非单位步长、整数边界、零次和短循环、多个累加器、无标记与幂等性。
第二项对 split-D attention 的无标记、双/三缓冲和 BK=32/64 运行完整 LLVM 导出；
执行模型将 DMA 延迟到 wait 才完成，检查槽位地址冲突、读前等待、MMA 执行时的
未完成预取和数值结果。这些是编译与执行模型检查，不是 GPU 计时或独立 wave
调度的硬件验证。

## 手工 stage/order 调度

独立模块，参考 tilelang 的 `T.Pipelined(..., stage = [...], order = [...])`，
把带标注的 `affine.for` 重写成 FA3 Algorithm 2 那种 prologue / steady /
epilogue 结构。不依赖其它 pass，也不改 IR 里的 op，只在循环上读方案、在跨级
buffer 上做多槽化。

## 文件

| 文件 | 作用 |
| --- | --- |
| `include/Pipeline/Passes.td` | `weft-pipeline-schedule` pass 声明 |
| `include/Pipeline/PipelineSchedule.h` | `PipelineScheduleOptions` + 入口 |
| `lib/Pipeline/PipelineSchedule.cpp` | 分析与重写实现 |
| `lib/Pipeline/test/pipeline_schedule_test.cpp` | 结构自检（`WeftPipelineTest`） |
| `lib/Pipeline/test/attn_p2_pipeline_scheme.mlir` | 输入：`test/test_weftBaseDebug.mlir` + 2-stage/2-buffer 方案 |

输入文件是 `test/test_weftBaseDebug.mlir`（`createConvertWeftToBasePass` 在
`@Attn_p2` 上的输出）**逐字复制**，op 一个都没改，只在 `affine.for` 上加了
方案标记。循环体有 22 个顶层 op。

为此顺手修了 `lib/Dialect/Weft/IR/WeftOps.cpp` 里 `weft.buffer_view` 的
parser：它的 printer 把下标打印成 SSA 名字代入后的 affine map
（`%arg2[0, (%i + 4) floordiv 8, %j]`），原来的 parser 却按裸操作数列表解析，
导致这种写法根本无法回读。现在改成 `parseAffineMapOfSSAIds`，同时把
attr-dict 挪到 `:` 之前（与 printer 及其它 op 的约定一致）。

## 标注语义

方案挂在 `affine.for` 上，`pipeline.stage` / `pipeline.order` 都是
`array<i64: ...>`：

```mlir
%9 = affine.for ... attributes {
  // 每个顶层 op 一项；同一条语句的 op 重复同一个 (stage, order) 对
  pipeline.stage = array<i64: 0,0, 1,1, 1, 1,1,1,1,1,1,1,1,1,1,1,1,1, 2,2,2, 1>,
  pipeline.order = array<i64: 0,0, 1,1, 2, 4,4,4,4,4,4,4,4,4,4,4,4,4, 3,3,3, 5>
}   //                   K    V    QK  softmax(mask..copy到P槽)          PV   rowsum
```

* `pipeline.stage`：语句所属流水级。0 最超前，数字越大越靠近当前迭代。
* `pipeline.order`：稳态循环体内的发射顺序，小的先发射。同一循环体内必须构成全序。
* 两个列表长度必须都等于循环体**顶层 op 数**（不含 terminator），且按顶层 op 在
  循环体里的位置下标；相邻且 `(stage, order)` 相同的 op 自动合成一条语句，所以
  同一条语句的 op 重复写同一个 pair。长度对不上会直接报错。
* 注意列表不是按发射顺序排的；上例里 `order` 的 4（softmax）出现在 3（PV）前面，
  就是因为 PV 在循环体里靠后。

即 tilelang 的说法：`stage` 是逻辑流水级（**数字小的先跑**，
`num_stages = max(stage) + 1`），`order` 只决定发射先后，不改变每个语句处理哪个
tile。

### 槽位规则

应用标注后还会检查数据依赖：生产者语句的 `stage` 不能大于消费者的 `stage`
（生产者不能排在消费者之后）；两者同 `stage` 时，生产者的 `order` 必须更小。
违反会直接报错。

* `numStages = max(stage) + 1`，语句 `s` 在稳态第 `i` 步处理 tile
  `i + offset(s)`，其中 `offset(s) = numStages - 1 - s`；槽位
  `slot = tile % slots`，`slots = 1 + (写者 offset - 读者 offset)`。
  `slots == 1` 的 buffer 留在原位（例如 QK 的结果 S 不必物化）。

## FA3 2-stage / 2-buffer 方案

| 语句 | stage | order | 稳态第 i 步处理 |
| --- | --- | --- | --- |
| K view + load | 0 | 0 | tile i+2（提前 2 级，K 双缓冲） |
| V view + load | 1 | 1 | tile i+1（V 双缓冲） |
| QK gemm | 1 | 2 | tile i+1 |
| PV gemm + `acc += PV` | 2 | 3 | tile i（P 双缓冲） |
| mask + softmax + rowsum | 1 | 4 | tile i+1 |
| rowsum -> 寄存器 | 1 | 5 | tile i+1 |

生成的骨架：

```
prologue:   K(0)                     -- 第 1 步
            K(1) + V(0) + QK(0) + P(0)  -- 第 2 步（K(1) 带越界保护）
steady  :   affine.for 0 .. Ub-step   （T-1 次）
              一个 barrier（每一步唯一的同步点）
              1 个 scf.if(isEven)      -- 只按奇偶选出这一步要用的槽
              K load(tile i+2) -> V load(tile i+1) -> QK(tile i+1)
                  -> PV(tile i) 叠加到 acc -> softmax(tile i+1)
epilogue:   barrier + 选槽 + 最后一个 tile 的 PV + 原 tail（div / truncf / store）
```

稳态循环里每步只有顶部一个 barrier：它正好把“本步写”和“上一步读”隔开，
满足双缓冲的距离 2 依赖。发射顺序把 PV 排在 softmax 之前，是为了让
`P·V` 的 MMA 和下一块的 softmax 在硬件上重叠（IR 层面是结构性重叠，
真实重叠取决于下游是否把它降成异步 copy / 双发射队列）。

### 奇偶只用来选槽，不用来复制语句

稳态（和 epilogue）里 tile 的奇偶只有运行期才知道，但没必要时把整段语句复制成
`scf.if` 的两个大分支——那样循环体里每个 op 都会出现两次。这里只对 **buffer**
做选择，而且整个 step 只发**一个**多结果的 `scf.if`：它一次产出这一步所有要用
的槽，两个 `yield` 就是整张槽表

```mlir
// 稳态循环体：一个 if 选出这一步要用的 6 个槽
%44:6 = scf.if %isEven -> (memref<128x32xf16, 3>, memref<32x128xf16, 3>,
                           memref<128x32xf16, 3>, memref<32x128xf16, 3>,
                           memref<64x32xf16, 3>,  memref<64x32xf16, 3>) {
  // 偶块：K 写槽 0 / 读槽 1，V 写槽 1 / 读槽 0，P 写槽 1 / 读槽 0
  scf.yield %kSlot0, %vSlot1, %kSlot1, %vSlot0, %pSlot0, %pSlot1
} else {
  // 奇块：写者和读者互换
  scf.yield %kSlot1, %vSlot0, %kSlot0, %vSlot1, %pSlot1, %pSlot0
}
scf.if %guard { weft.copy ... to %44#0 }   // K load -> 槽
weft.copy ... to %44#1                     // V load -> 槽
%qk = weft.gemm(%qtileScale, %44#2)        // QK 读 K 槽
%pv = weft.gemm(%44#4, %44#3)              // PV 读 P 槽 / V 槽
weft.copy %qkme to %44#5                   // softmax 写 P 槽
```

每个槽只归约到 `(buffer, offset % slots)` 这个键上：槽位是
`(parity + offset) % slots`，只跟 `offset` 对槽数取模有关，所以 offset 相差整数
倍槽数的语句共用同一个句柄。后序语句照常只发射一遍、直接用这些槽句柄。
epilogue 同理，只是那边只剩 `offset == 0` 的语句有活干，所以只选 V/P 两个槽。

### `weft.copy` 的 SSA 句柄就是它写入的 buffer

这一版 Weft IR 不给 `weft.copy` 单独写一行了，而是用它的返回值当 buffer 句柄
往下传（`%ktile = weft.copy %view to %ktile_slot`，gemm 读 `%ktile`）。这种句柄
和它的 dst 指向同一份存储，所以 pass 里凡是处理 buffer 的地方都跟着走：

* 依赖分析把句柄上的 use 算成对 buffer 的 use——否则 K/V/P 的 `maxLead` 会算成 0，
  一个 buffer 都不会双缓冲（句柄 `%ktile` 有 use，buffer 本身没有）；
* `statementTouches` 认句柄，`(buffer, offset)` 的槽才会被选中；
* 发射语句时句柄和 buffer 一起绑到选出来的槽，读句柄的 gemm 才读到正确的槽。

因此「`weft.copy` 的结果 = 它的 dst」是本模块的一条基本假设；这也是回写
iter_arg 的写法（`%oAcc_next = weft.copy %22 to %oAcc`），prologue 里同一套逻辑
把它折成稳态循环的初值。

## 使用

```bash
cmake -S . -B build && cmake --build build --target WeftPipelineTest -j8
./build/lib/Pipeline/WeftPipelineTest lib/Pipeline/test/attn_p2_pipeline_scheme.mlir
./build/lib/Pipeline/WeftPipelineTest lib/Pipeline/test/attn_p2_pipeline_scheme.mlir --idempotence
./build/lib/Pipeline/WeftPipelineTest lib/Pipeline/test/attn_p2_pipeline_scheme.mlir --bad-annotation
```

默认模式打印变换后的 IR 并做结构自检；`--idempotence` 验证跑第二遍无变化；
`--bad-annotation` 验证非法标注（重复 order）被拒绝。

默认模式还会做一次**同步检查**：解析输入和 `test/test_weftBaseDebug.mlir`（从输入
文件往上找），把输入上的 `pipeline.stage`/`pipeline.order` 去掉后逐行比对打印出
来的 module，所以注释和排版不影响结果，只有真正的 IR 改动会被报出来（会指出第
一行差异）。做法是「输入 = 冻结 IR 逐字复制 + 循环标记」，这条检查保证两边不会
悄悄漂移。也可以单独跑：

```bash
./build/lib/Pipeline/WeftPipelineTest lib/Pipeline/test/attn_p2_pipeline_scheme.mlir --sync-check
# 或指定基准文件
./build/lib/Pipeline/WeftPipelineTest <input.mlir> --sync-check test/test_weftBaseDebug.mlir
```

在代码里作为普通 pass 用：

```cpp
pm.addNestedPass<func::FuncOp>(mlir::pipeline::createPipelineSchedulePass());
// 或 mlir::pipeline::applyPipelineSchedule(func, {.peeledTiles = 1, .maxSlots = 2});
```

## 限制

* 只支持 2 槽（`maxSlots = 2`），即一个流水级的距离；
* 跨流水级的值必须是 `weft.alloc_buffer` 的结果，否则报错；
* 语句之间的 SSA 依赖只认「buffer + 它的 `weft.copy` 句柄」；跨语句直接传一个
  中间 memref（例如某条语句的 gemm 结果被另一条语句当输入）时，只能靠同 `stage`
  的 slot 折叠，跨级则要求它是 `weft.alloc_buffer`；
* 稳态/epilogue 的槽句柄是由 `scf.if` 选出来的 **memref** 值，语句通过它引用
  buffer；下游要能把 memref 类型的 `scf.if` 结果一路处理下去（这种值的
  defining op 已经不是 `weft.alloc_buffer` 了）；
* 循环必须带 `iter_args`；
* 每次运行只重写 func 里第一个被标注的循环（想处理多个就多跑几次）。

## 下游 shared 布局与寄存器直传

`WeftToBase/SharedBufferAliases.h` 将完整、同类型的 owned shared allocation
与其 `scf.if`、`arith.select`、SCF/affine 循环携带值和 copy 返回句柄组成别名组。
这表示可能引用哪些存储，不表示槽位里的数据相同。分析不依赖 attention 名称、
tile 尺寸或 pipeline 属性，也用于普通 GEMM 和控制流。

* 布局规划检查整组的 producer/consumer，然后给所有槽位同一 packing 方案。
* 物理 packing 同时改写所有 allocation、选槽/循环描述符及实际访存地址。
  未标记或布局冲突的备选槽位、未知来源、逃逸、未支持的 view/访存会让整组回退，
  不会出现写入布局和读取布局不一致的半转换。
* 计算结果可按 producer 的寄存器布局直接写入选中的存储；GEMM 按自己的布局读取。
* 提升到循环外的归约临时量可在各个代码块内分别直传。必须证明读者观察的是本块的
  归约结果、没有中间写入且逐 lane 地址映射相同；跨块读写和存储逃逸保留原路径。
* 桥接折叠仍比较地址布局和实际线程形状；`block_repeat` 仅描述全 tile 预算，
  不会再仅因 rowsum 广播改变预算而插入一次 LDS 中转。

从仓库根目录运行回归：

```bash
python 3rd/test/check_shared_buffer_aliases.py
python 3rd/test/check_attention_pipeline.py \
  3rd/build/test/MyTest /data2/xsl/install/bin/llvm-as
python 3rd/test/check_attention_codegen.py
```

第一项包含 CPU 逐坐标读写、两种选槽结果、零次循环和保守回退验证。第二项验证
完整导出的 LLVM IR、相邻迭代 K/V/P 写入到 MMA 读取的地址关系，以及 rowsum 的
FP32 shuffle/add 递推。第三项保护非 pipeline 的原有优化。这些检查不替代 gfx936
上的完整数值验证和计时。

当前 `test_input.mlir`（BM=64、BN=32、128 threads）的修复前后静态对照：
LDS 49,408 → 40,960 B，稳态 LLVM barrier 调用点 8 → 4，K 读取
128 条标量 half load → 16 条 `<8 x half>` load，稳态 P/rowsum 的 FP32 LDS
读写均消除。调度层的单个同步点不代表最终代码只有一个 barrier；copy lowering
仍保留发布同步，不能按 pipeline 标记直接删除。

### Async task SSA

`async_copy_gm_to_shm` 返回 `!weft.async_task`（C++ `weftAsyncTaskType`），
`wait_buffer_ready` 的 operand 是该 token。自动流水线通过 iter_args 传递
预取任务队列；显式 stage 调度按 issue/wait 的迭代距离传递 token。
无效的预取分支 yield `async_task_completed`。buffer 轮转和 token 队列分别
维护，同一 buffer 的多次 issue 不共享任务身份。后端目前仍是 wait-all，
不会把 token 的 SSA 身份误当成硬件 wait-group 编号。
