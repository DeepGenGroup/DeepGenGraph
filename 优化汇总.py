# =============================================================================
# Weft Attention 优化汇总（2026-12-17，按当前 weftc 源码整理）
# =============================================================================
#
# PIPELINE 按编译顺序列出 Pass、分析和导出步骤。后面的 Python 伪代码展示
# 一个 workgroup 的运行顺序及关键变换前后对比，省略硬件实现，不能直接启动 kernel。
#
# 源码入口（表中省略目录的文件可在 Weft/src/ 下按文件名查找）
#   main.cpp                        readDeepgenGraphIRAndConvertToWeftPipeline、printLLVM22CompatibleIR
#   Pipeline/FragmentScheduling.cpp  buildFragmentSchedulingPipeline
#   Conversion/ConvertToLLVM/        LowerPipe.cpp、TranslateToLLVM.cpp、AttentionLoop.cpp
#
# 每行依次为编号、名称、阶段、调用条件、功能。按首次出现从 1 连续编号。
# 主项下的 27.1、27.2 等是内部步骤，按实现顺序列出。可选分支只在满足所列条件时执行。
# 同一实现只列一次，后续调用在对应位置用「复用」标明。标准 MLIR 清理按阶段合并。
# 条件按 weftc 直接调用、未指定 --ablate 说明。开启选项仍需匹配 IR 并通过合法性检查。
# Python 入口 Weft/python/weft/compiler.py 的 graphir_to_llvmir 先单独导出 BlockIR，
# 再以它为输入编译 LLVM。PipelineConfig.flags 默认选择 wmma-layout=3.3（b-permute），
# 仅 opt_level=3 时默认打开 O3。Weft/python/examples/*.pipeline.json 可覆盖这些设置。
#
# 固定执行的 ThreadIR 清理
#   SimplifyBoundedAffine 利用循环范围折叠整除和取模。ThreadElideBackedgeBarrier 利用已有
#   等待消除重复同步，仍遵守 CP-SAT 和 thread-compute 分组消融约束。两项均无单独开关。
#   收益指命中后省去的索引运算或屏障。循环展开会增加代码量，不变量外提可能延长寄存器
#   活跃区间，这类变换保留调优开关。
#
# 术语
#   tile 是一个 workgroup 处理的矩阵块，fragment 是其中分给单个线程的部分。
#   本文采用 wave64。wave 中有 64 个 lane，多个 wave 可以通过共享内存 LDS 交换数据。
#   DMA 把全局显存 GM 的数据异步搬到 LDS，MMAC 用寄存器中的数据计算 C + A @ B。
#   wait 等搬运完成，workgroup barrier 协调不同 wave 的读写，sched_barrier 限制编译器调度。
#   下文的「保留预算」以每线程 32 位 word 计，LDS 容量以每个 workgroup 的字节数计。

PIPELINE = [
    # ── 输入分流 ─────────────────────────────────────────────────────────────
    # --input-ir=weft.graph_ir（默认）按是否存在 deepgengraph.kernel 二选一。
    # 两种图不能混用。--input-ir=weft.block_ir 跳过两条图转换路径，直达公共入口。
    # 新图先做 CSE，再进入 Conversion/WeftGraphLowering/WeftGraphLowering.cpp。
    (1, "LowerWeftGraph", "Graph → Block", "无 legacy kernel",
     "将 tile SSA、循环、分支和访存降为 BlockIR，展开 online_softmax，保留 NaN 传播、启动网格与参数签名。"),
    #   1.1  在模块副本上逐函数转换签名和区域，lowerRegion 将循环携带的 tile 改为向量 SSA。
    #   1.2  lowerGraph 按操作转换。load 分配共享缓冲并 copy，逐元素结果按直接用户选择表示。
    #        外部 buffer 保留原地址空间，ComputedTile 的 space=3 不强制写入 LDS。
    #   1.3  遇到 online_softmax 时计算行峰值与新基准，再算缩放因子和权重，返回权重、
    #        新分母、新基准和缩放后的旧输出，供后续 PV 使用。
    #   1.4  补齐缺失的 thread_id，只给已知静态网格和线程维写 range。确认无残留图操作并验证后提交。

    # 兼容路径见 Dialect/Weft/Transforms/ 和 Conversion/WeftToBase/WeftToBasePass.cpp。
    (2, "DeepgenGraphSimplify", "legacy Graph", "deepgengraph.kernel",
     "将设备调用和返回值统一成后续转换可处理的 kernel 接口。"),
    #   2.1  InlineDeviceKernelPattern 把设备函数体内联到 kernel。
    #   2.2  ModifyKernelSignaturePattern 把返回值改成输出参数，使 kernel 不再返回结果。
    #   2.3  给 block advance、load、store 补充参数使用信息，供后续追踪指针来源。
    (3, "AddKernelargPermuteInfo", "legacy Graph", "legacy 路径",
     "记录参数维度排列，供后续转换识别逻辑转置。"),
    (4, "ConvertScfForOp", "legacy Graph", "边界和步长可表示",
     "把符合条件的 scf.for 转成 affine.for 并传递循环标记。"),
    (5, "MemspaceAnalyze", "legacy Graph", "legacy 路径",
     "分析分配、搬运和计算的使用关系，标注显存、共享内存和局部存储。"),
    (6, "ConvertKernelOpToWeft", "legacy Graph → Weft", "legacy 路径",
     "转换 kernel 参数、启动信息与并行结构。"),
    (7, "ConvertMemAndCalcOp", "legacy Weft", "legacy 路径",
     "将内存、copy、GEMM、归约和 block 操作转为 Weft 表达。"),
    (8, "ReconcileUnrealizedCasts", "MLIR 清理", "legacy 转换后及 LLVM dialect 转换末尾",
     "消除类型已经相容的临时转换链。"),
    (9, "WeftFuseBlockOps", "legacy Weft", "相邻 block 的数据流可衔接",
     "合并生产者和消费者 block，减少中间搬运。"),
    (10, "ConvertWeftToBase", "legacy Weft → Block", "legacy 路径",
     "展开 kernel、parallel 和 block 外壳，生成 func、显式循环和块级操作。"),
    #   10.1  转换 KernelOp、ParallelOp 和 ForOp，再逐函数调用 materializeCopyMasks 补齐访存掩码。
    #   10.2  从内向外处理 affine.for，将局部累加器改成循环携带值，保留内层每轮重新初始化的语义。

    # ── 公共 BlockIR 入口 ───────────────────────────────────────────────────
    # 仅显式指定 --threads / --block-warps 时覆盖对应属性。--emit=block-ir 在这里返回。
    # --math 默认 strict。下文的「非严格」指 math!=strict，仍要检查函数的浮点属性。
    (11, "WeftOpFuse", "Block", "分块前后各调用一次，浮点重结合要求非严格模式",
     "把单用户、零初值 GEMM 后的同形状加数并入累加器。先处理完整 PV 的 αO，再捕获分块后暴露的机会。"),
    (12, "TileAttention", "Block", "--qk-tile / --vo-tile 逐轴覆盖 weft.attention_tiles",
     "沿 QK 归约轴和 V/O 输出轴独立切分，连同分配、生产者、掩码和累加器一起切片，共享同一份分数和 softmax。"),
    #   12.1  检查同一 affine 循环内的两个未转置 GEMM。块宽须为 16 的正倍数且整除对应 D。
    #         驱动的 useKPack 只放大未显式指定的轴，改变 QK 归约分组还需允许重结合。
    #   12.2  QK 块宽小于 D 时，tileQK 在函数副本上沿 D 切 Q/K，构造携带 FP32 累加值的内循环，
    #         传递流水和展开提示。
    #   12.3  tileOutput 沿输出列切分 V、PV 累加器和写回路径，沿 SSA 追踪哪些值随输出列变化。
    #   12.4  cleanDeadStaging 清理无用分配和写入，记录 weft.attention_tiled，验证副本后提交。
    # --pipeline=1 时在此调用 annotateAttentionSeqLenPipeline 写入 stage/order。
    # 复用 WeftOpFuse。先处理完整 softmax 递推，再改写 mask 和循环边界。
    (13, "BlockLazySoftmaxBase", "Block", "--lazy-softmax-base=T，0<T<=15，非严格且非 CP-SAT",
     "识别带标记的在线 softmax，在 QK 初值中减去旧基准。首个有效块或峰值超过阈值时更新基准并重缩放分母和输出。"),
    #   13.1  match 从 running_max 标记追踪 QK、掩码、权重、分母和输出递推。要求一行归一个 wave64。
    #   13.2  apply 把负基准写入首个 QK 累加器。需要处理空行时，addSeenPeakState 另记可见性。
    #   13.3  以实际循环下界判断首轮。慢路径扣除基准增量、缩放 L/O 并更新基准，快路径沿用旧状态。
    #   13.4  替换原递推的使用点，清理失效的初始化和计算，验证后提交首个匹配的改写。
    (14, "BlockMaskAddBypass", "Block", "--mask-add-bypass=approx 且 uniform-masks=1 且（fuse-mask-add=1 或 causal-mask=finite）",
     "匹配相邻且单用户的 mask → add。整个 workgroup 能证明因果可见且无 KV padding 时直接返回 score。"),
    # --mask-add-bypass=approx、--local-reduce=approx、--defer-lane-sum=approx 均要求 --math=approx。
    # uniform-masks 默认 0，fuse-mask-add 默认 1，causal-mask 和 mask-add-bypass 默认 off。
    # 以下两步见 CheckedGlobalIO.cpp。访存有效性和分数可见性分别证明。
    (15, "PeelMaskedLoopTails", "Block", "非 CP-SAT 且未启用手动流水",
     "把可证明至多含一个尾块的循环拆为完整主循环和可选尾块，沿用原下界、零轮语义与 O/L/M 状态。"),
    #   15.1  检查掩码起点与迭代变量、tile 长度与步长的对应关系，排除已有调度或不支持的状态写回。
    #   15.2  动态路径将结束位置限制到不低于对齐下界，再向下取整到完整 tile 边界，避免空滑窗多读。
    #   15.3  尾段接收主循环结果，移除尾循环的流水和槽数提示，将原循环的外部用户接到最终状态。
    (16, "SpecializeBlockIO", "Block", "默认",
     "完整块去掉边界检查，必要时生成一致的快慢分支。对带提示的循环可按完整性和对齐条件分流，仅快路径保留流水提示。"),
    #   16.1  materializeCopyMasks 补掩码，specializePipelineLoops 按循环不变条件区分快慢路径。
    #   16.2  canOmitCopyMask 逐轴证明完整性。动态维与网格轴绑定同一标量、起点是原始 block_id
    #         且只取一个元素时，该轴可免检查。
    #   16.3  无法静态证明时尝试生成 fullCopyCondition。已知不完整的分支留到布局选定后再折叠。
    #   16.4  foldCompleteScorePadding 去掉完整主循环的 padding 判断，foldScoreMask 折叠恒值掩码。
    #         仅允许近似绕过时省略 score+0，最后清除无用的 mem_mask。
    (17, "ReorderWorkgroups", "Block 或 Thread", "--workgroup-group-size 为正，默认关闭",
     "对 query/head 分组并处理末组不足，可反转 query 顺序。动态 query 可由 seq_len_args 和 query_tile 恢复网格宽度。"),
    # 默认 query=y、head=x。跨批次分组需 --workgroup-flatten-batch=1、--workgroup-query-axis=x、
    # --workgroup-head-axis=y，并要求 batch 所在的 z 轴有已知正范围。--workgroup-reverse=1 反转 query。
    # 启用保留预算、非 CP-SAT 且无手动流水时，重排推迟到 ThreadIR，避免除法和取模妨碍范围证明。
    (18, "NormalizeAttentionKLayout", "Block", "仅缺少 weft.arg_layouts 的 legacy 图路径",
     "识别 Attn_p2 的静态 K 参数，按连续 BHSD 存储表达逻辑 BHDS 转置，保留直接 BlockIR 的外部布局。"),
    (19, "PromoteGlobalToSharedAsync", "Block", "WEFT_GM_TO_SHM_MODE 非 legacy",
     "把满足地址、对齐及边界条件的 GM → LDS copy 改为异步任务和显式 wait_buffer_ready，保留受保护的回退路径。"),
    #   19.1  保存手动调度的 stage/order 映射。筛选静态同元素类型的搬运，要求掩码可省且至少 4 B 对齐。
    #   19.2  用 buffer_view 表达切片或非零偏移，创建 issue 和匹配其 token 的 wait，传递动态步长对齐证明。
    #   19.3  将 copy 结果的用户接回目的缓冲，按新循环体重建 stage/order 数组。
    # 搬运模式默认 legacy，CP-SAT 默认 async。sync 在分块布局前转回同步，hybrid 在布局
    # 规划时只保留可直接发射的异步搬运。非 legacy 的 --dma-pack 仅支持 async 模式。

    # ── 块级流水与存储（Pipeline/）─────────────────────────────────────────
    # --pipeline=0 只关闭手动流水。自动流水由循环标记触发，另有两种独立的流优化。
    # --v-double-buffer=1 为连续 GEMM-B 搬运交替使用两槽，--cross-bn-k0=1 在上一轮
    # 尾部发下一轮首个 DMA。两者均需证明旧读者已结束，并在物理规划时复核。
    (20, "PreparePipeline", "Block", "非 CP-SAT，开启 V 双缓冲或跨轮 K0",
     "在存储规划前展开无既有调度冲突、带 weft.loopUnrollFull 的有界内循环，暴露连续的搬运和计算。"),
    #   20.1  从内向外筛选 1..64 轮的 affine.for，排除自身或祖先已有流水、槽位或调度约束的循环。
    #   20.2  将对向量 iter_arg 的整块写回恢复为 SSA 递推，保证展开副本传递上一次更新后的值。
    #   20.3  每函数最多新增 65536 个操作。展开后折叠 GEMM/Zero 结果上多余的往返 cast。
    (21, "HoistInvariantBlockInputs", "Block", "--retain-fragment-words=N（N>0），非 CP-SAT 且无手动流水",
     "在 M×1 wave 布局和预算内，将不变输入的完整块/受保护读、等待、寄存器读取和缩放一起移到循环前。"),
    #   21.1  在入口循环中找一致的 full_tile_io 分支，确认异步和受保护复制使用同一源、同一目的缓冲。
    #   21.2  对可能零轮的已拆尾循环，检查 weft.kernel_signature 或 weft.seq_len_args 及回退掩码。
    #         因此可区分 KV 缓存容量和有效长度。
    #   21.3  优先复用主循环已保留的等价输入。新外提的值按位宽和线程数计费，记入 weft.retained_words。

    # main.cpp 的 lowerSharedCandidate 从这里运行到 LowerWeftFragments。
    # 非 CP-SAT 时，runWithSharedMemoryBudget 按最终物理分配（含对齐）检查 weft.shm_max_budget。
    # 超预算或大小未知则恢复快照，先移除受限函数的循环 hint/slots 再试，最后禁用可选存储和
    # 调度重试。三次均不满足时报错。lowering 自身失败直接返回错误。见 Pipeline/SharedMemoryBudget.cpp。
    (22, "MultiVersionBuffer", "Block", "非 CP-SAT，允许可选调度，--auto-pipeline-slots=0 默认读标记",
     "为单写者共享缓冲生成 S 个轮换版本和读者交接，保持 copy/wait 顺序。另为 V 双槽和跨轮首 DMA 声明存储。"),
    #   22.1  applyLoopBufferStorage 处理 weft.pipeline_hint 或 weft.buffer_slots 标记的循环。
    #         非零 slots 优先于 buffer_slots，再取 hint。unit 提示等同 2，仅有 hint=1 时跳过。
    #   22.2  buildVersionedLoop 在循环外分配同族缓冲，按 ((iv-lower)/step) % S 选槽，
    #         在循环尾保护旧读者，并写入 pipeline.slots 和初始预取距离 0。
    #   22.3  双缓冲分支在入口块和外层循环中寻找同源、同形状的 2..32 个连续 GEMM-B 搬运阶段，
    #         用 sharedBufferPlanAttr 记录阶段序号、总数、槽数 2 和交替槽号。
    #   22.4  跨轮分支寻找首个地址随 iv 变化的 DMA，检查缓冲所有权和读者，声明单槽跨轮复用。
    (23, "AutoPipeline", "Block", "紧随存储版本化，--auto-pipeline-distance=-1 默认取提示级数减一",
     "在已有版本上生成受保护的预热、任务队列、未来迭代发射和出口等待。对 V/K0 记录发射点与依赖，留待物理验证。"),
    #   23.1  applyLoopPrefetchSchedule 读取已物化的 S，检查 0 < d < S <= 64 和未来地址安全性。
    #         仅指定 buffer_slots 时默认 d=0，跳过循环预取，保留存储版本和独立的 V/K0 规划机会。
    #   23.2  buildPrefetchLoop 预发前 d 轮，越界返回已完成 token。稳态先等队首、释放旧读者，
    #         再向 (j+d)%S 发未来搬运并消费 j%S。退出时等待全部剩余 token。
    #   23.3  planSharedCopyStreams 复核每一阶段的 wait、读者和地址依赖，标记下一片可在上片就绪后发射。
    #   23.4  planCrossIteration 确认首槽读者在末片就绪前结束，且其后仍有矩阵计算，标记循环、首 DMA 和尾锚点。
    (24, "PromoteGemmMatrixLoads", "Block", "默认，按 --wmma-layout 选型",
     "依据 LowerInfoAnalysis 的线程布局、形状和对齐条件，为合适的 GEMM B 选择从 LDS 到寄存器的协作矩阵读。"),
    #   24.1  仅处理仍有未线程化 GEMM 的 kernel。选择 A 输入布局方法并预规划 WMMA 输出转换。
    #   24.2  LowerInfoAnalysis::run 从硬件 GEMM 布局出发，沿生产者和消费者双向传播，
    #         迭代补全待定操作，再用 conflictResolve 和 resolveGemmLayouts 协调不同使用点的要求。
    #   24.3  adaptGemmReductionLayouts 协调归约布局，promoteGemmMatrixLoads 按结果选择矩阵读。
    # 先 CSE，再按已写入的标记执行手动调度。
    (25, "PipelineSchedule", "Block", "--pipeline=1，与 CP-SAT 互斥",
     "校验 affine.for 的 pipeline.stage/order 和依赖，把标注的循环改写成预热、稳态和收尾三段。"),
    #   25.1  findAnnotatedLoop 选择首个含 stage 标记的循环，检查 iter_args，再由 collectStatements 解析计划。
    #   25.2  collectRotatedBuffers 确定跨阶段轮换的缓冲。build 生成三段执行代码，写入 scheduled、级数和槽数。
    (26, "LowerWeftAsyncToSync", "Block", "WEFT_GM_TO_SHM_MODE=sync",
     "将异步任务与等待转换为普通复制和必要的块同步。"),
    #   26.1  校验任务 token。普通搬运改为带 explicit_wait 的同步 copy，在原 wait 位置插入块同步。
    #   26.2  带 weft.source_map 的打包搬运保留置换和等待，标记 weft.force_sync，交给后段按映射复制。

    # ── 布局和 FragmentIR（Conversion/WeftToBase/WeftBaseToTheadlevelIR.cpp）──
    (27, "ConvertWeftBaseToFragmentIR", "Block → Fragment", "默认，--pack-shared=1，--wmma-layout=shuffle",
     "把 GEMM、逐元素运算、归约、掩码和访存转换为带类型与布局的 fragment SSA，保留可调度的循环。"),
    #   27.1  清理死操作并区分是否需要分块和布局推断。已显式描述访问的 kernel 可直接走共享布局规划。
    #   27.2  selectGemmAInputLayoutMethod 选输入布局，planWmmaLayoutConversions 预规划连续输出。
    #         按当前 IR 复用 LowerInfoAnalysis，优先从首个 GEMM 的结果确定 wave 和 block 分布。
    #   27.3  调整归约布局并按需复核矩阵读。insertConvertLayoutOps 和 insertWmmaCLayoutOps
    #         衔接生产者与消费者，foldInverseLayoutConversions 消掉相互抵消的转换。
    #   27.4  sinkLoopLayoutConversions 将可外移的转换放到出口。foldRebasedLoopResultLayouts
    #         处理重设基准后的循环结果，再为可在 wave 内完成的转换生成 shuffle 计划。
    #   27.5  runSharedPlanning 收集共享分配、别名及读写者，联合评估 packing、DMA 包宽和 XOR
    #         swizzle。asm128 允许 4/8/16 B，其余允许 4/16 B。SharedMemoryPlan::publish
    #         为读写双方发布统一映射、参与线程数和搬运宽度，或标记需要同步复制的访问。
    #   27.6  sinkWaitBufferReady 将等待推到首次依赖或同步边界，applyPartialConversion 生成片段。
    #         MaskOpTiling 传递 --causal-mask 模式，坐标缩窄与有限分数选择在片段展开时分别处理。
    #   27.7  折叠成对的线程桥接，再用 foldIncompleteTileIO 删除已证不可达的完整块分支，
    #         清理死操作并消除仅执行一次的 affine.for。
    # VectorSafeCanonicalizer 先整理片段，随后才进入融合和调度。
    (28, "FuseFragmentAccumulator", "Fragment", "默认，片段坐标、用途和覆盖范围可证明",
     "把逐片 add 并入 MMA 结果的生产循环，保留从零开始的 K 归约和原加法顺序。"),
    #   28.1  fuseTypedAccumulator 核对生产循环和消费者的片段提取、相加、插入坐标，融合后移除消费循环。
    #   28.2  对剩余 arith.addf，fuseAccumulator 依次尝试左右操作数上的向量切片插入链。

    # buildFragmentSchedulingPipeline（weft-fragment-scheduling）从这里开始。
    # 启发式调度要求非 CP-SAT 且未消融 fragment-scheduling。
    (29, "FragmentDeferLaneSum", "Fragment", "--defer-lane-sum=approx",
     "对零初值、缩放系数组内一致且中间状态不逃逸的 FP32 递推，每轮仅累加本地和，循环结束后再跨 lane 求和。"),
    #   29.1  在函数副本上做 specialize，逐个循环状态证明控制流一致、归约组匹配且没有中途观察者。
    #   29.2  在原循环出口插入 lane_reduce_frag，沿用原 lane 数和步距，必要时用 pack/unpack 衔接。
    #   29.3  将原图和分析副本中的循环内归约都改成 lane_extent=1，避免后续证明依赖失效的跨 lane 结果。
    (30, "WeftFragIRReorder", "Fragment", "启发式调度",
     "融合依赖和别名安全的相邻片段循环，尝试把下一片的只读 load 提前到当前片计算之前。"),
    #   30.1  fuseFragmentLoops 规范化片段读写并尝试相邻循环融合。每次成功后重新收集循环和别名关系。
    #   30.2  prefetchFragments 从内层开始调用 pipelineFragments，建立一级预读并再次规范化。
    # 无论是否重排，此处都执行 VectorSafeCanonicalizer → CSE。
    (31, "SimplifyLoopControl", "Fragment", "--simplify-loop-control=1（默认），随后 CSE",
     "展开带 pipeline.scheduled 或 weft.simplify_loop 的常量小循环，折叠槽选择和条件。默认最多 8 轮，每函数预算 2048 个操作。"),
    #   31.1  先化简边界，再从内向外计算轮数。这里按完整展开体大小计费，即轮数乘以循环体操作数。
    #   31.2  零轮直接用初始值替代结果，预算内的正轮数循环完全展开，最后再折叠地址和条件。
    (32, "RetainInvariantFragments", "Fragment", "--retain-fragment-words=N（N>0）",
     "跳过已标记 weft.retained_words 的循环，在预算内保留只读片段和纯计算结果。无保护的 DMA 外提要证明循环非空且无别名写。"),
    #   32.1  从异步复制向后追踪 wait、片段读取及纯寄存器计算，检查循环不变性和所有使用点。
    #   32.2  按外提后仍需留在寄存器中的结果计费。符合预算时保持依赖顺序整体外提，并记录已用字数。
    (33, "PrefetchFragmentLDS", "Fragment", "启发式调度，--k-lds-prefetch 或 --k-tail-prefetch 非零",
     "提前发起供 GEMM 使用的 LDS 读并标记锚点。普通窗口与允许跨局部归约的窗口分别设距离 0..8，不能越过写入或同步。"),
    #   33.1  只展开含 gemm_frag 的静态片段循环，至多 256 轮，每函数新增操作预算 16384。
    #         内部运行 VectorSafeCanonicalizer 和 CSE，折叠坐标并合并重复读。
    #   33.2  runWindow 先扫普通窗口，再扫含局部归约的窗口。若后面紧接依赖当前 MMA 的归约，
    #         普通窗口会提前受较短的归约距离限制。
    #   33.3  每个窗口内按条件调用 groupSharedB 复用 B，按首次消费位置向前寻找合法 MMA 锚点，
    #         移动读取和必要地址计算，记录 FragmentLDSAnchor 供 ThreadIR 落实。
    (34, "ScheduleAsyncCopies", "Fragment", "启发式调度",
     "沿任务和缓冲依赖提前发 DMA，将等待推到真实读者之前。遇到写冲突、集体操作或已有调度时保留必要顺序。"),
    #   34.1  跳过已经物化 LDS 池的函数。逻辑阶段只处理生命周期可分析且处于块内一致控制流的目标。
    #   34.2  收集地址表达式和可移动的静态分配，向上扫描到依赖边界，按拓扑顺序连同 issue 一起前移。
    #   34.3  按同一 token 找 wait 并向后移动。物理访问可见后，只有 DirectDMAWaitMotion
    #         证明安全才允许 wait 越过另一条 DMA。
    # Fragment 子流水结束。CP-SAT 路径仍可执行延迟求和、循环简化和不变片段保留。
    (35, "processScheduleJSON", "Fragment 驱动", "--cpsat-export / --cpsat-import / --cpsat-baseline",
     "对选中循环展开并导出依赖图，或校验和应用外部调度。标记 cpsat.preserve_schedule，--cpsat-stop-after=1 在此返回。"),
    #   35.1  prepareSchedulingLoop 在副本中准备目标循环。analyze 收集操作、内存访问和任务依赖。
    #   35.2  按请求先写 baseline，再导出问题 JSON。导入时在副本中重新分析同一循环并调用 apply。
    #   35.3  应用成功后替换模块主体，按 --cpsat-dump-ir 保存调度后的 IR。
    (36, "AnalyzeShmLiveness", "Fragment 分析", "默认",
     "结合别名、读写、异步任务和循环交接分析共享缓冲的活跃区间与冲突，不分配物理地址。"),
    (37, "AnalyzeRegisterPressure", "Fragment / Thread 分析", "--analyze-register-pressure=1",
     "按 SSA 定义、使用和类型估算活跃寄存器数据量，分别在片段转换前和 firstLowering 前报告。"),
    #   37.1  追踪共享底层存储的值，分别估计数据、地址和描述符占用，单独记录成本未知的值。
    #   37.2  对比操作前后活跃量与输入、输出同时存活的峰值。各分类峰值可出现在不同位置，不能直接相加。

    # ── ThreadIR 与共享内存落实 ────────────────────────────────────────────
    (38, "ConvertFragmentToThreadIR", "Fragment → Thread", "默认",
     "展开片段访存、GEMM、归约、布局与掩码，生成寄存器向量、线程访问和跨 lane 通信，将 wave_any 降为投票。"),
    #   38.1  检查函数参数、返回类型和所有片段用户，保存原片段类型及待改写操作，先处理 wave_any。
    #   38.2  统一替换内部 SSA 和循环携带值的类型，按原布局和片段坐标生成向量读写、MMA 与归约。
    #         将 LDS 预取锚点传给对应的 MMA，校验布局转换中序列化的映射。
    #   38.3  对 mask 分别处理比较和加法。i32 需范围证明，finite 可在保留宽比较时直接选择有限
    #         score 或负无穷。未证明完整的 KV 尾块仍须检查 padding。
    #   38.4  splitLazyRebaseScores 拆分延迟基准分支中的分数结果，折叠线程桥接并清理死操作。
    (39, "FinalizeThreadTiling", "Thread", "默认，随后规范化和 CSE",
     "消除 to_threadtile/from_threadtile 类型桥接，按线程实际持有的向量形状连接生产者和消费者。"),
    #   39.1  materializeAsyncView 处理异步复制的视图。先转换 cast 和循环边界，再抵消成对的线程桥接。
    #   39.2  物化剩余 buffer_view 和线程访问，用 ForwardThreadScratch 转发可直接复用的临时值。
    #   39.3  清理后若仍有桥接、视图或 Weft cast 则报错。最后 lowerCheckedGlobalIO 展开受保护的访存。
    (40, "LowerWeftFragments", "Thread", "默认，见 WeftFragIRReorder.cpp",
     "落实共享布局，保护回边读者，按最终访问时序验证并分配可复用的 LDS 槽位，插入必要的跨轮等待与同步。"),
    #   40.1  packSharedMemory 按已发布的布局改写分配、视图和读写地址，保持 DMA 和读者映射一致。
    #   40.2  CP-SAT 分支若有 cpsat.pool_bytes 则用 materializeCPSATStorage 落实导入的池，
    #         否则关闭 V/K0 重叠并按实际生命周期分配。两条路径都补齐回边同步，然后返回。
    #   40.3  普通分支先保护回边读者，按需复用 ScheduleAsyncCopies，再复核回边同步。
    #   40.4  决定展开时机。开启 V 或 K0 时先展开再执行以下物理规划，两者都关闭时先规划再展开。
    #         只展开带 weft.loopUnrollFull 且为 1..64 轮的循环，每函数最多新增 65536 个操作。
    #   40.5  planSharedMemoryExecution 保存 IR 快照，用 analyzeShmLiveness 和 planShmReuse
    #         建立基准分配。以下可选方案先在生命周期模型中验证，详见 Analysis/SharedMemorySchedule.cpp。
    #   40.6  V 双缓冲将提前发射点计入活跃区间，重新分配后要求两槽互不重叠、各阶段严格交替、
    #         已选槽位不变且池容量不超过基准，否则放弃该候选。
    #   40.7  确认池化能节省 LDS 后，跨轮 K0 分支加入循环首尾相连的活跃区间。若扩大池或改变
    #         已选 V 槽则放弃跨轮候选。planShmHandoffs 为最终方案确定槽位交接屏障。
    #   40.8  materializeExecution 先核对快照，再物化池和视图，移动 V 的地址计算及发射点，
    #         最后由 materializeCrossIteration 建立受保护的首发、循环携带任务、下轮预取和出口等待。
    # 非 CP-SAT 路径在此检查物理 LDS 预算。之后外提缓冲和循环不变量，再规范化循环。
    # BufferLoopHoisting → AffineLoopInvariantCodeMotion → AffineLoopNormalize → VectorSafeCanonicalizer → CSE。
    (41, "ThreadLevelIRLegalize", "Thread", "默认，见 TheadlevelIRLegalize.cpp",
     "整理 kernel 启动信息，将线程级存储、同步和矩阵操作转换为后端支持的形式。"),
    #   41.1  移除缺少 thread_num 的函数，按 block_id 上界填写 gridDim。签名或序列长度参数
    #         允许动态网格时，若上界未知则移除静态 gridDim。
    #   41.2  将共享 memref.alloc 改为静态全局 LDS 分配和 get_global，再用 shape_cast 消除向量单位维。
    #   41.3  块同步改为 gpu.barrier，寄存器 MMA 按目标设置生成 HCU MMAC intrinsic 或内联汇编。
    # 省略其间重复的 CSE 和向量安全规范化，主要顺序为 LoopInvariantCodeMotion → AffineLoopNormalize
    # → BufferLoopHoisting → BufferHoisting → BufferDeallocationSimplification → LoopFusion（非 CP-SAT）
    # → AffineScalarReplacement。先将局部缓冲访问转成标量，再静态化向量索引。
    (42, "IRDeepOptimize", "Thread", "默认，--reorder=1 且非 CP-SAT 时允许展开后重排",
     "将寄存器向量的动态下标化为常量，合并 LDS 访问，可选地重排展开后的操作。"),
    #   42.1  做向量安全的规范化，再由 collectIndexLoops 从 vector.insert/extract 的动态下标
    #         反向追踪可完全展开的 affine.for。
    #   42.2  优先展开内层。按循环体操作数 × (轮数 - 1) 计费，每函数累计上限 65536。
    #         每次展开后回到 42.1，直到没有预算内的候选。
    #   42.3  coalesceUnrolledSharedScalars 先合并标量，再运行三轮 coalesceUnrolledSharedReads，
    #         将相邻小包合并到最宽 128 位。--reorder=0 仍执行这一步。
    #   42.4  允许重排时，reorderUnrolledOperations 在直线代码窗口内按依赖交错访存与计算。
    # AffineLoopNormalize → Mem2Reg → VectorSafeCanonicalizer。
    (43, "SimplifyBoundedAffine", "Thread", "固定执行，随后规范化和 CSE",
     "利用常量 affine.for 边界化简 affine.apply 中的向下取整除法和取模，保留纯线程索引的形式。"),
    #   43.1  loopRange 取迭代变量的保守区间 [lower, upper-1]。对正整数除数 d，将被除数拆为 q*d+r。
    #   43.2  若含循环变量的 r 始终落在同一周期 [k*d, (k+1)*d)，则商为 q+k，余数为 r-k*d。
    #         从内向外化简，外层取模还可去掉内层化简后暴露的 d 的倍数。
    # 延后的 ReorderWorkgroups 在范围化简和 CSE 之后执行。
    (44, "CanonicalizeThreadLDSAddresses", "Thread", "显式开启 swizzle，或配对预取、QK 交错需要地址证明",
     "统一 LDS 读的基址和字节偏移，为后续配对或交错提供地址证明。首次证明后仅在仍有候选时重跑。"),
    #   44.1  从静态步长、偏移和连续向量访问推导字节地址，检查访问宽度和对齐。
    #   44.2  在同一缓冲的候选中找支配当前读、地址差可证为常量的锚点，最多检查 128 个。
    #   44.3  找到公共基址或能提高对齐时，在原位置生成 weft.lds_load，记录字节偏移、对齐和
    #         nontemporal 属性。配对由 49 处理。
    (45, "ApproximateThreadMath", "Thread", "--math=approx 或 mmac-recip",
     "对同一基本块内共享非常量 FP32 分母的除法计算一次倒数并复用乘法。原生 exp2 由目标转换单独控制。"),
    (46, "ThreadMaskAddBypass", "Thread", "--mask-add-bypass=approx",
     "在向量和 SSA 暴露后绕过剩余的 score+0，无需额外开启 uniform-masks 或 fuse-mask-add。"),
    #   46.1  先处理带 weft.uniform_mask 的 scf.if，在无掩码的 then 分支折叠加正零。
    #   46.2  对其余 scf.if 和 arith.select 用 Candidate::match 检查条件及使用关系，
    #         匹配成功后让无掩码路径直接使用 score，保留有掩码路径的加法。
    (47, "ThreadReductions", "Thread", "非 CP-SAT，--local-reduce=legal|approx 或 --defer-lane-sum=legal",
     "分别按选项拆分线程内浮点归约链、延迟跨 lane 的整数求和。"),
    #   47.1  开启 local-reduce 时，splitLocalReductions 筛选带 weft.try_multichain 的标量链。
    #         legal 要求每个节点允许 nsz，加乘另需 reassoc，最值另需 nnan。
    #   47.2  输入 i 分给第 i % chains 条链，最后两两合并部分结果。对 maximum/minimum
    #         单独检测 NaN，并在最终结果中恢复 NaN 传播。
    #   47.3  defer-lane-sum=legal 时再调用 deferThreadLaneSums，将符合条件的 i32 跨 lane 求和移到循环出口。
    (48, "ThreadPrefetchGlobalPackets", "Thread", "非 CP-SAT，--prefetch-packets=1",
     "将普通 GM 小包读取提前到独立的 exp2 之前。"),
    #   48.1  找到可跨越的 exp2，递归收集可以一起前移的纯地址计算，每批最多 8 个 word。
    #   48.2  在访存与同步约束内拟定顺序，通过 LocalSchedulePlan 依赖校验后再移动。
    # 复用 CanonicalizeThreadLDSAddresses 后落实 FragmentIR 已选定的预取。
    (49, "ThreadPrefetchPairedLDS", "Thread", "非 CP-SAT，任一片段预取距离非零",
     "在 fragment 模式下将物理 LDS 读配对，沿用片段层选定的预取距离。"),
    #   49.1  foldVectorViews 折叠向量视图，deduplicateLoads 在没有写入和同步的窗口中消除重复读。
    #   49.2  finalizeFragmentSchedule 筛选至少 8 B 对齐的 64 位读，要求所有用户都是同块 MMA 的 A 或 B 输入。
    #   49.3  pairFragmentReads 在首次消费前为同基址的读配对。偏移差须为 8*n 或 512*n 字节
    #         （1 ≤ n ≤ 255），验证移动计划后才将两次读排在一起并标记。
    #   49.4  仅当配对移走了某个发射位置的全部读且没有未知访问时，才撤掉对应 MMA 锚点。
    #         对保留的锚点在 MMA 前后插入调度屏障，给内联汇编补上 weft.scheduled_mma。
    (50, "ThreadScheduleLDSMMA", "Thread", "非 CP-SAT，thread-scheduling 组内固定执行",
     "在同一访存区间内交错 LDS 读和独立的 MMA 累加链，跳过已调度的 MMA 和受保护的读对。"),
    #   50.1  要求 A/B 均来自区间内的 LDS 读，匹配 2..16 条等深链，每链至少 2 个 MMA，总数不超过 128。
    #   50.2  每组最多 4 条链，按首次使用安排读取。若同时活跃的读结果超过 32 个 word，放弃改写。
    #   50.3  验证操作顺序，在 LDS 读和 MMA 切换处插入调度屏障。见 ThreadInterleaveMMAChains.cpp。
    (51, "ThreadInterleaveMMAChains", "Thread", "非 CP-SAT，先 --pv-interleave 再 --qk-interleave，分别取 0|1|2|4",
     "按指定宽度交错独立的 MMA 累加链。0 关闭，1 保留串行顺序，2/4 交错发射。"),
    #   51.1  getChain 沿 C 操作数回溯，按输入来源筛选等深链。先尝试整组调度，失败时缩小到
    #         独立窗口，或按相同的输入包集合分组。
    #   51.2  PV 使用 matrix/none，只用已就绪的矩阵读。QK 使用 lds/bounded，可提前读取和计算地址，
    #         不可拆散已有读对。--qk-prefetch-words 对去重后的输入包计费，含已就绪的包。
    #   51.3  schedule 校验 SSA 顺序后提交，分别按 PV、QK 的 guard-group 设置调度屏障。
    # 驱动在 QK 交错前按需复用 CanonicalizeThreadLDSAddresses。CP-SAT 可做地址证明，但跳过两次交错。
    (52, "ThreadScheduleSoftmaxFragments", "Thread", "非 CP-SAT，--softmax-fragments=fragment|pv",
     "把 exp2、FP32 分母累加和 FP16 打包安排到对应片段，保持原求和依赖。"),
    #   52.1  matchPacket 匹配四元素 FP32 exp2 到 FP16 的截断，要求结果供同块 MMA 的 A 输入使用。
    #   52.2  收集可移动的纯计算及已就绪的分母加法。fragment 以原转换位置为锚点，pv 以首次消费为锚点。
    #   52.3  检查 SSA 和已固定的访存、MMA 顺序，再移动操作并插入屏障。发生改写才标记 weft.softmax_fragments。
    # sched_barrier 置位表示允许该类指令跨越。MMA 交错用 0x406，片段预取锚点用 0x404
    # 以额外限制 VALU，softmax 打包边界用 0x004，只允许 SALU 跨越。见 ThreadScheduleUtils.h。
    (53, "ThreadElideBackedgeBarrier", "Thread", "非 CP-SAT，thread-compute 组内固定执行",
     "当下一轮等待与循环出口等待都能保护旧读者时，删除冗余的循环尾 barrier。"),
    #   53.1  检查跨轮 K0 的 shared-plan-v1 标记和控制流一致性，确认尾屏障后只剩寄存器操作。
    #   53.2  核对入口首次等待使用循环携带的 token，出口在其他副作用之前等待对应循环结果。
    #         每个命中的循环每轮少一次屏障，保留覆盖零轮和最后一轮的出口等待。
    # check_causal_tail_specialization.py 的 S=516 用例与旧版单独关闭该项对比，导出的 LLVM 中
    # s.barrier 静态调用从 38 减至 37，vmcnt(0) 仍为 13 处，MMAC 仍为 512 条。未测 GPU 耗时。
    (54, "LowerWeftAsyncCopy", "Thread → 目标操作", "默认，sync 禁用异步发射",
     "按已选宽度和布局生成目标搬运、等待与发布同步。"),
    #   54.1  validateAsyncTaskTokens 校验任务关系。检查所有 copy 的视图和线程数，异步模式要求完整 wave64。
    #   54.2  selectAsyncDMATransferBytes 选择包宽，复核已发布的源、目的映射和元素总数。计划失效时报错。
    #   54.3  优先直接 DMA。未发布目的映射且无法直搬时，可先按源存储顺序搬入临时 LDS，
    #         在匹配的 wait 处重排。两种 DMA 均不可行时，指定了包宽则报错，否则回退到同步复制。
    #   54.4  DMA 包数能均分且每线程不超过 16 包时逐轮静态发射，否则保留循环。DMA 发射后生成 asyncmark。
    #   54.5  异步模式下在 wait 处生成 wait.asyncmark(0)，随后执行块同步。临时 LDS 重排后再同步一次，
    #         最后由 lowerAsyncTaskTokens 消除任务 token。
    (55, "LowerGPUShuffleToROCDL", "Thread → ROCDL", "默认，随后规范化和 CSE",
     "在结构化循环仍可见时展开 gpu.shuffle，暴露 lane 编号和跨 lane 访问索引。"),
    (56, "HoistWaveInvariants", "Thread / ROCDL", "--hoist-lds-bases 和 --hoist-lane-shuffles 默认均为 1",
     "分别外提循环不变的 LDS 基址准备和 lane 索引计算。"),
    #   56.1  hoistStructured 从内向外处理控制流一致的 affine/scf 循环，追踪 DMA 基址的 readfirstlane
    #         和 shuffle 索引的 mbcnt 等依赖。
    #   56.2  按依赖顺序外提，按需将 shuffle 的准备操作移到入口，mergeEntryReads 合并入口块内重复的读取。
    #   56.3  若输入中已有 LLVM 函数，则分析其控制流图，只外提满足一致性要求的顶层计数循环中的
    #         不变量，再做 CSE 并合并入口块中操作数相同的 readfirstlane。
    (57, "ThreadSoftmaxCvtPack", "Thread", "--softmax-cvt-pack=rtz，改写要求 math=approx 或 mmac-exp2",
     "只替换 exp2 的四元素 FP32 → FP16 转换且所有用户均为 MMA 的 A 输入。向零舍入改变精度，分母仍用 FP32。"),
    # 记录 asm128 的逐参数分配大小，按需复用 AnalyzeRegisterPressure 观察 ThreadIR。

    # ── MLIR 后端（Conversion/ConvertToLLVM/LowerPipe.cpp）──────────────────
    (58, "firstLowering", "MLIR 驱动", "默认，最后一次 wave CSE 有改动或启用 cvt-pack 时先做 CSE",
     "LowerAffine 将 affine 降到 SCF 等标准操作，然后执行向量安全规范化、CSE 和 SymbolDCE。"),
    # secondLowering 先按下列顺序处理 ABI，再构建目标为 ROCm 的转换流水。
    (59, "materializeSignatureABI", "ABI", "存在 weft.kernel_signature",
     "按通用签名从裸指针重建 buffer 视图，保持标量参数顺序。"),
    #   59.1  逐函数校验完整签名，要求外部启动的无返回值 kernel，参数名唯一、类型与声明一致。
    #         缓冲须为零偏移的 GM 浮点 memref，shape/strides 与秩和静态维匹配，动态表达式引用 index 参数。
    #   59.2  materializeSignatureExpr 生成动态大小和步长，用单元素 memref 承载指针，
    #         在入口用 memref.reinterpret_cast 恢复真实视图。
    #   59.3  更新函数类型，移除 weft.kernel_signature 和 weft.seq_len_args，避免再次处理。
    (60, "materializeDynamicAttentionABI", "ABI", "仍有动态 memref 或 weft.seq_len_args",
     "为未声明通用签名的动态 Attention 恢复六参数 ABI。"),
    #   60.1  核对 Q/K/V/O/qLen/kvLen 和 [4,5,5,4] 绑定，要求四个 FP16 张量仅序列轴动态且 B/H/D 一致。
    #   60.2  Q/O 取 S=qLen，K/V 取 S=kvLen。按 head 步长 S*D、batch 步长 H*S*D 重建稠密视图，
    #         K 以 BHDS 表达逻辑转置，其余为 BHSD。最后移除长度绑定。
    (61, "AmendAllocaOpAddrSpace", "MLIR", "函数级 LICM 之后",
     "把线程私有 alloca 调整到 ROCm 的 private 地址空间 5。"),
    # ExpandStridedMetadata → ConvertVectorToSCF → LowerAffine → VectorSafeCanonicalizer → CSE。
    (62, "SynchronizationCleanup", "MLIR", "默认，见 CoalesceWaitsAndBarriers.cpp",
     "分别清理基本块内重复的等待与发布操作，以及没有跨线程依赖的同步。"),
    #   62.1  coalesceInBlocks 始终合并仅隔纯计算的重复 wait-all
    #         和 barrier。遇到访存、调用、栅栏或新 DMA 时重置状态，新完成的等待仍需发布。
    #   62.2  非 CP-SAT 时，removeRedundantWorkgroupBarriers 分析跨线程访存依赖并删除多余屏障。
    # SCFToControlFlow → ConvertControlFlowToLLVM → FinalizeMemRefToLLVMConversion → ConvertFuncToLLVM。
    (63, "LowerWeftSchedBarrier", "LLVM dialect", "函数转换后",
     "将 weft.sched_barrier 的允许掩码传给 llvm.amdgcn.sched.barrier，保留编译期调度边界。"),
    (64, "LLVMFuncOpAddGPUAttr", "LLVM dialect", "默认",
     "给 LLVM 函数补齐 GPU kernel 调用约定、线程数和目标相关属性。"),
    (65, "GPUToROCDLOrNVVM", "LLVM dialect", "weftc 选择 ROCm",
     "按目标数据布局转换 GPU 索引、同步、矩阵读与数学操作。"),
    #   65.1  按 AMDGCN 数据布局和索引位宽创建类型转换器，注册 block_id、thread_id、shuffle 和 barrier 的转换。
    #   65.2  同一组转换规则中，ReadMatrixFromShmLowering 处理协作矩阵读，ConvertPackLowering
    #         生成成对转换及两端的寄存器锚点。approx 或 mmac-exp2 另启用 NativeExp2Lowering。
    #   65.3  applyPartialConversion 统一应用规则，要求不再残留 GPU 方言操作、共享矩阵读或 convert_pack。
    (66, "VectorToLLVM", "LLVM dialect", "默认",
     "将高阶向量运算、动态元素访问和带偏移的 LDS 读取降到 LLVM。"),
    #   66.1  贪心展开广播、形状转换和掩码，按点积展开 contract，按元素展开 transpose。
    #         同一轮处理秩不超过 1 的 transfer，用 FlattenDynamicVectorExtract 和 FlattenDynamicVectorInsert 展平动态下标。
    #   66.2  applyPartialConversion 用 LDSLoadToLLVM 落实字节偏移与对齐，处理索引位宽转换，
    #         并将剩余 vector 操作转为 LLVM 操作。
    # ArithToLLVMConversion → UBToLLVMConversion → ConvertIndexToLLVM
    # → 复用 ReconcileUnrealizedCasts → 规范化、CSE、SymbolDCE。
    # secondLowering 结束。驱动补齐未知位置和 LLVM 调试作用域。

    # ── LLVM IR 与导出（main.cpp、Conversion/ConvertToLLVM/）────────────────
    (67, "translateModuleToLLVMIR", "LLVM 翻译", "默认，含 strict 和 llvm-cleanup=none",
     "通过注册的 WeftLLVMTranslation 生成 llvm::Module，落实 MMA 与寄存器锚点的导出属性。"),
    (68, "cleanupLLVMInstructions", "LLVM", "非 CP-SAT 且非严格，--llvm-cleanup=both|early|late|none，默认 both",
     "early 在翻译后做两轮 InstCombine。late 在 DMA 导出后先做 SimplifyCFG，再做两轮 InstCombine。"),
    (69, "anchorNextKSums", "LLVM", "非 CP-SAT，寄存器优化前及导出清理后",
     "为跨轮 K0 预取分支之前的分母加法添加寄存器锚点，限制加法下沉。重复检查不会重复插入。"),
    (70, "optimizeRegisterLifetimes", "LLVM", "--register-lifetimes=1（默认）",
     "缩短线程索引、数学结果、访存地址与比较操作数的寄存器活跃区间。"),
    #   70.1  普通路径对未处理的函数先做 Reassociate，canonicalizeThreadIDs 合并分支内的线程号读取，
    #         有改动时执行 InstCombine。随后 simplifyThreadExpressions 枚举线程号，证明索引替换等价。
    #   70.2  运行 InstCombine → OptimizeRegisterLifetimesPass → DCE。中间一步先用 scheduleMathConsumers
    #         提前打包数学结果，再由 AddressRematerializer 选择共享基址、在使用点附近重算地址并记录标记。
    #   70.3  compactIntegerComparisons 压缩整数比较，改写后再做 DCE。已有寄存器优化标记时只做此步。
    #   70.4  CP-SAT 单独走 simplifyThreadExpressions → 受限的地址重算 → DCE，跳过已处理的函数，
    #         保留数学运算顺序，不执行普通路径的比较改写。
    (71, "reuseLDSFragments", "LLVM", "非 CP-SAT，--lds-reuse-words=N（N>0）",
     "在每线程的寄存器预算内复用同址的 LDS 向量读取结果。"),
    #   71.1  在同一基本块内匹配指针 SSA 和定长向量类型均相同的普通 LDS 读。写入、同步或未知调用
    #         会清空候选，待替换读的用户不能是 PHI 或位于其他块。
    #   71.2  从首次读取到被替换读的最后一个直接用户，逐位置累计重叠区间的 word 数。
    #         全程未超预算才替换使用点并删除重复读。

    # printLLVM22CompatibleIR 从这里开始。--llvm-cleanup 不控制导出规范化或 --llvm-opt。
    (72, "canonicalizeLLVMExport", "LLVM 导出", "非 CP-SAT 且 --k-lds-prefetch 非零",
     "执行 EarlyCSE → InstCombine → EarlyCSE。动态 asm128 在 DMA 前先整理地址以辅助范围证明，导出清理后再合并重复描述符。"),
    (73, "lowerAsyncDMA", "LLVM 导出", "--dma-export=asm128|split32|hcu128",
     "选择 DMA 导出形式并保护源地址。async/hybrid 默认 asm128，其余默认 split32。"),
    #   73.1  asm128 调用 lowerWideAsyncDMAToBufferAsm。4 B 保留 intrinsic，动态源的 8/16 B 包
    #         先尝试证明可用 wave 一致的 64 位基址加有界 32 位偏移。证明失败时，通用签名检查整个
    #         wave 的包偏移，六参数 Attention 检查长度对应的字节容量，越界则用原 64 位地址同步复制。
    #   73.2  split32 分支调用 splitFullWaveAsyncDMAToDwords，将完整 wave 的宽包拆成 dword。
    #   73.3  各路径均调用 protectAsyncDMASourceAddresses，保护剩余 DMA 的最终源指针，
    #         避免常量折叠改变 LDS 目的地址。
    #   73.4  hcu128 在地址保护后调用 lowerWideAsyncDMAToHCU，将宽包转换为目标 intrinsic。
    # 依次复用 cleanupLLVMInstructions（late）、canonicalizeLLVMExport、anchorNextKSums。
    (74, "legalizeLLVMTextForLLVM22", "LLVM 文本", "首次 O3 往返解析前和最终写出时",
     "将浮点常量转为 LLVM 22 可解析的精确十六进制表示，保留汇编字符串、符号名和注释。"),
    (75, "default<O3>", "LLVM 导出", "非 CP-SAT，--llvm-opt=3（默认，0 关闭）",
     "校验模块，按 LLVM 22 文本格式往返解析，在链接设备库之前运行标准模块优化流水并再次校验。"),
    (76, "scalarizeVectorGuards", "LLVM 导出", "在可选 O3 之后调用，llvm-opt=0 也会调用",
     "将打包后的向量条件还原成逐元素判断和 any/all 逻辑。"),
    #   76.1  匹配 2..64 个 i1 打包为整数后与全零或全一的相等、不等比较。
    #   76.2  collectGuardComparisons 逐元素追踪整数比较和浮点 ord/uno 判断。全部支持时，
    #         根据目标常量和比较谓词用 and、or 及取反重建条件。
    (77, "localizeLateRegisterOperands", "LLVM 导出", "非 CP-SAT，已标记寄存器优化的 AMDGPU 函数",
     "在最终使用点附近重建向量比较的操作数、DMA 偏移和矩阵读地址。"),
    #   77.1  首次处理时用 LateOperandPlan 重建至少四元素的 i32 向量比较操作数和 DMA 偏移，
    #         最多四条连续 DMA 可共享相同的 SSA 子表达式。
    #   77.2  遍历调用，分别用 separateDMAArithmetic 分隔 DMA 地址计算、localizeMatrixAddress
    #         就近生成矩阵读地址。写入 weft.register_late_operands="2"，后续跳过该函数。
    # 驱动在 76 和 77 之后统一验证模块。
    (78, "optimizeAttentionLoops", "LLVM 导出", "非 CP-SAT，llvm-opt=3、math=approx、启用 lazy-softmax-base 且至少打开一个子选项",
     "AttentionLoopPass 在带 weft.softmax_fragments 属性的 wave64 内层循环中匹配两轮跨 lane 最大值归约，依次尝试已开启的改写。"),
    # AttentionLoop.cpp 的五个子选项默认均关闭。
    #   78.1  interleavePVPacks（--interleave-pv-packs=1）仅用于 fragment 模式。
    #         在 P 打包后半段穿插 V 矩阵读和 PV 更新，保持访存顺序。
    #   78.2  shareAddresses（--selective-address-hoist=1）选择性解除 DMA 和矩阵读的地址锚点，
    #         外提不变线程索引，使公共地址可共享。
    #   78.3  initializeQK（--qk-init-mov64=1）用两次 v_mov_b64 构造四元素 QK 初值，保留可能非零的行基准。
    #   78.4  delayMax（--defer-lane-max=1）在外部只观察行是否为空时先投票，将跨 lane 最大值归约移入重缩放分支。
    #   78.5  buildTree（--local-reduce-tree=3）每行 32 个分数加一个 -inf 初值，按三路树重建两行局部 maxnum。
    # 只有实际改写了模块，才再次校验并复用 default<O3>，日志中记作 attentionLoopO3。
    # 最终打印模块，复用 legalizeLLVMTextForLLVM22 写出 .ll。设备库链接和机器码生成在这条流水之外。
]


# ── 分组消融 ───────────────────────────────────────────────────────────────
# --ablate=GROUP 可重复指定不同组。以下仅列各组实际影响，便于解释消融结果。
#
# block-compute       关闭两次 WeftOpFuse、延迟基准、块级 mask 绕过和 IO 中的零加法绕过。
# block-scheduling    关闭工作组重排、自动和手动流水及 V/K0 计划，尾块和输入外提按无手动流水处理。
# block-layout        关闭 pack-shared-operands，仍执行布局推断并保留显式 swizzle 和搬运约束。
# block-memory        要求 dma-pack=legacy，强制 sync，禁用矩阵读选型、自动与手动流水和 V/K0。
#                     单独消融该组仍可重排工作组。
# fragment-compute    仅关闭 FuseFragmentAccumulator。
# fragment-scheduling 关闭片段延迟求和、重排、循环简化、两种 LDS 预取和两处异步重排。
#                     仍执行规范化、CSE 和按预算保留不变输入。
# thread-compute      关闭倒数复用、ThreadReductions 和回边屏障删除，保留线程 mask 绕过与 RTZ 选型。
# thread-scheduling   关闭展开后重排、普通 GM 预取、LDS/MMA 调度、PV/QK 交错与 softmax 调度，仍可落实片段预取。


# =============================================================================
# Attention 算法和运行时顺序
# =============================================================================
# 以下为无 mask 的静态示例。单个 batch、32 个 head，序列长 4096，D=128，输入 FP16。
# BM=BN=128，QK 与 VO 块宽均为 32。每个 workgroup 负责一个 query tile 和一个 head，
# 共 32×32 个 workgroup。每组 4×1 个 wave，共 256 个线程。以下运算按行广播。
# 每个 K/V 分片为 128×32×2 B = 8 KiB。示例假设布局和生命周期允许两个槽交替使用。


def attention_textbook(Q, K, V):
    """单个 head 的数学定义。"""
    scores = Q @ K.T / sqrt(Q.shape[-1])
    weights = exp(scores - scores.max(axis=1, keepdims=True))
    return (weights / weights.sum(axis=1, keepdims=True)) @ V


def attention_online_softmax(Q, K, V, query_tile):
    """每次只处理一个 KV 块，基准变化时按同一比例缩放旧分母和分子。"""
    q = Q[query_tile] * (log2(e) / sqrt(Q.shape[-1]))
    M, L, O = -inf, 0, 0
    for n in range(0, len(K), 128):
        scores = q @ K[n:n + 128].T
        new_M = maximum(M, scores.max(axis=1, keepdims=True))
        alpha = exp2(M - new_M)
        weights = exp2(scores - new_M)
        L = alpha * L + weights.sum(axis=1, keepdims=True)
        O = alpha * O + to_fp16(weights) @ V[n:n + 128]
        M = new_M
    return to_fp16(O / L)


def final_program_one_block(bx, by):
    """示例使用 Q 常驻、V 双缓冲、跨轮 K0 和延迟求和，按普通基准更新。"""
    q, head = bx, by  # 本例 query=x、head=y，组宽 32，未反转
    Q_reg = load_and_scale_Q_into_registers(q, head)
    slot = (LDS[:8192], LDS[8192:16384])
    M, L_local, O = -inf, 0, zero_output_slices(4)
    k_task = dma_K(0, 0, dst=slot[0])

    for n in range(0, 4096, 128):
        S = 0
        for dk in range(4):
            wait_and_barrier(k_task)
            if dk < 3:
                k_task = dma_K(n, dk + 1, dst=slot[(dk + 1) % 2])
            else:
                v_task = dma_V(n, 0, dst=slot[0])  # K3 使用另一个槽
            S = qk_mmac(Q_reg[dk], read_K(slot[dk % 2]), S)

        new_M = maximum(M, cross_lane_max(local_max4(S)))
        alpha = exp2(M - new_M)
        M = new_M
        for od in range(4):
            wait_and_barrier(v_task)
            if od < 3:
                v_task = dma_V(n, od + 1, dst=slot[(od + 1) % 2])
            elif n + 128 < 4096:
                k_task = dma_K(n + 128, 0, dst=slot[0])
            else:
                k_task = async_task_completed()
            packets = read_V_matrix(slot[od % 2])
            if od == 0:  # P 和分母每轮只生成一次，调度时可逐片穿插到 PV 中
                W = exp2(S - M)
                P = to_fp16(W)
                L_local = alpha * L_local + local_sum(W)
            O[od] = pv_mmac(P, packets, seed=alpha * O[od])
        # 本例已证明下一轮等待和出口 drain 足以替代循环尾 reader barrier。

    wait_and_barrier(k_task)
    L = cross_lane_sum(L_local)
    store(q, head, to_fp16(convert_layout(O) / L))


# =============================================================================
# 关键变换前后对比
# =============================================================================
# 按 PIPELINE 中的名称查找。每个例子只展示与该变换相关的数据依赖。
# 相关回归脚本位于 Weft/src/test/unittest/，可按以下主题查阅。
#   循环与存储    check_pipeline_pass_split.py、check_fragment_scheduling_pipeline.py
#   动态输入      check_dynamic_workgroup_order.py、check_tail_loop_specialization.py、check_attention_kvcache.py
#   LLVM 导出     check_generic_buffer_dma.py、check_vector_bounds_guards.py、check_late_register_operands.py
#   循环后处理    check_late_matrix_addresses.py、check_attention_loop.py


# ── WeftOpFuse · 分块前直接把旧输出作为 GEMM 初值


def block_gemm_fuse_before(A, B, old, alpha):
    partial = gemm(A, B, acc=zero_tile())
    return partial + alpha * old


def block_gemm_fuse_after(A, B, old, alpha):
    return gemm(A, B, acc=alpha * old)


# ── BlockLazySoftmaxBase · 无掩码示例，暂不延迟跨 lane 最大值


def lazy_base_before():
    M, L_local, O = -inf, 0, 0
    for n in tiles:
        S = qk_mmac_tile(n, seed=0)
        peak = cross_lane_max(local_max4(S))
        new_M = maximum(M, peak)                     # 每行独立更新
        alpha = exp2(M - new_M)
        W = exp2(S - new_M)                          # 每个 score 都要减基准
        L_local = alpha * L_local + local_sum(W)
        O = pv_mmac_tile(to_fp16_rne(W), n, seed=alpha * O)
        M = new_M
    return to_fp16_rne(O / cross_lane_sum(L_local))


def lazy_base_after(T=8, use_cvt_pack=False):
    N, L_local, O = 0, 0, 0                          # N=-B，基准初值 B=0
    for iteration, n in enumerate(tiles):
        shifted = qk_mmac_tile(n, seed=N)            # MMAC 直接得到 QK-B
        peak = cross_lane_max(local_max4(shifted))   # 此例每轮都做跨 lane 归约
        if iteration == 0 or wave_any(peak > T):     # ThreadIR 将 weft.wave_any 降为 ballot
            delta = peak if iteration == 0 else maximum(peak, 0)
            shifted = shifted - delta
            alpha = 1 if iteration == 0 else exp2(-delta)
            L_local, O = alpha * L_local, alpha * O
            N = N - delta                           # B 向真实行最大值推进
        # 快路径复用旧基准及 L/O
        W = exp2(shifted)
        P = softmax_cvt_pack_after(W) if use_cvt_pack else to_fp16_rne(W)
        L_local = L_local + local_sum(W)             # 分母继续用 FP32
        O = pv_mmac_tile(P, n, seed=O)
    return to_fp16_rne(O / cross_lane_sum(L_local))


# ── BlockMaskAddBypass · 整块可见时跳过 mask 计算和加法


def block_mask_bypass_before(score_tile):
    mask_tile = causal_mask_tile()                  # 整块 weft.mask
    return score_tile + mask_tile                   # 紧邻的唯一 weft.add 消费者


def block_mask_bypass_after(score_tile):
    # 编译器证明控制条件在整个 workgroup 一致。QK 计算仍在分支外。
    if whole_tile_is_clear():
        return score_tile                          # 不生成本 tile 的 mask/add
    return score_tile + causal_mask_tile()


# ── PeelMaskedLoopTails 和 SpecializeBlockIO · 因果注意力的尾块


def masked_loop_before(q_start, kv_len, state):
    end = min(q_start + BM, kv_len)                 # 当前 causal 模板的循环上界
    for n in range(0, end, BN):
        state = attention_tile_checked(n, state, kv_len)
    return state


def masked_loop_after(q_start, kv_len, state):
    end = max(0, min(q_start + BM, kv_len))
    full_end = (end // BN) * BN
    for n in range(0, full_end, BN):
        # K/V 访存和 score padding 已证明完整。causal mask 仍按需保留。
        state = attention_full_kv_tile(n, state)
    if full_end < end:
        state = attention_tile_checked(full_end, state, kv_len)
    return state


def block_io_before(view, valid_mask):
    return checked_copy(view, valid_mask, other=0.0)


def block_io_after(view, valid_mask):
    if proven_complete_tile(view, valid_mask):
        return unmasked_copy(view)                 # 后续才可提升成 DMA
    return checked_copy(view, valid_mask, other=0.0)


# ── ReorderWorkgroups · query=x、head=y、batch=z，跨 batch 分组


def grouped_workgroup(bx, by, bz, queries, heads, batches, group, reverse=False):
    """queries 为 query 块数，group 为正。末组按实际宽度拆回三个坐标。"""
    linear = bx + queries * (by + heads * bz)
    group_id, within = divmod(linear, group * heads * batches)
    start = group_id * group
    width = min(group, queries - start)
    batch_head, rank = divmod(within, width)
    batch, head = divmod(batch_head, heads)
    q = start + rank
    return (queries - 1 - q if reverse else q), head, batch


# ── PromoteGlobalToSharedAsync · 暴露搬运与首次使用之间的窗口


def promote_async_before():
    for i in range(128):
        LDS[i] = load_global(K, i)          # 线程先从 GM 读取再写入 LDS
    gemm(Q_reg, LDS)


def promote_async_after():
    task = async_copy_gm_to_shm(K, dst=LDS)  # 等待之前可穿插独立计算
    wait_buffer_ready(task)                 # 用之前再等
    gemm(Q_reg, LDS)


# ── HoistInvariantBlockInputs · 保留 Q 的完整块和尾块两条访存路径


def guarded_q_before(kv_tiles):
    for n in kv_tiles:
        q = load_full_or_checked_Q_into_registers()  # 含 full/tail 分支、wait、读取与缩放
        consume_q_and_kv(q, n)


def guarded_q_after(kv_tiles):
    q = load_full_or_checked_Q_into_registers()
    for n in kv_tiles:
        consume_q_and_kv(q, n)


# ── MultiVersionBuffer 和 AutoPipeline · 单个输入的循环槽位与任务队列


def versioned_loop(lower, upper, step, slots):
    # 仅版本化，原 copy 与计算仍在同一轮。
    buffers = allocate_shared_tiles(slots)
    for j, iv in enumerate(range(lower, upper, step)):
        buf = buffers[j % slots]
        copy_tile(iv, buf)
        compute(buf)
        release_readers()


def prefetched_loop(lower, upper, step, buffers, distance):
    # 槽位按从 0 开始的迭代序号轮换，适用于非零下界和非单位步长。
    slots = len(buffers)
    assert 0 < distance < slots <= 64

    def issue(j):
        iv = lower + j * step
        if iv >= upper:
            return async_task_completed()
        return async_copy_tile(iv, buffers[j % slots])

    tasks = [issue(j) for j in range(distance)]
    for j, _ in enumerate(range(lower, upper, step)):
        wait_buffer_ready(tasks.pop(0))
        release_readers()
        tasks.append(issue(j + distance))
        compute(buffers[j % slots])
    for task in tasks:
        wait_buffer_ready(task)  # 短循环和零轮也保留出口等待


# ── PromoteGemmMatrixLoads · 支持矩阵读的 FP16 操作数


def matrix_load_before():
    # 每个 fragment 分别从 LDS 读一次，每次 8 B
    for f in range(8):
        v_low, v_high = ds_read_b64(addr(f)), ds_read_b64(addr(f) + 8)


def matrix_load_after():
    # llvm.hcu.ds.read.m32x16.b16.v4i32 每线程返回 16 B，按 8 个 half 解释
    # 低 4 个 half 给一条 MMAC，高 4 个 half 给另一条 MMAC
    for p in range(8):
        packet = as_half8(ds_read_matrix_m32x16(addr(p)))
        v_low, v_high = packet[:4], packet[4:]


# ── ConvertWeftBaseToFragmentIR · 循环布局和共享地址


def layout_sink_before():
    O_store = 0
    for n in tiles:
        pv_native = pv_mmac(P, V, c=0)
        pv_store = convert_layout(pv_native)  # 每轮跨 lane 重排（ds.bpermute）
        O_store = alpha * O_store + pv_store
    return O_store


def layout_sink_after():
    O_native = 0
    for n in tiles:
        pv_native = pv_mmac(P, V, c=0)
        O_native = alpha * O_native + pv_native  # 循环内全程用 MMAC 原生布局
    return convert_layout(O_native)              # 循环结束才转换一次


def k_address_swizzle(a):
    # 示例组合 --swizzle-k=8:6 和 --shared-copy-constraints=1:8:9:3。
    # 同一字节地址映射同时作用于 DMA 写和 LDS 读。
    a ^= ((a >> 8) & 1) << 6
    a ^= ((a >> 9) & 1) << 3
    return a


# ── 因果比较和结果选择 · 片段转换到 ThreadIR 时落实


def causal_mask_before(score, row, col, diagonal=1):
    masked = row + diagonal <= col                  # 通用 index / 宽整数比较
    mask = -inf if masked else 0.0
    return score + mask


def causal_mask_i32_after(score, row, col, diagonal=1):
    # 编译期已证明 row、col、row+diagonal 在非负 signed-i32 范围内
    masked = i32(row) + i32(diagonal) <= i32(col)
    return score + (-inf if masked else 0.0)         # 保留原 mask 和浮点加法语义


def causal_mask_finite_after(score, row, col, diagonal=1, kv_len=None):
    # 证明坐标范围后可用 i32，否则保留原 index/64-bit 比较。
    masked = row + diagonal <= col
    if kv_len is not None:
        masked = masked or col >= kv_len            # 尾块仍排除 padding key
    return -inf if masked else score                # 直接选结果，省去 score+mask


# ── FuseFragmentAccumulator · 保持从零开始的归约


def fuse_fragment_acc_before(S, Q, K):
    # 先计算这一片 DK 的 QK 结果
    for f in fragments:
        part[f] = 0
        for kk in range(2):
            part[f] = mmac(Q[f, kk], K[f, kk], part[f])
    # 再把结果加到 S 上
    for f in fragments:
        S[f] = S[f] + part[f]


def fuse_fragment_acc_after(S, Q, K):
    # 两个循环合成一个，算完一个 fragment 立刻加，不用保存整块 part
    for f in fragments:
        part = 0
        for kk in range(2):
            part = mmac(Q[f, kk], K[f, kk], part)
        S[f] = S[f] + part


# ── FragmentDeferLaneSum · alpha 在归约组内一致


def defer_sum_before():
    L = 0
    for n in tiles:
        # 每轮每行 2 次 shuffle，每线程 2 行，所以每轮 4 次跨 lane 通信
        L = alpha * L + cross_lane_sum(local_sum(W))
    return L


def defer_sum_after():
    L_local = 0
    for n in tiles:
        L_local = alpha * L_local + local_sum(W)     # 循环内只累加本线程的部分
    return cross_lane_sum(L_local)                   # 循环结束才通信一次


# ── WeftFragIRReorder · 融合后预读一片，假设 N > 0


def frag_reorder_before(acc):
    for i in range(N):
        a[i] = load(i)
    for i in range(N):
        acc = compute(a[i], acc)


def frag_reorder_after(acc):
    # 融合后先发出下一片的 load，再计算当前片
    carried = load(0)
    for i in range(N - 1):
        next_value = load(i + 1)            # load 发出去后，下面的 compute 掩盖它的延迟
        acc = compute(carried, acc)
        carried = next_value
    acc = compute(carried, acc)             # 最后一次，不会越界多读


# ── RetainInvariantFragments · 只读的 Q 片段在寄存器中跨轮复用


def retain_q_before():
    for n in range(0, 4096, 128):
        S = 0
        for dk in range(4):
            task = async_copy(Q[dk], dst=lds_q)  # Q 根本没变，却每轮都重新搬、重新读
            wait_buffer_ready(task)
            q = load_frag(lds_q) * scale
            task_k = async_copy(K[n, dk], dst=lds_k)
            wait_buffer_ready(task_k)
            S = mmac(q, load_frag(lds_k), S)


def retain_q_after():
    # Q 的搬运、读取、缩放全部提到 BN 循环外，结果留在寄存器里
    q_reg = []
    for dk in range(4):
        task = async_copy(Q[dk], dst=lds_q)
        wait_buffer_ready(task)
        q_reg.append(load_frag(lds_q) * scale)
    # 从这里开始 Q 占用的 LDS 可以释放给 K/V
    for n in range(0, 4096, 128):
        S = 0
        for dk in range(4):
            task_k = async_copy(K[n, dk], dst=lds_k)
            wait_buffer_ready(task_k)
            S = mmac(q_reg[dk], load_frag(lds_k), S)


# ── ScheduleAsyncCopies · 推迟等待，保留首次读之前的同步


def schedule_copies_before():
    task = async_copy(K1, dst=b)
    wait_buffer_ready(task)                 # 发射后立即等待
    x = compute_something_unrelated()
    y = use(b)


def schedule_copies_after():
    task = async_copy(K1, dst=b)
    x = compute_something_unrelated()       # 不依赖 b 的计算排到 wait 前面
    wait_buffer_ready(task)                 # 推到第一次真正用 b 之前
    y = use(b)


# ── LowerWeftFragments · 跨轮首 DMA 的边界与任务传递


def next_k_before():
    for n in tiles:
        k_task = dma_K(n, 0, dst=slot0)              # 每轮开头才发起 K0 搬运
        wait_and_barrier(k_task)
        qk_and_pv(n)
        reader_barrier()


def next_k_after():
    k_task = async_task_completed()
    if has_iterations():                            # 原上下界/步长证明，零次循环不读 GM
        reader_barrier()                            # 首轮槽位 handoff
        k_task = dma_K(first_tile(), 0, dst=slot0)
    for n in tiles:
        wait_and_barrier(k_task)                     # 等本轮 K0 就绪
        qk_and_pv_except_last_slice(n)
        wait_and_barrier(v3_task)                    # V3 只读 slot1，slot0 已空
        if next_tile_is_in_original_bounds(n):
            k_task = dma_K(next_tile(n), 0, dst=slot0)
        else:
            k_task = async_task_completed()         # inactive path 仍有合法任务 token
        last_pv_slice(n)                             # 可与下一轮 K0 搬运重叠
        reader_barrier()
    wait_and_barrier(k_task)                         # 显式 exit drain，保护退出后的 LDS 使用


# ── SimplifyBoundedAffine · 由 iv 范围证明除法结果与 iv 无关


def simplify_affine_before(iv, s0, s1):             # iv 在 [0, 32) 内
    return ((iv + s0 * 4096 + s1 * 131072 + 1024) // 4096) % 32


def simplify_affine_after(iv, s0, s1):
    # 0 <= iv + 1024 < 4096，且 131072 = 32 * 4096，取模后只剩 s0 % 32。
    return s0 % 32


# ── CanonicalizeThreadLDSAddresses · 在公共基址上表示相邻读取


def lds_gep_before(lane):
    # 每个 load 单独算地址，相邻关系尚未显式表示
    a = load_b64(complicated_address_1(lane))
    b = load_b64(complicated_address_2(lane))
    return a, b


def lds_gep_after(lane):
    base = common_base(lane)
    a = load_b64(base + 0)                           # 差值是常量，且标注了对齐
    b = load_b64(base + 8)                           # 后端可合并成一条 ds_read2_b64
    return a, b


# ── ApproximateThreadMath · 复用同一分母的 FP32 倒数


def approx_math_before(a, b, c, d, L):
    return a / L, b / L, c / L, d / L


def approx_math_after(a, b, c, d, L):
    inverse = 1.0 / L
    return a * inverse, b * inverse, c * inverse, d * inverse


# ── ThreadMaskAddBypass · 对已展开的线程值绕过零加法


def mask_bypass_before(S):
    mask = 0 if fully_visible else causal_mask()
    return S + mask                                  # clear 分支仍有 S+0


def mask_bypass_after(S):
    return S if fully_visible else S + causal_mask()


# ── ThreadReductions · 将 32 个输入的串行加法拆为四条链


def local_sum_before(x):                             # x 是本线程的 32 个值
    total = x[0]
    for i in range(1, 32):
        total = total + x[i]                         # 每次加法都要等上一次的结果
    return total                                     # 31 次加法，依赖深度 31


def local_sum_after(x):
    a, b, c, d = x[0], x[1], x[2], x[3]              # 4 条链互不依赖，可以连续发射
    for i in range(4, 32, 4):
        a, b, c, d = a + x[i], b + x[i + 1], c + x[i + 2], d + x[i + 3]
    return (a + b) + (c + d)                         # 仍是 31 次加法，依赖深度 9


# ── ThreadPrefetchGlobalPackets · 普通 GM 读与独立计算重叠


def global_packets_before(x, ptr):
    w = exp2(x)
    packet0 = load_global_half4(ptr, offset=0)
    packet1 = load_global_half4(ptr, offset=4)
    return consume(w, packet0, packet1)


def global_packets_after(x, ptr):
    packet0 = load_global_half4(ptr, offset=0)
    packet1 = load_global_half4(ptr, offset=4)
    w = exp2(x)                                     # packet 在路上时先做独立计算
    return consume(w, packet0, packet1)


# ── ThreadPrefetchPairedLDS · 物理配对并固定片段层的预取窗口


def paired_prefetch_before():
    unrelated_mmac_1()
    unrelated_mmac_2()
    b0 = load_b64(base + 0)                          # 紧贴着消费者才读
    b1 = load_b64(base + 8)
    mmac(a, b0, c)                                   # 紧邻读取，可能等待数据
    mmac(a2, b1, c2)


def paired_prefetch_after():
    b0 = load_b64(base + 0)                          # PrefetchFragmentLDS 提前逻辑读取
    b1 = load_b64(base + 8)                          # ThreadIR 在合法窗口配对，供后端选择 ds_read2_b64
    sched_barrier(0x404)                             # 片段预取锚点同时限制 MATRIX、访存和 VALU
    unrelated_mmac_1()                               # load 在路上时 MMAC 照常执行
    sched_barrier(0x404)
    unrelated_mmac_2()
    mmac(a, b0, c)
    mmac(a2, b1, c2)


# ── ThreadInterleaveMMAChains · PV 四链和 QK 两链分别举例


def pv_interleave_before(a, b, c, d):
    # 一条链做完再做下一条。同链相邻 MMAC 有累加器依赖，下一条要等上一条的 C
    for kn in range(8):
        a = mmac(Pa[kn], V[kn], a)
    for kn in range(8):
        b = mmac(Pb[kn], V[kn], b)
    for kn in range(8):
        c = mmac(Pc[kn], V[kn], c)
    for kn in range(8):
        d = mmac(Pd[kn], V[kn], d)
    return a, b, c, d


def pv_interleave_after(a, b, c, d):
    # 相邻 4 条 MMAC 来自不同的链，互不依赖
    for kn in range(8):
        a = mmac(Pa[kn], V[kn], a)
        b = mmac(Pb[kn], V[kn], b)
        c = mmac(Pc[kn], V[kn], c)
        d = mmac(Pd[kn], V[kn], d)
    return a, b, c, d


def qk_interleave_before(a, b):
    # 从 SSA 累加关系识别两条等深链。
    packets = []
    for k in range(8):
        packet = load_lds_K(k)
        packets.append(packet)                      # 表示已加载的 SSA 值供第二条链共享
        a = mmac(Qa[k], packet, a)
    for k in range(8):
        b = mmac(Qb[k], packets[k], b)
    return a, b


def qk_interleave_after(a, b):
    # 预读要求整个窗口安全且预算足够。两条链复用同一 packet。
    packets = [load_lds_K(k) for k in range(8)]
    for k in range(8):
        a = mmac(Qa[k], packets[k], a)
        b = mmac(Qb[k], packets[k], b)
        sched_barrier(0x406)                        # guard-group=2 时每两条 MMAC 后插入一次
    return a, b


# ── ThreadScheduleSoftmaxFragments · pv 模式按消费顺序计算 P


def softmax_fragments_before():
    # 先把所有 P 和分母一次算完，这段全是 ALU，然后才开始 PV
    for f in all_fragments:
        w = exp2(S[f] - M)
        update_denominator(w)
        P[f] = to_fp16(w)
    for f in all_fragments:
        mmac(P[f], V[f], c)


def softmax_fragments_after():
    # 第一次使用时计算 P，后续 V 分片直接复用
    for f in all_fragments:
        w = exp2(S[f] - M)
        update_denominator_if_inputs_ready(w)
        P[f] = to_fp16(w)
        mmac(P[f], V[f], c)


# ── ThreadElideBackedgeBarrier · 出口仍须等待最后的任务


def elide_barrier_before():
    k_task = issue_first_k()
    for n in tiles:
        wait_and_barrier(k_task)                     # 入口等待及发布屏障
        k_task = qk_and_pv_with_next_k(n)             # 已证明下一轮 DMA 可安全复用该槽
        reader_barrier()                             # 尾部读者屏障，此后本轮无 LDS 访问
    wait_and_barrier(k_task)                         # 匹配循环结果的 exit drain


def elide_barrier_after():
    k_task = issue_first_k()
    for n in tiles:
        wait_and_barrier(k_task)                     # 下一轮开头这个 barrier 已能保证同样的顺序
        k_task = qk_and_pv_with_next_k(n)
    wait_and_barrier(k_task)                         # 最后一轮/零轮退出的保护仍保留


# ── HoistWaveInvariants · 循环中复用不变的 wave 级索引


def hoist_wave_before():
    for n in tiles:
        for dma in dmas_in_this_iteration:
            base = readfirstlane(lds_address)        # 每次 DMA 都读一遍，值其实不变
            issue_dma(m0=base)
        lane = mbcnt()                               # 每轮重算 lane 号
        index = lane ^ 16                            # 每轮重算 bpermute 索引
        x = bpermute(index, value)


def hoist_wave_after():
    base = readfirstlane(lds_address)                # 提到入口，相同的合并为一个
    lane = mbcnt()
    index = lane ^ 16
    for n in tiles:
        for dma in dmas_in_this_iteration:
            issue_dma(m0=base)                       # lowering 时直接复用（reuseLeaderRead）
        x = bpermute(index, value)


# ── ThreadSoftmaxCvtPack · 改变 P 的舍入方式，保留 FP32 分母


def softmax_cvt_pack_before(w):                      # 一个 fragment，4 个 FP32 exp2 结果
    h = [to_fp16_rne(w[i]) for i in range(4)]         # 最近偶数舍入，各自转换
    return as_half4(pack_half2(h[0], h[1]), pack_half2(h[2], h[3]))


def softmax_cvt_pack_after(w):
    # ThreadIR 使用 weft.convert_pack %w {rounding = "rtz"} : vector<4xf32> -> vector<4xf16>
    return weft_convert_pack(w, rounding="rtz")


def softmax_cvt_pack_rocm_lowering(w):
    w = register_identity(w)                       # FP32 输入生命周期锚点，空的 tied-register asm
    lo = v_cvt_pkrtz_f16_f32(w[0], w[1])            # 向零舍入，一条指令转换并打包两个值
    hi = v_cvt_pkrtz_f16_f32(w[2], w[3])
    return register_identity(as_half4(lo, hi))      # FP16 输出锚点，每对前一个元素占低 16 位


# ── SynchronizationCleanup · 合并局部同步，再按依赖裁剪


def coalesce_sync_before():
    wait_all()
    barrier()
    pure_index_work()
    wait_all()
    barrier()


def coalesce_sync_after():
    wait_all()
    barrier()
    pure_index_work()


def barrier_dependency_before():
    a = read_shared(buffer_a)
    barrier()
    b = read_shared(buffer_b)                        # 两侧都只有读，不需要写的可见性
    return register_compute(a, b)


def barrier_dependency_after():
    a = read_shared(buffer_a)
    b = read_shared(buffer_b)
    return register_compute(a, b)


# ── lowerAsyncDMA · 通用动态 buffer 的 asm128 导出


def dynamic_dma_after(allocation_base, offset, packet_bytes):
    # 前提是 BlockIR 已经证明逻辑访存合法。这里只检查硬件描述符能否覆盖当前包。
    proof = prove_uniform_base_and_bounded_lane_offset(allocation_base, offset, packet_bytes)
    if proof is not None:
        base64, displacement32, capacity = proof
        descriptor = buffer_descriptor(base64, capacity)
        issue_buffer_dma(descriptor, displacement32, packet_bytes)
    elif wave_all(0 <= offset <= UINT32_MAX - packet_bytes):
        descriptor = buffer_descriptor(allocation_base, UINT32_MAX)
        issue_buffer_dma(descriptor, u32(offset), packet_bytes)
    else:
        synchronous_global_to_lds(allocation_base + offset, packet_bytes)


# ── optimizeAttentionLoops · defer-lane-max 的投票顺序


def rebase_before(local_peak, empty, first, threshold):
    peak = cross_lane_max(local_peak)
    if first or wave_any((peak > threshold) | (empty & (peak != -inf))):
        rebase(peak)


def rebase_after(local_peak, empty, first, threshold):
    # 同一行的四个 lane 共享空行标记。只要有一个 lane 超过阈值或首次可见，
    # 整个 wave 就进入慢路径。在快路径上省掉两轮 XOR shuffle。
    vote = wave_any((local_peak > threshold) | (empty & (local_peak != -inf)))
    if first or vote:
        rebase(cross_lane_max(local_peak))
