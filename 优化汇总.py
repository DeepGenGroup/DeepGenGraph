# =============================================================================
# Attention 优化手段说明（2026-12-09 更新，含 Pass Pattern 与 Pipeline 边界）
# =============================================================================
#
# 这是用 Python 语法写的“说明书”，不是可执行的 kernel。
#
# 怎么读：
#   第 1 部分  术语：先把 wave / lane / tile / fragment / LDS / DMA 对齐
#   第 2 部分  算法本身：不含任何优化，先弄懂要算什么
#   第 3 部分  优化后的完整程序：优化都叠上以后长什么样
#   第 4 部分  优化步骤总表：实际顺序、Pattern、通用性、开关和迁移关系
#   第 5 部分  Pass 前后对比：就地列出匹配条件、通用性边界和源码入口
#   第 6 部分  近期验证记录：区分结构检查、CPU 模型与 GPU 实测
#
# 说明用配置（沿用 Frisk/generated_ir/wave_invariant_noncausal/command.sh）：
#   输入 (B,H,S,D) = (1, 32, 4096, 128)，FP16，无 mask。
#   BM = BN = 128，D = 128，BK = 32；256 线程，每个 workgroup 4 个 wave。
#
# 本次以 Frisk/ 当前工作区源码为准（2026-12-09），不再用旧目录的驱动推断流程。
# 主程序：Frisk/src/main.cpp::readDeepgenGraphIRAndConvertToFriskPipeline；
# 构建目标：FriskExe，默认构建产物为 Frisk/build/src/FriskExe。
# Fragment 子流水：Frisk/src/Pipeline/FragmentScheduling.cpp；
# MLIR 后端：Frisk/src/Conversion/ConvertToLLVM/LowerPipe.cpp。
# 下文未写 Frisk/ 前缀的 src/、include/ 路径均相对 Frisk/；
# 简写 FriskToBase/、ConvertToLLVM/ 指 src/Conversion/ 下的同名目录。
# 旧优化实验主要位于 Frisk/generated_ir/；动态回归位于根目录 generated_ir/dynshape_regression/。
# 旧 command.sh 可能仍记录当时的路径/程序名。
# 历史计时来自 测试数据分析/1104.md、pmc_test.log 和对应实验目录。
# “单步”= 上一版耗时 / 这一版耗时；组合收益不能拆成当前单个 Pass 的收益。
# 第 6 部分保留 MyTest 等历史名称，不表示当前主程序仍叫 MyTest。
#
# Pattern 阅读约定：
#   “Pattern”包括手写 matcher、数据流/别名分析、属性契约和转换规则，不只指 OpRewritePattern。
#   表中开关表示驱动会调用；不代表输入一定命中。证明失败通常保留输入，非法契约可能报错。
#   “通用性/边界”是按当前实现范围作的判断，不是所有变体都已实测；源码路径相对 Frisk/。
#   第 4 部分覆盖每个表项，第 5 部分在功能说明旁给出更便于查代码的定位。
#   以下默认没有 --ablate；八类消融的实际作用见 4I，不能简单按所在 IR 层理解。
#
# 当前职责与实际调用：
#   新 GraphIR：90 LowerFriskGraph 直接生成 BlockIR；legacy GraphIR 才走 42~50。
#   ABI：secondLowering 优先 91 materializeSignatureABI，再走 89 的 legacy 动态兼容检查。
#   BlockIR：34 BlockLazySoftmaxBase → 83 BlockMaskAddBypass，之后才布局/线程化。
#   之后按条件执行 86 PeelMaskedLoopTails → 87 SpecializeBlockIO，先分离完整块与尾块。
#   流水：85 PreparePipeline → 88 HoistInvariantBlockInputs → 84 MultiVersionBuffer
#         → 51 AutoPipeline；88 提前保留带访存保护的 Q，15 消费契约并物理落实。
#   2 工作组重排：启用 retention、非 CP-SAT 且 pipeline=0 时延至 17 后，保留前段范围证明。
#   Fragment：80 统一调用 22 → 8 → 清理 → 9 → 10 → 29/31 → 11；按选项执行。
#   Thread：20 ThreadMaskAddBypass 仍由 main.cpp 显式调用，不是已删除的旧入口；
#           在静态向量/SSA 暴露后补处理，83 与 20 的启用条件不同，详见第 83/20 项。
#   34 的旧 ThreadIR 入口仅兼容，不在 FriskExe 后段重跑；35 转换打包仍在 ThreadIR。
#   38/39 合为一次 SynchronizationCleanup；CP-SAT 只合并同步，不做依赖裁剪。
#   26/29/30/41 用 frisk.sched_barrier 固定调度边界，79 最终降为调度 intrinsic。
#   MMA/转换锚点属性由 LLVM translation 补齐；25 的 early/late 仅做通用 LLVM 清理。
#   71 普通 GM packet 预取在 ThreadIR；旧 --frag-prefetch / --frag-prefetch-words 已删除。
#   动态长度：91 根据每个参数的 shape/strides 重建 ABI；89 保留六参数兼容路径；75 的 DMA 证明独立。
#   6/13 的 finite mask 融合不再依赖 i32 缩窄成功；动态 KV padding 必须单独保留/证明消除。
# 本次是说明文件与源码的对齐；第 6 部分已有实验不代表本次重新运行的 GPU 结果。
# 第 2/3 部分仍是静态、无尾块的阅读示例；动态长度/ABI 与受保护尾块见第 86~89/91/75 项。
# 原优化编号 2~41 保留；新增流程编号从 42 起，编号不是执行序号。
# 同编号重复出现表示多次调用或多个内部阶段；标为“内部”的行不额外运行一个 Pass。
# 26/41 已合为通用 MMA 链交错；29/31 已合为通用 LDS 配对预取。
# 表中编号保留，分别描述通用 Pass 的不同来源/窗口配置；旧命令行参数作为兼容映射。
# 表中 32 / 4 / 8 / rtz 等是说明用调优值；各开关默认值在第 4 部分另列。
#
# 证据程度：第 5 部分的 before / after 是对 IR 改动的概括，来自 Pass 说明和源码；
# “为什么快”里写“推断”的部分，没有经过单变量实验证实。
# 第 23 项的历史性能解释仍来自 1014.md；本次补核对当前实现的匹配入口，不追认历史单项收益。


# =============================================================================
# 第 1 部分：术语
# =============================================================================
#
# block（workgroup）  一次处理一个 query tile + 一个 head。4096/128 = 32 个 query tile，
#                     32 个 head，所以共 32*32 = 1024 个 block。
#                     硬件编号是 bx、by（各 0~31），线性编号 linear = bx + 32 * by。
#                     编号如何对应到 (query tile, head)，由第 2 项 ReorderWorkgroups 决定。
# wave                一个 block 有 4 个 wave，每个 wave 64 个 lane。
# lane（线程）        4*64 = 256 个线程。
#
# tile                一块矩阵。Q tile = 128行 x 128列（BM x D）。
# QK tile / VO tile   归约轴与输出轴独立选择；本配置各为 32。tensor IR 不分 D，
#                     block 层才生成 QK 的 4 轮归约和 PV 的 4 个输出分片。
#                     QK 的分片叫 DK（K 的 D 轴）；PV 的分片叫 OD（输出 D 轴）。
# fragment            一个 tile 中，某个线程在寄存器里持有的一小块。
#                     本例 S 每线程持有 2行 x 8个 1x4 的 FP32 fragment。
#
# GM（global）        显存，慢。
# LDS（shared memory）workgroup 内共享的高速内存，本示例占用 16 KiB（不是硬件容量上限）。
#                     数据从 GM 搬到 LDS，再读进寄存器。
# DMA                 一条异步指令：把 GM 的数据直接写进 LDS。发出去后可以继续计算。
#                     这里是 buffer_load_dwordx4 / dwordx2 ... lds。
#
# MMAC                矩阵乘加指令 v_mmac_f32_16x16x16_f16：C = C + A @ B。
#                     一条指令由整个 wave 协作完成 16x16x16 的计算。
#                     每个 lane 提供 4 个 half 的 A、4 个 half 的 B、4 个 float 的 C。
#
# wait                s_waitcnt vmcnt(0)：等本 wave 发出的 DMA 全部完成。
# barrier             s_barrier：全部 wave 到齐才继续。
#                     数据搬运完成后要 barrier，才能让别的 wave 安全地读。
#                     某块 LDS 要被覆盖前也要 barrier，确保旧数据的读者都读完了。
# sched_barrier(mask) 只是告诉编译器调度器别跨过这里，不是真 barrier，运行时没有代价。
#                     mask 的置位表示“允许这类指令跨过”，各 Pass 按保护目的取值，见 4H。
#
# 性能的三类损失（后面所有优化都是在减少其中一种）：
#   1. 等数据：MMAC 要用的数据还在路上（GM → LDS 的 DMA，或 LDS → 寄存器的 load）。
#   2. 等同步：wave 之间互相等（barrier）。
#   3. 空转：指令之间有依赖，下一条要等上一条的结果。


# =============================================================================
# 第 2 部分：算法本身（不含任何优化）
# =============================================================================

def attention_textbook(Q, K, V):
    """要算的东西，一共 4 行。"""
    S = Q @ K.T / sqrt(D)                  # 每个 query 对每个 key 的分数
    W = exp(S - S.max(axis=1, keepdims=True))   # 减最大值防止溢出
    P = W / W.sum(axis=1, keepdims=True)   # softmax
    return P @ V


def attention_online_softmax(Q, K, V, query_tile):
    """safe online softmax：key 一块一块（每块 BN 个）处理，不用一次拿到全部 S。

    难点：减的最大值 M 会随着看到新 key 而变大，之前累积的 L、O 是按旧 M 算的，
    所以 M 变大时要乘 alpha 把旧值换算到新基准。
    """
    M = -inf     # 到目前为止每行的最大分数
    L = 0        # 分母：sum(exp(S - M))
    O = 0        # 分子：sum(exp(S - M) @ V)
    for n in range(0, 4096, BN):                  # 每一轮是 1 个 key tile，共 32 轮
        S = Q[query_tile] @ K[n:n + BN].T          # 这一轮的分数（实际 Q 已预乘 log2(e)/sqrt(D)）
        new_M = max(M, S.max(axis=1))
        alpha = exp2(M - new_M)                    # 把旧基准换算到新基准的系数
        W = exp2(S - new_M)                        # FP32，用来算分母
        P = to_fp16(W)                             # FP16，MMAC 的 A 操作数
        L = alpha * L + W.sum(axis=1)
        O = alpha * O + P @ V[n:n + BN]
        M = new_M
    return to_fp16(O / L)


# =============================================================================
# 第 3 部分：当前调度主线的完整程序（未开启第 34/35/41 项）
# =============================================================================
# 方括号是优化名，对应第 5 部分的同名步骤。这里关注“一个 block 的执行顺序”。
# PreparePipeline 先暴露标记内循环；MultiVersionBuffer 声明 V/K0 存储槽，
# AutoPipeline 仅规划 stage / 发射锚点与依赖；LDS/DMA 布局在
# block → fragment 时联合选择。LowerFriskFragments 内的 SharedMemoryPlan.execution
# 校验并落实物理槽位、发射顺序及早期跨 bn K0 计划；LLVM 发射已定方案。
# 下面写的是本配置规划成功的结果；不能把两个固定 8 KiB 槽当作所有输入的默认布局。
# 开启第 34/35 项后的 softmax 算法见 lazy_base_after：先在 BlockIR 改写 QK 初值
# 和 softmax 状态更新，再由后续 Pass 安排 DMA/LDS 与寄存器调度；实际次序需以生成 IR 为准。
# 第 35 项还可把 P 转换换成 softmax_cvt_pack_after。

def final_program_one_block(bx, by):
    q, head = bx, by                        # [工作组分组] group=32 时恰好就是这样

    # ---- 循环外：Q 只准备一次 --------------------------------------------
    Q_reg = load_and_scale_Q_into_registers()   # [Q 保留] 4 个 DK 分片，每线程 32 words
    slot0, slot1 = LDS[0:8192], LDS[8192:16384]  # [LDS 复用] 全程只用这两块，共 16 KiB
    slot = (slot0, slot1)
    M, L_local, O = -inf, 0, 0

    k_task = dma_K(n=0, dk=0, dst=slot0)

    for n in range(0, 4096, 128):            # 32 轮，每轮一个 key tile
        # ---- QK：4 个 DK 分片，K 轮流放 slot0 / slot1 ----------------------
        # K分片大小=DK*BN=32*128*f16 = 8KiB
        # V分片大小=BN*OD=128*32*f16 = 8KiB
        # Q 总体大小= BM*D = 128*128*f16, 每个线程=128*128/(4*64)=64*f16
        S = 0
        for dk_index in range(4):
            wait_and_barrier(k_task)         # 这一片 K 到了
            if dk_index < 3:
                k_task = dma_K(n, dk_index + 1, dst=slot[(dk_index + 1) % 2])
            else:
                v_task = dma_V(n, od=0, dst=slot0)  # K3 在 slot1，slot0 已空，提前搬 V0
            # 每片 32 条 MMAC；K 读对提前发射 [K 读对预取] [尾部读对预取]
            S = qk_mmac(Q_reg[dk_index], read_K(slot[dk_index % 2]), S)

        # ---- softmax 需要的 max：每轮都要跨 lane 通信 -----------------------
        new_M = max(M, cross_lane_max(local_max4(S)))   # [局部四链归约]
        alpha = exp2(M - new_M)
        M = new_M

        # ---- PV：4 个 OD 分片，V 轮流放 slot0 / slot1 [V 双缓冲] -----------
        for od_index in range(4):
            wait_and_barrier(v_task)
            if od_index < 3:
                v_task = dma_V(n, od_index + 1, dst=slot[(od_index + 1) % 2])
            elif n + 128 < 4096:
                k_task = dma_K(n + 128, 0, dst=slot0)  # [跨 BN K0] 下一轮的 K0 现在就发
            packets = read_V_matrix(slot[od_index % 2])
            # 第一片 PV 的同时才生成 P 和分母更新 [softmax 交错]
            # 以下按逻辑依赖写出一次更新；第 30 项会将片段计算与 PV 交错。
            if od_index == 0:
                W = exp2(S - M)
                P = to_fp16(W)
                L_local = alpha * L_local + local_sum(W)
            # 4 条累加链交错执行 [PV 四链交错]；alpha*O 直接作为 C 初值 [MMAC 融合]
            O[od_index] = pv_mmac(P, packets, seed=alpha * O[od_index])

        # [elide barrier] 规划证明下一轮 publication / 退出 drain 足够时删除 reader barrier

    # ---- 循环外：只做一次的收尾 ------------------------------------------
    drain_async_and_barrier()                 # [跨轮预取] 等待退出任务，保护后续 LDS 使用
    L = cross_lane_sum(L_local)              # [延迟 lane sum]
    O_store = convert_layout(O)              # [布局转换移出循环]
    store(to_fp16(O_store / L))


# =============================================================================
# 第 4 部分：Frisk 完整流程总表（执行顺序、可选分支和 Pass 内部阶段）
# =============================================================================
# 入口见 src/main.cpp；fragment 子流水见 src/Pipeline/FragmentScheduling.cpp；
# 第 6 项内的顺序见 FriskBaseToTheadlevelIR.cpp；secondLowering 见 LowerPipe.cpp。
# 字段：稳定编号, 当前 Pass / 内部步骤, 阶段 / 所属 Pass, 调优取值, 历史收益 / 说明。
# 范围：FriskExe 中从进入 Frisk 前的准备，到 LLVM 导出的全部 Frisk 相关环节。
# 表中既有优化 Pass，也有转换、分析、驱动函数；它们不全是“让代码更快”的优化。
# 标为“内部”的行展开上一层 Pass 的工作；通用清理按阶段合并列出，避免淹没主线。
# 同一行中的多个编号表示这些步骤由同一次 Pass 调用处理。
# 默认介绍非 CP-SAT 路径；“可选”只在相应开关/标注存在时生效，不是全部串行叠加。
# 第 6 项下的 52/55/14/28/37 和第 15 项下的 78/11/27/32 都是内部阶段。
# 第 27/32 项先经第 85 项展开准备，第 84 项声明存储，第 51 项声明发射与依赖；
# 第 15 项内部消费两份契约，做物理校验与落实。85/84/51 都有独立 Pass 入口。
# 第 52 项在第 5、6 项中分别调用；第 57 项分别观察 fragment 和 thread。
# 第 83 项是 BlockIR 的整 tile mask bypass，第 20 项是当前仍被调用的 ThreadIR 补处理。
# 两者共用 --mask-add-bypass=approx，FriskExe 要求同时使用 --math=approx；
# 83 还要求 uniform-masks=1 且（fuse-mask-add=1 或 causal-mask=finite），20 无这两个额外门槛。
# 两处驱动调用都没有 !cpsat.enabled() 条件；能否改写还取决于各 Pass 的匹配和保护检查。
# 白话主线：整理输入 → 分块 → 分配线程任务和数据布局 → 安排流水 → 展开线程代码 → 导出。
# 注意：block 级流水可先安排“整块数据”的搬运；精确的线程布局随后才确定。

PIPELINE = [
    # ---- 进入 Frisk：把前端表达整理成统一的 block tile 操作 ----------------
    # graph_ir 分两支：无 legacy deepgengraph.kernel 时先 CSE→90；旧 kernel 才走 42~50。
    # 两类 graph 混用报错；frisk.block_ir 跳过两支。--emit=block-ir 在公共入口、36/40 之前返回。
    # Pattern[90]：func 内已支持的 friskgraph tile/算术/matmul/online_softmax/IO 及受支持的循环分支容器。
    # 通用性/边界：新前端转换：无硬编码 kernel 名；未知 tile consumer、masked shared IO 或不合法结果报错，克隆校验后提交。
    # 匹配源码：src/Conversion/FriskGraphLowering/FriskGraphLowering.cpp::GraphLowering。
    (90, "LowerFriskGraph",                  "新 GraphIR → block", "graph_ir 且无 legacy kernel；先 CSE",
     "按 tile SSA 降为 BlockIR，展开 online_softmax，保留 NaN 传播语义与 launch/签名契约"),
    # Pattern[42]：legacy deepgengraph.kernel 内的 device 函数/调用、输出 buffer 和可整理的指针表达。
    # 通用性/边界：前端专用转换：依赖旧 dialect 的约定；新版 friskgraph 不经过此步。
    # 匹配源码：src/Dialect/Frisk/Transforms/DeepgengraphSimplify.cpp。
    (42, "DeepgenGraphSimplify",              "Frisk 前准备", "默认，Frisk 转换层版本",      "内联 device kernel，整理输出参数和指针"),
    # Pattern[43]：legacy kernel 参数及前端维度 permutation 元数据。
    # 通用性/边界：元数据分析：记录布局排列供后续转换使用，不自动推断任意用户 ABI。
    # 匹配源码：src/Dialect/Frisk/Transforms/DeepgengraphSimplify.cpp。
    (43, "AddKernelargPermuteInfo",           "Frisk 前准备", "默认",                      "记录参数的维度排列，避免把转置读错"),
    # Pattern[44]：legacy kernel 内可表示为 affine 边界/步长的 scf.for。
    # 通用性/边界：循环转换：只转换支持的结构并传递标记；不是对任意动态控制流的等价化简。
    # 匹配源码：src/Dialect/Frisk/Transforms/DeepgengraphToFrisk.cpp。
    (44, "ConvertScfForOp",                  "Frisk 前准备", "默认，转换可处理的循环",      "把循环写成更便于分析下标的 affine 形式"),
    # Pattern[45]：legacy kernel 中参数、分配、copy 与计算之间的存储使用关系。
    # 通用性/边界：分析/标注：依赖旧前端内存表达，区分 GM/LDS/register，不独立安排流水。
    # 匹配源码：src/Dialect/Frisk/Transforms/DgMemspaceAnalyze.cpp。
    (45, "MemspaceAnalyze",                  "Frisk 前准备", "默认，分析/标注",            "分清数据放显存、共享内存还是寄存器"),
    # Pattern[46]：deepgengraph.kernel 的函数参数、launch/parallel 外壳和已知属性。
    # 通用性/边界：dialect 转换：不匹配算术优化图，目标是合法 Frisk kernel 结构。
    # 匹配源码：src/Dialect/Frisk/Transforms/DeepgengraphToFrisk.cpp。
    (46, "ConvertKernelOpToFrisk",           "Frisk kernel", "默认",                      "转换 kernel 外壳、参数与并行结构"),
    # Pattern[47]：legacy kernel 内已支持的 mem/copy/gemm/reduce/block 等 op 及相应类型。
    # 通用性/边界：dialect 转换：逐 op 分派；未支持的 op 不能推定会自动保留业务语义。
    # 匹配源码：src/Dialect/Frisk/Transforms/DeepgengraphToFrisk.cpp。
    (47, "ConvertMemAndCalcOp",              "Frisk kernel", "默认",                      "转换内部 copy/gemm/reduce/block 等操作"),
    # Pattern[48]：builtin.unrealized_conversion_cast 的可对消链/类型桥接。
    # 通用性/边界：标准转换清理：只能消除合法可协调的 cast，不能修复任意不匹配类型。
    # 匹配源码：src/main.cpp；src/Conversion/ConvertToLLVM/LowerPipe.cpp。
    (48, "ReconcileUnrealizedCasts",         "通用清理", "转换后；导出末尾还会重跑",        "清掉转换过程中临时搭建的类型桥梁"),
    # Pattern[49]：legacy Frisk kernel 中有可衔接 producer/consumer 数据流的 block。
    # 通用性/边界：block 融合模式：基于 block 输入输出约定；与第 36 项 GEMM+add 算术融合不同。
    # 匹配源码：src/Dialect/Frisk/Transforms/FriskCanonicalize.cpp。
    (49, "FriskFuseBlockOps",                "Frisk kernel", "默认",                      "按数据流合并相连 block，减少中间搬运"),
    # Pattern[50]：frisk.kernel/parallel/block 外壳和支持的 block op。
    # 通用性/边界：结构转换：生成 func/显式循环；新版 GraphIR 直接生成这一层，不重复运行。
    # 匹配源码：src/Conversion/FriskToBase/FriskToBasePass.cpp。
    (50, "ConvertFriskToBase",               "转 block", "默认",                          "展开 kernel/parallel/block 等外壳，形成 func 和显式循环"),
    # 至此已全部接入 frisk
    # ---- tensor / block IR：算法结构 -------------------------------------
    # 仅 legacy 分支：DeepgenGraphSimplify / AddKernelargPermuteInfo 各运行一次，随后运行 ConvertScfForOp、
    # MemspaceAnalyze，再接 ConvertKernelOpToFrisk → ConvertMemAndCalcOp
    # → ReconcileUnrealizedCasts → FriskFuseBlockOps → ConvertFriskToBase。
    # Pattern[36]：同块、单用户、零累加器的 GEMM 后接同形状浮点 tile add；另一操作数可作 seed，间隔无写/同步/region。
    # 通用性/边界：局部模式：需 allow-reassociation 且未 tiled/显式 scheduled；不要求 seed 一定是 alpha*O。
    # 匹配源码：src/Dialect/Frisk/Transforms/FriskOpFuse.cpp::FuseGemmAdd。
    (36, "FriskOpFuse（分块前）",            "block",    "allow-reassociation=(math!=strict)", "先融合完整 PV 的 alpha*O 初值"),
    # Pattern[40]：thread_num kernel 中恰好两个不转置 GEMM，共处一个 affine key 循环；静态 rank-2 FP16 Q/V 和可切片 producer 图。
    # 通用性/边界：Attention 结构专用：tile 为 16 的正倍数且整除 D；改变 QK 归约需 reassociation，无既有 schedule，失败可能报错。
    # 匹配源码：src/Conversion/FriskToBase/TileAttention.cpp::runOnOperation / tileQK / tileOutput。
    (40, "TileAttention",                    "block",    "QK=32，VO=32；math!=strict 可切 QK；frisk.qk_simplify_loop=false 可去标记",
     "真实切加载/分配；新 QK 归约循环默认带 frisk.simplify_loop + frisk.loopUnrollFull，供第 85/9/15 项展开；无 GPU 单项计时"),
    # --pipeline=1 在此标注手动 stage/order，第 5 项后才运行 PipelineSchedule。
    # Pattern[36]：同块、单用户、零累加器的 GEMM 后接同形状浮点 tile add；另一操作数可作 seed，间隔无写/同步/region。
    # 通用性/边界：局部模式：需 allow-reassociation 且未 tiled/显式 scheduled；不要求 seed 一定是 alpha*O。
    # 匹配源码：src/Dialect/Frisk/Transforms/FriskOpFuse.cpp::FuseGemmAdd。
    (36, "FriskOpFuse（分块后）",            "block",    "同上",                          "补充分块暴露的融合机会"),
    # Pattern[34]：带 online_softmax=exp2-v1 / softmax_role=running_max 的 max，完整匹配零种子 QK、row max、exp2、L/O 重缩放与最终 O/L。
    # 通用性/边界：算法模式：函数顶层 affine key 循环、M=-inf/L=O=0、状态不逃逸、wave64 且一行不跨 wave；不是通用 exp2/max 优化。
    # 匹配源码：src/Conversion/FriskToBase/BlockLazySoftmaxBase.cpp::match / runOnOperation。
    (34, "BlockLazySoftmaxBase",             "block，tile/fuse 之后、布局转换之前", "--lazy-softmax-base=8；非 CP-SAT 且 math!=strict；默认 off",
     "改写 QK 初值与 softmax 基准递推，生成重缩放谓词和寄存器慢路径，fragment lowering 再生成 wave_any；历史实验版 1.0582x，非本次迁移计时"),
    # Pattern[83]：相邻单用户 MaskOp→AddOp，同静态 rank-2 浮点 tile/layout；causal(+padding) mask 的 clear 值为 +0。
    # 通用性/边界：mask 模式：起点/长度须 workgroup 一致，score 是 ComputedTile 或合法 vector；不能绕过 KV padding。
    # 匹配源码：src/Conversion/FriskToBase/BlockMaskAddBypass.cpp::runOnOperation。
    (83, "BlockMaskAddBypass",                "block，第 34 项之后、布局转换之前", "--mask-add-bypass=approx；要求 math=approx 和 uniform-masks，且 fuse-mask-add 或 causal-mask=finite",
     "匹配相邻单用户 mask+add；完整可见 tile 返回 score，公共分支桥接保持布局，masked 分支禁止重复特化；含 CP-SAT；20 仍补处理"),
    # Pattern[86]：未调度 affine.for 的 mem_mask 原点等于 iv、tile extent 等于 step，常量尾部或受支持的有界动态上界。
    # 通用性/边界：IO 循环模式：仅函数入口层，动态路径还需 seq_len_args；保留状态、零轮语义和同一 clamped-end SSA。
    # 匹配源码：src/Conversion/FriskToBase/CheckedGlobalIO.cpp::PeelMaskedLoopTailsPass。
    (86, "PeelMaskedLoopTails",              "block，34/83 之后", "非 CP-SAT 且 pipeline=0；匹配可拆分的 masked 循环",
     "完整 tile 主循环 + 零或一次尾块，传递同一 O/L/M 状态；动态上界共用 clamped end SSA"),
    # Pattern[87]：copy+mem_mask 的访问 footprint 与边界可比较；score mask 可证明恒值或完整主循环可去 padding。
    # 通用性/边界：IO 模式：能证明则去 mask，否则建立完整/尾块分支；已证明不完整的快分支延至布局后折叠。
    # 匹配源码：src/Conversion/FriskToBase/CheckedGlobalIO.cpp::canOmitCopyMask / foldScoreMask。
    (87, "SpecializeBlockIO",                "block，DMA 规划之前", "默认；bypass-zero-score-add 由 mask-add-bypass=approx 控制",
     "证明完整 IO 后去 mask，或分成完整块快路径/受保护尾块；完整 KV 主循环另消除 score padding"),
    # Pattern[2]：gpu.block_id 的两个不同轴及一致的正 range；动态 query 由 seq_len_args/query_tile 提供 ceil-div 网格。
    # 通用性/边界：布局模式：静态二维网格可复用；动态路径仍依赖 Attention 长度契约，不能任意重排未知 grid。
    # 匹配源码：src/Conversion/FriskToBase/ReorderWorkgroups.cpp::runOnOperation。
    (2,  "ReorderWorkgroups（早期分支）",     "block", "设置工作组重排选项；未启用 retention 或 CP-SAT 或 pipeline=1",
     "重排 query/head；支持动态 ceil(qLen/BM) 和不满分组；历史静态 1.0645x"),
    # Pattern[3]：名为 Attn_p2 的四参数静态 rank-4 memref kernel；根据形状/arg_permutes/key-arg 识别 BHDS K。
    # 通用性/边界：Attention 专用：会改变外部 K ABI；新版 GraphIR、显式 arg_layouts 和直接 BlockIR 跳过。
    # 匹配源码：src/Conversion/FriskToBase/NormalizeAttentionKLayout.cpp::runOnOperation。
    (3,  "NormalizeAttentionKLayout",        "block",    "仅 legacy graph_ir，且 Attn_p2 缺失或无 frisk.arg_layouts", "显式布局与直接 block 输入保留 ABI"),
    # Pattern[4]：frisk.copy 的 GM(1)→LDS(3) 路径，静态 tile、兼容元素类型与可表达的 offset/view。
    # 通用性/边界：访存模式：受保护的 masked copy 不直接变无条件 DMA；alignment 必须有证据或显式契约。
    # 匹配源码：src/Conversion/FriskToBase/PromoteGlobalToSharedAsync.cpp。
    (4,  "PromoteGlobalToSharedAsync",       "block",    "FRISK_GM_TO_SHM_MODE 非 legacy", "将合适的 GM→LDS copy 改为异步搬运及显式 readiness"),
    # ---- 至此，attention 算法结构确定；下面开始规划数据搬运
    # 非 CP-SAT、未消融 block-scheduling：85（27/32 任一开启）→ 88（按条件）→ 84 → 51。
    # 后两者均接入 FriskExe；无标记且对应 V/K0 选项关闭时不改写。
    # Pattern[85]：带 frisk.loopUnrollFull=true 的 affine 内循环，有外层循环且自身/祖先无 hint、slots 或既有 schedule。
    # 通用性/边界：准备模式：常量 trip=1..64、每函数新增<=65536 op；legacy carrier 必须先能恢复 SSA 才展开。
    # 匹配源码：src/Pipeline/PreparePipeline.cpp::exposeMarkedInnerLoops。
    (85, "PreparePipeline",                  "block，独立前置 Pass", "非 CP-SAT；FriskExe 中 27/32 任一开启时调用",
     "有界展开带 frisk.loopUnrollFull 的内层循环，先恢复 legacy vector carrier 的 SSA 递推；不分配版本、不生成调度"),
    # Pattern[88]：入口循环的不变 block 输入链：完整或 full/tail 保护的 copy、寄存器读和缩放，源内存不可写且预算允许。
    # 通用性/边界：数据流模式：不依赖 Q 名称；动态零轮的投机安全和主/尾等价输入复用均单独验证。
    # 匹配源码：src/Conversion/FriskToBase/RetainInvariantFragments.cpp::HoistInvariantBlockInputsPass。
    (88, "HoistInvariantBlockInputs",         "block，85 之后、84 之前", "retain-fragment-words>0；非 CP-SAT 且 pipeline=0",
     "在预算内外提循环不变输入的完整块/受保护读、寄存器读取和缩放；较早保留 Q，供后续 K/V 复用 LDS"),
    # Pattern[84]：hint/slots 标记 affine.for 中可独占的 GM→LDS 整 tile 单写者缓冲；或单独启用的顺序 GEMM-B 流/首 DMA 契约。
    # 通用性/边界：存储模式：版本化与调度分离；循环依赖/别名需证明，V/K0 仅声明待后端校验的资源契约。
    # 匹配源码：src/Pipeline/MultiVersionBuffer.cpp；src/Pipeline/LoopBufferPlan.cpp。
    (84, "MultiVersionBuffer",               "block，存储 Pass", "非 CP-SAT；循环标记 / 27 / 32 按需生效",
     "建立 S 槽 family、版本选择与读者交接；另声明 V 两槽和 K0 单槽跨轮复用；保持原 copy/wait 顺序"),
    # Pattern[51]：有 hint/slots 的 affine.for 已具备有效 buffer family；GM→owned LDS 的单写者整 tile 搬运、直接读者与 wait 可闭合。
    # 通用性/边界：循环模式：workgroup 一致、S>D、S<=64，未来地址可安全计算；失败保留存储版本，D=0 不生成预取。
    # 匹配源码：src/Pipeline/LoopBufferPlan.cpp::analyze；src/Pipeline/AutoPipeline.cpp。
    (51, "AutoPipeline",                     "block，调度 Pass", "非 CP-SAT；消费 84 的存储结果；循环 D>0 / 27 / 32 按需生效",
     "不展开、不分配或增加版本；D=0 保留循环输入，D>0 生成预取/FIFO/出口等待；V/K0 只声明发射与依赖"),
    # Pattern[27]：同 GM source 的 2..32 个顺序 async-copy/wait/GEMM-B 阶段，同 shape、owned LDS，读者在下次 copy 前结束。
    # 通用性/边界：流模式：不按 V 参数名匹配；目前每块优先尾部的一条双槽流，别名/额外读者/交错副作用会拒绝。
    # Pattern[32]：workgroup 一致外循环的首个随 iv 变化的 DMA，已有单槽跨轮存储契约，且最后读者/尾部锚点允许重发。
    # 通用性/边界：跨轮模式：先证明存储释放、未来地址和退出 drain；K0 是典型实例，不是任意循环首 load 都能预取。
    # 匹配源码：src/Pipeline/MultiVersionBuffer.cpp::planSharedCopyStream；src/Analysis/SharedMemoryPlan.cpp；src/Pipeline/AutoPipeline.cpp::planCrossIteration；src/Analysis/SharedMemoryPlan.cpp。
    ((27, 32), "V 双缓冲与跨 bn K0 契约",     "block，第 84/51 项内部", "--v-double-buffer=1 / --cross-bn-k0=1；FriskExe 联动存储、调度和后端",
     "84 声明 V slot / K0 单槽复用；51 指定 stage / issue-after 或首 DMA / 末片 readiness；均待后端校验"),
    # Pattern[5]：GEMM 操作数的共享读取及 LowerInfo 推断出的线程/WMMA 布局，可映射到支持的 matrix-read 指令。
    # 通用性/边界：硬件/布局模式：不能仅按“这是 V”判断；形状、对齐及目标指令共同限制。
    # 匹配源码：src/Conversion/FriskToBase/FriskBaseToTheadlevelIR.cpp。
    (5,  "PromoteGemmMatrixLoads",           "block",    "默认；透传 --wmma-layout",       "依照 GEMM 操作数布局选择矩阵读取，供后续 fragment lowering"),
    # CSE → PipelineSchedule（--pipeline=1）→ LowerFriskAsyncToSync（copy mode 为 sync）。
    # Pattern[52]：未分配线程布局的 GEMM 起点及其 copy/elementwise/reduce/循环携带值数据流。
    # 通用性/边界：内部分析：传播元素→lane/register 映射；受支持 op、硬件布局和冲突协调限制。
    # 匹配源码：src/Analysis/LowerInfo.cpp。
    (52, "LowerInfoAnalysis（矩阵读选型）",    "block，第 5 项内部", "有未分配线程的 GEMM 时运行", "先推断各线程拿哪些元素，才能选择矩阵读"),
    # Pattern[53]：带 pipeline.stage/order 数组的 affine.for，数组与 body op 对应且满足 stage/SSA/依赖校验。
    # 通用性/边界：显式调度实现：不自动选择 stage；无标记不改写，错误计划可能报错。
    # 匹配源码：src/Pipeline/PipelineSchedule.cpp。
    (53, "PipelineSchedule",                 "block，可选", "--pipeline=1；非 CP-SAT",        "按 stage/order 排好预热、稳态和收尾"),
    # Pattern[54]：block async_copy_gm_to_shm、wait_buffer_ready 及其 task 使用。
    # 通用性/边界：语义回退：改同步 copy/同步，必须保持 readiness；不是以性能模式匹配决定。
    # 匹配源码：src/Conversion/FriskToBase/PromoteGlobalToSharedAsync.cpp::LowerFriskAsyncToSyncPass。
    (54, "LowerFriskAsyncToSync",            "block，可选", "FRISK_GM_TO_SHM_MODE=sync",      "把异步任务改回同步 copy，便于对照和回退"),
    # -- 至此，block级别的pipeline已确定
    # ---- asynccopy / 矩阵读语义已明确；开始完整的计算布局与存储布局规划
    # Pattern[6]：支持的 block GEMM、elementwise、reduce、copy、mask、循环携带 tile，结合线程与布局信息生成 fragment。
    # 通用性/边界：转换：按 op/type/layout 分派，不存在单一 Attention Pattern；未知 op 或布局不合法可能报错。
    # 匹配源码：src/Conversion/FriskToBase/FriskBaseToTheadlevelIR.cpp。
    (6,  "ConvertFriskBaseToFragmentIR",     "转 fragment", "--wmma-layout=b-permute --swizzle-k=8:6", "将 block 计算/访存转换为带类型和布局的 fragment SSA，保留可调度循环"),
    # Pattern[52]：未分配线程布局的 GEMM 起点及其 copy/elementwise/reduce/循环携带值数据流。
    # 通用性/边界：内部分析：传播元素→lane/register 映射；受支持 op、硬件布局和冲突协调限制。
    # 匹配源码：src/Analysis/LowerInfo.cpp。
    (52, "LowerInfoAnalysis（完整线程布局）",  "block，第 6 项内部", "需要布局的计算运行；重新分析当前 IR", "从 GEMM 向前后传播，得到元素到线程/寄存器的映射"),
    # Pattern[55]：producer/consumer 的布局不一致、可对消的逆转换，以及可证明的 wave 内坐标重排。
    # 通用性/边界：布局模式：完整映射可证明才记录 shuffle_plan；不能把任意转置都当 wave 内 shuffle。
    # 匹配源码：src/Conversion/FriskToBase/WmmaLayoutConversion.cpp；src/Conversion/FriskToBase/FriskBaseToTheadlevelIR.cpp。
    (55, "布局衔接 / PlanWmmaLayoutConversions", "block，第 6 项内部", "wmma-layout；跨 52/14 前后调用", "推断前选布局，推断后插入/折叠转换，14 后补 shuffle 计划"),
    # Pattern[14]：循环携带值上的往返 convert_layout，内外使用允许改为 native 布局并在出口转换。
    # 通用性/边界：布局模式：必须证明完整 lane/register 坐标对应；主/尾 O 衔接不是只比较向量 shape。
    # 匹配源码：src/Conversion/FriskToBase/FriskBaseToTheadlevelIR.cpp::sinkLoopLayoutConversions。
    (14, "sinkLoopLayoutConversions",        "block，第 6 项内部", "自动",                    "布局转换移出循环；验证完整 lane/register 坐标后支持主/尾循环 native O 交接；历史 causal: 1.1655x（含 25）"),
    # Pattern[28]：共享分配及所有 producer/consumer 的访问映射、对齐、DMA 宽度、matrix-read 与 swizzle 约束。
    # 通用性/边界：布局求解：按资源联合选合法方案；硬件代价/支持宽度限制通用性，不是只改 K 的地址位。
    # 匹配源码：src/Analysis/SharedMemoryPlan.cpp。
    (28, "SharedMemoryPlan.layout",          "block，第 6 项内部", "--shared-copy-constraints=1:8:9:3", "历史 K DMA/swizzle: 1.0149x"),
    # Pattern[37]：wait_buffer_ready 与对应 async task，等待之后存在尚未读取其目标缓冲的安全操作窗口。
    # 通用性/边界：依赖模式：只下沉到首个真实读者之前；未知效果/别名/同步阻止继续移动。
    # 匹配源码：src/Conversion/FriskToBase/SinkWaitBufferReady.cpp::sinkWaitBufferReady。
    (37, "SinkWaitBufferReady",              "block，第 6 项内部", "自动",                    "延迟 readiness；无单项计时"),
    # ---- fragment IR：计算还是语义操作，物理存储未定 ----------------------
    # 转换后先做 VectorSafeCanonicalizer，再融合剩余的 fragment 累加。
    # Pattern[7]：producer 循环生成 MMA delta tile；consumer 用相同 fragment 坐标 extract(old/delta)→add→insert，且覆盖/用途可证明。
    # 通用性/边界：局部模式：合并逐片 add 与生产循环，保持 K 归约从零开始；不等同于把 old 塞进 MMA 初值。
    # 匹配源码：src/Conversion/ConvertToLLVM/FuseFragmentAccumulator.cpp::fuseTypedAccumulator。
    (7,  "FuseFragmentAccumulator",          "fragment", "默认",                          "将逐片 add 合入 MMA 结果的生产循环，保持 K 归约从零开始及原加法顺序"),
    # Pattern[80]：组合入口按 options 调用 22→8→清理→9→10→29/31→11。
    # 通用性/边界：Pipeline：自身无独立 matcher；各子 Pass 的 Pattern、合法性和开关分别生效。
    # 匹配源码：src/Pipeline/FragmentScheduling.cpp::buildFragmentSchedulingPipeline。
    (80, "FragmentScheduling（frisk-fragment-scheduling）", "fragment，组合流水", "默认；CP-SAT 关闭 heuristic-scheduling",
     "统一入口 buildFragmentSchedulingPipeline；顺序：22 → 8 → canonicalize/CSE → 9(+CSE) → 10 → 29/31 → 11；各项按开关执行，CP-SAT 仍可运行 22/9/10"),
    # 子流水内先做 lane-sum deferral 再 reorder；canonicalize/CSE 保持在 reorder 后的既有边界。
    # 不能额外提前 CSE：共享广播载体可能改变 retention 切分及后续存储调度。
    # Pattern[22]：零初值循环状态 s'=s+lane_sum(x) 或 s'=a*s+lane_sum(x)，a 在归约组内一致；允许已证明的 uniform lazy 分支。
    # 通用性/边界：递推模式：fragment 为 f32 approx、寄存器元素<=128、无中间逃逸；thread legal 另匹配 i32 精确递推。
    # 匹配源码：src/Conversion/FriskToBase/FragmentDeferLaneSum.cpp::match；src/Conversion/ConvertToLLVM/ThreadDeferLaneSum.cpp。
    (22, "FragmentDeferLaneSum",             "fragment，第 80 项内部，调度前", "--defer-lane-sum=approx；要求 math=approx；含 CP-SAT",
     "将循环内 reduce_frag 改为本地归约，循环出口插入 lane_reduce_frag；历史 causal 组合 1.0347x（含 20/21），无本次迁移单项计时"),
    # 统一入口已收拢为 FragmentScheduling；FriskFragIRReorder 仍是内部 Pass 的源码名。
    # Pattern[8]：可证明依赖/别名安全的相邻 affine fragment 循环，以及可构造下一片 load/MMA lookahead 的循环。
    # 通用性/边界：循环模式：融合和预取分别检查；已有显式调度、未知写别名、同步边界会限制移动。
    # 匹配源码：src/Conversion/FriskToBase/FriskFragIRReorder.cpp::tryFuse / pipelineFragments。
    (8,  "FriskFragIRReorder",               "fragment，第 80 项内部", "非 CP-SAT 路径",       "循环融合 + fragment 一级 lookahead"),
    # Pattern[9]：带 pipeline.scheduled 或 frisk.simplify_loop 的 affine/scf 小循环，常量有符号边界、合法步长和可证明 trip。
    # 通用性/边界：通用循环模式：默认 trip<=8、每函数 2048 op 预算；动态、unsigned、溢出或超预算保留循环。
    # 匹配源码：src/Pipeline/SimplifyLoopControl.cpp。
    (9,  "SimplifyLoopControl",              "fragment，第 80 项内部", "--simplify-loop-control=1；only-marked 默认 true，trip<=8，每函数 2048 op 预算",
     "展开带 pipeline.scheduled / frisk.simplify_loop 的常量小循环，删除零轮循环并折叠槽选择和 guard；第 40 项写入后者，已有流水/输入也可提供标记"),
    # 不变 fragment 保留会改变工作图；启发式和 CP-SAT 路径都在导出调度前执行。
    # Pattern[10]：入口层 collective 循环中不变且不可写的 GM→LDS→fragment 读及纯计算链；常驻结果在 word 预算内。
    # 通用性/边界：数据流模式：不识别 Q 名称；检查零轮安全、别名、调度和驻留预算，不能任意外提嵌套读取。
    # 匹配源码：src/Conversion/FriskToBase/RetainInvariantFragments.cpp::Candidate。
    (10, "RetainInvariantFragments",         "fragment，第 80 项内部", "--retain-fragment-words=32", "按每线程 word 预算跨循环保留不变 fragment，减少重复读取；历史 causal: 1.08~1.10x/档"),
    # 非 CP-SAT 路径上任一距离非零即运行。
    # Pattern[29]：LDS load_frag 的所有 use 都是同块 gemm_frag 的 A/B，依赖允许跨更早 MMA 提前读；thread 消费 fragment marker 配对。
    # 通用性/边界：两层模式：逻辑层不限 K 名称；物理层仍要求支持的读宽、对齐和常量差，不能重新自选距离。
    # Pattern[31]：第 29 项 LDS→GEMM 候选之前存在 local reduce_frag(lane_extent=1) 或支持的 add/min/max 计算窗口。
    # 通用性/边界：局部窗口模式：仅移动合法地址依赖和读取，不跨 readiness/写入/collective；由 reduction-distance 单独控制。
    # 匹配源码：src/Conversion/FriskToBase/PrefetchFragmentLDS.cpp::candidate；src/Conversion/ConvertToLLVM/ThreadPrefetchPairedLDS.cpp；src/Conversion/FriskToBase/PrefetchFragmentLDS.cpp::localReduction。
    ((29, 31), "PrefetchFragmentLDS",        "fragment，第 80 项内部", "--k-lds-prefetch=8 / --k-tail-prefetch=4，各自可选",
     "迁移前：普通窗口 1.0272x（FriskExe 路径）；归约窗口 1.0098x"),
    # Pattern[11]：同块 async_copy、task/wait 和直接读者；依赖允许时提前 issue、把 wait 推到首次真实使用前。
    # 通用性/边界：调度模式：受写冲突、collective、已有 schedule 约束；thread 再跑是基于新暴露的物理访问。
    # 匹配源码：src/Conversion/FriskToBase/FriskFragIRReorder.cpp::scheduleAsyncCopies。
    (11, "ScheduleAsyncCopies",              "fragment，第 80 项内部", "启发式；子流水末尾", "在依赖与同步约束内提前 DMA、推迟 wait，覆盖搬运延迟"),
    # CP-SAT 在此调用 processScheduleJSON；--cpsat-stop-after=1 成功后直接返回。
    # Pattern[56]：选中 FragmentIR 循环中的计算/共享读写/task 依赖与可展开静态子循环，或导入与此图相符的 JSON。
    # 通用性/边界：调度接口：编译器导出/验证/应用，求解器在外部；不是与启发式调度无条件串联的 Pass。
    # 匹配源码：src/Pipeline/ScheduleJSON.cpp。
    (56, "ScheduleJSON / CP-SAT",             "fragment，可选驱动步骤", "--cpsat-export/import/baseline", "第 10 项后导出/导入调度；替代第 11 项"),
    # shm liveliness 分析
    # Pattern[12]：共享分配及其别名、读写、async task/wait 和循环交接。
    # 通用性/边界：分析：构建生命周期/冲突，不能仅凭最后一个 SSA use 判断异步写已结束。
    # 匹配源码：src/Analysis/LivelinessAnalyze.cpp。
    (12, "AnalyzeShmLiveness",               "fragment", "默认（只分析，不改 IR）",        "分析共享缓冲的使用区间和冲突，供存储规划与诊断"),
    # Pattern[57]：fragment/thread SSA 值的定义、使用及对应寄存器 payload 类型。
    # 通用性/边界：分析：报告逻辑活跃量，非硬件寄存器分配；不能据此保证无 spill。
    # 匹配源码：src/Analysis/RegisterPressure.cpp。
    (57, "AnalyzeRegisterPressure（fragment）", "fragment，可选分析", "--analyze-register-pressure=1", "估算同时活跃的寄存器数据，查找压力峰值"),
    # ---- thread IR：reduce/布局变换展开为通信，确定物理 LDS ---------------
    # Pattern[13]：带类型/布局的 fragment 访存、GEMM、elementwise、reduce、lane_reduce、layout conversion、wave_any。
    # 通用性/边界：转换：按 fragment 寄存器形状和通信布局展开；受目标 MMA/shuffle 能力约束。
    # 匹配源码：src/Conversion/FriskToBase/FriskBaseToTheadlevelIR.cpp。
    (13, "ConvertFragmentToThreadIR",        "thread",   "默认",                          "展开 fragment 访存/计算、归约及布局通信；lane_reduce_frag→shuffle/add，wave_any→ROCDL ballot"),
    # FinalizeThreadTiling 移除 to/from_threadtile 桥接，随后 VectorSafeCanonicalizer → CSE。
    # Pattern[58]：to_threadtile/from_threadtile 类型桥接及与布局相容的源/目标线程形状。
    # 通用性/边界：类型转换：仅在形状/布局契约成立时消桥，不能抹去真实通信需求。
    # 匹配源码：src/Conversion/FriskToBase/FriskBaseToTheadlevelIR.cpp。
    (58, "FinalizeThreadTiling",              "thread", "默认",                            "清除 to/from_threadtile 桥接，落实线程数据形状"),
    # Pattern[15]：已展开 fragment 的物理共享访问、task 依赖，以及早期存储/发射或 CP-SAT 契约。
    # 通用性/边界：存储实现：重新校验物理槽、读者交接和容量；不能凭早期 marker 无条件双缓冲或删 barrier。
    # 匹配源码：src/Conversion/FriskToBase/FriskFragIRReorder.cpp。
    (15, "LowerFriskFragments",              "thread",   "默认；启发式验证 27/32，CP-SAT 保留调度", "落实物理 LDS 分配与同步；非 CP-SAT 还展开 frisk.loopUnrollFull 循环（trip<=64，每函数累计新增 <=65536 op）"),
    # Pattern[78]：已有 SharedMemoryPlan.layout 的共享分配、view 与全部读写地址。
    # 通用性/边界：内部物化：统一应用 packing/swizzle，不能只改 load 而遗漏 DMA/store。
    # 匹配源码：src/Conversion/FriskToBase/PackSharedMemory.cpp。
    (78, "PackSharedMemory",                 "thread，第 15 项内部", "使用第 28 项发布的布局",       "将打包/swizzle 方案落实到分配和所有访问地址"),
    # ScheduleAsyncCopies（物理访问可见后）
    # Pattern[11]：同块 async_copy、task/wait 和直接读者；依赖允许时提前 issue、把 wait 推到首次真实使用前。
    # 通用性/边界：调度模式：受写冲突、collective、已有 schedule 约束；thread 再跑是基于新暴露的物理访问。
    # 匹配源码：src/Conversion/FriskToBase/FriskFragIRReorder.cpp::scheduleAsyncCopies。
    (11, "ScheduleAsyncCopies（物理访问可见后）", "thread，第 15 项内部", "非 CP-SAT 路径",        "重查搬运/等待顺序，再按最终生命周期分配槽位"),
    # Pattern[27]：同 GM source 的 2..32 个顺序 async-copy/wait/GEMM-B 阶段，同 shape、owned LDS，读者在下次 copy 前结束。
    # 通用性/边界：流模式：不按 V 参数名匹配；目前每块优先尾部的一条双槽流，别名/额外读者/交错副作用会拒绝。
    # 匹配源码：src/Pipeline/MultiVersionBuffer.cpp::planSharedCopyStream；src/Analysis/SharedMemoryPlan.cpp。
    (27, "SharedMemoryPlan.execution（V 物理落实）", "thread，第 15 项内部", "--v-double-buffer=1；非 CP-SAT；消费早期计划", "历史: 1.0306x"),
    # Pattern[32]：workgroup 一致外循环的首个随 iv 变化的 DMA，已有单槽跨轮存储契约，且最后读者/尾部锚点允许重发。
    # 通用性/边界：跨轮模式：先证明存储释放、未来地址和退出 drain；K0 是典型实例，不是任意循环首 load 都能预取。
    # 匹配源码：src/Pipeline/AutoPipeline.cpp::planCrossIteration；src/Analysis/SharedMemoryPlan.cpp。
    (32, "SharedMemoryPlan.execution（跨轮物理落实）", "thread，第 15 项内部", "--cross-bn-k0=1；非 CP-SAT；消费早期计划", "历史: 1.0168x（含 sum anchor）"),
    # 第 15 项始终落实共享存储：启发式路径在重排前后补循环回边同步，按最终生命周期分配。
    # 27/32 开启时先有界展开再物理落实；均关闭时先落实再展开。
    # CP-SAT 有 pool_bytes 时使用其槽位计划，否则只做保序分配；两者均补必要同步。
    # Pattern[60]：标准 hoisting/LICM、循环 normalize、scalar replacement/Mem2Reg、canonicalize/CSE 的各自规则。
    # 通用性/边界：标准 Pass 集合：必须分别满足支配、别名、副作用和循环安全条件；并非一个统一 matcher。
    # 匹配源码：src/main.cpp；src/Conversion/ConvertToLLVM/LowerPipe.cpp。
    (60, "通用循环/存储清理（前段）",         "thread，多个标准 Pass", "默认；CP-SAT 跳过循环融合", "外提不变分配和计算，规范循环、消除冗余读写"),
    # Pattern[59]：ThreadIR kernel 属性、内存分配、block 同步与目标 GEMM/矩阵指令形式。
    # 通用性/边界：合法化：依赖目标硬件和 thread 表示；未覆盖的形式可能不合法。
    # 匹配源码：src/Conversion/ConvertToLLVM/TheadlevelIRLegalize.cpp。
    (59, "ThreadLevelIRLegalize",             "thread，穿插在第 60 项中", "默认",              "整理 kernel 属性、内存分配和目标矩阵指令"),
    # 第 16 项前保留两轮 CSE → VectorSafeCanonicalizer：第一轮折叠地址或算术后，
    # 第二轮 CSE 仍可合并新出现的相同表达式，随后规范化还能继续折叠其使用者。
    # Pattern[16]：循环中的 vector 动态索引、可静态化的迭代，以及展开后独立的访存/计算。
    # 通用性/边界：循环/向量模式：保守展开和重排；reorder-after-unroll=false 仍保留其余整理工作。
    # 匹配源码：src/Conversion/ConvertToLLVM/IROptimize.cpp。
    (16, "IRDeepOptimize",                   "thread",   "reorder-after-unroll=(reorder && 非 CP-SAT)", "静态化可证明的向量索引，选择性展开循环并按开关重排独立访存/计算"),
    # Pattern[60]：标准 hoisting/LICM、循环 normalize、scalar replacement/Mem2Reg、canonicalize/CSE 的各自规则。
    # 通用性/边界：标准 Pass 集合：必须分别满足支配、别名、副作用和循环安全条件；并非一个统一 matcher。
    # 匹配源码：src/main.cpp；src/Conversion/ConvertToLLVM/LowerPipe.cpp。
    (60, "通用循环/存储清理（后段）",         "thread，多个标准 Pass", "默认",              "规范循环，用 SSA 值替代可消除的临时内存"),
    # 算术优化。简化affine的ub indice计算
    # Pattern[17]：affine.apply 等索引表达式中的 div/mod/min 及可从循环、launch range 推导的有界变量。
    # 通用性/边界：算术模式：仅在范围/符号/溢出证明成立时折叠；不依赖固定 Attention 尺寸。
    # 匹配源码：src/Conversion/ConvertToLLVM/SimplifyBoundedAffine.cpp。
    (17, "SimplifyBoundedAffine",            "thread",   "--simplify-bounded-affine=1",   "组合实测，见表后说明"),
    # Pattern[2]：gpu.block_id 的两个不同轴及一致的正 range；动态 query 由 seq_len_args/query_tile 提供 ceil-div 网格。
    # 通用性/边界：布局模式：静态二维网格可复用；动态路径仍依赖 Attention 长度契约，不能任意重排未知 grid。
    # 匹配源码：src/Conversion/FriskToBase/ReorderWorkgroups.cpp::runOnOperation。
    (2,  "ReorderWorkgroups（延后分支）",     "thread，17 之后", "retain-fragment-words>0；非 CP-SAT 且 pipeline=0；设置重排选项",
     "与早期分支二选一；先完成 Q retention 和范围化简，再引入分组 min/div/rem"),
    # Pattern[24]：ThreadIR 共享地址可证明为共同基址+常量差，且能推出 load 的对齐和访问宽度。
    # 通用性/边界：地址模式：依赖范围与布局证明；未知差值不配对，不能凭相邻文本地址认定 read2。
    # 匹配源码：src/Conversion/ConvertToLLVM/CanonicalizeThreadLDSAddresses.cpp。
    (24, "CanonicalizeThreadLDSAddresses",    "thread",   "swizzle 自动开启", "历史 causal: 1.0233x"),
    # 算术优化
    # Pattern[19]：同一基本块内 f32 标量/向量 divf(x,d)，d 非常量且是同一个 SSA 值。
    # 通用性/边界：局部模式：缓存 1/d(arcp) 并改乘法；不跨分支/循环，跳过 strictfp/optnone，不附加 nnan/ninf。
    # 匹配源码：src/Conversion/ConvertToLLVM/ApproximateThreadMath.cpp::runOnOperation。
    (19, "ApproximateThreadMath",            "thread",   "math=approx 或 mmac-recip",    "倒数复用；native exp2 属于 lowering"),
    # 计算图变化。暂时视为数学算法优化
    # Pattern[20]：uniform-mask clear 分支中的 score+0，或 scf.if/select 产生零/非零 mask 后被 score 加法消费。
    # 通用性/边界：局部模式：验证零值、用途、支配和可复制纯依赖；approx 允许 signed-zero 差异，非任意 mask 消除。
    # 匹配源码：src/Conversion/ConvertToLLVM/ThreadMaskAddBypass.cpp。
    (20, "ThreadMaskAddBypass",              "thread，当前主线中的可选补处理", "--mask-add-bypass=approx；要求 math=approx；含 CP-SAT；默认 off",
     "main.cpp 仍显式调用：清除 uniform-mask 分支内 S+0，或改写 scf.if/select 的零 mask 加法；不要求 83 已执行；无 mask 通常不命中"),
    # 计算图变化。暂时视为数学算法优化
    # Pattern[21]：带 frisk.try_multichain 的标量浮点 add/mul/min/max 单用户同种归约链，长度达到 min-inputs。
    # 通用性/边界：归约模式：legal 逐节点检查 nsz+reassoc 或 nsz+nnan；approx 允许重组；不是所有 add 树都改写。
    # 匹配源码：src/Conversion/ConvertToLLVM/ThreadLocalReduction.cpp::classify / rewrite。
    (21, "ThreadReductions（local reduction）", "thread", "--local-reduce=legal|approx；非 CP-SAT", "缩短线程内归约依赖链；与 22 的 legal 兼容路径合用一次 Pass；历史 causal: 1.0347x（含 20、22）"),
    # Pattern[22]：ThreadIR 的 i32 精确加法递推及匹配的跨 lane shuffle/reduce，状态初值、用途和 lane 参与可证明。
    # 通用性/边界：兼容模式：当前驱动仅 defer-lane-sum=legal 走此处；f32 approx 走 FragmentIR。
    # 匹配源码：src/Conversion/ConvertToLLVM/ThreadDeferLaneSum.cpp。
    (22, "ThreadReductions（lane sum 兼容路径）", "thread，可选；与 21 合用一次 Pass", "--defer-lane-sum=legal；非 CP-SAT", "仅保留 i32 精确递推的延迟跨 lane 求和；f32 approx 已在 fragment 完成"),
    # 第 22 项的 f32 计算图改写已前移；thread 仅保留 i32 legal 兼容入口。
    # Pattern[71]：同块 f32 exp2 后的普通 GM load packet，地址可提前计算，每包<=128 bit、默认每批<=8 words。
    # 通用性/边界：局部延迟覆盖：窗口仍绑定 exp2；不跨控制流、同步、已有 pair/guard 或潜在 GM 写冲突。
    # 匹配源码：src/Conversion/ConvertToLLVM/ThreadPrefetchGlobalPackets.cpp::prefetch。
    (71, "ThreadPrefetchGlobalPackets",       "thread，归约后、LDS/MMA 调度前", "--prefetch-packets=1；非 CP-SAT；默认关闭",
     "同块内将普通 GM load 及合法地址计算提到 f32 exp2 前；每包≤128 bit，每批默认≤8 个 32-bit payload word，不跨控制流/同步边界"),
    # LDS 提前读取由 fragment 第 29/31 项安排；这里仅落实物理读对和锚点。
    # Pattern[24]：ThreadIR 共享地址可证明为共同基址+常量差，且能推出 load 的对齐和访问宽度。
    # 通用性/边界：地址模式：依赖范围与布局证明；未知差值不配对，不能凭相邻文本地址认定 read2。
    # 匹配源码：src/Conversion/ConvertToLLVM/CanonicalizeThreadLDSAddresses.cpp。
    (24, "CanonicalizeThreadLDSAddresses（预取落实前）", "thread", "29/31 任一距离非零；非 CP-SAT", "补足物理地址证明"),
    # Pattern[29]：带 fragment 预取标记的物理 LDS 读取；地址对齐、常量差和 MMA 锚点可验证。
    # 通用性/边界：落实模式：固定 {0, fragment}，配对并加 guard，不重新搜索预取距离。
    # 匹配源码：src/Conversion/ConvertToLLVM/ThreadPrefetchPairedLDS.cpp。
    (29, "ThreadPrefetchPairedLDS（落实 29/31）", "thread", "29/31 任一距离非零；非 CP-SAT；{0, fragment}", "完成物理读对和 MMA 锚点，不重新选择预取距离"),
    # Pattern[26]：同块 MMA 的 C 操作数串起单用户累加链，按独立等深链分组；B 追溯至已就绪 matrix-read packet。
    # 通用性/边界：硬件局部模式：当前 matrix reader 为 llvm.hcu.ds.read.m32x16.b16/vector<4xi32>；保留内存/同步序位。
    # 匹配源码：src/Conversion/ConvertToLLVM/ThreadInterleaveMMAChains.cpp::getChain / operandOrigin / schedule。
    (26, "ThreadInterleaveMMAChains（matrix）", "thread", "--pv-interleave=4 --pv-guard-group=-1；非 CP-SAT", "历史: 1.0043x（接近噪声）"),
    # Pattern[24]：ThreadIR 共享地址可证明为共同基址+常量差，且能推出 load 的对齐和访问宽度。
    # 通用性/边界：地址模式：依赖范围与布局证明；未知差值不配对，不能凭相邻文本地址认定 read2。
    # 匹配源码：src/Conversion/ConvertToLLVM/CanonicalizeThreadLDSAddresses.cpp。
    (24, "CanonicalizeThreadLDSAddresses（QK 交错前）", "thread", "qk-interleave!=0 时运行", "保留已有读对/guard 边界，补足地址证明"),
    # Pattern[41]：第 26 项独立 MMA 累加链，但 B 来源改为对齐>=8 的 frisk.lds_load vector<4xf16>。
    # 通用性/边界：硬件局部模式：同一内存 epoch 内按 word 预算提前 B；已有 pair/guard、晚到地址或未知效果拒绝。
    # 匹配源码：src/Conversion/ConvertToLLVM/ThreadInterleaveMMAChains.cpp::operandOrigin / schedule。
    (41, "ThreadInterleaveMMAChains（lds）", "thread，可选", "--qk-interleave=2 --qk-guard-group=2 --qk-prefetch-words=32；非 CP-SAT", "CPU 验证；无 GPU 计时"),
    # Pattern[30]：同块 exp2(vector<4xf32>)→truncf(vector<4xf16>)→MMA A，连同可移动的 score/sum 纯寄存器 DAG。
    # 通用性/边界：softmax 局部模式：不要求完整 Attention，但形状固定；sum shuffle 只接受 wave64 XOR 16/32，保持固定 IO/MMA/guard 次序。
    # 匹配源码：src/Conversion/ConvertToLLVM/ThreadScheduleSoftmaxFragments.cpp::matchPacket / preservesFixedSchedule。
    (30, "ThreadScheduleSoftmaxFragments",    "thread",   "--softmax-fragments=pv；非 CP-SAT", "历史: 1.0162x"),
    # Pattern[33]：函数/外循环带 frisk.cross_bn_k0=shared-plan-v1 契约，尾 reader barrier、首 loop-carried task wait、出口匹配 drain。
    # 通用性/边界：契约特例：替代同步之间仅允许寄存器计算/shuffle；不独立推导通用循环内存依赖。
    # 匹配源码：src/Conversion/ConvertToLLVM/ThreadElideBackedgeBarrier.cpp::runOnOperation。
    (33, "ThreadElideBackedgeBarrier",        "thread",   "--elide-backedge-barrier=1；非 CP-SAT", "历史组合实测；当前无迁移单项计时"),
    # LowerFriskAsyncCopy → LowerGPUShuffleToROCDL → VectorSafeCanonicalizer → CSE，随后外提 wave setup。
    # Pattern[61]：Frisk async copy/task/wait 与已选物理布局、合法 DMA 宽度和同步 fallback。
    # 通用性/边界：目标转换：保留完成等待及跨 wave 可见性；输入不支持直接 DMA 时走合法回退/诊断。
    # 匹配源码：src/Conversion/ConvertToLLVM/LowerFriskAsyncCopy.cpp。
    (61, "LowerFriskAsyncCopy",               "thread → 目标操作", "默认；sync 模式禁用异步发射", "落实 DMA、task、wait 和跨 wave 可见性"),
    # Pattern[62]：gpu.shuffle 的 mode、value 类型、offset 和 width 等显式通信操作。
    # 通用性/边界：目标转换：映射为 ROCDL 支持的 lane 操作，受 wave/类型限制。
    # 匹配源码：src/Conversion/ConvertToLLVM/GPUToNvvmRocdl.cpp。
    (62, "LowerGPUShuffleToROCDL",            "thread → ROCDL", "默认",                     "把 lane 间交换数据变成目标 GPU 操作"),
    # Pattern[18]：循环不变的 LDS 地址准备和受支持的 lane shuffle/setup，其操作数和参与线程满足外提条件。
    # 通用性/边界：硬件/数据流模式：只外提已证明不变且合法的部分；不是任意 collective 的 LICM。
    # 匹配源码：src/Conversion/ConvertToLLVM/HoistWaveInvariants.cpp。
    (18, "HoistWaveInvariants",              "thread + ROCDL/LLVM dialect", "--hoist-lds-bases=1 --hoist-lane-shuffles=1", "组合实测"),
    # 第 34 项的基准递推已在 fragment 调度前改写；此处只选择 FP16 转换边。
    # 指令优化
    # Pattern[35]：exp2(vector<4xf32>)→无显式 roundingmode 的 truncf(vector<4xf16>)，所有用户都是 MMA 的 A operand。
    # 通用性/边界：目标局部模式：native-exp2+rtz 显式许可；只改窄化边，不改 FP32 分母；其他向量宽度/用户不命中。
    # 匹配源码：src/Conversion/ConvertToLLVM/SoftmaxCvtPack.cpp::match。
    (35, "ThreadSoftmaxCvtPack",              "thread",   "--softmax-cvt-pack=rtz",       "历史 LLVM 版 1.0439x；见 35"),
    # Pattern[57]：fragment/thread SSA 值的定义、使用及对应寄存器 payload 类型。
    # 通用性/边界：分析：报告逻辑活跃量，非硬件寄存器分配；不能据此保证无 spill。
    # 匹配源码：src/Analysis/RegisterPressure.cpp。
    (57, "AnalyzeRegisterPressure（thread）",  "thread，可选分析", "--analyze-register-pressure=1", "观察展开和调度后寄存器压力如何变化"),
    # ---- MLIR 后端：first/secondLowering 是组合流程，不是单个 Pass ---------
    # Pattern[63]：Module 上的 affine 控制流、标准 canonicalize/CSE 和未使用符号。
    # 通用性/边界：组合流程：无单一 Pattern；入口 CSE 根据 waveCSEChanged 或 cvt-pack 决定是否补跑。
    # 匹配源码：src/Conversion/ConvertToLLVM/LowerPipe.cpp::firstLowering。
    (63, "firstLowering",                    "MLIR lowering 驱动", "默认",                  "降低 affine；waveCSEChanged 或 cvt-pack 开启时补入口 CSE，再清理重复计算和符号"),
    # Pattern[64]：已合法化 ThreadIR Module，先处理 signature/legacy ABI，再降控制流、memref、GPU、vector 与算术。
    # 通用性/边界：组合流程：调用 91→89→其余后端步骤，不能当作一个优化 matcher。
    # 匹配源码：src/Conversion/ConvertToLLVM/LowerPipe.cpp::secondLowering。
    (64, "secondLowering",                   "MLIR lowering 驱动", "默认；以下 91/89/65/60/38/39/66~69/79 为其内部阶段", "先物化声明式 signature ABI，再兼容旧动态 ABI，随后结构清理和 LLVM dialect 转换"),
    # Pattern[91]：带 frisk.kernel_signature 的外部启动 void kernel；每个参数都有名称/类型，global buffer 另有 rank 对应 shape/strides 表达式。
    # 通用性/边界：声明驱动 ABI：独立解析各参数，不绑定 Q/K/V/O；只支持列出的浮点 memref/标量、零 offset、index 引用和合法整数表达式。
    # 匹配源码：src/Conversion/ConvertToLLVM/LowerPipe.cpp::materializeSignatureABI。
    (91, "materializeSignatureABI",           "第 64 项入口内部函数，89 之前", "frisk.kernel_signature；声明逐参数校验",
     "各 buffer 转裸指针并按自身 shape/strides 重建 descriptor；标量位置保持，可表达不同 head 数/维度/类型"),
    # Pattern[89]：没有 signature 已处理掉的 seq_len_args=[4,5,5,4] 六参数外部 kernel，四个 dense rank-4 FP16 memref 仅 S 动态。
    # 通用性/边界：legacy ABI 特例：B/H/D 必须匹配，不能覆盖 GQA/任意 rank/dtype；新版声明 ABI 见 91。
    # 匹配源码：src/Conversion/ConvertToLLVM/LowerPipe.cpp::materializeDynamicAttentionABI。
    (89, "materializeDynamicAttentionABI",    "第 64 项内部，legacy 兼容", "无已物化 signature；frisk.seq_len_args=[4,5,5,4]",
     "Q/K/V/O 裸指针 + qLen/kvLen，入口重建 memref sizes/strides；只支持 S 动态、B/H/D 静态的稠密 FP16 布局"),
    # Pattern[65]：线程私有 memref alloca 的地址空间与目标平台。
    # 通用性/边界：目标合法化：ROCm private=5；不匹配 Attention 计算图。
    # 匹配源码：src/Conversion/ConvertToLLVM/GPUToNvvmRocdl.cpp。
    (65, "AmendAllocaOpAddrSpace",            "第 64 项内部", "ROCm private 地址空间为 5",      "为线程私有分配填写正确地址空间"),
    # Pattern[60]：标准 hoisting/LICM、循环 normalize、scalar replacement/Mem2Reg、canonicalize/CSE 的各自规则。
    # 通用性/边界：标准 Pass 集合：必须分别满足支配、别名、副作用和循环安全条件；并非一个统一 matcher。
    # 匹配源码：src/main.cpp；src/Conversion/ConvertToLLVM/LowerPipe.cpp。
    (60, "通用结构清理",                     "第 64 项内部", "默认",                         "展开 memref 步长信息、vector 循环，再清理"),
    # Pattern[38]：同一基本块中的相邻或可安全合并的 wait-all/publication barrier，同步之间没有需要单独保留的发射/效果。
    # 通用性/边界：同步局部模式：CP-SAT 保序仍允许这一阶段；不能将任意不同 task 的 wait 当成重复。
    # Pattern[39]：barrier 前后的共享读写、别名与跨线程依赖均可分析，证明该 barrier 不承担必要交接。
    # 通用性/边界：依赖模式：保守处理未知访问/控制流；CP-SAT 关闭，独立入口默认也不启用此阶段。
    # 匹配源码：src/Conversion/ConvertToLLVM/CoalesceWaitsAndBarriers.cpp；src/Conversion/ConvertToLLVM/CoalesceWaitsAndBarriers.cpp；src/Conversion/ConvertToLLVM/IROptimize.cpp。
    ((38, 39), "SynchronizationCleanup（源码名 CoalesceWaitsAndBarriers）", "第 64 项内部", "38：--coalesce-waits=1 或 CP-SAT 保序；39：非 CP-SAT，不受 coalesce-waits 控制",
     "secondLowering 一次调用内先合并重复 wait/barrier，再按跨线程内存依赖删 barrier；CP-SAT 只合并并保留调度，独立 Pass 入口默认只合并；无单项 GPU 计时"),
    # Pattern[66]：scf/cf、memref、func、arith/UB/index 中标准 LLVM conversion pattern 支持的 op/type。
    # 通用性/边界：标准转换集合：按目标合法性降级；不表示所有高阶业务操作均能直接导出。
    # 匹配源码：src/Conversion/ConvertToLLVM/LowerPipe.cpp::secondLowering。
    (66, "控制流/内存/函数转 LLVM",           "第 64 项内部，标准 Pass", "默认",              "把循环分支、内存访问和函数接口变成低层表示"),
    # Pattern[79]：frisk.sched_barrier 及合法 allow-mask/origin；ROCm 下匹配 LLVM intrinsic 声明签名。
    # 通用性/边界：机械转换：签名冲突报错，保留调度语义；不是运行时同步/访存 Pattern。
    # 匹配源码：src/Conversion/ConvertToLLVM/LowerFriskSchedBarrier.cpp。
    (79, "LowerFriskSchedBarrier",           "第 64 项内部", "默认，函数转 LLVM 后、加 GPU 属性前；仅 ROCm",
     "校验/声明调度 intrinsic 后把 frisk.sched_barrier 降为 llvm.amdgcn.sched.barrier(i32 mask)：mask 变成立即数实参，origin marker 原样保留，不是运行时 barrier"),
    # Pattern[67]：带 kernel/thread_num 等启动属性的 LLVM function。
    # 通用性/边界：目标标注：转换 calling convention/launch 属性，依赖合法启动信息。
    # 匹配源码：src/Conversion/ConvertToLLVM/GPUToNvvmRocdl.cpp。
    (67, "LLVMFuncOpAddGPUAttr",              "第 64 项内部", "默认",                         "标明 GPU kernel、workgroup 大小及目标信息"),
    # Pattern[68]：GPU id/barrier、目标数学与 Frisk 目标操作，按 ROCm/NVVM 分支选择 lowering。
    # 通用性/边界：目标转换：native exp2 需模式许可；后端支持不等于上游所有布局都跨平台。
    # 匹配源码：src/Conversion/ConvertToLLVM/GPUToNvvmRocdl.cpp。
    (68, "GPUToROCDLOrNVVM",                 "第 64 项内部", "FriskExe 目标为 ROCm",            "翻译线程编号、barrier 和目标相关数学操作"),
    # Pattern[69]：vector 操作及支持的静态/动态多维索引、寄存器类型。
    # 通用性/边界：转换集合：展开/转 LLVM；具体形状受各 lowering 规则限制。
    # 匹配源码：src/Conversion/ConvertToLLVM/LowerPipe.cpp。
    (69, "VectorToLLVM",                     "第 64 项内部", "项目封装的 vector lowering",    "展开动态多维向量访问，转换为 LLVM 向量操作"),
    # Pattern[66]：scf/cf、memref、func、arith/UB/index 中标准 LLVM conversion pattern 支持的 op/type。
    # 通用性/边界：标准转换集合：按目标合法性降级；不表示所有高阶业务操作均能直接导出。
    # 匹配源码：src/Conversion/ConvertToLLVM/LowerPipe.cpp::secondLowering。
    (66, "标量转 LLVM 与转换清理",            "第 64 项内部，标准 Pass", "默认",              "转换 arith/UB/index，清理临时 cast 和无用代码"),
    # ---- LLVM IR：寄存器处理与最终导出 ------------------------------------
    # Pattern[70]：合法 LLVM dialect Module，加 Frisk MMA、convert-pack/生命周期锚点的已验证导出契约。
    # 通用性/边界：translation：精确识别目标操作后补属性；不会重新搜索 Attention 算法 Pattern。
    # 匹配源码：src/Conversion/ConvertToLLVM/FriskLLVMTranslation.cpp；src/Conversion/ConvertToLLVM/TranslateToLLVM.cpp。
    (70, "translateToLLVM / FriskLLVMTranslation", "LLVM 导出入口", "默认，包括 strict/cleanup=none", "导出真正的 LLVM IR，并补齐 MMA/锚点属性契约"),
    # Pattern[25]：LLVM InstCombine 的局部折叠规则；late 另加 SimplifyCFG，再运行两轮 InstCombine。
    # 通用性/边界：标准清理集合：无单一业务 Pattern，不负责恢复 MMA/转换锚点契约。
    # 匹配源码：src/Conversion/ConvertToLLVM/CleanupRegisterMMA.cpp::cleanupLLVMInstructions。
    (25, "cleanupLLVMInstructions（early）",  "LLVM",     "非 CP-SAT；math!=strict；llvm-cleanup=both/early", "两次 InstCombine；不补齐导出契约"),
    # Pattern[72]：LLVM 中已识别的跨轮首 DMA 预取与此前分母 sum 的依赖/标记。
    # 通用性/边界：后端契约特例：保护该调度的 sum 输入；不是所有 reduce 都加锚点，重复调用幂等。
    # 匹配源码：src/Conversion/ConvertToLLVM/PrefetchNextK.cpp::anchorNextKSums。
    (72, "anchorNextKSums（首次）",            "LLVM", "非 CP-SAT，匹配跨轮预取结构时生效",    "保护分母求和输入，避免被下沉到跨轮预取之后"),
    # Pattern[23]：LLVM thread-id/range、整数地址/GEP 的可化简或重算 DAG，以及已识别数学 producer/consumer 的生命周期。
    # 通用性/边界：LLVM/目标模式：有启发式与保序两条路径；不是物理寄存器分配器，也不保证减少 VGPR。
    # 匹配源码：src/Conversion/ConvertToLLVM/OptimizeRegisterLifetimes.cpp。
    (23, "optimizeRegisterLifetimes",        "LLVM",     "--register-lifetimes=1（默认）", "先按 launch dimensions 合并重复 thread-id，再化简/重算地址；CP-SAT 保序时不合并 ID"),
    # Pattern[73]：LLVM 中可证明重复的 LDS fragment 读取，在无破坏性写入/同步的可复用窗口内。
    # 通用性/边界：局部复用：受 word 预算、地址/效果证明限制；与 GM packet 预取是不同优化。
    # 匹配源码：src/Conversion/ConvertToLLVM/ReuseLDSFragments.cpp。
    (73, "reuseLDSFragments",                 "LLVM，可选", "--lds-reuse-words=N；非 CP-SAT",  "在预算内复用已读 fragment，减少重复 LDS 读取"),
    # Pattern[76]：LLVM 导出产生的整数地址/GEP、重复 descriptor 与可规范化表达式。
    # 通用性/边界：标准清理组合：给 DMA 证明暴露结构，不代替内存越界证明。
    # 匹配源码：src/Conversion/ConvertToLLVM/TranslateToLLVM.cpp::canonicalizeLLVMExport。
    (76, "canonicalizeLLVMExport（动态 DMA 前）", "LLVM 导出内部", "动态 asm128 且 k-lds-prefetch!=0；非 CP-SAT",
     "先规范整数/GEP 表达式，使有界窗口证明能识别 uniform 基址与 lane 偏移"),
    # Pattern[75]：已 lower 的 async DMA 调用及其源指针、宽度、对齐和源分配容量信息。
    # 通用性/边界：目标导出：asm128/split32/hcu128 分支不同；动态局部窗口须证明边界，失败保留保护/回退。
    # 匹配源码：src/Conversion/ConvertToLLVM/TranslateToLLVM.cpp::boundedDMAWindow / lowerWideAsyncDMAToBufferAsm。
    (75, "lowerAsyncDMA（最终导出）",          "LLVM 导出内部", "--dma-export 选择实现",          "动态 asm128 优先有界局部 descriptor，证明失败保留容量检查/同步回退；保护源地址生命周期"),
    # Pattern[25]：LLVM InstCombine 的局部折叠规则；late 另加 SimplifyCFG，再运行两轮 InstCombine。
    # 通用性/边界：标准清理集合：无单一业务 Pattern，不负责恢复 MMA/转换锚点契约。
    # 匹配源码：src/Conversion/ConvertToLLVM/CleanupRegisterMMA.cpp::cleanupLLVMInstructions。
    (25, "cleanupLLVMInstructions（late）",   "LLVM，DMA 导出后", "非 CP-SAT；math!=strict；llvm-cleanup=both/late", "SimplifyCFG + 两次 InstCombine"),
    # Pattern[76]：LLVM 导出产生的整数地址/GEP、重复 descriptor 与可规范化表达式。
    # 通用性/边界：标准清理组合：给 DMA 证明暴露结构，不代替内存越界证明。
    # 匹配源码：src/Conversion/ConvertToLLVM/TranslateToLLVM.cpp::canonicalizeLLVMExport。
    (76, "canonicalizeLLVMExport",            "LLVM", "k-lds-prefetch!=0；非 CP-SAT",         "合并最终 DMA 导出带来的重复描述符和表达式"),
    # Pattern[72]：LLVM 中已识别的跨轮首 DMA 预取与此前分母 sum 的依赖/标记。
    # 通用性/边界：后端契约特例：保护该调度的 sum 输入；不是所有 reduce 都加锚点，重复调用幂等。
    # 匹配源码：src/Conversion/ConvertToLLVM/PrefetchNextK.cpp::anchorNextKSums。
    (72, "anchorNextKSums（再次检查）",        "LLVM", "非 CP-SAT；重复调用不重复加锚点",      "导出清理之后再次保护跨轮求和顺序"),
    # Pattern[77]：LLVM default<O3> 各标准优化分析和 pattern。
    # 通用性/边界：标准管线：没有单一 Pattern；目标、别名、属性和调度 intrinsic 决定实际移动/优化。
    # 匹配源码：src/main.cpp（buildPerModuleDefaultPipeline 调用）。
    (77, "default<O3>",                      "LLVM，标准优化管线", "--llvm-opt=3；非 CP-SAT",   "常规 LLVM 优化后输出 .ll，尚未生成机器码"),
]
# 13 后运行第 58 项 FinalizeThreadTiling：去掉 to/from_threadtile 桥接；第 14 项的
# 布局转换外提在第 6 项内已经完成，不能再把它归给 FinalizeThreadTiling。
# 启发式 fragment 子流水先由 29/31 合用一次 Pass 规划预取，再执行 11。
# thread 归约后先按需运行 71，再运行 24 → 29（落实 fragment 的 29/31）→ 26 → 24 → 41 → 30 → 33，
# 各项按开关执行；预取落实和 QK 交错沿用第 24 项已证明的地址，仅在仍有候选时重跑。
# 31 不再是 30 之后独立运行的 thread Pass；CP-SAT 跳过这些启发式调度。
# 29/26/41/30 不靠“后续 Pass 不动它”保序，而是插入 frisk.sched_barrier 边界；
# 各自的 allow-mask 按“这一项要保护什么”计算，lowering 由第 79 项完成，详见 4H。
# 33 之后先局部 lower async copy / GPU shuffle，再执行 18，使 wave setup 可见并保留结构化循环。
# wave lowering 和可选的 18 都以 CSE 收尾。若最后一次 CSE 未改动 IR，且之后未执行
# 35，FriskExe 跳过 firstLowering 入口 CSE；独立调用 firstLowering 默认仍执行入口 CSE。
# translateToLLVM 已完成 MMA/锚点契约；25 的 early 在其后、23 之前执行，
# late 在最终 DMA 导出后带 simplifyCFG=true 执行，两轮由 --llvm-cleanup 独立选择。
# 23 后仅有可选的 LDS 复用 73；DMA 导出及 late 之后，k-lds-prefetch!=0 时
# canonicalizeLLVMExport 做通用 CSE/InstCombine 清理；anchorNextKSums 再调用一次
# （幂等），最后默认 O3。LLVM 不再运行 33，none 也不关闭这些其他步骤。
# 第 34 项在 BlockIR tile/fuse 之后执行 BlockLazySoftmaxBasePass；
# 第 35 项在 18 之后、first/secondLowering 之前执行 ThreadSoftmaxCvtPackPass，各自可独立开启。
# 第 35 项在 ThreadIR 选择转换边，ROCm lowering 落实指令和两端锚点；LLVM 不再匹配转换。
# --llvm-opt=0 可关闭最终 O3，--llvm-opt=3 为默认；CP-SAT 跳过最终 O3。
# --llvm-cleanup=both|early|late|none 默认 both；strict 或 CP-SAT 跳过两轮清理。
# 该选项不控制导出契约或最终 O3；strict / none 也必须得到完整 MMA/锚点属性。
# 新增 causal 分支能力：第 6 项传递 --causal-mask=off|i32|finite（默认 off），
# 第 13 项展开 fragment mask 时落实；直接 thread lowering 路径也支持。详见第 6/13 项对比。
# 它是已有转换 Pass 内的优化，不是排在 LLVM 调度之后的新 Pass；non-causal 主线不使用它。
# 第 17/18/33 项的历史组合产物 wave_invariant_noncausal/kernel.o3.ll 已记录 1.545679 ms，
# VGPR 228、scratch 0（pmc_test.log）；没有各项单独开关的同版对照，不填写单项加速比。
# 纯 lowering 与导出也已列入表；通用规范化按第 48/60/63/66 项归组，细节见下方介绍。
# 第 3、12、16 项在第 5 部分没有单独对比。
# 第 40 项替代旧 tensor split-D 和 driver retile：BK 现在只是 lowering hint，
# QK/softmax 在生成时就共享；旧 tensor jam Pass 和 carrier budget 参数已删除。
# 第 6/13 项只补充新增的 causal mask 能力，不代表这两个转换 Pass 的全部工作。
#
# ---- 4A. 先分清：布局、流水、存储复用分别在解决什么 -------------------------
#
# 想象一个 workgroup 是一组工人，tile 是一批货，LDS 是共同使用的临时货架：
#   LowerInfo（52）：分工表。某个矩阵元素交给哪个 wave、哪个 lane、哪个寄存器位置？
#   SharedMemoryPlan.layout（28）：货架排布。元素放哪一格，怎样搬得宽、读得顺？
#   PreparePipeline（85）：先展开有标记的小内循环，让每批货的计算/搬运显式可见。
#   MultiVersionBuffer（84）：准备 S 个货架版本，或声明 V/K0 的槽位复用约定。
#       保持原 copy/wait 顺序；AutoPipeline（51）再决定是否提前 D 轮搬货。
#       两个 Pass 共用 LoopBufferPlan 的基础分析，但各自物化、可以串联。
#       D=0 时调度器保持存储结果；版本化由前面的 84 完成。
#   AutoPipeline / PipelineSchedule / CP-SAT（51/53/56）：作业时间表。
#       当前批在计算时，下一批能不能先搬？什么操作必须等前面的结果？
#   SharedMemoryPlan.execution（15 内部）：货架使用时间表。
#       哪批货已经用完，空位能否给下一批；覆盖旧数据之前是否需要同步？
#       V 槽位来自 MultiVersionBuffer，时间表来自 AutoPipeline；验证后一起落实。
#       跨 bn K0 同样先有单槽复用声明，再有跨轮发射关系；这里验证循环生命周期。
# 这几件事互相约束：提前搬运能减少等待，却可能多占 LDS 和寄存器，未必总是更快。
#
# ---- 4B. 进入 Frisk 的准备（90 新入口；42~50 legacy 入口）-------------------
# --input_ir=frisk.graph_ir 按实际 dialect 分支：
#   新版：func + friskgraph.* → CSE → 90 LowerFriskGraph → 公共 BlockIR。
#   legacy：deepgengraph.kernel → 42~50 → 公共 BlockIR；两种 graph 混用报错。
# --input_ir=frisk.block_ir 跳过 90/42~50，从 func 形式的 BlockIR 接入 36/40。
# --emit=block-ir 在公共入口应用线程/布局覆盖后输出；此时尚未运行 36/40 和后续优化。
# 90 展开 online_softmax 并保留 max/reduce 的 NaN 传播标记；GraphIR 的显式签名由 91 物化。
# 新前端入口不等于所有后续优化已通用：40/34/3 等仍有各自的结构或 ABI 限制。
# Python API 还有一层 PipelineConfig（Frisk/python/frisk/pipeline.py）：
#   JSON 的 options 映射为 FriskExe 参数，environment 只接收 FRISK_* 字符串；
#   它不定义另一套 Pass 顺序。input/output/emit/threads/block-warps 等由 compiler/DSL 管理。
#   graphir_to_llvmir 先独立调用 --emit=block-ir 保存 BlockIR，再以 block_ir 输入和
#   config.flags(opt_level) 编译 LLVM；具体命令见 Frisk/python/frisk/compiler.py。
#   Python 默认 wmma-layout=3.3，而裸 FriskExe 默认 shuffle；两者不可混用来解释结果。
#   Python 默认 copy mode=legacy、math=strict；opt_level=3 才默认 llvm-opt=3，
#   其余级别默认 llvm-opt=0，显式 options 可覆盖。不存在自动选择“最佳优化组合”。
#   AutotuneSpec/compile_candidates 只是枚举笛卡尔积并编译，正确性检查和计时由调用方完成。
# 静态模板可由 generate_block_ir.py 生成；动态示例为 blockIR_causal_dynshape.mlir，
# 不能把静态生成器的 --shape 当作运行时 qLen/kvLen ABI。
#
# 前端写的是“对矩阵做计算”；后端需要知道“哪个线程读写哪个地址”。
# 42~45 先整理函数、参数维度、循环和存储空间；46 换 kernel 外壳，47 转换里面的算子。
# 49 把可以衔接的 block 合在一起；50 再展开外壳，形成普通函数、循环和 block tile。
# 此时 GEMM 仍表示一块矩阵的乘加，还没有把工作拆成每个 lane 的具体指令。
# 49 与 36 不同：49 融合 block 的数据流；36 把 GEMM 后的加法并入累加器。
# 第 3 项处理旧 attention 输入的 K 轴顺序；已有明确参数布局的输入无需再规范一次。
#
# ---- 4C. Layout 分析 / LowerInfo 推断（52、55，重点）----------------------
#
# Layout 不只是“行优先还是列优先”，还包括“矩阵元素由哪个线程持有”。
# LowerInfo 可以理解为某个值在某个操作处的线程分工表，主要记录：
#   1. 矩阵乘指令要求的基础布局：一条 MMA 里每个 lane 提供哪些 A/B/C 元素。
#   2. block 内 wave 如何分工；一条指令覆盖不完时，重复多少次才能算完 tile。
#   3. 每个线程持有多少数据，以及线程编号/循环下标如何换算成矩阵的行列坐标。
#   4. 归约只在本线程完成，还是需要同 wave 的 shuffle，或跨 wave 的 LDS 通信。
#
# 推断过程：
#   GEMM 的硬件布局作为起点
#       → 沿 copy、逐元素计算、reduce、循环携带值等向前/向后传播
#       → 收集并协调不同使用点的布局要求
#       → 必要时插入 convert_layout，让前一步的输出接得上后一步的输入。
# 举例：QK 产生 S → softmax 产生 P → P 作为 PV 的 A 输入。
# QK 输出布局和 PV 输入布局可能不同，即使都是同样大小的矩阵，也不能直接当作同一种布局。
# 若数据只需在同 wave 内重排，可规划 shuffle；不能这样完成的转换可能需要 LDS 和同步。
# 55 包含 insertConvertLayoutOps、WMMA C 布局衔接、逆转换消除和
# planWmmaLayoutConversions；后者会把可证明的 wave 内重排记录为 shuffle_plan。
# 14 接着尝试把循环里反复发生的布局转换移到循环外，减少重复通信。
#
# 为什么表中出现两次 LowerInfo？
#   第一次在 PromoteGemmMatrixLoads 内：先知道 GEMM 需要的线程分工，才能选矩阵读。
#   第二次在 ConvertFriskBaseToFragmentIR 内：重新分析当前 IR，生成完整 fragment 布局。
#   第 6 项还会在推断前设置 WMMA 布局偏好，推断后协调归约布局和实际转换。
#   两次分析服务于不同阶段；不能把第一次的分析结果当作后续一直有效的缓存。
#
# LowerInfoAnalysis 是内部分析组件，不是当前独立运行的 frisk-layout-infer Pass。
# 分析负责给出布局信息，插入转换和展开代码由调用它的转换流程完成。
# 它也不是全局最优布局搜索器：要满足硬件规则、线程数、使用点约束和所选布局方案。
# 需要推断的计算通常要求 GEMM 起点；单纯显式搬运等路径可以跳过这项推断。
#
# ---- 4D. 前置规范化、存储版本化与调度（85、84、51、53、56）------------------------
# 以下三阶段描述存储/调度契约；当前驱动还在 85 与 84 之间按条件调用 88。
# 86/87 更早拆分尾块并证明 IO；88 外提带 full/tail 保护的循环不变输入，见第 5 部分。
#
# PreparePipeline → MultiVersionBuffer → AutoPipeline 是三个独立 Pass：
#   85 负责有界展开和递推规范化；84 建立存储；51 消费已有存储并安排调度。
#   S = buffer slots：84 为每个搬运分配多少个逻辑 LDS 版本；
#   D = prefetch distance：51 提前多少轮搬运；D=0 不改循环，D>0 才生成循环预取。
# 下文 S/D 示例表示“存储之后再调度”的组合效果，不表示 AutoPipeline 自行分配版本。
# 例如 S=2、D=0：搬 tile0→槽0、等待、计算；搬 tile1→槽1、等待、计算；
# 下一轮再用槽0。copy/wait 相对计算的位置不变，不生成序言或跨轮任务队列。
# S=2、D=1：先搬 tile0；等 tile0 到达后发出 tile1 搬运并计算 tile0；
# 等 tile1 到达后向空闲槽发出 tile2 搬运并计算 tile1，退出时等待剩余任务。
# 真正的重叠发生在硬件执行期间；提前发出 DMA 不代表数据已经到达。
# 单独增加版本数不保证提速，还会改变 LDS 占用和选槽开销；收益需要目标 GPU 实测。
#
# 两个 Pass 共用 LoopBufferPlan 的候选遍历、所有权、生命周期和同步基础分析。
# 84 通过 buildVersionedLoop 物化版本；51 在已有 family 上通过 buildPrefetchLoop 调度。
# 可以先运行版本化、保存/重新读取 IR，再运行预取；调度不会增加或重分配版本。
# pipeline.buffer_versioned 阻止重复版本化，但允许 51 消费；pipeline.scheduled 阻止重复调度。
# 调度无法证明安全或容量不足时保留串行存储结果；物理 LDS 偏移仍由后端规划。
#
# 循环之外还有独立的直线 V 流计划（--v-double-buffer=1）和跨 bn K0 计划
# （--cross-bn-k0=1）；它们不要求循环 hint，可触发内层提前展开，详见 4D.2。
# --auto-pipeline-distance=0 只控制标记循环的路径，不关闭这两项其他能力。
#
# ---- 4D.1 独立循环存储与预取：共享分析，分开物化 ------------------------
# 84 调用 applyLoopBufferStorage；51 调用 applyLoopPrefetchSchedule。
# 两者在 LoopBufferPlan.cpp 共用 applyLoopPlans / analyze，但不再以 D=0 作为另一个 Pass 的替身。
# LoopBufferStorage.cpp 管分配、版本访问器与 family 校验；LoopBufferPlan.cpp 保留循环预取构造。
# 原 applyLoopBufferPlans 和按 distance 分支的 build() 已删除，旧功能迁移而非保留重复路径。
# 实现不会搜索最优槽数/预取距离，也不会重排 GEMM/softmax 的计算依赖。
#
# 配置入口与优先级：
#   循环 frisk.pipeline_hint=N：兼容旧行为，默认 S=N、D=N-1；unit 标记取 2。
#   循环 frisk.buffer_slots=S：单独指定槽数；没有 pipeline_hint 时默认 D=0。
#   MultiVersionBuffer 的 slots=0 表示按属性取值；AutoPipeline 的 prefetch-distance=-1 按 hint 推导。
#   S 的优先级：非零 slots > frisk.buffer_slots > frisk.pipeline_hint；51 读取已物化的 pipeline.slots。
#   原 AutoPipeline 的 buffer-slots 选项已移除；不能让调度 Pass 重新覆盖容量。
#   D 由非负 prefetch-distance 覆盖；否则取 hint-1，无 hint 时取 0。
#   仅有 hint=1、没有 buffer_slots 时仍关闭循环路径，即使设置了全局覆盖参数。
#   未标记循环不成为候选；选项不会自动给所有循环加标记。
#
# 独立工具示例（输入为 Frisk Base，循环路径须有上述标记且为 affine.for）：
#   ThreadTilingTest input.mlir --frisk-prepare-pipeline -o prepared.mlir
#   ThreadTilingTest prepared.mlir --frisk-multiversion-buffer='slots=4' -o storage.mlir
#   ThreadTilingTest storage.mlir --frisk-auto-pipeline='prefetch-distance=1' -o scheduled.mlir
#   可以省略无需展开的准备阶段，也可以停在存储阶段。最后一条使用已有 4 槽，只提前 1 轮。
#   若同时处理 V/K0，分别给存储和调度 Pass 添加 double-buffer=true cross-iteration=true；
#   两个 Pass 的选项可以独立设置；只启用调度而没有对应存储声明，不会凭空生成存储。
#
# FriskExe 保持旧命令兼容，尚无三个 Pass 各自的启停总开关：
#   --auto-pipeline-slots=S → 84 的 slots；默认 0 代表按标记取值，不是关闭。
#   --auto-pipeline-distance=D → 51 的 prefetch-distance；默认 -1；0 只关闭循环预取。
#   --v-double-buffer=1 → 84 / 51 / lower-frisk-fragments 的 double-buffer=true。
#   --cross-bn-k0=1 → 84 / 51 / lower-frisk-fragments 的 cross-iteration=true。
#   未消融时，27/32 任一开启才插入 85；84/51 在非 CP-SAT 路径调用，是否改写由标记/选项决定。
#   因此 FriskExe 暂不能单独要求“只展开”或“V/K0 只做存储，不做调度”；独立工具可以。
#   --pipeline=0|1 仍只控制手动 stage/order 路径，0 不关闭上述启发式流程。
#
# 循环 hint 是什么时候加上的？当前有两条输入路径，这个分支只消费标记：
#   路径 A：输入里已经有要流水化的循环。
#     手动在 scf.for/affine.for 上写 frisk.pipeline_hint=N，或由 TuneAttention.py
#     的 prepare_input 按 pipeline-stages=N 给选定的 scf.for 添加它。
#     ConvertScfForOp 等循环转换保留 pipeline_hint / buffer_slots；不是在这里自动选 S/D。
#   路径 B：输入还是 full-D Attention，QK 分块循环尚未生成。
#     先在 Attn_p2 kernel 上指定 frisk.qk_pipeline_hint=N（注意多了 qk_）。
#     TuneAttention.py 的共享 QK 输入路径也把 pipeline-stages=N 写到这个 kernel 属性。
#     FriskExe 在转换 kernel 前暂存该属性，ConvertFriskToBase 后写回 func。
#     第 40 项 TileAttention 的 tileQK 创建 QK 归约分块 affine.for 时，才将它写成
#     循环属性 frisk.pipeline_hint=N；成功分块后删除函数上的 frisk.qk_pipeline_hint。
#     若 QK tile 等于完整归约维度，tileQK 不创建新循环，也就不会通过此路径添加循环 hint。
#
# 因此共享 QK 主线的传递顺序是：
#   输入/调优脚本：kernel.frisk.qk_pipeline_hint=N
#     → FriskExe 保留到 Frisk Base func
#     → TileAttention：新 QK 循环.frisk.pipeline_hint=N
#     → PromoteGlobalToSharedAsync
#     → MultiVersionBuffer：读取循环 hint/槽数，建立版本并保留 hint
#     → AutoPipeline：读取距离和已建立的存储，检查并尝试预取调度。
# 没有输入 hint 时，TileAttention 不会自行猜测预取深度，AutoPipeline 也不自动标注所有循环。
# TuneAttention 的 pipeline-stages=keep 保留输入、none 删除标记、1 保留关闭标记；
# --pipeline=1 是另一套显式 stage/order 调度入口，不负责添加这里的 hint。
# 源码定位：TuneAttention.py::prepare_input；src/main.cpp 的 qkPipelineHint 保存/恢复；
# TileAttention.cpp::tileQK；DeepgengraphToFrisk.cpp 中的循环 hint 复制。
#
# 第一步：两个入口分别收集标记循环（共用 applyLoopPlans）。
#   从内向外收集 pipeline_hint / buffer_slots，校验格式；存储侧确定 S，调度侧确定 D 并读取容量。
#   两种属性都要求正整数；只有 pipeline_hint 接受 unit。属性为 0、负数或不支持的
#   格式会让 Pass 失败；选项 slots<0 或 distance<-1 也报错。
#   目标必须是 Frisk Base affine.for；尚未转换的 scf.for 会跳过。
#   FriskExe 在 PromoteGlobalToSharedAsync 之后、PromoteGemmMatrixLoads 之前调用它；
#   D>0 可将合格的同步 frisk.copy 转成异步搬运；D=0 保留同步 copy。
#   CP-SAT 模式跳过 85/84/51 全部三个启发式 Pass；循环标记和 --pipeline=1 是独立入口。
#
# 第二步：先检查循环本身能不能处理（LoopBufferPlan::analyze，两条路径共用）。
#   a. 不能覆盖已有 pipeline.stage/order/scheduled，也不能越过祖先的 buffer_versioned 归属。
#      自身 buffer_versioned 是 51 的必要输入；84 遇到它直接跳过，51 已 scheduled 时也跳过。
#   b. 循环边界和所在控制流必须能证明对整个 block/workgroup 一致，不只是 warp/wave 内一致。
#      所有线程必须参与同一轮的集体等待/同步；不能只有部分 wave 进入或迭代次数不同。
#      这要求同步点的参与和顺序一致，不要求每个线程的数据、地址或所有计算路径都相同。
#
#      当前检查有三个不同层次（isInBlockUniformControlFlow / isCollectiveLoop）：
#        循环边界：lb/ub（scf 外层循环还包括 step）必须通过 isBlockUniform。
#          常量、标量函数入口参数、block_id/block_dim/grid_dim，以及由这些值构成的
#          受支持 arith/affine.apply 表达式可通过；共同执行的外层循环 iv 也可通过。
#          thread_id、load 结果、循环携带的计算值不被证明为一致，即使实际数据恰好相同。
#        外层控制流：目标循环必须直接位于单 block 函数入口，或仅嵌在通过检查的
#          scf.for/affine.for 中。当前任何外层 if 都不接受，不会再分析 if 条件；
#          所以 if tid<64 包住循环会跳过，连 if block_id==0 包住循环也会保守跳过。
#        循环体内部：这个检查不递归禁止所有 if tid，也不禁止使用 thread_id。
#          例如所有线程执行同样的循环，体内按 tid 分支做纯算术，再回到共同同步点，
#          不会仅因分支条件含 tid 就被这一项拒绝；仍需通过 safeEffects 等其余检查。
#          特别是预取缓冲的直接读者必须在循环体顶层，不能移到这个 if 内，
#          也不能在分歧路径插入本 Pass 不支持的同步或外部写入。
#      因此“warp 内不分歧”不够，但“出现任何 tid 相关 op 就拒绝”也不符合当前实现。
#   c. 1<=S<=64、0<=D<=63，且 S>D，保证当前发射顺序不覆盖活跃版本；
#      D>0 时还要求 D*step 不溢出。64 是代码体积上限，不是性能建议。
#   d. 不支持 memref 类型的循环携带结果，避免跨轮指针别名难以证明。
#      普通标量/vector 的累加状态可以保留，例如每轮更新的 sum、acc。
#   边界不要求全是编译期常量，但需要满足上面的 workgroup 一致性要求。
#
# 第三步：找出可预取的整块搬运，并检查地址（analyze / address）。
#   只扫描循环体顶层的 async_copy_gm_to_shm 或表示完整拷贝的 frisk.copy。
#   候选必须满足：源是 GM（地址空间 1），目的地是 LDS（地址空间 3）；
#   tile 形状静态、源/目的形状及元素类型相同；84 要求目的地由循环体内 alloc_buffer 分配。
#   51 则通过 recoverVersions 恢复已分配在循环外的 family，校验各槽完整、支配循环且没有逃逸，
#   并验证选择器确为基于原 lb/step 的迭代序号取模；仅有元数据不能授权任意描述符重绑定。
#   同一目的缓冲不能登记两次；已有 frisk.source_map 的异步搬运拒绝，
#   因为此时已涉及物理 packing，AutoPipeline 应在那之前安排逻辑 tile 的流水。
#   没有找到合格搬运，就不改写这个循环。
#
#   地址可以随当前循环下标 iv 变化，也可以依赖循环外的值；
#   D>0 时，例如 K[iv * stride] 可以提前算出 K[(iv + D*step) * stride]。
#   只有 D>0 才要求源地址不依赖本循环 iter_arg，且可以安全提前计算：
#   循环内地址表达式须在顶层、没有 region，所有输入通过检查，不能依赖副作用。
#   D=0 没有未来地址，可以保留依赖标量递推状态的当前轮地址；其余安全检查仍需通过。
#   所以“可提前计算地址”不等于“地址完全不随循环变化”。
#
# 第四步：确认缓冲读写和异步任务不会逃出当前迭代（analyze / safeEffects）。
#   每个预取缓冲及 copy 返回的句柄，只能被同一循环体顶层、位于 copy 之后的
#   直接读者使用，例如 GEMM、部分 Frisk 算术、memref/affine load、作为源的 copy。
#   不能把它作为循环结果传出去、生成未受支持的别名、再次写入，或放到嵌套分支里读。
#   每块缓冲至少要有一个直接读者；异步 task 只能交给当前循环体内的 wait_buffer_ready。
#   对每个异步读者，都必须已有位于“发射之后、读取之前”的匹配 wait。
#
#   接着检查整个循环体：允许已知的计算、只读操作和能证明安全的局部写入；
#   拒绝写外部内存、未知副作用，以及无法处理的同步/region。
#   普通 scf/affine 的 if/for 会递归检查，但其中不能藏着不受支持的预取缓冲使用。
#   causal MaskOp 可以保留，前提是其内部所有操作都没有内存副作用；mask 仍在原轮计算。
#   这些是当前实现的保守规则，不是完整的通用别名分析或任意循环流水调度器。
#
#   以上 analyze 阶段只收集信息，不修改 IR。任何一项证明失败，就输出
#   “automatic pipeline skipped: 原因”并保留各自输入；通过后才物化该 Pass 的变换。
#   这与第一步的非法 hint 不同：非法 hint 是报错，合法但不支持的循环是跳过。
#   已标记版本化的循环若缺失有效 pipeline.slots，也会报错，不能当作普通不支持候选。
#
# 第五步：84 独立物化存储，51 消费该结果；以下不是二选一的分支。
#   allocateVersions 将每个候选搬运的 alloc_buffer 复制为循环外的 S 份，
#   分配和搬运关联 pipeline.buffer_family，各版本标记 pipeline_slot=0..S-1；共 T*S 个缓冲。
#   每份 tile 为 B 字节时，单个搬运的逻辑容量为 S*B；此处不决定物理偏移或跨区域复用。
#   存储与预取阶段都通过存储访问器按 j=(iv-lb)/step 选当前槽 j%S，而不是直接用 iv%S。
#   selectVersion 用 scf.if 返回所选缓冲描述符，不为每个槽复制一套 GEMM。
#
#   存储阶段：buildVersionedLoop 保留原循环上下界、step、iter_args，以及原 copy、
#   copy-result alias 和精确 wait 的相对顺序；只把缓冲用途替换为当前槽并删除原 alloc。
#   同步 copy 不转为 async；无预热、未来地址、task FIFO 或循环后新增 drain。
#   循环体末尾添加 block 同步并标记 pipeline.storage_release，结束旧版本及最后一轮的读者生命周期。
#   版本选择计算标记 pipeline.storage_index，供调度验证后重建；成功后保留输入 hint，写
#   pipeline.buffer_versioned、pipeline.slots=S、
#   pipeline.prefetch_distance=0，不写 pipeline.scheduled / pipeline.num_stages。
#   仅有 buffer_versioned 不会触发 SimplifyLoopControl 默认展开；
#   若另有 frisk.simplify_loop，仍按第 9 项的条件处理。
#   版本化本身不证明 barrier 冗余，删除同步仍需下游生命周期/依赖证明。
#
#   调度阶段：D=0 直接保留上述循环；D>0 先校验已有存储，失败时保持该存储结果。
#   buildPrefetchLoop 不再调用 allocateVersions；通过存储访问器把 tile 0..D-1 发往对应版本，形成预热。
#   每次预热都有边界检查，零轮不发 DMA，短循环不越界；越界返回 async_task_completed。
#   issue 克隆必要的源地址计算，以目标下标替换 iv；同步 copy 在此转为 async copy。
#   以下第六/七步仅适用于 D>0。
#
# 第六步：重建稳态循环，使用任务 FIFO 和环形槽（buildPrefetchLoop / selectVersion）。
#   新 affine.for 保留原上下界、step 和原 iter_args，在后面追加 D*T 个 task。
#   FIFO 就是“先进先出的任务队列”：每组 T 个 task 对应同一轮的所有输入搬运。
#   队首对应当前轮的数据，后面是尚未消费的未来轮；队列深度是 D，缓冲槽数是 S。
#   令 j=(iv-lb)/step，j 是从 0 开始的迭代编号，不是原始 iv：
#       当前读取槽 = j % S
#       未来写入槽 = (j + D) % S
#       未来数据下标 = iv + D * step
#   因此非零/负的 lb、step>1 都不能直接拿 iv%S 选槽。
#   selectVersion 用 scf.if 返回所选缓冲的描述符；不会为每个槽复制一份 GEMM。
#
#   每轮严格按下面的顺序生成：
#     ① wait 队首的 T 个 task，确保当前 tile 可读。
#     ② sync_threads_in_block，让所有线程都结束上一轮对旧槽的读取，才允许覆盖旧槽。
#     ③ 若未来 tile 存在，向未来槽发出它的搬运；否则返回 completed task。
#     ④ 执行原循环体的计算，把原缓冲/句柄替换成“当前槽”，原 iter_args 接到新循环上。
#        原预取 copy、旧 wait 和存储选择/释放脚手架不再复制；已有槽分配复用，其他计算保持顺序。
#     ⑤ yield 原计算结果，同时将 task 队列左移一组，尾部追加本轮新发出的 T 个 task。
#
#   为什么一定先 wait，再发未来搬运？
#   底层 wait 可能实现为“等待该 wave 所有在途搬运”。如果先发未来任务再 wait，
#   就可能把刚发出的未来任务也等完，再去计算，导致本想隐藏的搬运延迟重新暴露出来。
#   显式的 block 同步还保护旧槽的读者；不能只因当前 task 完成就认为所有旧读者都已退出。
#
#   未来 tile 的检查用 remaining=ub-iv，再比较 remaining>D*step；
#   只有条件成立的分支内才生成 futureIv，避免先算最后几轮的未来下标而溢出。
#   预热也使用剩余跨度和距离检查，支持少于 D 轮、尾部不足一个 step 等情况。
#
# 一个 S=3、D=2、总共 5 个 tile、只有 1 个搬运的例子（tX 表示 tile X 的 task）：
#   阶段        当前读取/等待       提前发出的搬运       计算后任务队列
#   预热        —                   tile0→槽0、tile1→槽1 [t0,t1]
#   第 0 轮     槽0，wait t0        tile2→槽2             [t1,t2]
#   第 1 轮     槽1，wait t1        tile3→槽0             [t2,t3]
#   第 2 轮     槽2，wait t2        tile4→槽1             [t3,t4]
#   第 3 轮     槽0，wait t3        不发射，返回 done      [t4,done]
#   第 4 轮     槽1，wait t4        不发射，返回 done      [done,done]
#   每一轮 wait 后都有上述 block 同步；第 1 轮重用槽0时，tile0 的读取已经结束。
#
# 用伪代码把 D>0 的核心串起来（仅说明顺序，边界检查使用上面所述的安全算法）：
#   slots = 读取并校验存储 Pass 已分配的 S 个版本  # 不新建槽
#   queue = [带边界检查地搬第 j 块到槽 j，j=0..D-1]
#   state = 原循环初值
#   for iv in 原来的循环范围:
#       j = (iv-lb)//step
#       wait(queue[0])                         # 一组 T 个任务
#       block_barrier()                       # 保护将被覆盖的旧槽
#       future = guarded_issue(iv+D*step, slots[(j+D)%S])
#       state = 原计算(state, slots[j%S])     # 例如原来的累加/softmax 递推
#       queue = queue[1:] + [future]
#   wait(queue 中全部剩余任务)
#   return state
#
# 第七步：明确收尾、替换旧循环（buildPrefetchLoop 尾部）。
#   在新循环后对全部 D*T 个出口 task 分别生成 wait_buffer_ready。
#   即使边界分析可推断它们通常已经是 completed，也仍保留显式完成关系，
#   让后续共享内存活跃性分析能证明任务已经结束，进而判断前后区域能否复用存储。
#   这不代表 S 个轮换槽可彼此合并：流水内部它们的生命周期仍可能同时重叠。
#   新循环写 pipeline.scheduled、pipeline.num_stages=D+1、pipeline.slots=S、
#   pipeline.prefetch_distance=D，移除 pipeline_hint / buffer_slots / buffer_versioned；
#   对外仅用原数量的计算结果替换旧结果，再删除旧循环，新增 task 只用于内部收尾。
#   再跑一次本 Pass 不会重复改写成功生成的循环。
#   尾部通过条件发射和队列完成来处理，没有另外复制一套 GEMM/softmax 收尾循环。
#
# 如何对照代码或排查没有生效：
#   LoopBufferPlan.cpp::applyLoopBufferStorage / applyLoopPrefetchSchedule：独立入口，共用 applyLoopPlans。
#   analyze / address / safeEffects：共用候选搬运、消费者及副作用检查，D>0 额外检查未来地址。
#   LoopBufferStorage.cpp：allocateVersions / selectVersion / recoverVersions / buildVersionedLoop。
#   LoopBufferPlan.cpp::buildPrefetchLoop / protectReaders：消费已有版本，生成预热、FIFO、出口 wait。
#   FriskOps.cpp::AllocBufferOp::print 保留 family/slot 等附加属性，避免保存 IR 时丢失存储契约。
#   check_pipeline_pass_split.py 验证单独调用、跨进程序列化后串联、固定容量、损坏契约拒绝和幂等。
#   回归 check_multiversion_buffer.py 覆盖独立 S/D、D=0 原顺序和递推地址、延迟 DMA、
#   负/非零/极值 bounds、槽位复用、拒绝路径、串联组合与幂等性；
#   check_auto_pipeline.py / check_auto_pipeline_shm_reuse.py 继续覆盖预取及出口存储复用。
#   CPU 模型不说明 GPU 的实际重叠程度或加速比。
#
# ---- 4D.2 前置展开、直线 V 流存储/调度契约与后端分工 ---------------------
# 本例 vo-tile=32 将 V/O 拆为 4 个直线 slice，并没有创建一个 V 循环。
# PreparePipeline 先展开有 frisk.loopUnrollFull=true 的内层 QK 循环，保留外层 bn。
# 先将 legacy copy-to-vector iter_arg 更新恢复为显式 SSA，再展开并清理临时 carrier；
# 否则会丢失累加递推，或让人工引入的 cast 边界影响布局推断。
# 单循环最多 64 次、累计最多新增 65536 个操作；有 pipeline_hint / buffer_slots，
# 或已有显式调度/版本化归属的循环保留。
# Q0/K0～Q3/K3 与 V0～V3 在同一 block 内可见，候选搬运流按源存储分别分析；
# 当前双缓冲契约每 block 选择一个合法末尾流，其余搬运仍走依赖/别名检查的调度。
# FriskExe 将 --v-double-buffer=1 同时传给 84、51 和后端的 double-buffer 选项；
# --pipeline=0、没有循环 hint 时，这条路径仍可工作。CP-SAT 模式跳过全部早期启发式 Pass。
#
# MultiVersionBuffer.cpp::planSharedCopyStream 在同一 block 内识别 2~32 个 GM→shared copy：
# 要求同源、形状匹配、独立 owned allocation、直接 GEMM B 消费者，
# 并检查控制流一致性、读者与副作用。成功后给 DMA 写 frisk.shared_buffer_plan：
#   [member, count, slots, slot]，本例为 [0,4,2,0]、[1,4,2,1]、[2,4,2,0]、[3,4,2,1]。
# AutoPipeline.cpp 消费存储声明，重新验证发射依赖、地址可用性和调度归属，再写
#   frisk.shared_pipeline_plan = [stage, count, issueAfter]，不再包含槽号。
# 本例为 [0,4,-1]、[1,4,0]、[2,4,1]、[3,4,2]；stage 编号仅在当前 block 内有效。
# 两个阶段均保留串行流顺序及独立分配；存储侧的逻辑槽声明不等于已完成物理 LDS packing。
#
# 随后 Fragment/Thread 调度保护这个契约；其中 stage 0 的 issueAfter=-1
# 表示没有前一 V stage 的就绪锚点，仍允许既有 alias-checked 调度器安全前移首次 DMA。
# 所有 wait 和其余 stage 的 DMA 都继续受保护；显式调度、同步、其他搬运、
# 未知副作用、源写入或目的访问仍限制前移，不能把“首发无锚点”理解成任意移动。
# 将 V0 也完全冻结会丢掉最后一段 QK 对 V0 DMA 的延迟掩盖；历史修复见第 6 部分第 10 条。
#
# SharedMemoryPlan.execution 分别校验存储与调度契约，结合真实 DMA、matrix reader、
# task readiness、别名活跃期和原 LDS 预算验证后，才建物理池、落实 handoff 和 DMA 移动。
# 本例 4 个 V stage 使用两个 8192 B 槽，整个 kernel LDS 仍为 16384 B。
# 证明失败时保留普通分配/安全调度；不重新发现没有早期标记的 V 流。
# 因此单独启用 lower-frisk-fragments 的 double-buffer=true 不等价于完整 FriskExe 路径。
#
# --cross-bn-k0=1 同时启用 MultiVersionBuffer / AutoPipeline / execution 的 cross-iteration。
# 84 在首 DMA 写 frisk.cross_iteration_buffer=[1,0]，表示旧读者结束后跨轮复用同一个槽。
# 51 用 frisk.cross_iteration_plan 标记外层循环，cross_iteration_issue 标记首 DMA，
# cross_iteration_anchor 标记末片 DMA（后两者同样以 frisk. 为前缀）；等待点由 task 恢复。
# execution 的 collectCrossIteration 消费并验证契约，不再自行寻找未标记候选；
# materializeCrossIteration 落实首次/下一 bn 的 K0、原 bounds/step guard、
# loop-carried task、inactive completed task、exit drain 和跨轮生命周期，详见第 32 项。
# 代码：Pipeline/{PreparePipeline,MultiVersionBuffer,AutoPipeline}.cpp；
# Pipeline/SharedPipelinePlan.h（include 目录）；
# Analysis/SharedMemorySchedule.cpp；FriskToBase/FriskFragIRReorder.cpp。
#
# ---- 4D.3 三种调度入口的区别 --------------------------------------------
#   启发式 85 →（按条件 88）→ 84 → 51：前置展开/输入保留、建立存储、消费存储并调度。
#       84 可单独运行；51 的 D=0 不改变循环，D>0 才预取；V/K0 时间计划由各自选项控制。
#   53 PipelineSchedule：给 pipeline.stage/order，按已有分级和顺序展开流水。
#       stage 表示提前多少级安排，order 表示稳态内发射顺序；生成预热/稳态/收尾。
#       FriskExe 的 --pipeline=1 会调用已有 attention 标注逻辑，再运行这个 Pass。
#       它和 AutoPipeline 的 hint 是独立开关，不应当成同一个选项。
#   56 ScheduleJSON / CP-SAT：在 Fragment 阶段建立依赖/资源约束调度图，导出给外部求解器；
#       导入时先校验再应用。它是驱动流程，不能只在 Pass 列表中加一个名字就完成求解。
#       当前在第 10 项之后，替代第 11 项；与 --pipeline=1 互斥，并跳过 85/84/51。
#       --cpsat-stop-after=1 可在该阶段结束；否则继续 lowering，并保护导入的顺序。
#
# ---- 4E. Fragment、共享内存和线程代码如何接起来（6~16、57~60、78）---------
#
# 6：把“算整块矩阵”拆成带类型、布局的小片段（fragment），此时仍方便调整计算顺序。
# 28：联合考虑所有读者/写者，选择 LDS 元素排布、打包方式、swizzle 和合法 DMA 宽度。
#     swizzle 是有规则地重排地址，目的是减少多个 lane 同时挤向同一 LDS bank。
# 37：把“等数据准备好”尽量放到第一次真正使用附近，让等待前还能做别的工作。
# 7~11：融合累加器、调整片段顺序、简化小循环、保留不变片段、提前搬运。
#     统一入口 80 在 reorder 之前先按开关执行 22 的延迟 lane sum。
#     34 的滞后基准改写和 83 的 mask bypass 已在 BlockIR 执行，34 仅用于非 CP-SAT。
# 12：分析共享数据“从何时开始到何时结束仍可能被使用”，不是这里就直接分配物理槽。
# 57：在 fragment/thread 两处报告同时活跃的数据量；用于找寄存器压力峰值。
#     这是估算和诊断，不会自动减少寄存器，也不等于机器码最终的 VGPR 数或 spill 结果。
# 13：将 fragment 计算、归约和布局转换展开为每个线程的向量计算与通信。
#     22 的 lane_reduce_frag 在出口只做跨 lane 求和；34 的 wave_any 在此变成 ballot。
#     34 的慢路径仅做寄存器计算，GEMM、load、DMA 与同步继续由原有调度流程处理。
# 58：去掉连接 block/线程两种表示的临时桥接；要求线程形状和布局都能对上。
# 15：根据已经展开的真实访问，落实物理 LDS 与任务生命周期；其中：
#     78 先把已选的 packing/swizzle 应用到分配及所有别名访问，保证搬入和读出一致；
#     非 CP-SAT 路径还会重排 async copy、检查循环回边同步，再规划最终存储复用。
#     27/32 同时消费 MultiVersionBuffer 的存储契约和 AutoPipeline 的发射/依赖契约。
#     两项均关闭时仍要落实基本存储；V 逻辑规划前移不意味着整个 execution 前移。
#     CP-SAT 路径落实导入的存储安排或按最终活跃期分配，并补充必要的交接同步。
# 59：把共享分配、矩阵乘和 block 同步变成后端能接收的形式，并整理 kernel 信息。
# 16：进一步展开/整理线程 IR；是否在展开后重排由 reorder-after-unroll 控制。
#
# 第 60 项归组的标准步骤包括 BufferLoopHoisting、BufferHoisting、LICM、
# AffineLoopNormalize、BufferDeallocationSimplification、LoopFusion、
# AffineScalarReplacement、Mem2Reg，以及转换后反复运行的 canonicalizer / CSE。
# 白话说：把不变的事移出循环、消掉不必要的临时存储、把同一个表达式只算一次。
# 项目实际使用 VectorSafeCanonicalizer：关闭一个已知不安全的向量转换规则，
# 其余规范化仍保留。CSE 是消除重复表达式，不是新的 Attention 算法优化。
#
# ---- 4F. 最后如何变成 LLVM IR（61~77）------------------------------------
#
# 61/62 先落实异步任务与 lane 通信，让 18 能看到其中不随循环变化的准备工作。
# 63/64 是两段 PassManager 流程：先展开 affine，再逐步处理控制流、内存、GPU 和向量。
# 64 入口先由 91 物化 signature ABI，再由 89 检查 legacy 动态 ABI；随后 65 修正地址空间，38/39 清理同步，66 转换通用操作，
# 79 把调度边界降为 llvm.amdgcn.sched.barrier（见 4H），67 填 GPU 属性，
# 68 选择 ROCm/NVVM 表达，69 完成向量 lowering。
# 这里得到的 LLVM dialect 仍在 MLIR 里；70 才导出真正的 llvm::Module。
# FriskLLVMTranslation 同时说明哪些 MMA 是寄存器计算、哪些锚点必须保留，
# 避免 LLVM 误删或错误移动；这类正确性信息不受 llvm-cleanup=none 影响。
#
# 71 已在 ThreadIR 预取普通 GM packet；LLVM 阶段只有可选的 LDS 复用 73。
# 两者均受各自开关和预算控制，不能算作默认必经优化。
# 72 保护跨轮预取前的分母求和，23 缩短值需要被保留的时间，以降低寄存器压力。
# 75 按 dma-export 选择 lowerWideAsyncDMAToBufferAsm、splitFullWaveAsyncDMAToDwords
# 或 lowerWideAsyncDMAToHCU 等导出方式，并保护异步搬运源地址。
# 动态 asm128 在启用 export canonicalization 时先运行一次 76，再证明局部 DMA 窗口。
# 然后做 25 的 late 清理、按需执行 76、再次检查 72，最后由 77 运行常规 O3。
# 输出 .ll 只完成了 LLVM IR 导出；生成 GPU 机器码和运行 kernel 是之后的工作。
#
# ---- 4G. 独立入口与未接入主线的名字，避免误读源码 --------------------------
#
# ConvertFriskBaseToThreadLevelIR：可直接从 block 降到 thread 的另一条路径；
#     FriskExe 主线采用第 6 → 13 项的 fragment 中间层，不会再串行运行此直接路径。
# PlanWmmaLayoutConversions、SinkWaitBufferReady、PackSharedMemory 有独立 Pass 入口；
#     主线分别在 55、37、78 所属流程内调用对应实现，不额外再跑一遍独立 Pass。
# FriskCanonicalize / FuseBlockOpWithDTypeConvertOp：不是 FriskExe 当前调用的 49；
#     前者 dtype 融合仍未完成，后者有实现但没有接入此主线。
# frisk-layout-infer：Pass 定义已注释；现在应查 LowerInfoAnalysis 和第 5/6 项。
# frisk-overlap：目前是占位；不能把它算作已经实现的流水优化。
# ExecutionOpInterface：操作共同提供的执行语义查询，辅助判断能否移动/融合，
#     是基础设施而非单独 Pass；更详细说明见本部分末尾。
# ThreadLazySoftmaxBase：旧 ThreadIR 输入的兼容入口；FriskExe 已改用第 34 项的
#     BlockLazySoftmaxBase，不在后段重复改写。ThreadDeferLaneSum 的 f32 入口也仅兼容旧输入。
# prefetchMMACFragments：实现、调用和 --frag-prefetch / --frag-prefetch-words 已删除；
#     当前 LDS 预取使用 29/31，普通 GM packet 预取使用 71，LLVM LDS 复用仍为 73。
#
# 源码索引（以下相对 Frisk/）：
#   实际执行顺序：src/main.cpp；src/Conversion/ConvertToLLVM/LowerPipe.cpp。
#   LowerInfo：include/Analysis/LowerInfo.h；src/Analysis/LowerInfo.cpp。
#   布局与线程转换：src/Conversion/FriskToBase/FriskBaseToTheadlevelIR.cpp。
#   前置展开与存储：src/Pipeline/{PreparePipeline,MultiVersionBuffer,LoopBufferStorage}.cpp。
#   共享循环分析与自动调度：src/Pipeline/{LoopBufferPlan,AutoPipeline}.cpp；LoopBufferPlanInternal.h。
#   手动/外部调度：src/Pipeline/{PipelineSchedule,ScheduleJSON}.cpp。
#   存储落实：src/Conversion/FriskToBase/{FriskFragIRReorder,PackSharedMemory}.cpp。
#
# FriskExe 默认值（不是 ThreadTilingTest 独立 Pass 的默认值）：
#   pipeline=0；reorder=1（控制 16 的展开后重排）；pack-shared=1；wmma-layout=shuffle。
#   uniform-masks=0；fuse-mask-add=1；qk-tile=0 / vo-tile=0（自动选 tile）。
#   threads 的驱动后备值为 128；未显式传入时保留已有输入线程属性，不能据此认定输入都是 128 线程。
#   workgroup-group-size=0；reverse=false；query-axis=y；head-axis=x（与 reorder=1 独立）。
#   retain-fragment-words=0；pv-interleave=0；v-double-buffer=0；k-dma=128；
#   qk-interleave=0；pv-guard-group=-1；qk-guard-group=2；qk-prefetch-words=32。
#   k-lds-prefetch=0；k-tail-prefetch=0；softmax-fragments=off；cross-bn-k0=0；
#   mask-add-bypass=off；local-reduce=off；defer-lane-sum=off；causal-mask=off；
#   lazy-softmax-base=off；softmax-cvt-pack=off；math=strict；llvm-cleanup=both；llvm-opt=3。
#   prefetch-packets=0；lds-reuse-words=0；register-lifetimes=1。
#   auto-pipeline-slots=0（读取循环属性）；auto-pipeline-distance=-1（hint-1，无 hint 则 0）。
#   simplify-loop-control / simplify-bounded-affine / hoist-lds-bases /
#   hoist-lane-shuffles / coalesce-waits / elide-backedge-barrier 默认为 1。
#   local-reduce、defer-lane-sum 支持 off|legal|approx；mask-add-bypass 仅 off|approx。
#   mask bypass / local-reduce / defer-lane-sum 的 approx 均要求 math=approx；
#   math=mmac-recip 开启倒数优化，不许可这些 approx 改写。
#   softmax-cvt-pack=rtz 还要求 native exp2 路径（math=approx 或 mmac-exp2）；
#   strict / mmac / mmac-recip 下不改写，也不依赖 --register-lifetimes 开启。
#   未设置 FRISK_GM_TO_SHM_MODE 时通常为 legacy；启用 CP-SAT 时默认 async。
#   dma-pack=legacy；dma-export 在 async/hybrid 下默认 asm128，其余模式默认 split32。
#   math 可取 strict|mmac|mmac-exp2|mmac-recip|approx；只有 approx 同时选择 native exp2 与倒数优化。
#   本说明的 DMA 调度要求显式选 async，不能把表中调优值当作裸 FriskExe 默认行为。
#
# FriskExe 已支持 --名称=值；旧位置参数及 <input> <output.ll> 简写仍兼容。
#   名称：input / pipeline / output / reorder / pack-shared / wmma-layout /
#   math / threads / block-warps / register-lifetimes / uniform-masks /
#   prefetch-packets / fuse-mask-add / lds-reuse-words / dma-pack / dma-export /
#   qk-tile / vo-tile。例：--wmma-layout=b-permute 等价于旧值 3.3。
#   命名/位置参数混用时，位置编号不因命名项而前移；同一项重复指定会报错。
#   未指定 --threads 时保留输入线程属性；--qk-tile=0 / --vo-tile=0 各自选择自动值。
#   命名参数本身不改变优化或默认值；完整例见 causal_kv_shm_reuse_20261119/command.sh。
#   当前启动路径：Frisk/build/src/FriskExe --input=PATH --output=PATH.ll ...。
#   独立 Pass 工具：Frisk/build/src/test/ThreadTilingTest；历史回归脚本名中的 mytest 未改名，
#   如 check_mytest_named_options.py 应显式传入当前 FriskExe 路径。
#
# FriskExe 的三种流水入口：
#   启发式 85 →（按条件 88）→ 84 → 51（第 4/5 项之间）：27/32 任一开启时先展开标记内循环；
#     retention>0 且 pipeline=0 时再保留不变 block 输入；之后建立存储并按距离调度。
#     默认 hint=N 仍得到 S=N、D=N-1；D=0 保留存储结果，D>0 生成预取/FIFO/出口 wait。
#     V/K0 不要求循环 hint；FriskExe 的两个功能开关联动准备、存储、调度和后端，
#     尚无三个独立总开关。ThreadTilingTest 可单独调用/保存各阶段，详见 4D.1。
#   手动 --pipeline=1：第 40 项后标注 stage/order，第 5 项及 CSE 后由 PipelineSchedule
#     展开序言、稳态、收尾。AutoPipeline 尊重已有调度标记。
#   CP-SAT（--pipeline=0）：--cpsat-export / --cpsat-baseline / --cpsat-import 任一启用，
#     跳过 86/88 及 PreparePipeline、MultiVersionBuffer、AutoPipeline，87 仍调用。
#     第 7 项后仍跑 fragment 子流水的规范化、可选 22/9/10；
#     跳过 34、8、29/31、11（由 heuristic-scheduling=false 控制）。
#     在第 12 项前设置 cpsat.preserve_schedule，调用 processScheduleJSON，
#     展开所选外循环内的静态循环，在 FragmentIR 导出问题/基线或校验并应用外部解。
#     --cpsat-stop-after=1 到此为止。继续 lowering 时，15 依据解里的存储偏移或实际
#     生命周期落实 LDS 与交接同步；禁用 16 的展开后重排以及 ThreadIR 的 21/71/29/26/41/30/33。
#     第 22 项 approx 在调度前改变工作图，不再随 ThreadIR 优化一起禁用；i32 legal 兼容路径仍仅用于非 CP-SAT。
#     第 20 项不在上述禁用名单中：mask-add-bypass=approx 时仍由驱动调用；83 同样按自身条件调用。
#     secondLowering 仍执行 38，跳过 39。LLVM 在开启 23 时走保序的索引简化和地址重算，
#     跳过启发式预取、两次 25、分母锚定和最终 O3。
# 可选预取参数：ThreadPrefetchGlobalPackets 用 --prefetch-packets=1，LLVM reuseLDSFragments 用
# --lds-reuse-words=N。
# 可选分支补充（已列入 PIPELINE；按各自开关启用，不与主线混作默认链）：
#   PreparePipeline（85）→（按条件 88）→ MultiVersionBuffer（84）→ AutoPipeline（51）：在第 4/5 项之间运行。
#     无 pipeline_hint / buffer_slots 不走循环改写；与旧位置参数 pipeline=0|1 独立。
#     本例 --v-double-buffer=1 启用直线 V 流逻辑规划，不受循环 D=0 开关关闭。
#     共用分析允许内部全为无内存副作用操作的 causal MaskOp；有副作用/未知嵌套操作仍拒绝。
#     D>0 才有 FIFO / 出口 drain：显式 wait 闭合任务生命周期，供后端判断 Q/KV 存储复用。
#     S 个槽的生命周期仍可能重叠，不能仅凭 completed token 省略读者交接。
#   MultiVersionBuffer（84）：slots=N 控制标记循环；double-buffer / cross-iteration 声明 V/K0 存储。
#     保留原 copy/wait，在体末释放旧读者；既可单独运行，也可把输出交给 51 调度。
#   PreparePipeline（85）：独立入口 --frisk-prepare-pipeline；不隐含存储或调度。
#   ScheduleJSON / CP-SAT：--cpsat-export=graph.json / --cpsat-import=solution.json
#     或 --cpsat-baseline=baseline.json，在第 10 项后处理 typed Fragment 调度图。
#     求解器在外部生成 JSON，编译器校验后导入；启用时跳过 85/84/51、第 8/11 项，
#     以及会改变既定顺序的多项 Thread/LLVM 调度、两轮 25 和最终 O3。
#     第 83 项的 BlockIR mask bypass、第 22 项的 f32 延迟 lane sum 和第 9/10 项会改变工作图，
#     因此按各自开关在导出之前执行；第 34 项仍跳过。
#     LowerFriskFragments 仍落实存储，但关闭其双缓冲/跨轮预取选项；不再次另排一套流水。
#     secondLowering 的同一次 SynchronizationCleanup 仍做局部重复同步合并（38），
#     关闭依赖分析裁剪（39）；不再独立调用 BarrierOptimize。
#   PipelineSchedule：--pipeline=1（也兼容旧位置参数）时，按 pipeline.stage/order 展开
#     序言、稳态、收尾；在第 6 项之前，与 cpsat 启用模式互斥。
#   ThreadPrefetchGlobalPackets（71）：晚期 ThreadIR，21/22 的归约兼容阶段之后、
#     LDS/MMA/softmax 最终调度之前（--prefetch-packets=1）。
#   reuseLDSFragments：LLVM 中、23 之后，由 --lds-reuse-words=N 或旧位置参数开启。
# 具体选项与约束以 src/main.cpp、src/Pipeline/ScheduleJSON.cpp 为准。

# ---- 4H. 调度屏障 frisk.sched_barrier 的 allow-mask 契约（26/29/30/41/79）--
#
# 为什么需要它：29/26/41/30 这些晚期调度 Pass 只负责“把顺序排好”，但后面还有
# canonicalize / CSE / LICM / LLVM O3 会重新移动指令。过去靠“后续 Pass 不动它”
# 保序，一旦某一步把 MMA 或 DMA 挪出重叠区，排好的调度就失效、性能退回去。
# 现在这些 Pass 显式插入 frisk.sched_barrier 边界，把顺序写进 IR。
#
# 它不是什么：不是线程 barrier（s_barrier），不是内存栅栏，也不是异步完成等待
# （s_waitcnt / wait_buffer_ready）。它只是编译器调度边界，运行时没有代价。
#
# mask 的含义是“允许谁跨过去”（set bit = ALLOW），合法范围 0x0000..0x0fff：
#   0x001 ALU（聚合）   0x002 VALU   0x004 SALU   0x008 MFMA/WMMA（MATRIX）
#   0x010 VMEM（聚合）  0x020 VMEM read   0x040 VMEM write
#   0x080 DS（聚合）    0x100 DS read     0x200 DS write
#   0x400 transcendental（如 exp2）       0x800 LDSDMA
# mask=0 表示谁都不许跨。只使用叶子类：置聚合位会连带放行它保护的子类
# （例如置 0x010 等于把 VMEM read/write 一起放出去）。
#
# 因此代码里不直接写 mask，而是“按保护目的”算出来（barrier_mask::allowExcept）：
#   MEMORY = VMEM read|write | DS read|write | LDS_DMA = 0xB60
#   ALL    = VALU|SALU|MATRIX|MEMORY|TRANS                = 0xF6E
#   allowExcept(要保护的类) = ALL & ~要保护的类
# 各 Pass 的实际取值：
#   26/41 ThreadInterleaveMMAChains：保护 MATRIX|MEMORY → allow=0x406。
#       累加链分组和内存/DMA 次序固定，独立地址计算与寄存器算术仍可跨过。
#       pv-guard-group=-1 时每条 MMA 前后都插；>0 时每 guard-group 条后插一个。
#   29 ThreadPrefetchPairedLDS：普通窗口保护 MATRIX|MEMORY → allow=0x406；
#       归约窗口再保护 VALU → allow=0x404，把归约算术钉在重叠区内。
#       fragment 窗口的锚点也用 0x404：展开后共享同一 marker，无法区分普通
#       与归约窗口，保守保留 VALU。
#   30 ThreadScheduleSoftmaxFragments：保护 MEMORY|MATRIX|VALU|TRANS → allow=0x004。
#       只保护 MATRIX 会让 exp2/VALU 提前堆到 PV 分组之前。
# Frisk 自己的调度器对任何 mask 都当成完整边界：高层 op 和 inline asm 不一定
# 只对应一个指令类。mask 只在 lowering 之后由后端解释。
#
# memory_mma_guard：planner 插入的边界（guardMemoryAndMMA）额外带 unit 属性
# frisk.memory_mma_guard，前提是它的 allow-mask 是 VALU|SALU|TRANS 的子集，
# 也就是 MEMORY 和 MATRIX 都仍受保护。只有纯寄存器调度器（当前是第 30 项）在能
# 证明“其他所有操作——包括别的 guard、内存、MMA、同步——相对顺序完全不变”时，
# 才允许跨过这类 guard 细化计划。第 30 项自己插入的 guard 用普通 guard()，不带
# 这个属性，不可再被细化；显式边界同样不授予该许可。这条许可只作用于 lowering
# 之前的 Frisk op，不放宽后端最终 mask，也不改变 LLVM 调用表示。
#
# 第 79 项 LowerFriskSchedBarrier（仅 ROCm，函数转 LLVM 之后、加 GPU 属性之前）：
#   校验或声明外部函数 llvm.amdgcn.sched.barrier(i32)，带 inaccessible-memory
#   的 ModRef 效果，使它在 O3 下存活且不会被当成写 LDS；
#   把 mask 变成立即数实参，复制 origin marker（哪个 Pass 插的）供后续诊断，
#   mask 属性本身不再保留；遇到签名冲突的已有声明直接报错。
#
# 证据程度：这一项目前只有结构检查（src/test/unittest/check_sched_barrier.py、
#   check_thread_fragment_schedules.py、check_mma_interleave.py、
#   check_pv_interleave.py、check_fragment_lds_prefetch.py），
#   没有本次 mask 改动前后的同版 GPU 计时。
# 源码：src/Conversion/ConvertToLLVM/ThreadScheduleUtils.h（barrier_mask、guard、
#   guardMemoryAndMMA、isRefinableMemoryMMAGuard、preservesScheduleBarriers）、
#   同目录 ThreadPrefetchPairedLDS.cpp / ThreadInterleaveMMAChains.cpp /
#   ThreadScheduleSoftmaxFragments.cpp / LowerFriskSchedBarrier.cpp；
#   op 定义见 include/Dialect/Frisk/IR/FriskOps.td。

# ---- 4I. 当前驱动的分组消融（--ablate=GROUP，可多次指定不同组）--------------
# 以下按 src/main.cpp 实际分支列出；独立 Pass 的选项/默认值不随这些组自动变化。
#   block-compute：关 36（两次）、34、83 和 87 的 zero-score-add bypass。
#     40 分块与 86/87 的 IO 正确性处理仍执行；20 的 Thread mask bypass 也仍可执行。
#   block-scheduling：关 2 工作组重排、84/51、手动 53；V/K0 选项清零，因而不触发 85。
#     88 retention 和 86 peel 仍按“有效的 isPipelineSched=false”条件判断。
#   block-layout：只把 pack-shared-operands 关闭；仍进行合法布局推断/转换，
#     不自动清空显式 swizzle、wmma-layout 或 shared-copy-constraints。
#   block-memory：强制 copyMode=sync（dma-pack 必须为 legacy），关 5，并给 6 设置 matrix-loads=false；
#     同时关 84/51、手动 53 和 V/K0；仍可能运行 4→54 的异步到同步转换。
#     它不等同于 block-scheduling：第 2 项仅检查后者，block-memory 单独使用不关闭工作组重排。
#   fragment-compute：只关 7 的 fragment accumulator 融合。
#   fragment-scheduling：关 80 内的 22 approx、8、9、29/31、11；k-lds/k-tail 距离清零；
#     给 15 设置 reschedule-async-copies=false，关闭其再次启发式重排。
#     canonicalize/CSE 和 10 retention 仍保留；88 也不由这个组关闭。
#   thread-compute：关 19、21/22 legal、33；不关闭 17/18/20/24/35。
#   thread-scheduling：关 16 的展开后重排及 71/26/41/30；不自动关闭已计划的 29 物理配对。
#
# 因此 --ablate 不是“该层完全不优化”，单个消融结果也不等于某个 Pass 的独立收益。
# --pipeline=0 只关闭手动调度；--auto-pipeline-distance=0 只关闭循环预取，
# --v-double-buffer/--cross-bn-k0 还控制另外两条流模式；见 4D 的 S/D 与契约划分。
# 位置规则：34 先看完整 softmax，再做 83 和 86/87；85 暴露流、88 外提不变输入，
# 84 管容量、51 管发射，6 管布局，15 最终证明物理槽与同步。改变次序会改变可匹配结构。
#
# ---- 4J. 从当前 Pattern 判断后续通用化方向（建议，尚未实现）----------------
#   先拆硬编码/整体识别：3 的 kernel/参数 ABI、40 的“恰好两个 GEMM”、34 的完整
#     softmax 递推和 wave 行归属。91 已把 ABI 改为声明驱动，但不自动解除其他 Pass 的限制。
#   再拆局部算法与合法性证明：22 可抽“线性递推+组内一致系数+出口归约”；
#     19/21/36 可抽算术许可、单用户链、局部依赖与效果证明，保留各自浮点语义。
#   调度复用：26/41 已共享累加链识别器，但 matrix/LDS reader 仍是硬件特例；
#     30/35 固定 vec4，71 固定 exp2 窗口。可把 chain、packet、latency window 和
#     目标读宽/指令能力分离；不能仅换 op 名就宣称支持所有 GPU 或 Attention 变体。
#   存储复用：84/51 的循环路径较通用，但需 owned buffer、block 一致控制流、无逃逸；
#     27 的两槽 B 流、32/33 的跨轮契约仍更窄。优先复用别名/生命周期证明，避免重复猜缓冲角色。
#   布局与尾块：14/28/55 的坐标映射、86/87 的范围/footprint 证明可成为共用分析；
#     88/10 已按数据流而非 Q 名称匹配，但动态零轮与预算仍有专门检查。
# 建议按“候选发现→合法性证明→生成 plan→预算/代价选择→IR 改写”划分工具；
# 先扩大候选发现并添加负例，再改证明范围，避免把保守拒绝条件直接删除。
# 回归应围绕真实边界：额外用户、别名写、不同 layout、不同 vec 宽度、动态零轮、
# 不一致控制流、NaN/Inf/±0、已有 schedule，而不只替换 Attention 的函数名。

# 已前移 / 合并关系（旧名字仅用于查历史，不是当前 FriskExe 的执行入口）：
#   optimizeApproximateRegisterMath → 19 + native exp2 lowering。
#   mask-add bypass → BlockIR 主路径 83 + ThreadIR 补处理 20；
#   optimizeLocalReductions → 21；deferLaneSums → 22。
#   canonicalizeLDSGEPs → 24；interleavePVAccumulators → 26。
#   doubleBufferV → 84 声明存储 + 51 声明发射/依赖 + 15 内的 27 物理落实；独立 Thread V Pass 已删除。
#   narrowKDMA → 28（已删除；--k-dma=64-swizzle 兼容翻译为 argument:8:9:3 约束）。
#   prefetchPairedLDS / prefetchPairedLDSTail → 29/31 的 fragment 逻辑窗口 + 29 的 thread 物理配对。
#   scheduleSoftmaxFragments → 30。prefetchNextK → 32 规划、15 落实，LLVM 保留 anchorNextKSums。
#   lazySoftmaxBase / ThreadLazySoftmaxBase → 34（BlockIR；旧 thread 入口仅兼容）。
#   softmaxCvtPack → 35（ThreadIR 选择 + ROCm lowering）。
#   prefetchGlobalPackets → 71（ThreadIR）；LLVM 旧入口仅供兼容，不在主线重跑。
#   prefetchMMACFragments 已删除；LDS 逻辑预取归 29/31，不能继续使用 --frag-prefetch。
#   elideBackedgeBarrier → 33（ThreadIR，最终 LDS 调度之后、async lowering 之前）。
#   fuseMMACAccumulators → 36 的 block 融合；25 改由 cleanupLLVMInstructions 清理。
#   cleanupRegisterMMA → prepareLLVMExportContracts + cleanupLLVMInstructions，
#     只保留为 LLVM-only 兼容组合入口；prepareRegisterMMAForLLVM 是前者的旧名别名。
#     FriskExe / 库导出直接在 FriskLLVMTranslation 中补齐契约，不再后置扫描 Module。
#   LegacyLLVMExportTest 仍保留部分历史转换用于回归，且拒绝已删除的调度选项；
#   第 33/34/35 项也拒绝在旧 LLVM 入口重放，需使用 FriskExe / ThreadTilingTest。
#   不能把旧 .ll 重放入口等同于当前 FriskExe 流水线。


# 第 40 项：TileAttention（frisk-tile-attention）
# Pattern[40]：thread_num kernel 中恰好两个不转置 GEMM，共处一个 affine key 循环；静态 rank-2 FP16 Q/V 和可切片 producer 图。
# 通用性/边界：Attention 结构专用：tile 为 16 的正倍数且整除 D；改变 QK 归约需 reassociation，无既有 schedule，失败可能报错。
# 匹配源码：src/Conversion/FriskToBase/TileAttention.cpp::runOnOperation / tileQK / tileOutput。
#   输入：每个 key tile 一次 full-D QK、一次 softmax、一次 full-D PV；O/L/M 共享。
#   输出：QK 用 qk_tile 沿归约轴切 Q/K，PV 用 vo_tile 沿输出列切 V/O。
#   切片沿 SSA producer 图推到 global buffer_view、copy 和 alloc_buffer，
#   因而 K/V 的 128x128 FP16 暂存可变为 32x128 / 128x32（8 KiB），
#   而不是在 32 KiB 的原分配上只加 reader view。输出分片共享同一份 P 和 L/M。
#   分块不减少总乘加次数，也不保证降低全 Q 或全 O 常驻寄存器总量；
#   它改变 LDS 暂存大小、搬运批次和可调度的片段。16x16x16 MMAC 不强制 BK=32。
#   strict 保留原 QK 分组（QK=D）；切 QK 需要 allow-reassociation。
#   新 QK 循环默认带预算展开标记；frisk.qk_simplify_loop=false 可关闭，
#   frisk.qk_pipeline_hint 传给循环的 frisk.pipeline_hint，TuneAttention 可独立控制。
#   运行在 ConvertFriskToBase 后、两次 FriskOpFuse 之间，早于布局/DMA/流水规划。
#   分块前融合得到的 alpha*O 显式累加器随 V/O 一起切片，不需要跨过下一片 V 的写入再融合。
#   源码：Frisk/src/Conversion/FriskToBase/TileAttention.cpp。

# =============================================================================
# 第 5 部分：Pass 前后对比
# =============================================================================
# 有调度/计算示例的 Pass 用 *_before / *_after 表示；分析/转换项以总表 Pattern 和文字为准：
#   省了什么：对应第 1 部分的三类损失
#   限制：什么时候不生效，或者有什么代价


# ---- 2. ReorderWorkgroups：工作组分组 ---------------------------------------
# Pattern[2]：gpu.block_id 的两个不同轴及一致的正 range；动态 query 由 seq_len_args/query_tile 提供 ceil-div 网格。
# 通用性/边界：布局模式：静态二维网格可复用；动态路径仍依赖 Attention 长度契约，不能任意重排未知 grid。
# 匹配源码：src/Conversion/FriskToBase/ReorderWorkgroups.cpp::runOnOperation。
# 实测：L2 命中 74% -> 94%，耗时 1.957 -> 1.839 ms，是 non-causal 收益最大的一项。
# 上述是历史静态配置。动态 query 轴由 frisk.seq_len_args + frisk.query_tile 绑定：
# queries = (qLen - 1) // BM + 1（qLen>0），避免 qLen+BM-1 溢出。
# 最后一组 width=min(group, queries-start)，reverse 使用 queries-1-q；head 轴仍须静态。
# 开启 retention、非 CP-SAT 且 pipeline=0 时，本项延至 17 后；两个位置不会重复运行。

def reorder_workgroups_before_group4(linear):
    # 对照配置 group=4：连续 4 个 block 是 head0 的 q0~q3，接着是 head1 的 q0~q3 ...
    # 线性编号 0,1,2,3 -> (q0..q3, head0)；4,5,6,7 -> (q0..q3, head1)；...
    # 32 个 head 都做完 q0~q3，才轮到 q4~q7。
    # 所以一个 head 的 32 个 q 被拆成 8 段，每段只连续 4 个 block。
    start = (linear // (4 * 32)) * 4
    within = linear % (4 * 32)
    return start + within % 4, within // 4          # (q, head)

def reorder_workgroups_after_group32(linear):
    # group=32：连续 32 个 block 是 head0 的全部 q0~q31，再到 head1。
    # 本形状下公式恰好化简为 q = bx, head = by（linear = bx + 32*by）。
    start = (linear // (32 * 32)) * 32              # linear < 1024，所以恒为 0
    within = linear % (32 * 32)                     # 就是 linear
    return start + within % 32, within // 32        # (bx, by)

# group 数 G 的含义：同一个 head 连续处理多少个 query tile。只改执行顺序，不改计算内容。
# reverse：再做一次 q = 31 - q，翻转的是 q，不影响 head 的分组。non-causal 的最佳配置不开。
#
# 省了什么：等数据。每个 block 读的数据量：
#     Q：只读自己的 tile，128 * 128 * 2 B = 32 KiB
#     K、V：读该 head 的全部 token，各 4096 * 128 * 2 B = 1 MiB
#   同一 head 的 block 读同一份 2 MiB 的 K/V，紧接着运行的 block 可以直接命中 L2。
#   关键是时间上相邻，不要求这些 block 同时运行。
#
# 简单模型：一个 head 被拆成 32/G 段，每段连续 G 个 block。段与段之间其他 31 个 head 的
#   约 62 MiB 数据流过 L2，这份 K/V 很可能已被挤出。所以每段只有第一个 block 不命中：
#     L2 命中率约为 1 - 1/G
#     G     模型      实测      耗时
#     4     75.0%     74.07%    1.939 ms
#     8     87.5%     85.37%    1.876 ms
#     16    93.75%    91.22%    1.850 ms
#     32    96.9%     93.71%    1.839 ms
#   这个模型是推断，表中实测值和耗时是实测。它依赖两个未确认的前提：硬件大致按线性编号
#   派发 block，L2 容量远小于全部 K/V（64 MiB）。
#
# 限制：只改编号，不保证硬件严格按编号调度。这个模型不完全适用于 causal：causal 的 query
#   只读部分 K/V、工作量也不同，最优值是 group4，且 L2 命中率更低时反而更快，不能照搬。


# ---- 4. PromoteGlobalToSharedAsync：把搬运变成异步 DMA ------------------------
# Pattern[4]：frisk.copy 的 GM(1)→LDS(3) 路径，静态 tile、兼容元素类型与可表达的 offset/view。
# 通用性/边界：访存模式：受保护的 masked copy 不直接变无条件 DMA；alignment 必须有证据或显式契约。
# 匹配源码：src/Conversion/FriskToBase/PromoteGlobalToSharedAsync.cpp。

def promote_async_before():
    for i in range(128):
        LDS[i] = load_global(K, i)          # 同步：线程自己 load 再 store，全程占着指令
    gemm(Q_reg, LDS)

def promote_async_after():
    task = async_copy_gm_to_shm(K, dst=LDS) # DMA 发出去就走，数据在路上时可以做别的
    # ... 这里可以穿插其他计算 ...
    wait_buffer_ready(task)                 # 用之前再等
    gemm(Q_reg, LDS)

# 省了什么：等数据。这是后面所有“提前发 DMA”优化的前提。


# ---- 5. PromoteGemmMatrixLoads：V 用矩阵读指令 --------------------------------
# Pattern[5]：GEMM 操作数的共享读取及 LowerInfo 推断出的线程/WMMA 布局，可映射到支持的 matrix-read 指令。
# 通用性/边界：硬件/布局模式：不能仅按“这是 V”判断；形状、对齐及目标指令共同限制。
# 匹配源码：src/Conversion/FriskToBase/FriskBaseToTheadlevelIR.cpp。

def matrix_load_before():
    # 每个 fragment 分别从 LDS 读一次，每次 8 B
    for f in range(8):
        v_low, v_high = ds_read_b64(addr(f)), ds_read_b64(addr(f) + 8)

def matrix_load_after():
    # 一条指令读 16 B：llvm.hcu.ds.read.m32x16.b16.v4i32，返回的 4 个 i32 = 8 个 half
    # 低 4 个 half 给一条 MMAC，高 4 个 half 给另一条 MMAC
    for p in range(8):
        packet = ds_read_matrix_m32x16(addr(p))
        v_low, v_high = packet[:4], packet[4:]

# 省了什么：一次读取供两条 MMAC 使用，读取次数减半。
# 限制：只有形状和布局能被该指令整除时才选用，否则保留普通 load。


# ---- 7. FuseFragmentAccumulator：把整块 add 融入 fragment 循环 ------------------
# Pattern[7]：producer 循环生成 MMA delta tile；consumer 用相同 fragment 坐标 extract(old/delta)→add→insert，且覆盖/用途可证明。
# 通用性/边界：局部模式：合并逐片 add 与生产循环，保持 K 归约从零开始；不等同于把 old 塞进 MMA 初值。
# 匹配源码：src/Conversion/ConvertToLLVM/FuseFragmentAccumulator.cpp::fuseTypedAccumulator。

def fuse_fragment_acc_before(S, Q, K):
    # 第 1 个循环：算这一片 DK 的 QK 结果
    for f in fragments:
        part[f] = 0
        for kk in range(2):
            part[f] = mmac(Q[f, kk], K[f, kk], part[f])
    # 第 2 个循环：把结果加到 S 上
    for f in fragments:
        S[f] = S[f] + part[f]

def fuse_fragment_acc_after(S, Q, K):
    # 两个循环合成一个，算完一个 fragment 立刻加，不用保存整块 part
    for f in fragments:
        part = 0
        for kk in range(2):
            part = mmac(Q[f, kk], K[f, kk], part)
        S[f] = S[f] + part

# 省了什么：中间结果活得更短，为后面的调度和累加融合创造条件。
# 限制：不把 S 作为 MMAC 的初值，保持精度和操作数顺序。


# ---- 8. FriskFragIRReorder：循环融合 + 下一片提前读 ----------------------------
# Pattern[8]：可证明依赖/别名安全的相邻 affine fragment 循环，以及可构造下一片 load/MMA lookahead 的循环。
# 通用性/边界：循环模式：融合和预取分别检查；已有显式调度、未知写别名、同步边界会限制移动。
# 匹配源码：src/Conversion/FriskToBase/FriskFragIRReorder.cpp::tryFuse / pipelineFragments。

def frag_reorder_before():
    for i in range(N):
        a[i] = load(i)
    for i in range(N):
        acc = compute(a[i], acc)

def frag_reorder_after():
    # 先融合成一个循环；再让“下一片的 load”排在“当前片的计算”之前（一级 lookahead）
    carried = load(0)
    for i in range(N - 1):
        next_value = load(i + 1)            # load 发出去后，下面的 compute 掩盖它的延迟
        acc = compute(carried, acc)
        carried = next_value
    acc = compute(carried, acc)             # 最后一次，不会越界多读

# 省了什么：等数据。累加顺序不变。
# 限制：循环中有写、barrier、未知副作用时跳过。


# ---- 9. SimplifyLoopControl：展开小循环 ----------------------------------------
# Pattern[9]：带 pipeline.scheduled 或 frisk.simplify_loop 的 affine/scf 小循环，常量有符号边界、合法步长和可证明 trip。
# 通用性/边界：通用循环模式：默认 trip<=8、每函数 2048 op 预算；动态、unsigned、溢出或超预算保留循环。
# 匹配源码：src/Pipeline/SimplifyLoopControl.cpp。

def simplify_loop_before():
    for dk in range(0, 128, 32):            # 只循环 4 次
        ...                                 # 同一段循环体

def simplify_loop_after():
    # 若该循环仍在 FragmentIR 且满足展开条件，会得到 4 段直线代码；27/32 也可在 Base 提前展开它。
    ...                                     # dk = 0
    ...                                     # dk = 32
    ...                                     # dk = 64
    ...                                     # dk = 96


# ---- 10. RetainInvariantFragments：跨 BN 保留 Q --------------------------------
# Pattern[10]：入口层 collective 循环中不变且不可写的 GM→LDS→fragment 读及纯计算链；常驻结果在 word 预算内。
# 通用性/边界：数据流模式：不识别 Q 名称；检查零轮安全、别名、调度和驻留预算，不能任意外提嵌套读取。
# 匹配源码：src/Conversion/FriskToBase/RetainInvariantFragments.cpp::Candidate。
# 实测（causal）：每多保留一个 DK 分片少 0.12~0.14 ms，累计约占 causal 总节省的一半。

def retain_q_before():
    for n in range(0, 4096, 128):
        for dk in range(4):
            task = async_copy(Q[dk], dst=lds_q)  # Q 根本没变，却每轮都重新搬、重新读
            wait_buffer_ready(task)
            q = load_frag(lds_q) * scale
            task_k = async_copy(K[n, dk], dst=lds_k)
            wait_buffer_ready(task_k)
            S = mmac(q, load_frag(lds_k), S)

def retain_q_after():
    # Q 的搬运、读取、缩放全部提到 BN 循环外，结果留在寄存器里
    # 真实 IR：06-optimized-fragment.mlir 的 %20、%26、%32、%36
    q_reg = []
    for dk in range(4):
        task = async_copy(Q[dk], dst=lds_q)
        wait_buffer_ready(task)
        q_reg.append(load_frag(lds_q) * scale)
    # 从这里开始 Q 占用的 LDS 可以释放给 K/V
    for n in range(0, 4096, 128):
        for dk in range(4):
            task_k = async_copy(K[n, dk], dst=lds_k)
            wait_buffer_ready(task_k)
            S = mmac(q_reg[dk], load_frag(lds_k), S)

# 省了什么：等数据、等同步。循环里 Q 的 DMA、wait、barrier、LDS 读全部消失。
# 代价：VGPR 228 -> 244（32 words/thread）。这是用寄存器换搬运。
# 当前还可能由第 88 项先在 BlockIR 保留 Q；此时本项报告 0 不表示 retention 失效。
# 动态回归的 4096 完整 query 块共读 Q 32768 B，而不是每个 BN 迭代重读；
# 该结论来自 lane 模型，不应推广为所有短序列/不完整 query 块也有相同读取量。


# ---- 11. ScheduleAsyncCopies：提前发 DMA，推迟 wait -----------------------------
# Pattern[11]：同块 async_copy、task/wait 和直接读者；依赖允许时提前 issue、把 wait 推到首次真实使用前。
# 通用性/边界：调度模式：受写冲突、collective、已有 schedule 约束；thread 再跑是基于新暴露的物理访问。
# 匹配源码：src/Conversion/FriskToBase/FriskFragIRReorder.cpp::scheduleAsyncCopies。

def schedule_copies_before():
    task = async_copy(K1, dst=b)
    wait_buffer_ready(task)                 # 发完马上等，异步等于没用
    x = compute_something_unrelated()
    y = use(b)

def schedule_copies_after():
    task = async_copy(K1, dst=b)
    x = compute_something_unrelated()       # 不依赖 b 的计算排到 wait 前面
    wait_buffer_ready(task)                 # 推到第一次真正用 b 之前
    y = use(b)

# 省了什么：等数据。
# 限制：只根据逻辑 LDS 生命周期做保守调度；不把 wait 移过另一条 DMA。
# 当前阶段：fragment IR。第 37 项先在 block tiling 内推迟逻辑 readiness，
# 本项再结合 fragment 读写和任务完成做保守调度；第 15 项最终按物理执行计划重算生命周期。


# ---- 14. sinkLoopLayoutConversions：布局转换移出循环（第 6 项内部）-----------
# Pattern[14]：循环携带值上的往返 convert_layout，内外使用允许改为 native 布局并在出口转换。
# 通用性/边界：布局模式：必须证明完整 lane/register 坐标对应；主/尾 O 衔接不是只比较向量 shape。
# 匹配源码：src/Conversion/FriskToBase/FriskBaseToTheadlevelIR.cpp::sinkLoopLayoutConversions。
# 历史实测（causal，与第 25 项合计）：1.449 -> 1.243 ms，smem 9.22M -> 5.16M。
# 当前在 block IR 的布局推断和转换插入之后、shared planning 和 fragment tiling 之前。

def layout_sink_before():
    for n in tiles:
        pv_native = pv_mmac(P, V, c=0)
        pv_store = convert_layout(pv_native)  # 每轮跨 lane 重排（ds.bpermute）
        O_store = alpha * O_store + pv_store
    return O_store

def layout_sink_after():
    for n in tiles:
        pv_native = pv_mmac(P, V, c=0)
        O_native = alpha * O_native + pv_native  # 循环内全程用 MMAC 原生布局
    return convert_layout(O_native)              # 循环结束才转换一次

# 省了什么：跨 lane 通信。ds.bpermute 是 DS 指令，计入 smem；循环内静态调用点 72 -> 8。
# 代码：FriskBaseToTheadlevelIR.cpp 的 sinkLoopLayoutConversions。
# WMMA producer 布局还支持 3.1/shared、3.2/shuffle、3.3/b-permute、
# 3.4/inner-inst-b-permute；3.4 在每条指令内排列 B 列，形状不支持时回退到 shuffle。
# terminal C 输出保留 shuffle。planWmmaLayoutConversions 在 tiling 内生成可序列化
# shuffle plan，不能把 producer 的布局选择当作额外 LLVM 调度 Pass。


# ---- 15. LowerFriskFragments：联合规划 LDS 槽位、生命周期与执行时序 -----------
# Pattern[15]：已展开 fragment 的物理共享访问、task 依赖，以及早期存储/发射或 CP-SAT 契约。
# 通用性/边界：存储实现：重新校验物理槽、读者交接和容量；不能凭早期 marker 无条件双缓冲或删 barrier。
# 匹配源码：src/Conversion/FriskToBase/FriskFragIRReorder.cpp。
# 物理布局 / DMA 映射已由第 28 项确定；这里规划 pool offset、发射点及同步。
# 第 27/32 项在此消费早期 V / 跨轮 K0 计划并做物理验证；
# 两项均不在 LLVM 再改槽位或移动 DMA。

def lds_plan_before():
    # 12 个逻辑分配，每个独立的话共需 98304 字节，远超 16 KiB
    q0, q1, q2, q3 = alloc(8192), alloc(8192), alloc(8192), alloc(8192)
    k0, k1, k2, k3 = alloc(8192), alloc(8192), alloc(8192), alloc(8192)
    v0, v1, v2, v3 = alloc(8192), alloc(8192), alloc(8192), alloc(8192)

def lds_plan_after():
    # 本配置：消费 MultiVersionBuffer 的 V/K0 存储声明和 AutoPipeline 的时间计划；
    # 按拟定发射顺序投影生命周期，再分配物理偏移
    # 只有互不干扰的生命周期能复用；先只读规划、验证输入快照，再统一落实
    slot0, slot1 = LDS[0:8192], LDS[8192:16384]
    k0, k2 = slot0, slot0                         # K 沿 DK 交替，当前片读、下一片写，互不覆盖
    k1, k3 = slot1, slot1
    v0, v2 = slot0, slot0                        # 27 的逻辑槽来自存储声明，此处落实物理偏移
    v1, v3 = slot1, slot1
    # Q 在 BN 循环前就读完了（第 10 项），它占用的空间也复用同一个池
    # XOR / DMA 宽度沿用第 28 项发布的方案，本阶段不再重新选 swizzle

# 限制：双缓冲 / 跨轮计划须满足原 LDS 预算、所有别名读写及 collective handoff 证明。
# 不能满足时保留普通调度；选项开启不等于实际命中。展开 fragment 循环后再做后续 Thread 调度。
# 代码：FriskToBase/FriskFragIRReorder.cpp 中的 LowerFriskFragments 调用
#   src/Analysis/SharedMemorySchedule.cpp 的 planSharedMemoryExecution / materializeExecution。


# ---- 17. SimplifyBoundedAffine：用循环范围消掉除法【仅组合实测】---------------
# Pattern[17]：affine.apply 等索引表达式中的 div/mod/min 及可从循环、launch range 推导的有界变量。
# 通用性/边界：算术模式：仅在范围/符号/溢出证明成立时折叠；不依赖固定 Attention 尺寸。
# 匹配源码：src/Conversion/ConvertToLLVM/SimplifyBoundedAffine.cpp。

def simplify_affine_before(iv, s0, s1):             # iv 在 [0, 32) 内
    return ((iv + s0 * 4096 + s1 * 131072 + 1024) // 4096) % 32
    # 编译器不知道 iv < 32，这个有符号除法和取模会一路留到底层

def simplify_affine_after(iv, s0, s1):
    # iv + 1024 < 4096，所以除以 4096 后这部分贡献为 0；131072 = 32*4096，mod 32 后消失
    return s0 % 32
    # 结果不依赖 iv，于是可以被 LICM 提到循环外

# 预期（推断）：减少每轮的地址计算。只省地址计算，预计收益有限。
# 限制：只改能证明范围的 affine.apply，纯线程坐标表达式仍刻意不折叠。
# 当前线程范围统一由 ThreadBounds 查询 gpu.thread_id 的 range / 函数 thread_num；
# 原 exposeThreadBounds 已删除，不再把额外 LLVM 范围暴露作为必需优化步骤。


# ---- 18. HoistWaveInvariants：循环不变的 wave 级计算外提【仅组合实测】---------
# Pattern[18]：循环不变的 LDS 地址准备和受支持的 lane shuffle/setup，其操作数和参与线程满足外提条件。
# 通用性/边界：硬件/数据流模式：只外提已证明不变且合法的部分；不是任意 collective 的 LICM。
# 匹配源码：src/Conversion/ConvertToLLVM/HoistWaveInvariants.cpp。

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

# 当前在 async / shuffle 局部 lowering 后、firstLowering 前运行，循环仍是 affine/scf。
# 为什么普通 LICM 做不到：readfirstlane 依赖 exec 掩码，需额外证明控制流 uniform。
# 本项证明循环和跨越的条件分支是 block-uniform，再外提基址；固定全 1 mask 的
# mbcnt 提供物理 lane 号。已有 LLVM CFG 的旧两块计数循环路径仍作为兼容路径保留。
# 预期（推断）：每轮少一些 ALU 指令。
# 代价：索引跨循环常驻 VGPR。K0 路径曾因 VGPR 到顶发生 spill，实测先看 scratch。


# ---- 19. ApproximateThreadMath：Thread IR 倒数复用 + native exp2 lowering ------
# Pattern[19]：同一基本块内 f32 标量/向量 divf(x,d)，d 非常量且是同一个 SSA 值。
# 通用性/边界：局部模式：缓存 1/d(arcp) 并改乘法；不跨分支/循环，跳过 strictfp/optnone，不附加 nnan/ninf。
# 匹配源码：src/Conversion/ConvertToLLVM/ApproximateThreadMath.cpp::runOnOperation。

def approx_math_before(x, L):
    return libm_exp2(x), a / L, b / L, c / L, d / L

def approx_math_after(x, L):
    inverse = 1.0 / L                                # 共享分母的除法只算一次倒数
    return amdgcn_exp2(x), a * inverse, b * inverse, c * inverse, d * inverse

# 上面合并展示两件事：本 Pass 只把 arith.divf 改为共享倒数的乘法；
# native exp2 在已有 math.exp2 → rocdl.exp2 lowering 中由 approx / mmac-exp2 选择。
# FriskExe 在 math=approx / mmac-recip 下运行本 Pass，位置在展开和 SSA 清理之后。
# 同一基本块、相同 SSA 分母、FP32 标量/向量才复用；常量分母和 strictfp/optnone 跳过。
# 只有倒数获 arcp，乘法不额外获得 reassoc/nnan/ninf 等假设。
# 省了什么：空转。一次倒数代替多次除法；近似倒数改变数值约定。
# 代码：ConvertToLLVM/ApproximateThreadMath.cpp；记录：Frisk/generated_ir/thread_approximate_math/README.md。


# ---- 83. BlockMaskAddBypass：布局规划前绕过整 tile 的零 mask 加法 ------------
# Pattern[83]：相邻单用户 MaskOp→AddOp，同静态 rank-2 浮点 tile/layout；causal(+padding) mask 的 clear 值为 +0。
# 通用性/边界：mask 模式：起点/长度须 workgroup 一致，score 是 ComputedTile 或合法 vector；不能绕过 KV padding。
# 匹配源码：src/Conversion/FriskToBase/BlockMaskAddBypass.cpp::runOnOperation。
# 实际先执行本项；稳定编号沿用历史，不按编号排序。34 若开启，必须先完成基准递推改写。
# FriskExe 调用条件：mask-add-bypass=approx 且 uniform-masks=1，
#   且（fuse-mask-add=1 或 causal-mask=finite）；approx 另经全局 math=approx 校验。
# 默认 mask-add-bypass=off、uniform-masks=0，因此只传 math=approx 不会启用本项。

def block_mask_bypass_before(score_tile):
    mask_tile = causal_mask_tile()                  # 整块 frisk.mask
    return score_tile + mask_tile                   # 紧邻的唯一 frisk.add 消费者


def block_mask_bypass_after(score_tile):
    # 编译器证明控制条件在整个 workgroup 一致；QK 计算仍在分支外。
    if whole_tile_is_clear():
        return score_tile                          # 不生成本 tile 的 mask/add
    return score_tile + causal_mask_tile()

# 匹配：静态二维浮点 mask，正零 clear 值，三角条件，起始坐标为 workgroup-uniform；
#   当前也接受 causal OR KV padding；keyLimit 须 uniform，clear tile 还须最后一列 < keyLimit。
#   mask 必须只有一个紧邻 add 消费者，结果形状/元素类型/布局兼容。
#   memref score 必须来自 ComputedTile，不能用物理可变缓冲别名替代 add 的新值。
#   标量 mask 体可用 select/scf.if；shared 结果标注通过公共 tile 布局桥接保留语义。
# 改写：生成带 frisk.block_tile_if / frisk.uniform_mask / frisk.mask_add_bypass 的 scf.if；
#   这些是属性，不是名为 frisk.block_tile_if 的独立 op。
#   masked 分支标记 frisk.mask_clear_tile_excluded，避免后续再做同一整 tile 特化。
# 省了什么：完整可见 tile 上的 mask 生成与 score+0；没有同版 GPU 单项计时。
# 代码：Frisk/src/Conversion/FriskToBase/BlockMaskAddBypass.cpp；接线：Frisk/src/main.cpp。
# 检查：Frisk/src/test/unittest/check_block_mask_add_bypass.py。


# ---- 20. ThreadMaskAddBypass：线程 SSA 暴露后继续处理剩余零 mask 加法 --------
# Pattern[20]：uniform-mask clear 分支中的 score+0，或 scf.if/select 产生零/非零 mask 后被 score 加法消费。
# 通用性/边界：局部模式：验证零值、用途、支配和可复制纯依赖；approx 允许 signed-zero 差异，非任意 mask 消除。
# 匹配源码：src/Conversion/ConvertToLLVM/ThreadMaskAddBypass.cpp。
# 当前仍在 FriskExe 主线调用，不只是独立工具里保留的历史兼容入口。
# 实际顺序：19（若开启）→ 20 → 21/22 的 thread 归约（若开启）→ 71/29/26/41/30/33。
# 调用只要求 mask-add-bypass=approx（全局已要求 math=approx），不要求 uniform-masks，
#   不要求 fuse-mask-add，也不要求 83 已执行/命中；CP-SAT 模式也没有在驱动处跳过它。

def mask_bypass_before(S):
    mask = 0 if fully_visible else causal_mask()
    return S + mask                                  # clear 分支仍有 S+0


def mask_bypass_after(S):
    return S if fully_visible else S + causal_mask()

# 当前实现分两步：
#   1. 对带 frisk.uniform_mask 的 scf.if，折叠 clear 分支内能证明为正零的 addf 操作。
#      这也覆盖 tiling 已融合 mask/add、但静态展开前尚未消除 S+0 的情况。
#   2. 匹配尚未标记 bypass 的单结果 scf.if / arith.select 及其静态向量使用图，
#      支持 extract/shuffle/broadcast 等包装及多个 add 消费者。
# 它处理的是 lowering 后的 SSA 模式，不再匹配 BlockIR 的 frisk.mask + frisk.add。
# 分支形式把 add 放进 masked 分支；select 形式仍为 select，不保证硬件跳过 add。
# 动态索引、逃逸消费者、内存/同步边界、不能证明 clear lane 为 +0 时不改写。
# 两个 Pass 均只支持 off|approx，允许 signed-zero 差异，不保证 NaN 位模式；
#   共用 include/Conversion/MaskAddBypass.h 的 strictfp/optnone/浮点环境保护。
# 无 mask 的说明配置通常没有候选；即使驱动调用了 Pass，也不代表有优化收益。
# 诊断：MaskAddBypassBlock 的 additions 按逻辑 tile 元素计数，
#   MaskAddBypassThread 按 arith.addf 操作计数，两者不能直接相加比较工作量。
# 独立入口（ThreadTilingTest）：--frisk-block-mask-add-bypass='mode=approx' 与
#   --frisk-bypass-mask-adds='mode=approx'；独立 Pass 的 mode 默认 approx，区别于驱动默认 off。
# 代码：Frisk/src/Conversion/ConvertToLLVM/ThreadMaskAddBypass.cpp；
#   定义：Frisk/include/Conversion/ConvertToLLVM/Passes.td；接线：Frisk/src/main.cpp。
# 检查：Frisk/src/test/unittest/check_mask_add_bypass.py（ThreadIR），
#   Frisk/src/test/unittest/check_early_mask_add_bypass.py（早期改写与 lowering 衔接）。
# 历史记录：Frisk/generated_ir/thread_mask_add_bypass/README.md，不代表本次重新实测。

# ---- 21. ThreadLocalReduction：局部四链归约 ----------------------------------
# Pattern[21]：带 frisk.try_multichain 的标量浮点 add/mul/min/max 单用户同种归约链，长度达到 min-inputs。
# 通用性/边界：归约模式：legal 逐节点检查 nsz+reassoc 或 nsz+nnan；approx 允许重组；不是所有 add 树都改写。
# 匹配源码：src/Conversion/ConvertToLLVM/ThreadLocalReduction.cpp::classify / rewrite。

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

# 省了什么：空转。max 同理，依赖深度 32 -> 10。
# 代价：同时存活的值变多；sum 的浮点结合顺序变了（approx 约定）。
# 当前在 Thread 展开后匹配带 frisk.try_multichain 的同块标量链，不任意重排所有算术。
# 支持 add/mul/minnum/maxnum，以及传播 NaN 的 minimum/maximum；默认 chains=4、min-inputs=16。
# minimum/maximum 链另匹配出独立 NaN 保护：freeze 输入，成对 ORD 检查并合并谓词，
# 内部数值链保留 minimum/maximum 并只加 nnan，最后 select(ordered, result, qNaN)。
# 这样避免逐节点传播 NaN 形成串行比较/select；不把 maximum 偷换成 maxnum，不新增 nsz。
# 该改写仍要求上面的候选标记、链长与模式许可；不是在任意 FP 计算上假定没有 NaN。
# legal 模式需原节点提供相应 fast-math 许可；approx 模式需显式开启 math=approx。
# 第 22 项 f32 approx 已前移到 fragment 调度前，独立于本项；本项仍在 CP-SAT 时跳过。
# 原 ThreadReductions 组合入口及两个 thread 独立入口保留兼容，支持旧 threadIR 输入。
# ThreadTilingTest 可用 --frisk-thread-reductions='local-reduce=legal defer-lane-sum=approx wave-size=64'。
# FriskExe 的 --defer-lane-sum=legal 仍走 thread i32 兼容路径；typed reduce_frag 当前只支持浮点。
# 代码：ConvertToLLVM/ThreadLocalReduction.cpp。


# ---- 22. FragmentDeferLaneSum：调度前延迟跨 lane 求和 -------------------------
# Pattern[22]：零初值循环状态 s'=s+lane_sum(x) 或 s'=a*s+lane_sum(x)，a 在归约组内一致；允许已证明的 uniform lazy 分支。
# 通用性/边界：递推模式：fragment 为 f32 approx、寄存器元素<=128、无中间逃逸；thread legal 另匹配 i32 精确递推。
# 匹配源码：src/Conversion/FriskToBase/FragmentDeferLaneSum.cpp::match；src/Conversion/ConvertToLLVM/ThreadDeferLaneSum.cpp。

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

# 为什么合法：同一行各 lane 的 alpha 相同，所以
#   sum(alpha * L_local + s_local) == alpha * sum(L_local) + sum(s_local)
# 省了什么：跨 lane 通信。32 轮时分母通信从 128 次降到 4 次。
# 限制：max 的跨 lane 通信不能延后，alpha 每轮都依赖完整的行最大值。
# 当前在 typed fragment SSA 上证明 affine/scf 零初值递推、组内一致缩放、wave-uniform
# 控制流，以及 state/sum/update 没有额外可观察用途；不匹配 kernel 名或固定 tile 尺寸。
# 使用 reduce_frag 序列化的 lane_extent/lane_stride/warp_threads，不等到 gpu.shuffle 才匹配。
# 分析副本有界展开纯 fragment 组装循环，穿透 pack/unpack/extract/insert；原图保留循环结构。
# 改写：循环内 reduce_frag 的 lane_extent=1；出口 lane_reduce_frag 对每个寄存器执行 XOR 求和，
# 不再次执行本地归约或添加单位元。原来的 local reduction 顺序保持，21 可在后段独立优化它。
# 位于第 80 项内部、8 之前；34/83 已在 BlockIR 执行，启发式和 CP-SAT 都消费改写后的 SSA 图。
# ScheduleJSON 将 butterfly 的 shuffle/add 纳入归约 issue_units，出口通信也有显式节点。
# FriskExe 使用 wave64；独立 --frisk-fragment-defer-lane-sum='approximate=true wave-size=32|64'。
# 默认关闭，f32 必须 approx；严格 FP、未知调用、非零初值、不一致缩放及逃逸状态保守跳过。
# 当前按完整寄存器状态匹配，最多 128 元素；分析副本小循环最多 64 轮，65536 op 预算。
# legal 的 i32 能力保留在原 thread Pass；浮点分配律不保证任意输入逐位等价。
# 代码：FriskToBase/FragmentDeferLaneSum.cpp；兼容：ConvertToLLVM/ThreadDeferLaneSum.cpp。
# 检查：src/test/unittest/check_fragment_defer_lane_sum.py；CPU lane 模型执行 lowering 后的 LLVM，
# 不代表目标 GPU 性能结论，也不把历史组合加速比当成本次迁移的单项收益。


# ---- 23. optimizeRegisterLifetimes：缩短寄存器生命周期（概括自 1014.md）---------
# Pattern[23]：LLVM thread-id/range、整数地址/GEP 的可化简或重算 DAG，以及已识别数学 producer/consumer 的生命周期。
# 通用性/边界：LLVM/目标模式：有启发式与保序两条路径；不是物理寄存器分配器，也不保证减少 VGPR。
# 匹配源码：src/Conversion/ConvertToLLVM/OptimizeRegisterLifetimes.cpp。

def lifetimes_before():
    addr = compute_address()                         # 算得早
    x = exp2(y)                                      # 算完很久才用，一直占着寄存器
    many_other_instructions()
    use(addr), use(to_fp16(x))

def lifetimes_after():
    many_other_instructions()
    addr = compute_address()                         # 用之前才算
    p = to_fp16(exp2(y))                             # 尽早打包成 half，占用的寄存器减半
    use(addr), use(p)

# 省了什么：寄存器压力。不 spill 才能让其他优化的提前量有空间。
# 本项仍在 LLVM。若 Thread softmax 调度已有标记，则保留该顺序；
# 第 35 项已经在 ThreadIR 选好转换，转换两端 identity 由 ROCm lowering 生成，
# FriskLLVMTranslation 在翻译时补齐 memory(none)、convergent、nounwind、willreturn
# 和 !frisk.register_lifetimes；锚点保留 sideeffect，不再依赖后置 Module 扫描。
# 不再要求本项先生成 identity 才能匹配第 35 项；第 32 项的分母锚定仍须在本项之前完成。
# lazy 慢路径引入纯计算分支后，地址重算器会在合法汇合点复用支配它的 header 地址缓存，
# 避免快路径每轮重算公共 DMA/LDS 地址；内存/副作用/汇合约束不满足时不复用。
# 验证记录：Frisk/generated_ir/thread_lazy_softmax_base_fix_20261118/README.txt。
# 动态 full/tail 分支可重复读取 thread-id，合流后的 PHI 会遮住纯线程地址表达式。
# 当前 canonicalizeThreadIDs 根据 !reqd_work_group_size 的全轴范围，在入口合并 ID，
# 再由 InstCombine 消去冗余 PHI，恢复线程表达式化简和地址重算；不外提分支局部 range。
# 仅处理有合法 launch dimensions 的 AMDGPU kernel；CP-SAT preserveSchedule 不运行此合并。
# 这只说明恢复了优化机会，不能据此声称最终 VGPR 或 spill 已降低。


# ---- 24. CanonicalizeThreadLDSAddresses：公共地址锚点 + 常量偏移 ---------------
# Pattern[24]：ThreadIR 共享地址可证明为共同基址+常量差，且能推出 load 的对齐和访问宽度。
# 通用性/边界：地址模式：依赖范围与布局证明；未知差值不配对，不能凭相邻文本地址认定 read2。
# 匹配源码：src/Conversion/ConvertToLLVM/CanonicalizeThreadLDSAddresses.cpp。

def lds_gep_before(lane):
    # 每个 load 单独算地址；编译器看不出它们相邻，只能生成两条读
    a = load_b64(complicated_address_1(lane))
    b = load_b64(complicated_address_2(lane))
    return a, b

def lds_gep_after(lane):
    base = common_base(lane)
    a = load_b64(base + 0)                           # 差值是常量，且标注了对齐
    b = load_b64(base + 8)                           # 后端可合并成一条 ds_read2_b64
    return a, b

# 省了什么：LDS 读次数。实测对照很清楚：K-swizzle 不做 GEP 时 smem +45%、VGPR 244，
#   做了 GEP 后 smem 和 VGPR 都恢复（L272 -> L214）。
# 上述数字来自历史 LLVM GEP 版本；当前在 packing、槽位分配和展开之后证明
# Thread LDS load 的 alignment 与常量差，记录为 frisk.lds_load 的 storage/anchor/offset。
# 使用符号 affine 差或完整线程范围的精确求值；未知地址不采样、不假定相邻。
# LLVM lowering 机械生成带对齐的公共 GEP，后端仍决定是否选 ds_read2_b64。
# 29/31 开启时，第 29 项的 ThreadIR 物理配对前会按需调用本 Pass；第 41 项 QK 交错前同样检查。
# 代码：ConvertToLLVM/CanonicalizeThreadLDSAddresses.cpp。


# ---- 25. cleanupLLVMInstructions：通用清理与导出契约分离 ---------------------
# Pattern[25]：LLVM InstCombine 的局部折叠规则；late 另加 SimplifyCFG，再运行两轮 InstCombine。
# 通用性/边界：标准清理集合：无单一业务 Pattern，不负责恢复 MMA/转换锚点契约。
# 匹配源码：src/Conversion/ConvertToLLVM/CleanupRegisterMMA.cpp::cleanupLLVMInstructions。
# 整数表达式示意，涵盖 late 的常量分支与指令折叠；不表示浮点 add 可以任意删掉。

def llvm_cleanup_before(x):
    y = x + 0                                      # x 为 i32
    if True:
        return y
    return 0

def llvm_cleanup_after(x):
    return x

# 省了什么：可证明冗余的指令和常量控制流；GPU 收益需单独测量。
# early：translateToLLVM 后、预取及生命周期优化前，连续两次 InstCombine。
# late：DMA 导出改写后，SimplifyCFG + 连续两次 InstCombine。
# --llvm-cleanup=both/early/late/none 分别选择两轮/仅早期/仅晚期/均关闭，默认 both；
# math=strict 跳过两轮。它不控制 --llvm-opt，也不关闭其他专用 Pass 内部的清理。
# 本项不匹配 MMA 来推导属性，不做累加融合；完整 PV 融合见 36，剩余 fragment add 见 7。
#
# 导出契约由 FriskLLVMTranslation 独立完成，在 strict / cleanup=none 下也生效：
#   frisk.register_mma：校验指令、寄存器约束和 v4f16/v4f32 ABI，清除 asm sideeffect，
#     设置 memory(none)、nounwind、willreturn、convergent。
#   frisk.register_anchor：校验空 asm、=v,0、单参数、同型 v4f32/v4f16 输入输出，
#     补齐同样的四个属性及 !frisk.register_lifetimes，但保留 sideeffect 固定转换边界。
#   标记不能代替结构验证，非法标记报错；不把任意 asm 当成无内存效果。
#   无 Frisk translation 扩展的外部导出仍保守；LLVM-only 兼容输入可显式执行
#     prepareLLVMExportContracts，旧 cleanupRegisterMMA 是它与通用清理的组合。
# 源码：ConvertToLLVM/{CleanupRegisterMMA,FriskLLVMTranslation,TranslateToLLVM}.cpp。
# 回归：src/test/unittest/check_llvm_cleanup_contracts.py、check_register_anchor_export.py。
# 同配置四模式的静态计数与输出一致性见第 6 部分；不能按指令数直接选最快模式。


# ---- 26. ThreadInterleavePV：PV 四链交错 ---------------------------------------
# Pattern[26]：同块 MMA 的 C 操作数串起单用户累加链，按独立等深链分组；B 追溯至已就绪 matrix-read packet。
# 通用性/边界：硬件局部模式：当前 matrix reader 为 llvm.hcu.ds.read.m32x16.b16/vector<4xi32>；保留内存/同步序位。
# 匹配源码：src/Conversion/ConvertToLLVM/ThreadInterleaveMMAChains.cpp::getChain / operandOrigin / schedule。

def pv_interleave_before(a, b, c, d):
    # 一条链做完再做下一条。同链相邻 MMAC 有累加器依赖，下一条要等上一条的 C
    for kn in range(8): a = mmac(Pa[kn], V[kn], a)
    for kn in range(8): b = mmac(Pb[kn], V[kn], b)
    for kn in range(8): c = mmac(Pc[kn], V[kn], c)
    for kn in range(8): d = mmac(Pd[kn], V[kn], d)

def pv_interleave_after(a, b, c, d):
    # 相邻 4 条 MMAC 来自不同的链，互不依赖
    for kn in range(8):
        a = mmac(Pa[kn], V[kn], a)
        b = mmac(Pb[kn], V[kn], b)
        c = mmac(Pc[kn], V[kn], c)
        d = mmac(Pd[kn], V[kn], d)

# 省了什么：空转（推断）。每条链内部顺序不变，数值完全相同。
# 实测：宽度 1/2/4 为 1.830/1.831/1.822 ms，只有 4 变快，且接近噪声。
# 当前在 Thread IR 识别寄存器 MMAC（Frisk op 或校验过的 inline asm）及 B 的
# matrix-read packet，先建完整拓扑计划，再交错独立链；不改变各链 K 顺序或 FP 属性。
# 等深链允许来自不同 matrix packet（如 causal 的不同输出列）；所有 packet 必须已在
# 候选 MMAC 之前，不提前内存读取。合并分组不合法时再尝试相同有序 packet 的小组。
# 动态 extract 的 SSA 值原样保留，不依赖 LLVM 先将其折叠为固定低/高半片。
# 0 关闭，1 是串行调度对照，2/4 是交错宽度；guard 独立由 --pv-guard-group 控制。
# guard=-1（默认）在每条 MMAC 前后加 sched_barrier(0x406)；0 不加；1..32 每 N 条后加一次，
# 包含不足 N 条的末组，不加首部 guard。这是编译器调度提示，不是 GPU 同步 barrier。
# 内存/同步原序、SSA 依赖和矩阵 packet 必须可证明；任意 asm / 未知效果不参与。
# 第 29 项（thread 落实）先完成 LDS 配对。本项之后按需执行 24 → 41、30、33，再 lower async/GPU。
# 代码：ConvertToLLVM/ThreadInterleaveMMAChains.cpp；说明：ConvertToLLVM/PVInterleave.md。


# ---- 27. V 双缓冲：独立存储/调度契约 + execution 物理落实 -----------------
# Pattern[27]：同 GM source 的 2..32 个顺序 async-copy/wait/GEMM-B 阶段，同 shape、owned LDS，读者在下次 copy 前结束。
# 通用性/边界：流模式：不按 V 参数名匹配；目前每块优先尾部的一条双槽流，别名/额外读者/交错副作用会拒绝。
# 匹配源码：src/Pipeline/MultiVersionBuffer.cpp::planSharedCopyStream；src/Analysis/SharedMemoryPlan.cpp。
# 历史实测：1.822 -> 1.768 ms；不代表本次迁移或 V0 修复的单项收益。
# 当前第 84 项声明 V 的 slots/slot，第 51 项写 stage/count/issue-after；
# 第 15 项联合验证两份契约，落实物理分配、handoff 和发射点，细节见 4D.2。

def v_double_buffer_before():
    # V0~V3 都放 slot0。下一片要覆盖当前片，所以必须等当前片读完
    for s in range(4):
        wait_and_barrier(v_task)                     # V[s] 到了
        packets = read(slot0)
        mmac_x4(packets)                             # 第 0~3 条
        barrier()                                    # 全部 wave 都读完了，才能覆盖
        if s < 3:
            v_task = dma_V(s + 1, dst=slot0)         # 第 4 条 MMAC 时才发下一片
        mmac_x28(packets)                            # 第 4~31 条

def v_double_buffer_after():
    # V0/V2 用 slot0，V1/V3 用 slot1，下一片不再覆盖当前片
    # 进入本段前，V0 首次 DMA 可在安全点提前发出，由最后一段 QK 掩盖延迟；
    # 它的 wait 仍留在消费点。下面只展示 V stage 之间的双缓冲顺序。
    for s in range(4):
        wait_and_barrier(v_task)                     # 这个 barrier 同时释放另一个 slot
        if s < 3:
            v_task = dma_V(s + 1, dst=slot[(s + 1) % 2])  # 第 0 条 MMAC 之前就发
        packets = read(slot[s % 2])
        mmac_x32(packets)

# 历史单缓冲 → 双缓冲对照省了什么（本次 V0 修复未减少 barrier 总数）：
#   等同步：每个 key tile 少 3 个 barrier。
#   等数据：DMA 现在能覆盖当前片的 LDS 读和全部 32 条 MMAC，原来只覆盖 28 条。
#   推断主要来自去 barrier：单缓冲下调整 DMA 时机（after2/4/8）几乎没有收益。
# 当前限制：候选 matrix-copy stage 的别名、完成事件和所有读者须完整可追踪，
# 地址须证明合法的 4/8/16 B wave transfer，控制流 uniform；在原 LDS 预算内选择两个槽。
# 相邻阶段按更早发射时间形成干扰，隔两阶段可复用；还须检查与其他 Q/K 缓冲的冲突。
# 无法规划时保留普通分配和调度，不在 LLVM 另找备用槽；落实前再次核验输入快照。
# 代码：Pipeline/{MultiVersionBuffer,AutoPipeline}.cpp；Analysis/SharedMemorySchedule.cpp；
# FriskToBase/FriskFragIRReorder.cpp；说明：FriskToBase/VDoubleBuffer.md。


# ---- 28. SharedMemoryPlan.layout：联合选择 packing / DMA / swizzle ------------
# Pattern[28]：共享分配及所有 producer/consumer 的访问映射、对齐、DMA 宽度、matrix-read 与 swizzle 约束。
# 通用性/边界：布局求解：按资源联合选合法方案；硬件代价/支持宽度限制通用性，不是只改 K 的地址位。
# 匹配源码：src/Analysis/SharedMemoryPlan.cpp。
# 历史 K 优化实测：bank 冲突 15.90% -> 0.125%，smem 不变，1.768 -> 1.742 ms。
# 当前在第 6 项的布局推断后收集 owned allocation 的全部访问和别名，统一选择
# pack axis、XOR 组合、DMA 宽度、参与线程与源/目的映射，再把唯一方案发布给所有访问。

def k_dma_before():
    # 一个 lane 一次搬 16 B，写到连续地址
    buffer_load_dwordx4(src=k_src(lane), lds=m0 + 16 * lane)

def k_dma_after():
    # 规划直接生成 8 B 包及其源/目的映射，不在 LLVM 把 16 B 指令二次拆分
    for packet in planned_8B_packets(lane):
        buffer_load_dwordx2(src=packet.src, lds=packet.dst)

def k_address_swizzle(a):
    # 读写都走这个映射。按 1014.md 的模型（32 bank，每 bank 4 B），bank 只由地址的 bit2~6 决定，
    # 所以只有高位不同、低位相同的两个地址会撞 bank。把高位异或到低位，就把它们分开了。
    a = a ^ (((a >> 8) & 1) << 6)                    # --swizzle-k=8:6（第 6、15 项已做）
    a = a ^ (((a >> 9) & 1) << 3)                    # 通用约束 1:8:9:3 的第二级 XOR
    return a

# 省了什么：等数据。同时读的 lane 不再撞 bank。
# 为什么要拆 64-bit：16 B 的包内不能做 bit3 的置换，8 B 的包才行。
# 实测对照：只拆不 swizzle，冲突仍是 15.20%（L243），所以消除冲突靠的是 swizzle。
# 限制：Q/V 仍是 128-bit。冲突几乎清零却只提速 1.5%，代价与计数不成比例。
# 上述 Q/V 宽度属于本历史配置，不是规划器只支持 K 的限制；通用规划不依赖
# attention 名称或固定参数位置。--shared-copy-constraints=argument:bytes[:xor-src:xor-dst]
# 显式绑定 ABI 参数；旧 --k-dma=64-swizzle --k-dma-arg=1 翻译为 1:8:9:3。
# swizzle-k=8:6 与它组合；8 B 包内可保留 bit3 XOR，读写必须使用相同物理映射。
# 代码：Analysis/SharedMemoryPlan.cpp、FriskToBase/FriskBaseToTheadlevelIR.cpp；
# 记录：Frisk/generated_ir/shared_memory_plan/README.txt。NarrowKDMA 已删除。


# ---- 29/31. PrefetchFragmentLDS 提前读取，ThreadPrefetchPairedLDS 落实物理读对 --
# Pattern[29]：LDS load_frag 的所有 use 都是同块 gemm_frag 的 A/B，依赖允许跨更早 MMA 提前读；thread 消费 fragment marker 配对。
# 通用性/边界：两层模式：逻辑层不限 K 名称；物理层仍要求支持的读宽、对齐和常量差，不能重新自选距离。
# 匹配源码：src/Conversion/FriskToBase/PrefetchFragmentLDS.cpp::candidate；src/Conversion/ConvertToLLVM/ThreadPrefetchPairedLDS.cpp。
# Pattern[31]：第 29 项 LDS→GEMM 候选之前存在 local reduce_frag(lane_extent=1) 或支持的 add/min/max 计算窗口。
# 通用性/边界：局部窗口模式：仅移动合法地址依赖和读取，不跨 readiness/写入/collective；由 reduction-distance 单独控制。
# 匹配源码：src/Conversion/FriskToBase/PrefetchFragmentLDS.cpp::localReduction。

def paired_prefetch_before():
    unrelated_mmac_1()
    unrelated_mmac_2()
    b0 = load_b64(base + 0)                          # 紧贴着消费者才读
    b1 = load_b64(base + 8)
    mmac(a, b0, c)                                   # 马上要用，只能干等
    mmac(a2, b1, c2)

def paired_prefetch_after():
    b0 = load_b64(base + 0)                          # 第 29 项已在 fragment 层提前了逻辑读取
    b1 = load_b64(base + 8)                          # 第 29 项（thread 落实）在合法窗口配对，供后端选择 read2_b64
    sched_barrier(0x406)                             # 保护选定的 MMA 锚点：MATRIX 与内存不得跨越
    unrelated_mmac_1()                               # load 在路上时 MMAC 照常执行
    sched_barrier(0x406)
    unrelated_mmac_2()
    mmac(a, b0, c)                                   # 到这里数据已经到了
    mmac(a2, b1, c2)

# 省了什么：等数据。MMAC 顺序不变。
# 限制：不跨 DMA、wait、barrier、基本块。距离 8 是上限，不是预取 8 个 tile。
# FragmentIR 可先展开小型静态 MMA 循环、折叠坐标并去重。共享 load_frag 的全部用途须为
# 同块 gemm_frag 的 A/B 输入。按首个消费者和可移动的地址依赖选发射位置，记录
# frisk.lds_prefetch_anchor。新累加链的 MMA 0 前最多额外预读下一条 MMA 的操作数；
# 可追溯到前序 MMA 的累加器保留完整窗口。第 8 项的一级 lookahead 独立运行。
# ThreadIR 在第 24 项证明物理地址后用 window=fragment distance=0 配对可编码的 b64 读，
# 可以跨过独立 MMA 补齐读对，边界是较早读取的首个消费者。仍有读取的锚点保留 guard；
# 后端决定是否生成 ds_read2_b64。thread 侧落实在 PV/QK 链交错之前完成。
# 代码：FriskToBase/PrefetchFragmentLDS.cpp、ConvertToLLVM/ThreadPrefetchPairedLDS.cpp。


# ---- 30. ThreadScheduleSoftmaxFragments：softmax 与 PV 交错 ---------------------
# Pattern[30]：同块 exp2(vector<4xf32>)→truncf(vector<4xf16>)→MMA A，连同可移动的 score/sum 纯寄存器 DAG。
# 通用性/边界：softmax 局部模式：不要求完整 Attention，但形状固定；sum shuffle 只接受 wave64 XOR 16/32，保持固定 IO/MMA/guard 次序。
# 匹配源码：src/Conversion/ConvertToLLVM/ThreadScheduleSoftmaxFragments.cpp::matchPacket / preservesFixedSchedule。

def softmax_fragments_before():
    # 先把所有 P 和分母一次算完，这段全是 ALU，然后才开始 PV
    for f in all_fragments:
        w = exp2(S[f] - M)
        update_denominator(w)
        P[f] = to_fp16(w)
    for f in all_fragments:
        mmac(P[f], V[f], c)

def softmax_fragments_after():
    # 第一次要用某个 P 时才算它；V1~V3 的 PV 直接复用
    for f in all_fragments:
        w = exp2(S[f] - M)
        update_denominator_if_inputs_ready(w)
        P[f] = to_fp16(w)
        mmac(P[f], V[f], c)

# 省了什么（推断）：把集中的一段 ALU 分散到 MMAC 之间，并和 V1 的在途 DMA 重叠。
# 不是靠省寄存器：VGPR 反而从 220 升到 228。
# 限制：算术表达式和分母加法顺序都不变。
# 当前在 Thread 中匹配 arith.subf → math.exp2 → arith.truncf 及真实 MMAC A 使用，
# 不依赖第 23 项的 LLVM identity；保留既有 FP32 sum DAG，并在输入就绪时调度
# broadcast / shape_cast / vector add 等包装，避免它们把整行 exp2 强迫留在 PV 之前。
# 模式 off|fragment|pv 默认 off；不跨未知效果或嵌套 region 的使用。
# 记录已有 softmax schedule，供第 23 项保持顺序；第 35 项随后只替换转换边，
# 其两端生命周期锚点由 ROCm lowering 生成，不依赖第 23 项提供匹配模式。
# 代码：ConvertToLLVM/ThreadScheduleSoftmaxFragments.cpp。


# ---- 31. PrefetchFragmentLDS：局部归约窗口 -------------------------------------
# Pattern[31]：第 29 项 LDS→GEMM 候选之前存在 local reduce_frag(lane_extent=1) 或支持的 add/min/max 计算窗口。
# 通用性/边界：局部窗口模式：仅移动合法地址依赖和读取，不跨 readiness/写入/collective；由 reduction-distance 单独控制。
# 匹配源码：src/Conversion/FriskToBase/PrefetchFragmentLDS.cpp::localReduction。

def tail_prefetch_before():
    mmac_1()
    x = local_max(y)                                 # 第 29 项把这种归约当作边界，不跨过去
    z = local_sum(w)
    b0, b1 = load_pair()                             # 这对没被提前
    mmac_2(b0, b1)

def tail_prefetch_after():
    b0, b1 = load_pair()                             # 允许越过局部 max/sum，最多越过 4 条 MMAC
    sched_barrier(0x404)                             # 归约窗口再钉住 VALU，算术不得离开重叠区
    mmac_1()
    sched_barrier(0x404)
    x = local_max(y)                                 # 归约自身不动
    z = local_sum(w)
    mmac_2(b0, b1)

# 省了什么：等数据，补上第 29 项够不到的区域。
# 历史实测：距离 2/4/8 为 1.693/1.691/1.693 ms。
# 与第 29 项在同一次 FragmentIR Pass 中执行。若窗口末端的 reduce_frag 消费本窗口的 MMA
# 结果，普通扫描先取两种距离的较小值；随后归约扫描允许跨 lane-local 归约。跨 lane 归约、
# DMA、wait 和写入仍划分窗口。物理读对及 guard 一起交给 thread 侧的第 29 项落实。
# 代码：FriskToBase/PrefetchFragmentLDS.cpp 的 runWindow(distance, false) / runWindow(reductionDistance, true)。


# ---- 32. SharedMemoryPlan.execution：跨轮首 DMA 预取 + LLVM 分母锚定 ------------
# Pattern[32]：workgroup 一致外循环的首个随 iv 变化的 DMA，已有单槽跨轮存储契约，且最后读者/尾部锚点允许重发。
# 通用性/边界：跨轮模式：先证明存储释放、未来地址和退出 drain；K0 是典型实例，不是任意循环首 load 都能预取。
# 匹配源码：src/Pipeline/AutoPipeline.cpp::planCrossIteration；src/Analysis/SharedMemoryPlan.cpp。
# --cross-bn-k0=1 同时映射为 MultiVersionBuffer / AutoPipeline / lower-frisk-fragments 的 cross-iteration=true。
# FriskExe 还会先运行 PreparePipeline；存储侧声明首 DMA 的单槽复用，调度侧声明首发/末片锚点。
# SharedMemoryPlan.execution 联合验证两份契约和物理生命周期，再落实跨轮发射。
# 调用链：planSharedMemoryExecution → collectCrossIteration，验证后由
# materializeCrossIteration 落实；首次发射、跨轮生命周期、槽位和 handoff
# 与第 27 项的物理计划协调。FriskExe 不在 LLVM 重试预取。

def next_k_before():
    for n in tiles:
        k_task = dma_K(n, 0, dst=slot0)              # 每轮开头才发，只能干等
        wait_and_barrier(k_task)
        qk_and_pv(n)
        reader_barrier()

def next_k_after():
    k_task = async_task_completed()
    if has_iterations():                            # 原上下界/步长证明，零次循环不读 GM
        reader_barrier()                            # 首轮槽位 handoff
        k_task = dma_K(first_tile(), 0, dst=slot0)
    for n in tiles:
        wait_and_barrier(k_task)                     # 数据大概率已经到了
        qk_and_pv_except_last_slice(n)
        wait_and_barrier(v3_task)                    # V3 只读 slot1，slot0 已空
        if next_tile_is_in_original_bounds(n):
            k_task = dma_K(next_tile(n), 0, dst=slot0)
        else:
            k_task = async_task_completed()         # inactive path 仍有合法任务 token
        last_pv_slice(n)                             # 这段计算掩盖 K0 的延迟
        reader_barrier()
    wait_and_barrier(k_task)                         # 显式 exit drain，保护退出后的 LDS 使用

def sum_anchor_why():
    # 上面的改写新增了一个 if 分支。LLVM 发现分母加法的结果只在后面用，
    # 就把 64 条加法全沉到分支之后，导致输入一直存活：VGPR 256、scratch 20，
    # 反而变慢（1.752 ms）。所以每条加法后面要加一个 identity 把它钉在原地：
    s = a + b
    s = asm_identity(s)                              # tied-register 空 asm，不生成指令
    return s

# 省了什么：等数据。加锚定后 1.691 -> 1.663 ms。
# 历史 CPU 模型记录 k0_overlap_mmac = 992，不能当作当前所有形状的 overlap 数。
# 当前 task token 跨 affine/scf loop 传递；下一轮地址替换原 IV，guard 沿用原 bounds/step。
# 生命周期包括循环前缀的当前读者，以及预取发射点到回边的后缀；最后 PV 读区必须与它分离。
# 未知内存效果、全局写、非 uniform bound、不可用源地址或冲突布局都会保守回退。
# LLVM 的 anchorNextKSums 只为 shared-plan-v1 标记的递推加法加锚，且在 23 前完成；
# 分母锚定不选择槽位、不移动 DMA。LegacyLLVMExportTest 的旧 PrefetchNextKPass 仅保留作兼容。
# 代码：Analysis/SharedMemorySchedule.cpp；ConvertToLLVM/PrefetchNextK.cpp（锚定 / 旧路径）。


# ---- 33. ThreadElideBackedgeBarrier：删除循环尾 barrier【历史组合实测】--------
# Pattern[33]：函数/外循环带 frisk.cross_bn_k0=shared-plan-v1 契约，尾 reader barrier、首 loop-carried task wait、出口匹配 drain。
# 通用性/边界：契约特例：替代同步之间仅允许寄存器计算/shuffle；不独立推导通用循环内存依赖。
# 匹配源码：src/Conversion/ConvertToLLVM/ThreadElideBackedgeBarrier.cpp::runOnOperation。
# 位置：第 30 项之后、async/GPU 局部 lowering 之前。

def elide_barrier_before():
    k_task = issue_first_k()
    for n in tiles:
        wait_and_barrier(k_task)                     # 第二个 barrier
        k_task = qk_and_pv_with_next_k(n)             # 已由 32 证明下一轮 DMA 槽安全
        reader_barrier()                             # 第一个 barrier，之后没有任何 LDS 访问
    wait_and_barrier(k_task)                         # 匹配循环结果的 exit drain

def elide_barrier_after():
    k_task = issue_first_k()
    for n in tiles:
        wait_and_barrier(k_task)                     # 下一轮开头这个 barrier 已能保证同样的顺序
        k_task = qk_and_pv_with_next_k(n)
                                                     # 循环尾的 barrier 删除
    wait_and_barrier(k_task)                         # 最后一轮/零轮退出的保护仍保留

# 预期（推断）：每轮少一次全 wave 同步。两个 barrier 本来就相邻，主要省 barrier 自身的开销。
# 历史 CPU 模型：barrier 次数 293 -> 261（每轮少 1 次，共 32 次），输出与基线逐位相同。
# 限制：必须在第 32 项之后。之前 K0 的 DMA 夹在两个 barrier 之间、会写 V3 正在读的 slot，
#   那时这个 barrier 不能删。负向对照也验证了这点：没有 slot 划分时删除会被检出。
#   现有组合产物已有 GPU 计时；CPU 模型本身不模拟 wave 独立时序，也没有单项性能对照。
# 当前 shared execution plan 允许循环后的 LDS 用户，因此还需证明 exit drain 在
# 退出后的任何内存效果之前；不能沿用“最后一轮没有读者”来无条件删除同步。
# 当前只处理带 shared-plan-v1 函数标记和跨轮循环标记的顶层 affine/scf 循环；
# 要求 block-uniform 控制流，开头 readiness 消费循环携带 task，出口等待对应循环结果。
# 两端仅可跨纯寄存器运算 / GPU shuffle，内存、调用、嵌套控制和其他同步都会阻断。
# 只删尾部 reader barrier，保留循环头 readiness 及出口 drain；strictfp/optnone 跳过。
# 代码：ConvertToLLVM/ThreadElideBackedgeBarrier.cpp；
# 当前回归：Frisk/src/test/unittest/check_thread_backedge_barrier.py。


# ---- 34. BlockLazySoftmaxBase：BlockIR 改写滞后 softmax 基准 ----------------
# Pattern[34]：带 online_softmax=exp2-v1 / softmax_role=running_max 的 max，完整匹配零种子 QK、row max、exp2、L/O 重缩放与最终 O/L。
# 通用性/边界：算法模式：函数顶层 affine key 循环、M=-inf/L=O=0、状态不逃逸、wave64 且一行不跨 wave；不是通用 exp2/max 优化。
# 匹配源码：src/Conversion/FriskToBase/BlockLazySoftmaxBase.cpp::match / runOnOperation。
# 开关：--lazy-softmax-base=off|<T>，默认 off；开启时要求 0 < T <= 15，实验取 T=8。
# 位置：BlockIR tile/fuse 之后，布局转换之前；非 CP-SAT、非 strict 路径。
# 作用：每轮不必都把基准推进到最新最大值。把 -B 放进 QK 的累加器初值，
#   直接算 S-B；仅在首轮或峰值超过阈值时重缩放，减少常走路径上的减法和乘法。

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
        peak = cross_lane_max(local_max4(shifted))   # 行最大值仍每轮通信，不能省掉
        if iteration == 0 or wave_any(peak > T):     # fragment: frisk.wave_any；13 才降为 ballot
            delta = peak if iteration == 0 else maximum(peak, 0)
            shifted = shifted - delta
            alpha = 1 if iteration == 0 else exp2(-delta)
            L_local, O = alpha * L_local, alpha * O
            N = N - delta                           # B 向真实行最大值推进
        # 快路径直接到这里：不减新的基准，不缩放旧 L/O
        W = exp2(shifted)
        P = softmax_cvt_pack_after(W) if use_cvt_pack else to_fp16_rne(W)
        L_local = L_local + local_sum(W)             # 分母继续用 FP32
        O = pv_mmac_tile(P, n, seed=O)
    return to_fp16_rne(O / cross_lane_sum(L_local))

# 上面按整 tile 表示算法；实际 W/P 按四元素 fragment 生成，仍可与 PV 交错。
# 为什么可行：O、L 用同一个基准缩放，最终 O/L 的比例不变；浮点运算顺序改变，
#   不保证逐位相同。快路径 shifted <= T，故 P <= 2^T，T<=15 给 FP16 留出范围。
# 首轮必须进慢路径：若初始分数很负，直接 exp2 可能全下溢；首轮 alpha=1，
#   避免旧状态为 0 时出现 0 * inf。后续由 ballot 带入慢路径的行可取 delta=0。
# 省了什么：常走路径省逐元素减法、旧 O/L 的乘法，以及 alpha 的 exp2 等 ALU 工作。
#   历史配置的快路径移走 64 条 score 减法和 32 条 packed O 乘法；慢路径仍保留它们。
# 代价：新增 ballot、分支和 PHI，触发慢路径过于频繁时可能得不偿失。
# 匹配与改写：在 BlockIR 验证 online-softmax 递推，生成重缩放谓词和 scf.if。
#   支持 causal/noncausal、拆分 O；布局明确后才生成 wave_any 并验证 wave64 行归属。
#   fragment-to-thread 将 score 返回值拆成 4 元素片段，避免快路径仅为向量拼装而分支。
#   O/L/base 保持整体传递；分支不包含访存或同步。首轮 alpha 指数有界，最终选择 1。
#   原 FragmentIR pass 的实现、注册和流水线配置已删除；此项不再在 FragmentScheduling 中执行。
# 当前回归：check_block_lazy_softmax_base.py、check_block_lazy_softmax_noncausal.py、
#   check_block_lazy_softmax_pipeline.py；覆盖 causal/noncausal、数值、LLVM/O3 CFG 和延迟 DMA。
#   CPU 模型不模拟目标寄存器分配或 GPU 时序；性能仍需目标设备验证。
# 代码：Frisk/src/Conversion/FriskToBase/BlockLazySoftmaxBase.cpp；
#   src/main.cpp 接入；FriskBaseToTheadlevelIR.cpp 降低谓词及 score 返回值。
#   旧 ThreadIR 兼容入口仍在 src/Conversion/ConvertToLLVM/ThreadLazySoftmaxBase.cpp。
# 当前额外功能：eliminate-nan-guards=true（独立 Pass 选项默认开启）。仅在 match 已证明
# 完整归一化递推、权重与状态无额外观察者时，删除 peak row-max 的 frisk.nan_propagate。
# 依据是 NaN score 会通过 exp2/sum 进入 L，最终 O/L 仍传播 NaN；不会添加 nnan/ninf。
# 这是整条 softmax 递推上的观察性证明，不等同于第 21 项局部 maximum 链的 guard 提取。
# NaN 行可能改变同 wave 的 rebase 投票与其他行舍入，仍属于显式许可的 lazy 近似模式。


# ---- 35. ThreadSoftmaxCvtPack：每两个 FP32 的转换与打包合成一条指令 -----------
# Pattern[35]：exp2(vector<4xf32>)→无显式 roundingmode 的 truncf(vector<4xf16>)，所有用户都是 MMA 的 A operand。
# 通用性/边界：目标局部模式：native-exp2+rtz 显式许可；只改窄化边，不改 FP32 分母；其他向量宽度/用户不命中。
# 匹配源码：src/Conversion/ConvertToLLVM/SoftmaxCvtPack.cpp::match。
# 开关：--softmax-cvt-pack=off|rtz，默认 off；rtz 显式允许改变 P 的舍入方式。
# 位置：ThreadIR 第 18 项之后、firstLowering 之前；匹配线程向量类型和 SSA 使用关系。
# 第 34 项已在 block 阶段完成；本项不重新匹配或改写基准递推。

def softmax_cvt_pack_before(w):                      # 一个 fragment，4 个 FP32 exp2 结果
    h = [to_fp16_rne(w[i]) for i in range(4)]         # 最近偶数舍入，各自转换
    return as_half4(pack_half2(h[0], h[1]), pack_half2(h[2], h[3]))


def softmax_cvt_pack_after(w):
    # ThreadIR: frisk.convert_pack %w {rounding = "rtz"} : vector<4xf32> -> vector<4xf16>
    return frisk_convert_pack(w, rounding="rtz")


def softmax_cvt_pack_rocm_lowering(w):
    w = register_identity(w)                       # FP32 输入生命周期锚点，空的 tied-register asm
    lo = v_cvt_pkrtz_f16_f32(w[0], w[1])            # 向零舍入，一条指令转换并打包两个值
    hi = v_cvt_pkrtz_f16_f32(w[2], w[3])
    return register_identity(as_half4(lo, hi))      # FP16 输出锚点；每对前一个元素占低 16 位

# 省了什么：转换/打包指令。典型每片由 4 次转换 + 2 次打包变成 2 次转换打包，
#   16 个 fragment 的该段预计从 96 条变成 32 条；这不是整个 kernel 的指令数。
# 匹配：math.exp2 直接产生 vector<4xf32>，经未显式指定舍入模式的 arith.truncf
#   变为 vector<4xf16>，且所有 half 使用都必须是可识别 MMAC 的 A 操作数。
#   支持 typed frisk.warp_mma_rr 或校验过的 MMAC inline asm；只替换这条 narrowing 边。
# 限制：需显式 rtz + native exp2（FriskExe 的 math=approx 或 mmac-exp2），
#   函数需有正数 thread_num；strictfp/optnone、非 exp2、错误宽度、显式舍入、
#   half 外逃或同时作为 B 操作数的转换都跳过；安全转换仍可在同函数中单独改写。
#   分母仍累计 FP32 W，最终输出转换保留原舍入；RNE -> RTZ 会改变数值，不能声称逐位等价。
#   不要求已有 register_lifetimes 标记或 identity；lowering 新建两端锚点以保持调度。
#   frisk.convert_pack 只接受固定 vector<4xf32> -> vector<4xf16> 与 rounding="rtz"；
#   目前仅有 ROCm lowering，CUDA 会拒绝，不能静默换回其他舍入模式。
#   保留 MMAC 顺序；可独立开启，也能用于匹配的 causal 路径。
#   排在第 34 项之后，但不要求开启它，也不依赖 workgroup-uniform 控制流。
# 历史实测：实验版 lazy_t8 1.571839 -> lazy_t8_pk_rtz 1.505759 ms（1.0439x，下降约 4.2%）；
#   旧 LLVM Pass 固化版 pass_pk_rtz.o3.ll 复测 1.505119 ms，VGPR 228、scratch 0。
#   固化版以原 lazy_t8.ll 为输入；不能把该计时标成当前 FriskExe 全流水线重导出的成绩。
#   保留 RNE 的 SDWA 实验版为 1.538879 ms；日志注明 PK_RNE 指令不支持，均非此 Pass 模式。
# 代码：Frisk/src/Conversion/ConvertToLLVM/SoftmaxCvtPack.cpp。
#   FriskOps.td / FriskOps.cpp 定义及验证 convert_pack；GPUToNvvmRocdl.cpp 实现 lowering；
#   FriskLLVMTranslation.cpp 在翻译时补齐锚点属性，LLVM 级 softmaxCvtPack 改写已移除。
# 当前验证：Frisk/src/test/unittest/check_softmax_cvt_pack.py 覆盖匹配边界、幂等、
#   FP32 sum DAG、类型验证、元素打包顺序、生命周期锚点、LLVM/O3 及旧入口拒绝。
# 历史验证：Frisk/generated_ir/noncausal_cvt_pack_pass/{validation.json,integration_validation.json}。
# 迁移产物：Frisk/generated_ir/thread_softmax_cvt_pack_20261118/noncausal/generation.json
#   记录 16 个 convert_pack -> 32 条 packed conversion 及 LLVM verify 通过；
#   assembly_audit/diagnosis.json 未发现结构性回退，但缺同基线汇编与成对 GPU 重测，
#   不能据此宣称 ThreadIR 迁移有独立性能收益。


# ---- 36. FriskOpFuse：在 block IR 给 GEMM 放入显式累加器 ----------------------
# Pattern[36]：同块、单用户、零累加器的 GEMM 后接同形状浮点 tile add；另一操作数可作 seed，间隔无写/同步/region。
# 通用性/边界：局部模式：需 allow-reassociation 且未 tiled/显式 scheduled；不要求 seed 一定是 alpha*O。
# 匹配源码：src/Dialect/Frisk/Transforms/FriskOpFuse.cpp::FuseGemmAdd。
# 当前在 ConvertFriskToBase 之后运行两次：先融合完整 PV，再 TileAttention，最后再尝试融合。

def block_gemm_fuse_before(A, B, old, alpha):
    partial = gemm(A, B, acc=zero_tile())
    return partial + alpha * old


def block_gemm_fuse_after(A, B, old, alpha):
    return gemm(A, B, acc=alpha * old)

# 省了什么：整块临时结果和后续 add，让布局推断直接看到累加器，避免依赖 LLVM 兜底。
# 限制：GEMM 是单用户、零初值，add 与 seed 同形同元素类型；支持 add 两种操作数顺序。
# 不匹配广播、非零 seed、多用户、已调度/已 tiled 的 op 或中间写/同步/未知效果。
# 浮点累加顺序改变，需 allow-reassociation=true；FriskExe 仅在 math!=strict 时许可。
# 分块前融合避免后续 V slice 的 alloc/copy 隔开 GEMM 与 add；tiler 将 seed 随 V/O 切分，
# 不放宽跨写、跨同步的合法性检查。分块后的第二次尝试保留新暴露的机会。
# 第 7 项仍处理 strict / block 融合回退后剩余的 fragment add；25 只清理 LLVM 指令。
# 代码：Dialect/Frisk/Transforms/FriskOpFuse.cpp。


# ---- 37. SinkWaitBufferReady：block tiling 内延迟 readiness --------------------
# Pattern[37]：wait_buffer_ready 与对应 async task，等待之后存在尚未读取其目标缓冲的安全操作窗口。
# 通用性/边界：依赖模式：只下沉到首个真实读者之前；未知效果/别名/同步阻止继续移动。
# 匹配源码：src/Conversion/FriskToBase/SinkWaitBufferReady.cpp::sinkWaitBufferReady。

def sink_ready_before():
    task = async_copy_gm_to_shm(src, dst)
    wait_buffer_ready(task)
    independent_register_work()
    consume(dst)


def sink_ready_after():
    task = async_copy_gm_to_shm(src, dst)
    independent_register_work()
    wait_buffer_ready(task)
    consume(dst)

# 第 6 项先完成布局和 async/sync 选择，再推迟 wait，最后才展开消费者为 fragment。
# 省了什么：用独立计算覆盖等待；这里只移动 readiness，第 11 项负责后续 fragment 调度。
# 限制：跟踪逻辑 view 与物理 alias，不越过源/目的访问冲突、同步、另一 DMA 或已有流水安排。
# 代码：FriskToBase/SinkWaitBufferReady.cpp。


# ---- 38. CoalesceWaitsAndBarriers：合并同块重复 wait-all / publication ---------
# Pattern[38]：同一基本块中的相邻或可安全合并的 wait-all/publication barrier，同步之间没有需要单独保留的发射/效果。
# 通用性/边界：同步局部模式：CP-SAT 保序仍允许这一阶段；不能将任意不同 task 的 wait 当成重复。
# 匹配源码：src/Conversion/ConvertToLLVM/CoalesceWaitsAndBarriers.cpp。
# secondLowering 中，任务 readiness 已变成 target wait-all 后、SCF → CFG 之前运行。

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

# 省了什么：多余等待和全 workgroup 同步。不能在 Base 层把不同任务 token 的 wait 当作相同。
# 限制：状态只在同一 block 内有效；内存、调用、opaque asm、新 async、partial wait、
# 未知 target op、region / 控制流边界均重置状态。barrier → wait-all → barrier 保留后一个
# publication，因为前一个 barrier 不能发布随后 wait 才完成的写。
# 代码：ConvertToLLVM/CoalesceWaitsAndBarriers.cpp；说明：src/Pipeline/README.md。


# ---- 39. CoalesceWaitsAndBarriers 的依赖分析阶段 -------------------------------
# Pattern[39]：barrier 前后的共享读写、别名与跨线程依赖均可分析，证明该 barrier 不承担必要交接。
# 通用性/边界：依赖模式：保守处理未知访问/控制流；CP-SAT 关闭，独立入口默认也不启用此阶段。
# 匹配源码：src/Conversion/ConvertToLLVM/CoalesceWaitsAndBarriers.cpp；src/Conversion/ConvertToLLVM/IROptimize.cpp。
# 启发式路径在同一次 Pass 调用中分析结构化 loop、回边和 zero-trip 路径。
# --coalesce-waits=0 时只做此阶段。CP-SAT 保序时只做第 38 项。

def barrier_dependency_before():
    a = read_shared(buffer_a)
    barrier()
    b = read_shared(buffer_b)                        # 两侧都只有读，不需要写的可见性
    return register_compute(a, b)


def barrier_dependency_after():
    a = read_shared(buffer_a)
    b = read_shared(buffer_b)
    return register_compute(a, b)

# 省了什么：无跨线程写依赖时的全 workgroup 同步；它与 38 的重复序列合并、
# 33 的 ThreadIR 回边特例分别匹配不同证据，不是三个位置无条件重复删同一个 barrier。
# 限制：只有能证明两侧读写范围不冲突才删，不能用不同 lane 的索引直接证明无跨线程别名。
# 未知效果 / 条件 barrier 保守保留；每删一个 barrier 就更新图，避免同时删掉唯一保护。
# 代码：ConvertToLLVM/IROptimize.cpp 中的 BarrierAnalysis。独立命令 barrier-optimize 仍只执行此阶段。


# ---- 6/13 补充. causal mask lowering：窄化比较并融合 mask 加法 -----------------
# Pattern[6]：支持的 block GEMM、elementwise、reduce、copy、mask、循环携带 tile，结合线程与布局信息生成 fragment。
# 通用性/边界：转换：按 op/type/layout 分派，不存在单一 Attention Pattern；未知 op 或布局不合法可能报错。
# 匹配源码：src/Conversion/FriskToBase/FriskBaseToTheadlevelIR.cpp。
# Pattern[13]：带类型/布局的 fragment 访存、GEMM、elementwise、reduce、lane_reduce、layout conversion、wave_any。
# 通用性/边界：转换：按 fragment 寄存器形状和通信布局展开；受目标 MMA/shuffle 能力约束。
# 匹配源码：src/Conversion/FriskToBase/FriskBaseToTheadlevelIR.cpp。
# 这是已有 ConvertFriskBaseToFragmentIR / ConvertFragmentToThreadIR 的新增能力。
# 开关：--causal-mask=off|i32|finite，默认 off；以下是 causal 分支，不用于上面的无 mask 主线。

def causal_mask_before(score, row, col, diagonal=1):
    masked = row + diagonal <= col                  # 通用 index / 宽整数比较
    mask = -inf if masked else 0.0
    return score + mask


def causal_mask_i32_after(score, row, col, diagonal=1):
    # 编译期已证明 row、col、row+diagonal 在非负 signed-i32 范围内
    masked = i32(row) + i32(diagonal) <= i32(col)
    return score + (-inf if masked else 0.0)         # 保留原 mask 和浮点加法语义


def causal_mask_finite_after(score, row, col, diagonal=1, kv_len=None):
    # 与 i32 缩窄分开：证明坐标范围后可用 i32，否则保留原 index/64-bit 比较。
    masked = row + diagonal <= col
    if kv_len is not None:
        masked = masked or col >= kv_len            # 尾块仍排除 padding key
    return -inf if masked else score                # 直接选结果，省去 score+mask

# 省了什么：范围证明允许用 i32 比较，去掉通用比较路径的额外计算/锚点；
#   finite 进一步消掉本例 16 个 vec4 mask add，降低 ALU 工作和寄存器压力。
# 限制：范围未知、负坐标或可能溢出时不做 i32 缩窄；finite 不以缩窄成功为前提。
#   finite 仍要求 -inf/+0 mask、
#   单个紧邻 add 消费者，并显式假定 pre-mask score 有限、允许 signed-zero 差异。
#   NaN/+inf 的传播不在 finite 的等价约定内；i32 模式没有这个浮点假设。
# 当前识别 causal OR padding；完整 KV 主循环可由 87 证明 padding 恒假，尾块保留。
# 83 的整 tile bypass 同样必须证明最后一列 < kvLen，不能只看 causal 可见性。
# 配套：K-tail 预取允许跨过纯寄存器 icmp/select，DMA/wait/barrier 仍是边界。
# 实测：同一 causal 配置的 off+PKRTZ 1.787039 ms、scratch 100，
#   finite+PKRTZ 1.199839 ms、scratch 0，二者 VGPR 均为 256（pmc_test.log）。
#   包含 mask lowering 与配套预取变化，不能把总收益全部归给少做一次加法。
# 代码：FriskBaseToTheadlevelIR.cpp / CausalMaskLowering.h（FriskToBase 目录）。
# 验证记录：Frisk/generated_ir/causal_mask_lowering/README.txt 与 validation.json；
#   27 次 LLVM CPU 执行通过，测试中的 i32/finite 与 off 输出逐位相同，不等于任意输入等价。


# ---- 41. ThreadInterleaveQK：QK 独立累加链交错与受预算约束的 K 预读 ----------
# Pattern[41]：第 26 项独立 MMA 累加链，但 B 来源改为对齐>=8 的 frisk.lds_load vector<4xf16>。
# 通用性/边界：硬件局部模式：同一内存 epoch 内按 word 预算提前 B；已有 pair/guard、晚到地址或未知效果拒绝。
# 匹配源码：src/Conversion/ConvertToLLVM/ThreadInterleaveMMAChains.cpp::operandOrigin / schedule。
# 与第 26 项共用通用入口 frisk-thread-interleave-mma-chains；
# 本项使用 operand-source=lds load-motion=bounded；旧 qk 名称仅为兼容别名。
# 默认关闭；--qk-interleave=0|1|2|4，guard 默认 2，prefetch-words 默认 32。
# 位置：第 29 项物理配对、第 26 项 PV 交错之后、30 之前；单独开启也先执行第 24 项地址证明。

def qk_interleave_before(a, b):
    # 示意两条等深链；实际从 SSA 的累加关系识别，不依赖 attention 的变量名。
    packets = []
    for k in range(8):
        packet = load_lds_K(k)
        packets.append(packet)                      # 表示已加载的 SSA 值供第二条链共享
        a = mmac(Qa[k], packet, a)
    for k in range(8):
        b = mmac(Qb[k], packets[k], b)
    return a, b


def qk_interleave_after(a, b):
    # 仅在整个窗口可安全预读且预算足够时；已有公共 packet 复用同一 SSA 值。
    packets = [load_lds_K(k) for k in range(8)]
    for k in range(8):
        a = mmac(Qa[k], packets[k], a)
        b = mmac(Qb[k], packets[k], b)
        sched_barrier(0x406)                        # guard-group=2：两条 MMAC 后一个提示
    return a, b

# 省了什么：希望用独立累加链覆盖 MMAC 依赖延迟，并提前准备 K（推断，无 GPU 单项计时）。
# 第 26 项要求已就绪的 matrix-read packet；本项接受对齐的 frisk.lds_load vector<4xf16>，
# 可将候选晚到的 B load 提到首个 MMAC 前，保持 load 顺序和每条累加链的 K 顺序。
# 每个不同 B packet 计 2 个 32-bit words/thread；共享 packet 只计一次，已有 packet 也计入。
# 预算限制的是 B 操作数 footprint，不是总 VGPR；0 拒绝所有候选。提前读取可能增加寄存器压力。
# 窗口仅允许选中的读取、MMAC 和可推测执行的纯寄存器操作；store、其他读取、调用、
# 嵌套控制、DMA、wait、硬件 barrier、已有 guard / 已保护的 read pair 都会拒绝该窗口。
# load 地址依赖尚未调度的 MMAC 也拒绝；绝不越过分支或同步投机读取。
# width=1 使用同样预读策略但串行排链，可与 width=2/4 对照；guard 规则与第 26 项相同。
# guard=0 只是去掉本 Pass 的提示，不保证后端仍保持交错，也不删除其他 Pass 的 guard。
# 保留 FP 属性，不要求 math=approx；strictfp/optnone 函数仍跳过。
# 计划成功后才修改 IR；通用 Pass 用 frisk.mma_interleave 标记已调度的 MMA。
# 代码：ConvertToLLVM/ThreadInterleaveMMAChains.cpp；回归：src/test/unittest/check_mma_interleave.py。


# ---- 71. ThreadPrefetchGlobalPackets：用 exp2 计算窗口覆盖普通 GM 读取 ------
# Pattern[71]：同块 f32 exp2 后的普通 GM load packet，地址可提前计算，每包<=128 bit、默认每批<=8 words。
# 通用性/边界：局部延迟覆盖：窗口仍绑定 exp2；不跨控制流、同步、已有 pair/guard 或潜在 GM 写冲突。
# 匹配源码：src/Conversion/ConvertToLLVM/ThreadPrefetchGlobalPackets.cpp::prefetch。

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

# 开关：FriskExe --prefetch-packets=1，默认 0，CP-SAT 跳过；位于 thread 归约之后、
# 最终 LDS/MMA/softmax 调度之前。普通 GM→寄存器 load 与第 4/51 项的 GM→LDS DMA 不同。
# 匹配 f32 math.exp2 后同块内的地址空间 1 读取，支持 memref/affine/vector load；
# 每包最多 128 bit，每批默认最多 8 个 32-bit payload word，上例两个 half4 共占 4 words。
# 预算不包括地址临时值，不等于机器码总 VGPR；提前读取也可能延长寄存器活跃期。
# 将合法地址依赖一并提前，验证完整局部计划后才修改；不跨 region、控制流、DMA、wait、
# barrier、未知副作用或已保护的 LDS 读对。不增加读取次数，不投机读取下一轮数据。
# 普通 LDS 读写可在依赖验证通过后跨越；GM store 会终止候选窗口。
# 函数标记 frisk.global_prefetch 保证幂等，并防止 legacy LLVM 入口重复使用预取预算。
# 独立入口 --frisk-thread-prefetch-global-packets='max-words=8' 可调整预算；
# FriskExe 的 --prefetch-packets 仅控制开关。无本项单独 GPU 计时。
# 代码：ConvertToLLVM/ThreadPrefetchGlobalPackets.cpp；
# 回归入口：src/test/unittest/check_thread_packet_prefetch.py（预算、边界、幂等及驱动接线）。


# =============================================================================
# 第 5 部分补充：动态长度与尾块相关优化（2026-12-07 源码对齐）
# =============================================================================
# 动态示例：blockIR_causal_dynshape.mlir / generate_kernel_causal_dynshape.sh。
# 当前样例固定 B=1、H=32、D=128，BM=BN=128；qLen/kvLen 为独立的正整数。
# Q/O 物理形状为 (B,H,qLen,D)，K/V 为 (B,H,kvLen,D)，均为连续 BHSD FP16。
# K 在 IR 中逻辑上为 BHDS，strides=[H*kvLen*D,kvLen*D,1,D]，调用方无需转置。
# 启动 grid=(ceil(qLen/128),32,1)，block=(256,1,1)；不伪造静态 query grid 范围。
# causal 使用左上对齐的 col<=row；动态长度不等于已支持逐 batch varLen 或 KV-cache。
# 所有示意中的索引比较都以前端合法长度/地址契约为前提，硬件执行仍依赖实际 IR。


# ---- 86. PeelMaskedLoopTails：把最多一个不完整 KV tile 从主循环分离 ---------
# Pattern[86]：未调度 affine.for 的 mem_mask 原点等于 iv、tile extent 等于 step，常量尾部或受支持的有界动态上界。
# 通用性/边界：IO 循环模式：仅函数入口层，动态路径还需 seq_len_args；保留状态、零轮语义和同一 clamped-end SSA。
# 匹配源码：src/Conversion/FriskToBase/CheckedGlobalIO.cpp::PeelMaskedLoopTailsPass。
# 源码：FriskToBase/CheckedGlobalIO.cpp；先做 34/83，再拆尾，保持 lazy rebase 递推。

def masked_loop_before(q_start, kv_len, state):
    end = min(q_start + BM, kv_len)                 # 当前 causal 模板的循环上界
    for n in range(0, end, BN):
        state = attention_tile_checked(n, state, kv_len)
    return state


def masked_loop_after(q_start, kv_len, state):
    end = max(0, min(q_start + BM, kv_len))
    full_end = (end // BN) * BN
    for n in range(0, full_end, BN):
        # K/V 访存和 score padding 已证明完整；causal mask 仍按需保留。
        state = attention_full_kv_tile(n, state)
    if full_end < end:
        state = attention_tile_checked(full_end, state, kv_len)
    return state

# state 包括 O/L/M 或 lazy base 的对应状态；主循环可为空，尾块接收它的真实结果。
# 实际先生成零或一次尾循环，使用与 full_end 相同的 clamped end SSA 作为上界；
# 后续 lowering 才能识别无回边路径。不能保留另一个等价但丢失关联的多结果 min。
# 限制：仅拆分能证明适用的 masked 循环；CP-SAT / 手动 pipeline 路径不调用本项。
# 省了什么：将尾块保护从重复热循环中分离，为 IO 特化和 K/V 流水提供完整块证明。


# ---- 87. SpecializeBlockIO：完整块保留快路径，尾块执行有界访存 --------------
# Pattern[87]：copy+mem_mask 的访问 footprint 与边界可比较；score mask 可证明恒值或完整主循环可去 padding。
# 通用性/边界：IO 模式：能证明则去 mask，否则建立完整/尾块分支；已证明不完整的快分支延至布局后折叠。
# 匹配源码：src/Conversion/FriskToBase/CheckedGlobalIO.cpp::canOmitCopyMask / foldScoreMask。
# 源码：FriskToBase/CheckedGlobalIO.cpp；在 PromoteGlobalToSharedAsync 之前。

def block_io_before(view, valid_mask):
    return checked_copy(view, valid_mask, other=0.0)


def block_io_after(view, valid_mask):
    if proven_complete_tile(view, valid_mask):
        return unmasked_copy(view)                 # 后续才可提升成 DMA
    return checked_copy(view, valid_mask, other=0.0)

# 已有静态/关系证明时直接去掉 mask；否则在 workgroup 一致的条件下生成 full/tail 分支。
# 不完整向量包逐元素保护，不先越界读取再 select；无效 Q/K/V 读零，无效 O 不写。
# 访存 mask 与 score mask 是两件事：K 读零仍会产生零分数，不能阻止 exp2(0) 污染 L。
# 无效 key 必须在 row-max/exp2 前变成 -inf；无效 query 行执行 dummy 计算，出口不写。
# foldCompleteScorePadding 复用主循环的完整 KV 关系证明，消除其中恒假的 padding 分支；
# causal 三角条件仍保留。仅证明全零且允许 bypass-zero-score-add 时才删除 score+0。
# AutoPipeline 同时递归检查 frisk.mask 内部的纯标量计算，允许纯 score mask 参与跨轮计划；
# 访存、副作用和同步仍阻断不安全移动。uniformity/LDS 生命周期分析也识别 affine.min/max
# 和相应 masked IO 作用域，避免把合法动态上界误判成 lane 分歧。


# ---- 88/10. HoistInvariantBlockInputs：在 BlockIR 提前保留带保护的 Q ---------
# Pattern[88]：入口循环的不变 block 输入链：完整或 full/tail 保护的 copy、寄存器读和缩放，源内存不可写且预算允许。
# 通用性/边界：数据流模式：不依赖 Q 名称；动态零轮的投机安全和主/尾等价输入复用均单独验证。
# 匹配源码：src/Conversion/FriskToBase/RetainInvariantFragments.cpp::HoistInvariantBlockInputsPass。
# Pattern[10]：入口层 collective 循环中不变且不可写的 GM→LDS→fragment 读及纯计算链；常驻结果在 word 预算内。
# 通用性/边界：数据流模式：不识别 Q 名称；检查零轮安全、别名、调度和驻留预算，不能任意外提嵌套读取。
# 匹配源码：src/Conversion/FriskToBase/RetainInvariantFragments.cpp::Candidate。
# 源码：FriskToBase/RetainInvariantFragments.cpp；88 与 fragment 第 10 项使用同一预算选项。

def guarded_q_before(kv_tiles):
    for n in kv_tiles:
        q = load_full_or_checked_Q_into_registers()  # 含 full/tail 分支、wait、读取与缩放
        consume_q_and_kv(q, n)


def guarded_q_after(kv_tiles):
    q = load_full_or_checked_Q_into_registers()
    for n in kv_tiles:
        consume_q_and_kv(q, n)

# 要证明 Q 地址/guard/计算循环不变，并受 retain-fragment-words 预算限制。
# 动态 peeled 主循环可能为空：仅允许带完整块/checked fallback 保护、可安全提前计算的
# block-input 路径外提；fallback 必须有 mask。无条件 fragment DMA retention 仍要求非空。
# 本例 4 个 Q 分片合计 32 words/thread，Q 的 LDS 生命周期结束后可与 K/V 复用。
# 延后第 2 项工作组重排可保留逻辑 block-id 范围，避免 min/div/rem 过早遮住上述证明。
# 第 14 项另验证主/尾循环 O 的完整 lane/register 映射，允许非 splat 初值沿用 native C
# 布局；只绕过匹配的 init 边，其他消费者仍保留布局边界，不是任意非恒定初值都可改写。


# ---- 90. LowerFriskGraph：新前端的 tile SSA 降为 BlockIR ------------------
# Pattern[90]：func 内支持的 friskgraph op 与 tile 控制流；按 op/type 分派，不匹配 Attn_p2 名称。
# 通用性/边界：是 dialect conversion；未实现的 tile consumer、masked shared IO 会报错。
# 匹配源码：src/Conversion/FriskGraphLowering/FriskGraphLowering.cpp::GraphLowering。
# load/store→buffer_view/copy（保留 mem_mask）；matmul→零初值 gemm，gemm 保留显式 acc；
# online_softmax→row-max/max/sub/exp2/scale/sum，携带 online_softmax/softmax_role 与 NaN 语义。
# affine/scf 循环、分支等支持的容器保留 tile SSA 状态；launch 静态维度提供 range，
# 动态 grid 不猜静态上界。先在 Module 克隆上转换并 verify，成功才替换原 Module。
# 通用入口不会自动给所有计算套 Attention 分块：第 40 项仍有两个 GEMM 等结构要求。

# ---- 91. materializeSignatureABI：按参数声明重建裸指针接口 ----------------
# Pattern[91]：frisk.kernel_signature 数组与 func 参数逐一对应，名称唯一、type 匹配；
#   kernel 有 thread_num、无返回值且在 Module 内没有符号使用，buffer 位于 GM 地址空间 1。
# 通用性/边界：不依赖固定参数数目、顺序、rank、Attention 角色或所有 buffer 形状相同；
#   仍限零 offset 的 strided 浮点 memref，以及 index/i1/f16/bf16/f32/f64 标量。
# 匹配源码：src/Conversion/ConvertToLLVM/LowerPipe.cpp::materializeSignatureABI。
# before：buffer 参数包含 shape/strides 声明，可引用任意 index 参数位置；
# after：每个 buffer 只传一个 allocation 裸指针，入口用 reinterpret_cast 重建实际 descriptor；
#   标量参数位置不变，静态 memref 尺寸/stride 必须与声明常量一致。
# 表达式目前支持 i64 常量、index 参数、+/-/*/floor-div/ceil-div；常量除数须正，
#   动态表达式的运行时合法值仍是调用契约，不代表自动生成所有 shape/除零检查。
# 这一层可表达 Q/KV 不同 head 数、独立维度/stride；是否能完整编译、执行某个变体，
#   还由前端、分块、布局、DMA 与目标指令决定，不能从 ABI 能表达推出全链支持。
# 在 89 之前运行并移除 kernel_signature/seq_len_args，避免同一 kernel 重复套 legacy ABI。
# DMA 的容量/有界窗口证明是 75 的独立约束；新的签名能力不自动扩展旧动态 DMA 推导。

# ---- 89. materializeDynamicAttentionABI：旧输入的运行时长度兼容接口 ----------
# Pattern[89]：没有 signature 已处理掉的 seq_len_args=[4,5,5,4] 六参数外部 kernel，四个 dense rank-4 FP16 memref 仅 S 动态。
# 通用性/边界：legacy ABI 特例：B/H/D 必须匹配，不能覆盖 GQA/任意 rank/dtype；新版声明 ABI 见 91。
# 匹配源码：src/Conversion/ConvertToLLVM/LowerPipe.cpp::materializeDynamicAttentionABI。
# 源码：ConvertToLLVM/LowerPipe.cpp；这是 secondLowering 在 91 之后的兼容内部函数，不是独立优化 Pass。
# 输入绑定 frisk.seq_len_args=[4,5,5,4]：Q/O 绑定参数 4，K/V 绑定参数 5。
# 校验六参数、无返回值、无内部调用、全局 FP16 rank-4 memref、只有 S 动态、
# B/H/D 一致且静态、offset=0，以及 Q/V/O [?,?,D,1]、K [?,?,1,D] strides。
# lowering 用静态一元素 carrier 接入既有裸指针调用约定，在函数入口以 qLen/kvLen
# 重建完整 sizes/strides 描述符，再消费 seq_len_args 属性。最终不是传四套 memref descriptor。
# LLVM/launcher ABI 为 (Q_ptr,K_ptr,V_ptr,O_ptr,qLen:i64,kvLen:i64)。
# 限制：长度须为正、实际分配须匹配；不支持任意动态轴、任意 stride 或外部 descriptor ABI。


# ---- 75/76. 动态 asm128 DMA：用局部窗口消除整块容量分支 --------------------
# Pattern[75]：已 lower 的 async DMA 调用及其源指针、宽度、对齐和源分配容量信息。
# 通用性/边界：目标导出：asm128/split32/hcu128 分支不同；动态局部窗口须证明边界，失败保留保护/回退。
# 匹配源码：src/Conversion/ConvertToLLVM/TranslateToLLVM.cpp::boundedDMAWindow / lowerWideAsyncDMAToBufferAsm。
# Pattern[76]：LLVM 导出产生的整数地址/GEP、重复 descriptor 与可规范化表达式。
# 通用性/边界：标准清理组合：给 DMA 证明暴露结构，不代替内存越界证明。
# 匹配源码：src/Conversion/ConvertToLLVM/TranslateToLLVM.cpp::canonicalizeLLVMExport。
# 源码：ConvertToLLVM/TranslateToLLVM.cpp::boundedDMAWindow / lowerWideAsyncDMAToBufferAsm。
# 前提：上游已经证明本次 DMA 的所有真实读取均在有效完整 tile 内。

def dynamic_dma_before(allocation_base, allocation_bytes, offset, packet_bytes):
    if allocation_bytes <= UINT32_MAX:
        descriptor = buffer_descriptor(allocation_base, allocation_bytes)
        issue_buffer_dma(descriptor, offset, packet_bytes)
    else:
        synchronous_global_to_lds(allocation_base + offset, packet_bytes)


def dynamic_dma_after(allocation_base, allocation_bytes, offset, packet_bytes):
    proof = prove_uniform_base_and_bounded_lane_offset(
        allocation_base, offset, packet_bytes)
    if proof is None:
        return dynamic_dma_before(allocation_base, allocation_bytes, offset, packet_bytes)
    uniform_base64, lane_offset32, capacity = proof
    descriptor = buffer_descriptor(uniform_base64, capacity)
    issue_buffer_dma(descriptor, lane_offset32, packet_bytes)

# uniform 64-bit 基址包含 allocation/head/循环偏移；只把已证明有界的线程偏移放入 32-bit offset。
# 地址规范化发生在窗口证明之前；相关 swizzle 必要时枚举完整线程域，不能将相关项独立估界。
# descriptor 容量可向上取整以复用描述符；它不是新的物理分配，也不替代上游实际访存边界证明。
# 不把整个 allocation 限制为 <4 GiB；跨 4/16 GiB 虚拟基址仍保留完整 64-bit 基址。
# 无法证明 uniform/范围时仍走容量检查与同步回退，不强制截断未知动态索引。
# 本例已有 LLVM 记录为 68 处 rebased、0 处 capacity-guarded，详见第 6 部分。


# =============================================================================
# 第 6 部分：近期验证记录
# =============================================================================
# 1. 分块前融合完整 PV（第 36 项）
#    Frisk/generated_ir/best_noncausal_early_wave_upstream_pv_fusion_20261119/README.txt：
#    BHSD=1/32/4096/128，BM=BN=128，QK/VO=32/32。导出 256 条 MMAC、32 次 matrix read、
#    32 次 RTZ pack、36 次 DMA，额外 float4 add 为 0；两个随机输入和单-wave 重缩放用例
#    与恢复融合对照的 CPU 输出逐位一致。记录没有 GPU 性能结果。
#
# 2. causal 自动流水 + Q/KV LDS 复用（第 15 项与可选 AutoPipeline）
#    Frisk/generated_ir/causal_kv_shm_reuse_20261119/README.txt、validation.json：
#    BHSD=1/32/4096/128，BM=64，BN=32，QK/VO=128/128，2-stage KV 流水。
#    出口等待闭合完成证明后，静态 LDS 48 -> 32 KiB；Q 初始化用 [0,16384)，
#    Q 读完并经交接 barrier 后，K0/K1 复用该区，V0/V1 使用 [16384,32768)。
#    输入与参数相同的旧流水产物作对照，4 个 query tile 共 8 次 CPU 执行逐位一致，
#    最大绝对误差约 0.001030902；每 workgroup 增加 1 个交接和 2 个出口 barrier。
#    LDS 降低不等于已证实提速，GPU 正确性/耗时仍未测。此配置不是第 3 部分的 16 KiB 布局。
#    更早的 test_input -> KV 双缓冲实验同时改了 QK/VO=32 -> 128，不能作为单变量对照。
#
# 3. QK/PV 链调度（第 26/41 项，已纳入当前源码）
#    Frisk/generated_ir/causal_mma_chain_pass_20261119/validation_summary.json、pass_tests.json：
#    BM128/D128，BN16 比较 QK width=2 的 guard=2/0，BN32 比较 PV width=4、guard=4。
#    每个变体 4 个数值用例、16 个 wave 调度检查，均与各自同版本基线逐位一致；
#    最大绝对误差约 0.001030901。三个回归脚本记录共 236 项通过，gpu_tested=false。
#    BN16 guard=2 的 schedule_check.json 确认 A0 B0 ... A7 B7、8 个 QK guard，
#    K 在首个 MMA 前加载并供每对 MMA 共享。这是 IR/CPU 证据，不是目标 ISA 性能结论。
#
# 4. 命名参数兼容
#    Frisk/generated_ir/causal_kv_shm_reuse_20261119/named_options_validation.json：
#    相同配置下命名参数与旧位置参数生成的原始 LLVM IR 逐字节一致，并通过 llvm-as。
#    当前回归入口：Frisk/src/test/unittest/check_mytest_named_options.py。
#
# 5. 完整 D 输入经 block tiling 的最新 GPU 记录（组合配置）
#    Frisk/generated_ir/best_early_wave_full_dim_bk32_20261120/test_input.mlir 保留完整 D=128，
#    MyTest 用 --qk-tile=32 --vo-tile=32 真正切分；BHSD=1/32/4096/128，BM=BN=128。
#    pmc_test.log 开头记录对应 kernel.o3.ll：HSACO median=1.474885 ms，
#    PyTorch SDPA median=1.554646 ms，speedup=1.054079x；这是组合结果，不能拆成单项收益。
#    命令启用 lazy-softmax-base=8、softmax-cvt-pack=rtz、prefetch-packets=1，
#    coalesce-waits=0；并非第 3 部分未开启 34/35 的示意或裸 MyTest 默认配置。
#    命令使用 --llvm-opt=0，随后外部 default<O3>,verify 生成测试 IR。
#    目录 README 的“GPU 未测试”描述生成时状态；后补的 GPU 耗时以 pmc_test.log 为据。
#    日志另有 RNE + 去掉转换两端空 asm 的实验；两处同时变化，不能归因于单个开关。
#
# 6. 执行语义与 MMA 导出契约（基础设施）
#    Frisk/generated_ir/frisk_execution_semantics_bk32_20261120/README.txt：
#    13 组回归通过；256 条 MMA 在 translateToLLVM 时已有完整调用属性。
#    raw/O3 IR 经 llvm-diff 与上述实测基线的函数体一致；未重新执行 GPU，不能记作新提速。
#
# 7. 第 25 项两轮通用清理消融
#    Frisk/generated_ir/llvm_cleanup_split_bk32_20261120/README.txt、validation/analysis.json：
#    四模式使用相同输入和调优参数，translation 产物逐字节一致，均保留完整导出契约。
#       模式      pre-O3 静态指令数     O3 静态指令数
#       both              2985                 3024
#       early             2988                 3018
#       late              3014                 3044
#       none              3036                 3058
#    raw/O3 及保存的中间模块通过 LLVM verifier；both 与实测基线经 llvm-diff 一致。
#    去掉任一轮均改变最终 IR，两轮在此配置下并非完全重复，当前默认保留 both。
#    early 的静态指令更少不等于更快；四模式没有成对 GPU 正确性/性能测试。
#    回归记录中，生命周期核心检查通过；可选 LLVM 15 解析器不接受 range 返回属性，
#    这是工具版本限制，不能把该回归的完整命令记为无条件通过。
#
# 8. 第 35 项生命周期锚点直接导出
#    Frisk/generated_ir/register_anchor_export_bk32_20261120/README.txt、validation/comparison.json：
#    32 个向量锚点与 256 条 MMA 在翻译时已补齐契约，6 组回归通过（含 7 项 cvt-pack 测试）。
#    新 translation 等于旧 translation + 后置补齐；后续各阶段及 raw/O3 输出一致，
#    比较忽略调试信息、文件名和 metadata 编号，仍核对调用属性及实际生命周期 metadata。
#    删除 MyTest、库 pre-O3/最终导出和 fragment prefetch 共四处冗余扫描；兼容入口保留。
#    这是职责迁移的一致性验证，没有新增 GPU 耗时。
#
# 9. BK32 的 LLVM 文本调度实验（没有纳入编译器 Pass）
#    Frisk/generated_ir/bk32_schedule_experiments_20261120/README.txt、numerical_validation.json：
#    baseline / 仅改名 control，加 QK 交错 4/8 链、PV guard 间隔 4/8、V 读取窗口 2/4，
#    共 8 份 IR。它们是独立文本实验，不扩展第 41 项 --qk-interleave=0|1|2|4 的取值。
#    所有变体保留 256 条 MMAC、32 次 V read、14 个硬件 barrier、13 个显式 VM wait 站点；
#    QK 相邻累加依赖可由 64 降为 0，PV 编译器 barrier 可由 272 降为 36/20，
#    V 的 IR 读取窗口可由 8 降为 2/4；均为静态指标，不代表最终机器调度或周期数。
#    llvm-as/verify 及 SSA、内存/同步顺序检查通过；指定 head=1、query block=31 的
#    完整 S=4096 CPU 执行 8/8 通过，与基线逐位一致，参考最大绝对误差约 6.12773e-05。
#    CPU 模型不模拟 gfx936 机器 hazard 或独立 wave 时序；未做目标代码生成和 GPU 测量。
#    build.sh 直接 llc -O3 编译既有 O3 IR；再次运行通用 O3 可能改变实验调度，
#    比较时需同路线重编 baseline/control，并在最终汇编中确认调度是否保留。
#
# 10. V 逻辑规划前移与 V0 首次预取回退修复（2026-11-26）
#    输入：Frisk/generated_ir/best_early_wave_full_dim_bk32_20261120/test_input.mlir，noncausal。
#    保持用户原生成参数，包括 --pipeline=0 --v-double-buffer=1 --cross-bn-k0=1。
#    首次迁移产物 auto_pipeline_v_double_buffer_noncausal_20261126/after/kernel.ll
#    是出现回退的版本；用户提供 kernel.amdgcn.bad.log，报告加速比降至 1.036。
#    参考 k_test.gcn.best.log，仅比较主 Attn_p2 kernel：两者均为 227 VGPR、
#    16384 B LDS、无 scratch spill；不能把参考文件内其他函数的 spill 算到主 kernel。
#    历史最佳汇编中，V0 最后一包 DMA 到 wait 之间有 229 条机器指令、32 条 MMAC；
#    回退汇编中为 0 条，DMA 后紧跟 s_waitcnt vmcnt(0)，丢失了预取重叠窗口。
#
#    原因是调度保护连无前驱锚点的 stage 0 也冻结在 QK/softmax 之后。
#    当时的修复仅允许旧格式 [0,count,0,-1] 首次 DMA 安全前移；拆分后时间契约为 [0,count,-1]；
#    中间 stage、全部 wait 和显式调度继续保护，V 两槽与跨 bn K0 均保留。
#    修复后 O3 LLVM 中 V0→wait 恢复 32 条 MMAC、447 条 LLVM 指令；
#    历史最佳 IR 对应为 32 / 424。LLVM 指令数不能与上面的 229 条机器指令直接比较。
#    修复前后总量均为 256 MMAC、13 个显式 VM wait、14 个 block barrier，
#    DMA 为 16 个 dwordx4 包、20 个 dwordx2 包；LDS 仍为 16384 B。
#
#    当时修复产物（以下路径相对 Frisk/generated_ir/；当前拆分验证见第 13 条）：
#      auto_pipeline_v_regression_fix_20261126/fixed/kernel.ll
#      同目录 command.sh、after_auto_pipeline.mlir、after_fragment_scheduling.mlir、
#      after_lower_frisk_fragments.mlir 和 lowering.log 保存复现命令与各阶段 IR。
#      上级 README.txt、summary.json、assembly_analysis.json 和 verify/ 保存证据。
#    已有验证：首发前移 24 + 早期 V 流 12 + 物理 V 双缓冲 24 + 跨轮 22 = 82 项；
#    另有 task/liveness、C++ 快照/循环生命周期、构建及 MLIR/LLVM verifier 检查通过。
#    本次文档更新核对这些记录，未重新跑 GPU；修复环境无 gfx936 GPU / DTK 代码生成器。
#    尚不能声称加速比恢复，修复后的目标汇编、GPU 正确性和性能仍需在目标机器复测。
#
# 11. 提前展开 QK，并将跨 bn K0 逻辑规划前移（2026-11-26）
#    Frisk/generated_ir/auto_pipeline_early_unroll_cross_bn_20261126/README.txt：
#    保持同一 noncausal 输入和完整参数，当时产物为该目录 after/kernel.ll。
#    当时 AutoPipeline 先把内层 0..128 step 32 展开为四段；现已迁至 PreparePipeline，外层 bn 保留；
#    先显式化 legacy vector iter_arg 的更新，保留 QK0→QK1→QK2→QK3 的累加链。
#    布局选择沿 GEMM 的 acc 边传播，使四段采用相同 C 排列，避免整块累加器落 LDS。
#    早期 IR 中有四个 V stage 契约，以及唯一的 cross_iteration_plan / issue / anchor；
#    execution 消费这些标记并验证/落实，未标记的跨轮候选不再由后端重新发现。
#    最终 LDS 为 16384 B，V0→wait 保留 32 MMAC / 447 条 LLVM 指令；
#    总计 256 MMAC、13 VM wait、14 block barrier、16 个 x4 和 20 个 x2 DMA 包。
#    llvm-diff 对上条 V0 修复版未报告差异；这是职责迁移及生成一致性检查，不是 GPU 计时。
#    102 项聚焦回归通过，另有循环流水、task/liveness、布局数值检查及 MLIR/LLVM 验证。
#
# 12. 第 38/39 项合并与 MyTest 重复调用清理
#    原合并提交 76a1f719 以 e2ae5ef0 为对照，用相同工具链和输入导出六组 --llvm-opt=0 的 LLVM IR：
#    causal 的 coalesce-waits=1/0、CP-SAT 保序、strict，以及 non-causal 的
#    K swizzle 和关闭两项地址/索引规范化的 mmac-recip。六组逐字节一致，
#    且各自通过 opt -passes='default<O3>,verify'。本次未测 GPU 耗时。

#
# 13. PreparePipeline / MultiVersionBuffer / AutoPipeline 完整拆分（2026-12-01）
#    Frisk/generated_ir/multiversion_buffer_split_noncausal_20261201/ 保存用户原 noncausal 命令和产物。
#    generation.json 记录 pass_order、输入/输出哈希和校验结果；kernel.ll 与 baseline.ll 逐字节一致。
#    after_prepare_pipeline.mlir：尚无存储或时间契约；after_multiversion_buffer.mlir：
#    4 个 V 存储契约 + 1 个 K0 单槽声明，无时间计划；after_auto_pipeline.mlir 再增加
#    4 个 V 时间契约 + 1 个跨轮计划。物理 LDS 保持 16384 B。
#    10 组回归通过，包含跨进程序列化后串联、固定容量、损坏契约拒绝、延迟 DMA 和 V/K0 生命周期。
#    主产物、纯版本化及 S=3/D=1 两种附加模式都通过完整 lowering 与 LLVM 校验。
#    此记录不表示新增性能收益；本次拆分没有重新运行 GPU 计时。

# 14. 说明文件按 Frisk 当前源码对齐（2026-12-02）
#    核对 src/main.cpp、FragmentScheduling.cpp、LowerPipe.cpp 及对应 Pass 实现，
#    更新为 FriskExe 主程序、Frisk/src 源码/测试路径和 Frisk/generated_ir 历史产物路径。
#    第 83/20 项均仍有实际驱动调用：本次明确各自条件，没有从流程表虚构删除 ThreadIR 补处理。
#    使用当前 Frisk/build/src/FriskExe / Frisk/build/src/test/ThreadTilingTest 运行：
#      check_mytest_named_options.py：命名参数、旧位置参数、默认值与错误诊断通过；
#      check_block_mask_add_bypass.py：布局桥接、序列化、拒绝路径及 tile 边界检查通过；
#      check_mask_add_bypass.py：线程向量/分支模式和保护检查通过，58,080 次 CPU 数值比较通过。
#    脚本位于 Frisk/src/test/unittest/。本次仅更新说明文件，未重建编译器或重新测量 GPU 性能。

# 15. 动态 causal 内核的漏优化修复（已有产物，2026-12-07 核对）
#    输入 blockIR_causal_dynshape.mlir；已有结果来自 RunAttention.md、
#    kernel_causal_dynshape.codegen.json、kernel_causal_dynshape.validation.json，
#    以及 generated_ir/dynshape_regression/tests.json 和其中列出的专项测试日志。
#    本条是核对记录，不表示本次重新执行了这些编译器回归或 GPU 测试。
#
#    产物 SHA256（避免将旧汇编指标归给新 LLVM）：
#      before.ll：ea646f32ba8ad5670685b33e0b57b6a52c62f6c317b3ee6bd3387e01502f5dae
#      kernel_causal_dynshape.ll：dacb87fbcb7fca684b1c9646f431826eb6aad3489c3731a8242288cbf83a53fb
#    本次确认当前 .ll 的 SHA256 与 validation/codegen/tests 记录一致。
#
#    LLVM 结构指标                              修复前       修复后
#      含 MMA 的循环区域数                         2            1
#      完整 K/V 主循环基本块数                    30            8
#      完整 K/V 主循环同步 global load 数         24            0
#      完整 K/V 主循环条件分支数                  11            4
#      完整 K/V 主循环静态 barrier 数              9            8
#      LDS 分配（B）                          16384        16384
#    主循环没有同步容量回退，不代表全 kernel 没有同步读取：尾块受保护读取仍存在。
#    已有编译记录为 68 处有界 DMA 窗口、0 处容量回退；不能推广到所有动态输入 IR。
#
#    CPU lane/DMA 模型（采样最后 query 块，非 GPU 周期）：
#      qLen=kvLen=4096 的 barrier：297 → 265；4100：321 → 289。
#      4096 与未完成 DMA 重叠的 MMA 次数：7168 → 8160；Q 读取量均为 32768 B。
#    validation 的 40 个动态采样 case、6 个 zero/rebase 定向 case 与 tests.json 记录的
#    2 个 4 GiB 边界 case 通过；atol=rtol=0.01。模型延迟 DMA 写入直到 wait，
#    检查数值、分配/head 边界、输出覆盖和 dispatch 双射，不模拟独立 wave 的真实时序。
#    完整 LLVM verifier 和相关专项日志也已有通过记录；hardware_tested 明确为 False。
#
#    旧 kernel.amdgcn.bad.log：256 VGPR、104 SGPR、768 B/thread scratch、
#    335 VGPR spills、6 SGPR spills、occupancy=1、16 KiB LDS。
#    RunAttention.md 引述的旧 0.68 是 SDPA median / kernel median；这些旧指标不能证明
#    新 LLVM 已降低 spill 或加速比超过 1。需要为当前 .ll 重新生成并实测同一个 HSACO。
#    复现入口：generate_kernel_causal_dynshape.sh、script/analyze_attention_codegen.py、
#    Frisk/src/test/unittest/check_dynamic_attention.py；硬件入口为 launchKernel_ds.py
#    和 script/validate_dynamic_attention.py，具体命令见 RunAttention.md。


# =============================================================================
# frisk.GraphIR -> frisk.BlockIR 时，内存空间的确定方法：

# 当前实现中，**外部 buffer 的 memspace 由 GraphIR 类型指定；中间 tile 的 memspace 由 `LowerFriskGraph` 按固定规则选择。这里没有运行全局存储空间优化分析。**

# 你看到的“不体现内存位置”，主要指计算结果的 `tensor<...>`。GraphIR 区分两种对象：

# | 对象 | GraphIR 表达 | 是否包含位置 |
# |---|---|---|
# | 输入/输出 buffer | `memref<..., 1>` | 是，`1` 为 global |
# | 显式 shared buffer | `memref<..., 3>` / `alloc_shm` | 是，`3` 为 shared |
# | 中间计算 tile | `tensor<MxNxf16>` | 否，只表示逻辑值 |

# 这个区分在 [FriskGraphTypes.td](/data2/xsl/DeepGenGraph/Frisk/include/Dialect/FriskGraph/IR/FriskGraphTypes.td:22) 中明确规定。你的 [GraphIR 文件](/data2/xsl/DeepGenGraph/blockIR_causal_dynshape.graph.mlir:2) 中，Q/K/V/O 参数类型末尾就有 `1`。

# **中间 tile 降到 BlockIR 时，目前采用以下规则：**

# | GraphIR 操作/位置 | BlockIR 中的选择 |
# |---|---|
# | `load` 的结果 | 创建 `space=3` 的 `alloc_buffer`，再从源 buffer `copy` 进去 |
# | `gemm/matmul` | A、B 转为 `space=3` 的表示；acc 和结果为默认 `space=0` |
# | `reduce` | 输入转为 `space=3`；目标分配也指定 `space=3` |
# | 普通逐元素计算、tile cast、部分 full | 根据结果的**直接用户**选择 `3` 或 `0` |
# | 循环携带值、分支等结构边界 | tile 转成 `vector`，保持 SSA 值传递 |
# | `store` | 源 tile 转为 `space=3` 表示；目标 buffer 保留原 memspace |
# | `alloc_shm` | 继承其显式 shared 类型 |

# 逐元素结果的选择集中在 [needsShared / resultType](/data2/xsl/DeepGenGraph/Frisk/src/Conversion/FriskGraphLowering/FriskGraphLowering.cpp:47)：

# ```python
# # 概括当前代码：只检查直接用户
# needs_shared = any(
#     用作_gemm或matmul的A或B
#     or 用作_reduce输入
#     or 用作_online_softmax的scores
#     or 用作_store的数据
# )
# result_space = 3 if needs_shared else 0
# ```

# 这是局部规则，没有沿整张图递归传播，也没有比较寄存器压力和 LDS 成本。GEMM、load、reduce、online_softmax 等还有自己的专门规则，不都走这个函数。具体见 [lowerGraph](/data2/xsl/DeepGenGraph/Frisk/src/Conversion/FriskGraphLowering/FriskGraphLowering.cpp:151)。

# **但最容易误读的一点是：BlockIR 中 `memref<..., 3>` 不一定意味着实际写入 LDS。**

# `gemm/add/mul/cast` 等带有 `ComputedTile` trait，其结果是新的逻辑 tile 值。源码明确规定：结果的 memref 类型**不强制物化到该地址空间**，后续 lowering 可以一直保存在寄存器里，直到显式 copy/store 边界。因此：

# - `alloc_buffer(space=3) + copy`：表达共享存储与搬运。
# - `add/cast/... -> memref<...,3>`：可能只是计算值的 BlockIR 表示，不能据此推断新增 LDS 读写。
# - 默认 `space=0` 是这里的 local 表示，也不保证最终物理寄存器分配没有 spill。

# 这份契约见 [FriskTraits.h](/data2/xsl/DeepGenGraph/Frisk/include/Dialect/Frisk/IR/FriskTraits.h:8)。

# 所以，针对你后续判断通用性的目的，当前值得关注的是：**GraphIR 的 tile 本身保持位置无关，但 Graph→Block lowering 已嵌入了“load 先 shared staging、GEMM 输入用 shared 表示”等策略；同时 BlockIR 的 memref 又兼作逻辑值表示。** 后续若要整理设计，可以把“真实 buffer 的地址空间”和“计算 tile 的布局/存储偏好”分开表达，让这些选择更容易独立调整。



# =============================================================================
# 附：MMAC 16x16x16 的坐标（lane 号 l，寄存器号 r，详见 1014.md 第 4 节）
# =============================================================================
#   A 的第 r 个 half：A[l % 16, 4 * (l // 16) + r]
#   B 的第 r 个 half：B[4 * (l // 16) + r, l % 16]
#   C 的第 r 个 float：C[l % 16, l // 16 + 4 * r]
#
# 相关说明：
#   RunAttention.md（静态/动态 ABI、启动约定、已有动态回归与 GPU 复测命令）
#   Frisk/src/test/unittest/check_dynamic_attention.py（六参数 ABI、动态长度、数值与延迟 DMA）
#   Frisk/src/test/unittest/check_dynamic_dma_windows.py（局部 descriptor、64-bit 基址与回退）
#   Frisk/src/test/unittest/check_loop_layout_recurrence.py（主/尾循环 native O 交接）
#   Frisk/src/test/unittest/check_masked_dma.py（完整块 DMA 与受保护尾块）
#   Frisk/src/test/unittest/check_shm_liveness.py（动态 uniform 上界与共享生命周期）
#   script/analyze_attention_codegen.py（LLVM/AMDGCN 结构报告，不等于硬件性能）
#   generated_ir/dynshape_regression/tests.json（已有动态回归产物与日志索引）
#   Frisk/src/test/unittest/（Python 回归脚本已从 test/ 根目录迁入）
#   Frisk/src/test/unittest/check_frisk_semantics.py（执行语义 / MMA 即时导出）
#   Frisk/src/test/unittest/check_llvm_cleanup_contracts.py（契约与通用清理拆分）
#   Frisk/src/test/unittest/check_register_anchor_export.py（锚点直接导出及兼容性）
#   Frisk/src/Conversion/ConvertToLLVM/{PVInterleave,PairedLDS}.md（当前 Thread 调度）
#   Frisk/src/Conversion/FriskToBase/{VDoubleBuffer,SharedSwizzle}.md（联合规划）
#   Frisk/src/Conversion/FriskToBase/FriskFragmentIR.md
#   Frisk/src/Pipeline/README.md（自动流水和同步清理；执行位置以当前源码为准）
#   Frisk/src/test/unittest/check_shared_cross_iteration.py（跨轮 token、guard、drain 回归）
#   Frisk/src/test/unittest/check_thread_fragment_schedules.py（29/30/31 当前调度回归）
#   Frisk/src/test/unittest/check_thread_lds_addresses.py（24 当前地址证明回归）
#   Frisk/src/test/unittest/check_thread_backedge_barrier.py（33 ThreadIR 回归）
#   Frisk/src/test/unittest/check_fragment_defer_lane_sum.py（22 FragmentIR 递推与出口通信）
#   Frisk/src/test/unittest/check_block_lazy_softmax_noncausal.py（34 BlockIR 非因果基准改写）
#   Frisk/src/test/unittest/check_thread_packet_prefetch.py（71 ThreadIR GM 预取）
#   Frisk/src/test/unittest/check_mma_interleave.py（26/41 调度、预算和 guard 回归）
#   Frisk/src/test/unittest/check_pipeline_pass_split.py（独立 Pass、序列化后串联、契约与幂等）
#   Frisk/src/test/unittest/check_multiversion_buffer.py（独立 S/D、纯版本化及共享生命周期检查）
#   Frisk/src/test/unittest/check_auto_pipeline_shm_reuse.py（自动流水的出口等待和复用）
#   Frisk/src/test/unittest/check_auto_pipeline_v_stream.py（V 逻辑契约及拒绝路径）
#   Frisk/src/test/unittest/check_auto_pipeline_v_head_prefetch.py（V0 安全前移与边界）
#   Frisk/src/test/unittest/check_v_double_buffer.py（消费早期计划、物理验证与落实）
#   Frisk/generated_ir/auto_pipeline_v_regression_fix_20261126/README.txt（历史 V0 修复及复测入口）
#   Frisk/src/test/unittest/check_auto_pipeline_cross_iteration.py（早期展开、递推及跨轮契约）
#   Frisk/generated_ir/auto_pipeline_early_unroll_cross_bn_20261126/README.txt（历史展开/跨轮迁移验证）
#   Frisk/generated_ir/multiversion_buffer_split_noncausal_20261201/generation.json（三 Pass 拆分后的生成与校验）
#   Frisk/generated_ir/shared_memory_plan/README.txt（28 联合布局 / DMA 的历史验证记录）
#   Frisk/generated_ir/thread_approximate_math/README.md（19 前移验证记录）
#   Frisk/generated_ir/thread_mask_add_bypass/README.md（20 前移验证记录）
#   SafeSoftmax最后两项优化说明.md
#   测试数据分析/1014.md（布局）、测试数据分析/1104.md（收益）
#   Frisk/generated_ir/noncausal_lazy_base/README.txt（第 34 项历史实验）
#   Frisk/generated_ir/thread_lazy_softmax_base_20261118/noncausal/README.txt（第 34 项历史 ThreadIR 迁移验证）
#   Frisk/generated_ir/thread_lazy_softmax_base_fix_20261118/README.txt（第 23/34 项地址生命周期修复）
#   Frisk/src/test/unittest/check_softmax_cvt_pack.py（第 35 项当前 ThreadIR 回归）
#   Frisk/generated_ir/thread_softmax_cvt_pack_20261118/assembly_audit/diagnosis.json（迁移产物审计）
#   Frisk/generated_ir/noncausal_cvt_pack_pass/README.txt（第 35 项历史 LLVM 版实测）
#   Frisk/generated_ir/causal_mask_lowering/README.txt（第 6/13 项新增能力）
