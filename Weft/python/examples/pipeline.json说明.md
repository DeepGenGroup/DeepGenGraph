# pipeline.json 调优参数说明

本文说明下方示例中的 **64 个 `options` 参数和 2 个环境变量**，依据当前工作区的配置解析和编译器实现核对。示例是一组 Attention 调优配置，不代表编译器默认配置，也不保证对所有形状或算子最优。

## 配置格式与默认值

- `options` 的键不带 `--`，例如 `"qk-tile": 32` 会转换为 `--qk-tile=32`。值只支持字符串、整数和布尔值；布尔值会转换为 `0/1`。小数参数应写为字符串，例如 `"lazy-softmax-base": "8.5"`。
- `environment` 只接受 `WEFT_*` 名称及字符串值，例如对齐值应写成 `"16"`。
- 下表“默认值”指通过 Python `PipelineConfig` 编译、未显式指定该键时的值。Python 默认补入 `pipeline=0`、`reorder=1`、`pack-shared=1`、`wmma-layout="3.3"`、`math="strict"`，并根据 `opt_level` 选择 `llvm-opt`；其余使用后端默认值。直接调用 `weftc` 时，`wmma-layout` 默认是 `"shuffle"`（`3.2`）。
- 表中的 `0/1` 通常表示关闭/开启；带特殊含义的 `0`、`-1` 和空字符串会单独解释。预算中的 `word` 均为 **32 位字，按每线程计算**，不是整个 block 的字节数。
- `threads`、`block-warps` 属于 DSL 启动配置，应通过 `@kernel_global(block=..., block_warps=...)` 设置；输入、输出和编译阶段也由 Python 编译器管理，不放入此 JSON。

## 配置示例

下方示例与 `attention.causal.pipeline.json` 一致，适用于 B8、H32、D128 的动态因果 MHA。

```json
{
  "options": {
    "pipeline": 0,
    "reorder": 1,
    "pack-shared": 1,
    "wmma-layout": "3.3",
    "math": "approx",
    "qk-tile": 32,
    "vo-tile": 32,

    "register-lifetimes": 1,
    "uniform-masks": 1,
    "prefetch-packets": 1,
    "fuse-mask-add": 1,
    "lds-reuse-words": 0,
    "retain-fragment-words": 32,

    "dma-export": "asm128",
    "shared-copy-constraints": "",
    "swizzle-v": "off",
    "swizzle-v-arg": -1,

    "auto-pipeline-slots": 0,
    "auto-pipeline-distance": -1,
    "v-double-buffer": 1,
    "cross-bn-k0": 1,
    "k-lds-prefetch": 8,
    "k-tail-prefetch": 4,
    "qk-interleave": 0,
    "pv-interleave": 4,
    "qk-guard-group": 2,
    "pv-guard-group": -1,
    "qk-prefetch-words": 32,

    "causal-mask": "finite",
    "mask-add-bypass": "approx",
    "softmax-fragments": "fragment",
    "lazy-softmax-base": 8,
    "softmax-cvt-pack": "rtz",
    "local-reduce": "approx",
    "local-reduce-chains": 4,
    "local-reduce-min-inputs": 16,
    "local-reduce-ops": "all",
    "defer-lane-sum": "approx",
    "defer-lane-sum-wave-size": 0,

    "selective-address-hoist": 1,
    "qk-init-mov64": 1,
    "local-reduce-tree": 3,
    "defer-lane-max": 1,
    "interleave-pv-packs": 1,
    "workgroup-flatten-batch": 1,
    "workgroup-group-size": 16,
    "workgroup-reverse": 1,
    "workgroup-query-axis": "x",
    "workgroup-head-axis": "y",

    "hoist-lds-bases": 1,
    "hoist-lane-shuffles": 1,
    "simplify-loop-control": 1,
    "llvm-cleanup": "both",
    "llvm-opt": 3,

    "cpsat-export": "",
    "cpsat-import": "",
    "cpsat-baseline": "",
    "cpsat-loop": "",
    "cpsat-unroll-max-trip-count": 0,
    "cpsat-unroll-max-expanded-ops": 2048,
    "cpsat-dump-ir": "",
    "cpsat-stop-after": 0,
    "analyze-register-pressure": 0,
    "dump-llvm-passes": 0
  },
  "environment": {
    "WEFT_GM_TO_SHM_MODE": "async",
    "WEFT_GM_TO_SHM_ALIGNMENT": "16"
  }
}
```

## 1. 基础布局、分块与数学模式

| 参数 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `pipeline` | `0` | `0/1`，控制旧手工软件流水调度，处理带 `pipeline.stage/order` 的循环。与基于循环提示的自动流水独立，`0` 不等于关闭所有流水。 |
| `reorder` | `1` | `0/1`，控制展开后的指令重排，改善加载与计算的调度。与 workgroup 顺序无关。 |
| `pack-shared` | `1` | `0/1`，控制共享内存行布局及自动 XOR 规划。保留原选项名以兼容旧配置。 |
| `wmma-layout` | `"3.3"` | WMMA 操作数传递布局：`"3.1"` / `"shared"`（共享内存）、`"3.2"` / `"shuffle"`（lane shuffle）、`"3.3"` / `"b-permute"`、`"3.4"` / `"inner-inst-b-permute"`。数字版本必须写成字符串。 |
| `math` | `"strict"` | `"strict"`、`"mmac"`、`"mmac-exp2"`、`"mmac-recip"`、`"approx"`，控制浮点重结合、native exp2 和倒数归一化等，见下表。 |
| `qk-tile` | `0` | QK 沿 head dimension 的归约分块大小。非负整数；`0` 按 DSL 提示和 DMA 策略自动选择。显式正值必须为 16 的倍数并整除 Q/K 对应 D，例如 D=128 时可用 `16/32/64/128`。严格模式不允许改变归约分组，此时需保持完整 QK D。 |
| `vo-tile` | `0` | V/O 沿输出列维度的分块大小，不是归约维度。非负整数；`0` 自动，正值必须为 16 的倍数并整除 V/O 对应 D。与 `qk-tile` 独立覆盖。 |

| `math` 值 | 数学变换含义 |
| --- | --- |
| `"strict"` | 不授权非严格浮点重结合，不启用 native exp2 或倒数归一化；仍可进行语义保持的优化。 |
| `"mmac"` | 允许 MMAC 累加融合及相关非严格重结合，不启用下面两类近似函数替换。 |
| `"mmac-exp2"` | 在 `mmac` 基础上使用 native exp2。 |
| `"mmac-recip"` | 在 `mmac` 基础上使用倒数乘法实现归一化。 |
| `"approx"` | 同时允许上述近似数学变换；需要显式授权近似语义的其他参数仍需单独开启。 |

## 2. 寄存器存活期、掩码与片段复用

| 参数 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `register-lifetimes` | `1` | `0/1`，优化寄存器值和地址计算的存活期，减少不必要的长生命周期。 |
| `uniform-masks` | `0` | `0/1`，识别整个 tile 均有效的情况，简化掩码并生成完整 tile 快速路径。 |
| `prefetch-packets` | `0` | `0/1`，提前读取普通 global-memory packet 到寄存器。与 LDS fragment 预取不同，直接 DMA 路径可能没有匹配对象。 |
| `fuse-mask-add` | `1` | `0/1`，融合掩码生成与 score 加法，减少中间操作。 |
| `lds-reuse-words` | `0` | 非负整数，LDS 读取片段的寄存器复用预算，单位 words/thread；`0` 关闭。它不指定 LDS 分配容量。 |
| `retain-fragment-words` | `0` | 非负整数，跨循环保留不变操作数片段的预算，单位 words/thread；`0` 关闭。按完整片段保留，可减少重复读取，但会增加长期占用的寄存器。 |

## 3. DMA、共享内存拷贝与 swizzle

| 参数 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `dma-pack` | `"legacy"` | `"legacy"`：常规规划；`"useKPack"`：要求最大 DMA 宽度，并可扩大未显式指定的 Attention 分块；`"noKPack"`：宽 DMA 策略中减少参与拷贝的 wave。后两者均要求 `WEFT_GM_TO_SHM_MODE="async"`，仍需满足实际布局和硬件约束。 |
| `dma-export` | 随拷贝模式选择 | `"split32"`：将宽 DMA 拆成 dword；`"hcu128"`：宽 HCU intrinsic；`"asm128"`：buffer DMA inline asm，支持相应的 8/16 字节宽包。未指定时，async/hybrid 选择 `asm128`，其他模式选择 `split32`。JSON 中不接受 `"auto"`。 |
| `shared-copy-constraints` | `""` | 为指定 ABI 输入设置早期共享拷贝约束。格式 `"arg:bytes[:src:dst],..."`，例如 `"1:8:9:3"`；空串不添加约束。`arg` 为有效的非负参数索引；`bytes` 为每 lane 的 `4/8/16` 字节；可选 XOR 位 `src/dst` 在 `0..30` 且不同。还须通过实际拷贝、布局和导出器合法性检查。 |
| `k-dma` | `"128"` | 兼容参数：`"128"` 不添加额外的窄化约束；`"64"` 等价于对 `k-dma-arg` 添加 `arg:8`；`"64-swizzle"` 添加 `arg:8:9:3`。名称中的 64/128 是位宽；当前实现不是在 LLVM 阶段修改 K DMA。 |
| `k-dma-arg` | `1` | 非负整数，`k-dma` 兼容约束所作用的函数 ABI 输入编号，从 0 开始。必须对应实际拷贝输入；不能仅凭“第二个矩阵操作数”推断它是 K。 |
| `swizzle-q` | `"auto"` | 自动根据行宽和 DMA 宽度设置 Q 的 XOR 位。`"off"` / `0` 关闭，`"on"` / `1` 等价于 `"8:6"`，也可显式写 `"源位:目标位"`。两位须不同且在 `4..30`，保留 16 字节包内地址。 |
| `swizzle-k` | `"auto"` | K 的共享内存 XOR 布局，可选值与 `swizzle-q` 相同。 |
| `swizzle-v` | `"off"` | V 的共享内存 XOR 布局，可选值与 `swizzle-q` 相同。 |
| `swizzle-q-arg` | `-1` | `-1` 从 `weft.shared_role="q"` 元数据识别输入；非负整数显式指定 Q 的 ABI 参数编号。 |
| `swizzle-k-arg` | `-1` | `-1` 从 `weft.shared_role="k"` 元数据识别输入；非负整数显式指定 K 的 ABI 参数编号。 |
| `swizzle-v-arg` | `-1` | `-1` 从 `weft.shared_role="v"` 元数据识别输入；非负整数显式指定 V 的 ABI 参数编号。 |

Q、K 默认沿全局内存的连续轴存放整行，分别对应 `[BM, BK]`、`[BN, BK]`。规划器先按对齐、源步长、完整 wave 和导出能力选择最大可用 DMA 宽度，再比较行内 XOR 与原始行布局的读取开销。无需手填位号。显式 `off` 禁用相应输入的 XOR。日志中的 `pack=1` 表示不交错行，`copy=16B` 表示每个 lane 搬运 128 位。

| FP16 BK | 每行字节数 | DMA128 下的自动 XOR 候选 |
|---:|---:|---|
| 16 | 32 | `7:4` |
| 32 | 64 | `7:4, 8:5` |
| 64 | 128 | `7:4, 8:5, 9:6` |
| 128 | 256 | `8:4, 9:5, 10:6` |

Swizzle 位编号基于相对 allocation 的**字节地址**，含义为“目标位 XOR 源位”。例如 `8:6` 对应 `offset ^= ((offset >> 2) & 64)`。显式布局必须满足 tile 大小、alias、生产者及读取包的约束，不能将所有位数组合视为可用配置。`shared-copy-constraints` 的位范围与 `swizzle-q/k/v` 不同：前者参与 DMA 宽度的联合规划，因此 `9:3` 配合 8 字节包可以表达兼容 K 布局；后者要求保留 16 字节包。

显式 `dma-export` 不会随环境变量变化而自动重选。当前驱动源码注明 gfx936 DTK 不接受相应宽 HCU global-load intrinsic，因此 `hcu128` 是否可用取决于目标工具链。

## 4. 自动流水、LDS 预取与 MMA 交错

| 参数 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `auto-pipeline-slots` | `0` | 非负整数，共享缓冲区版本/槽位数量；`0` 使用循环注解，正值覆盖槽位数。是否能流水仍取决于循环提示、存储与依赖证明。 |
| `auto-pipeline-distance` | `-1` | 整数 `>= -1`。`-1` 使用提示推导距离，通常为提示阶段数减一；`0` 只保留缓冲区版本化，不提前发出后续迭代的拷贝；正值为拷贝提前的循环迭代数，要求已有足够槽位。 |
| `v-double-buffer` | `0` | `0/1`，为符合条件的矩阵拷贝流规划双缓冲并安排重叠，在 Attention 中用于 V 分片。 |
| `cross-bn-k0` | `0` | `0/1`，规划跨 key tile 迭代的 opening DMA/K0 预取及依赖，使下一轮加载有机会与当前计算重叠。 |
| `k-lds-prefetch` | `0` | 整数 `0..8`，FragmentIR 中 LDS 操作数的提前读取距离，以首次消费者之前的 MMA 数量计；`0` 关闭该额外预取。不是提前几个 BN tile。 |
| `k-tail-prefetch` | `0` | 整数 `0..8`，允许经过 lane-local reduction 的 LDS 预取距离，并约束归约边界前的预取窗口；`0` 关闭对应路径。 |
| `qk-interleave` | `0` | `0/1/2/4`，QK 独立 MMA 累加链的调度宽度。`0` 关闭，`1` 串行但使用相应预加载/guard 策略，`2/4` 交错相应数量的输出片段。不是 wave 数。 |
| `pv-interleave` | `0` | `0/1/2/4`，PV 独立 MMA 累加链的调度宽度，各值含义同上。 |
| `qk-guard-group` | `2` | 整数 `-1..32`，QK 调度 guard 分组：`-1` 在每条 MMA 前后加 guard；`0` 不加；正值 N 在每 N 条 MMA 后加一个，末尾不足 N 条也加。 |
| `pv-guard-group` | `-1` | 整数 `-1..32`，PV guard 分组，规则与 QK 相同。对应 interleave 关闭时不独立启用调度。 |
| `qk-prefetch-words` | `32` | 非负整数，QK 交错候选中不同 B 操作数的寄存器占用预算，单位 words/thread；`0` 拒绝所有 QK 交错候选。 |

Guard 是约束编译器指令调度的屏障，不是额外的 GPU 线程同步。预取距离和交错宽度增大通常会增加同时存活的值；数值合法并不意味着一定匹配变换或提升性能。

## 5. Softmax、因果掩码与归约

| 参数 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `causal-mask` | `"off"` | 因果掩码的 lowering 优化：`"off"` 不启用该优化；`"i32"` 使用整数比较路径；`"finite"` 使用有限 score 假设进一步简化并忽略 signed-zero 差异。`off` 不会移除 DSL 已定义的因果掩码，开启也不会将非因果算法改成因果算法。 |
| `mask-add-bypass` | `"off"` | `"off"` / `"approx"`，使有效位置的零 mask 加法直通；`approx` 要求 `math="approx"`，允许忽略相应加零的零符号差异。当前不接受旧的 `"legal"` 值。 |
| `softmax-fragments` | `"off"` | `"off"` 不调度；`"fragment"` 按片段安排 exp2、转换等生产者；`"pv"` 进一步按实际 PV MMA 使用点安排这些片段。保留原有 FP32 求和 DAG 与内存/MMA 顺序。 |
| `lazy-softmax-base` | `"off"` | `"off"` 或 `0` 关闭；有限阈值 `0 < T <= 15` 开启，延迟 online softmax 基准更新及重缩放。示例为 `8`；小数写成字符串，如 `"8.5"`。当前主流水仅在非 strict 且未启用 CP-SAT 时尝试此变换。 |
| `softmax-cvt-pack` | `"off"` | `"off"` / `"rtz"`，后者使用向零舍入的 FP32→FP16 打包转换，改变概率值转换的舍入行为。 |
| `local-reduce` | `"off"` | `"off"` 关闭；`"legal"` 只进行可证明合法的线程内归约重排；`"approx"` 允许近似浮点重结合，要求 `math="approx"`。将长串行归约拆成多条部分累加链后合并。 |
| `local-reduce-chains` | `4` | 整数 `2..16`，部分累加链数量；链数越多通常需要更多寄存器。 |
| `local-reduce-min-inputs` | `16` | 触发局部归约优化的最小输入数，整数，必须满足 `2 * local-reduce-chains <= N <= 2048`。即使 `local-reduce="off"`，该组合仍会被验证。 |
| `local-reduce-ops` | `"all"` | `"all"` 或 `add,mul,and,or,xor,min,max` 的非空逗号分隔子集，例如 `"add,max"`。不能写成 JSON 数组或带空项的字符串。 |
| `defer-lane-sum` | `"off"` | `"off"` 关闭；`"legal"` 延后符合条件的整数跨 lane 求和；`"approx"` 允许浮点求和延后到循环外，要求 `math="approx"`。只对可证明符合递推条件的循环生效。 |
| `defer-lane-sum-wave-size` | `0` | `0` 交由驱动确定；启用 `defer-lane-sum` 时当前编译链要求 wave64，因此显式值应为 `64`，`32` 会报错。该值不是 block 的线程数。 |

### 5.1 Attention 主循环的 LLVM 优化

以下五项默认关闭。它们要求 `math="approx"`、`llvm-opt=3`、启用 `lazy-softmax-base` 且未使用 CP-SAT 显式调度。Pass 在寄存器存活期处理之后匹配 wave64 的双行 Max 归约。未匹配的结构保持原状。

| 参数 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `selective-address-hoist` | `0` | `1` 让 LICM 复用 K 读地址、部分 64 位 DMA 偏移和第一组 V 矩阵读地址。保留另一组地址的局部计算以控制寄存器占用。依赖 `register-lifetimes=1` 生成的地址标记。 |
| `qk-init-mov64` | `0` | `1` 用两条 `v_mov_b64_e32` 初始化每个 QK 累加器的四个元素，保留当前行的动态基准。用于支持该指令的目标，例如 gfx936。 |
| `local-reduce-tree` | `0` | `3` 将每行 32 个分数和负无穷初值按三路分组构建 Max 归约树。与 `local-reduce-chains` 分开控制。 |
| `defer-lane-max` | `0` | `1` 先用 lane 局部最大值做 wave 投票，仅在重标定分支执行四次跨 lane 交换。若数值最大值还被其他计算使用，保持原路径。 |
| `relative-mask-immediates` | `0` | `1` 在 wave64 Attention 主循环中，将两行的因果掩码边界分别减去 lane 的列基址和高半区偏移，再与 0 到 63 的立即数比较。仅在能证明边界范围和列映射时改写。 |
| `interleave-pv-packs` | `0` | `1` 在前八个 P 片段打包后，交错安排 V 读取、PV 矩阵计算和其余打包。要求 `softmax-fragments="fragment"` 和匹配的读取、同步及数据依赖。 |

可在 `block-to-llvm.log` 搜索 `Attention loop:`。本例完整命中时输出 `addresses=37 qk-init=16 max-tree=1 defer-max=1 pv-packs=1`。其中 `addresses` 是移动或移除的地址标记数。复测各项时可保持 group16 和 PV 交错不变，单独切换前四项。将五项都设为 0 可关闭整个后期优化。

## 6. Workgroup 顺序

| 参数 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `workgroup-group-size` | `0` | 非负整数，每个 head 分组处理的 query tile 数量。`0` 关闭重排；正值开启，支持不足一个完整组的尾组。改变逻辑 block ID 映射，不改变 launch grid。 |
| `workgroup-flatten-batch` | `false` | 设为 `1` 将 z 轴 batch 与 y 轴 head 一起分组，要求 query=x、head=y 和静态正的 batch 范围。尾组宽度按剩余 query tile 数计算。仅在 `workgroup-group-size>0` 时生效。 |
| `workgroup-reverse` | `false` | `0/1`、布尔值 `false/true` 或字符串 `"false"/"true"`。启用分组时反转逻辑 query 顺序；`group-size=0` 时不独立生效。 |
| `workgroup-query-axis` | `"y"` | `"x"` / `"y"` / `"z"`，query tile 所在的 block 轴。示例设为 `"x"` 以匹配对应 Python DSL。 |
| `workgroup-head-axis` | `"x"` | `"x"` / `"y"` / `"z"`，head 所在的 block 轴，须与 query 轴不同。示例设为 `"y"`。不接受脚本层的 `"auto"`。 |

重排要求各 workgroup 相互独立。动态 query 轴通过序列长度参数和 query tile 大小得到范围。head 轴和参与分组的 batch 轴需要静态范围。

## 7. 地址、循环、同步及 LLVM 清理

ThreadIR 固定运行有界 affine 化简，只折叠能由循环边界证明的整除和取模。非 CP-SAT 路径在启用 Thread 计算组时还会检查回边同步，只有下一轮入口和循环出口的等待都能保护读者时，才删除循环尾的冗余屏障。这两项无需配置。

| 参数 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `hoist-lds-bases` | `1` | `0/1`，整理和提升 LDS 基址计算，减少循环内重复地址工作。 |
| `hoist-lane-shuffles` | `1` | `0/1`，提升可证明不变的 lane shuffle 相关计算。 |
| `simplify-loop-control` | `1` | `0/1`，简化符合条件的循环控制；是否展开或消除循环还取决于标记、trip count 和展开预算。 |
| `llvm-cleanup` | `"both"` | `"none"` 关闭自定义清理；`"early"` 仅早期；`"late"` 仅导出前；`"both"` 两者均启用。`math="strict"` 或 CP-SAT 接管调度时跳过这些清理。 |
| `llvm-opt` | 取决于 `opt_level` | 仅 `0/3`：`0` 不运行导出阶段的 LLVM O3；`3` 运行 `default<O3>`。Python 在 `opt_level==3` 时默认传 3，否则传 0；直接调用后端默认 3。显式 JSON 值覆盖此推导；CP-SAT 路径不运行该 O3。 |

`llvm-cleanup="none"` 和 `llvm-opt=0` 控制不同阶段，不能相互替代。导出 LLVM 的优化级别也与后续生成 HSACO 的代码生成优化级别分开。

## 8. CP-SAT 调度与诊断

| 参数 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `cpsat-export` | `""` | 空串关闭；非空字符串为调度问题 JSON 的导出路径。导出问题本身不会调用求解器。 |
| `cpsat-import` | `""` | 空串关闭；非空字符串为已求解 schedule JSON 的输入路径，编译器重建问题并校验后应用。 |
| `cpsat-baseline` | `""` | 空串关闭；非空字符串为基线调度 JSON 的输出路径。单独指定也会启用 CP-SAT 工作流。 |
| `cpsat-loop` | `""` | 空串自动选择唯一标记循环，或单个 kernel 的外层计算/拷贝循环；也可显式写 `"函数名:affine前序编号"`，例如 `"Attn_p2:0"`。 |
| `cpsat-unroll-max-trip-count` | `0` | 非负整数，旧 Base 路径中允许准备展开的最大 trip count，`0` 不启用该可选展开。当前 `weftc` 的 CP-SAT Fragment 路径设置 `unrollAll=true`，对静态内层循环完全展开，不使用此阈值限制展开。 |
| `cpsat-unroll-max-expanded-ops` | `2048` | 非负整数，旧 Base 准备展开路径的操作数预算；当前 Fragment 全展开路径不使用该预算限制。 |
| `cpsat-dump-ir` | `""` | 空串不输出；非空字符串为 CP-SAT 阶段 IR 的保存路径。该键本身不会启用 CP-SAT。 |
| `cpsat-stop-after` | `0` | `0/1`；`1` 在 CP-SAT 导出/导入处理后停止，不再生成 LLVM。必须同时设置 export/import/baseline 中至少一个非空路径。 |
| `analyze-register-pressure` | `0` | `0/1`，打印寄存器压力分析信息。IR 估计不等于目标机器寄存器分配结果。 |
| `dump-llvm-passes` | `0` | `0/1`，输出 LLVM 优化阶段的 IR 快照，便于比较变换效果。不会自动选择最佳参数。 |

CP-SAT 要求 `pipeline=0`，并接管 Fragment 调度，停用多项启发式重排、预取、双缓冲、跨迭代和后续调度优化。不要将这些手工调度参数与 CP-SAT 结果解释为简单叠加。完整的导出→求解→导入流程可参考 [`../smt/run_pipeline.py`](../smt/run_pipeline.py)。

路径建议使用绝对路径，因为 Python 编译阶段在各自构建目录中执行。需要 `cpsat-stop-after=1` 时应直接调用 `weftc` 或专用脚本；普通 Python LLVM 编译阶段需要输出 LLVM 文件，提前停止不能完成该阶段。

## 9. 环境变量

| 环境变量 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `WEFT_GM_TO_SHM_MODE` | `"legacy"` | `"legacy"`：保留常规拷贝路径；`"async"`：将可处理的 global→shared 拷贝提升为异步任务；`"sync"`：先建模任务，再降回同步拷贝；`"hybrid"`：优先直接异步 DMA，无法使用合法直接包的布局可回退同步。显式 DMA 宽度约束不能靠回退绕过。 |
| `WEFT_GM_TO_SHM_ALIGNMENT` | `"0"`（未设置） | 字节对齐保证，字符串形式的 `0` 或正的 2 次幂，如 `"4"`、`"8"`、`"16"`。`0` 使用元素对齐或已有拷贝对齐信息；正值是调用者对所有提升后 tile 起始地址的保证，不会自动对齐地址或补 padding。legacy 路径不使用该提升参数。 |

Python `PipelineConfig.load()` 默认补入 `WEFT_GM_TO_SHM_MODE="legacy"`。只有直接调用后端、未设置该环境变量且启用 CP-SAT 时，后端才会默认选择 async；不能假定 Python 入口也自动切换。

## 常见组合约束

- `dma-pack="useKPack"` 或 `"noKPack"` 必须搭配环境中的 `"async"`，不是 `"hybrid"`。
- `mask-add-bypass`、`local-reduce`、`defer-lane-sum` 中任意一个设为 `"approx"`，都要求 `math="approx"`。若将本示例改为 strict，应同时调整这些开关及 QK 分块。
- `qk-tile`、`vo-tile` 是 head dimension 上的分块，不是 DSL 的 BM/BN，也不负责修改输入形状。显式值优先于对应 DSL 提示，`0` 才交由自动选择。
- `k-dma="64-swizzle"` 与 `swizzle-k="8:6"` 是两项不同约束；示例已移除这两个手动约束，以便优先使用 DMA128。
- `local-reduce-chains=16` 时，`local-reduce-min-inputs` 至少为 `32`；保留默认 `16` 会报错。
- `pipeline=0`、`auto-pipeline-slots=0`、`auto-pipeline-distance=-1` 都不表示“关闭自动流水”：后两者会读取输入 IR 的循环提示。

## 显式切分 D 的因果 MHA

[`attention.causal.tileD.wmma34.pipeline.json`](attention.causal.tileD.wmma34.pipeline.json) 供 [`mha_causal_dynshape_tileD.py`](mha_causal_dynshape_tileD.py) 单独选用。该预设使用 `wmma-layout="3.4"`、自动 Q/K 行内 XOR 和 `relative-mask-immediates=1`。不传 `--pipeline` 时示例仍使用默认的 3.3 配置。

在仓库根目录运行以下命令可生成 LLVM IR。

```bash
cmake --build Weft/build --target weftc -j8
PYTHONPATH=Weft/python python3 Weft/python/examples/mha_causal_dynshape_tileD.py \
  --stage compile --compiler Weft/build/bin/weftc --q-len 4096 --kv-len 4096 \
  --pipeline Weft/python/examples/attention.causal.tileD.wmma34.pipeline.json
```

当前 FP16 配置使用 BM=BN=D=128、BD=32、256 线程和 4×1 个 wave。每轮完整 KV 循环中，K 使用 128 位 DMA 后，K 和 V 合计发出 16 条 DMA 指令，原先 K 使用 64 位时合计为 24 条。更改分块、数据类型或 wave 布局后，应在目标设备重新计时。

在 `block-to-llvm.log` 中检查 `Static group 0 double buffer`、`Static group 1 double buffer`、`Cross BN K0 plan: buffer=` 和 `Relative mask immediates: 2 comparisons`。最后一项表示两处因果掩码比较均已改写。可用 `python3 Weft/src/test/unittest/check_explicit_split_d.py <kernel.ll>` 检查生成的 IR 和数值结果。

## 实现依据

- [Attention 主循环优化](../../src/Conversion/ConvertToLLVM/AttentionLoop.cpp) 和 [workgroup 映射](../../src/Conversion/WeftToBase/ReorderWorkgroups.cpp)。
- [Python 配置加载与参数合并](../weft/pipeline.py)。
- [weftc 参数解析、默认值和 Pass 接线](../../src/main.cpp)。
- [共享内存约束解析与规划](../../src/Conversion/WeftToBase/WeftBaseToTheadlevelIR.cpp)、[Attention 分块校验](../../src/Conversion/WeftToBase/TileAttention.cpp)。
- [自动流水参数](../../include/Pipeline/Passes.td)、[swizzle 与 workgroup 规则](../../src/Conversion/WeftToBase/SharedSwizzle.md)。
- [MMA 交错与 guard](../../src/Conversion/ConvertToLLVM/PVInterleave.md)、[LDS 预取距离](../../src/Conversion/ConvertToLLVM/PairedLDS.md)。
- [CP-SAT 配置结构](../../include/Pipeline/ScheduleJSON.h)、[展开及导入导出实现](../../src/Pipeline/ScheduleJSON.cpp)。
