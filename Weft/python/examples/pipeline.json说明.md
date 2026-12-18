# pipeline.json 调优参数说明

下方示例只列出因果 MHA 需要指定的参数。后面的表格也涵盖已省略的默认值和其他可选优化。

## 配置格式与默认值

- `options` 的键不带 `--`，例如 `"qk-tile": 32` 会转换为 `--qk-tile=32`。值只支持字符串、整数和布尔值；开关建议写成 `true` / `false`，Python 传给 `weftc` 时转换为 `1` / `0`，旧的数字写法仍可用。小数参数应写为字符串。
- `environment` 只接受 `WEFT_*` 名称及字符串值，例如 `"WEFT_GM_TO_SHM_MODE": "async"`。
- 下表“默认值”指通过 Python `PipelineConfig` 编译、未显式指定该键时的值。Python 默认补入 `pipeline=0`、`reorder=1`、`pack-shared=1`、`wmma-layout="3.3"`、`math="strict"`，并根据 `opt_level` 选择 `llvm-opt`。其余选项除下面的数学模式联动外，使用后端默认值。直接调用 `weftc` 时，`wmma-layout` 默认是 `"shuffle"`（`3.2`）。
- `math="approx"` 时，Python 自动将未指定的 `mask-add-bypass`、`local-reduce` 和 `defer-lane-sum` 设为 `"approx"`。可以单独设为 `"off"`，后两项也可设为 `"legal"`。其他数学模式和直接调用 `weftc` 时，这三项默认关闭。
- 表中的 `0/1` 通常表示关闭/开启；带特殊含义的 `0`、`-1` 和空字符串会单独解释。预算中的 `word` 均为 **32 位字，按每线程计算**，不是整个 block 的字节数。
- `threads`、`block-warps` 属于 DSL 启动配置，应通过 `@kernel_global(block=..., block_warps=...)` 设置；输入、输出和编译阶段也由 Python 编译器管理，不放入此 JSON。

## 配置示例

[`attention.causal.pipeline.json`](attention.causal.pipeline.json) 与 [`mha_causal_dynshape.py`](mha_causal_dynshape.py) 配合使用。

- 因果示例通过 `@kernel_global(finite_scores=True)` 声明掩码相加前的分数有限，包括被遮蔽的位置。若输入可能使分数出现 NaN 或无穷值，应省略该声明。该约定只适用于因果掩码加法。
- DSL 的 `attention_tiles=(32, 32)` 已给出 QK 和 VO 分块，JSON 只在需要覆盖时写 `qk-tile` 或 `vo-tile`。
- `WEFT_GM_TO_SHM_MODE="async"` 时，后端默认选用 `dma-export="asm128"`。编译器自动推导每个 tile 的对齐。
- `llvm-opt=3` 固定 LLVM 导出阶段使用 O3。若希望随命令行 `--opt-level` 变化，可删掉这一项。

```json
{
  "options": {
    "math": "approx",

    "softmax-fragments": "fragment",
    "rounding": "rtz",

    "llvm-opt": 3,

    "workgroup-flatten-batch": true,
    "workgroup-group-size": 16,
    "workgroup-reverse": true
  },
  "environment": {
    "WEFT_GM_TO_SHM_MODE": "async"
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
| `"approx"` | 同时允许上述近似数学变换，并在 Python 入口联动掩码加法和两项归约优化。 |

## 2. 寄存器存活期、掩码与片段复用

| 参数 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `register-lifetimes` | `1` | `0/1`，优化寄存器值和地址计算的存活期，减少不必要的长生命周期。 |
| `fuse-mask-add` | `1` | `0/1`，融合掩码生成与 score 加法，减少中间操作。 |
| `lds-reuse-words` | `0` | 非负整数，LDS 读取片段的寄存器复用预算，单位 words/thread；`0` 关闭。它不指定 LDS 分配容量。 |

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

矩阵读取结果已经就绪时，Thread IR Pass 按独立 MMA 链的数量和每线程寄存器预算选择四路或两路交错。无法整分、预算不足或依赖不允许时保留原顺序。日志 `Thread MMA interleave` 中的 `width=auto (2=..., 4=...)` 分别统计两种宽度的调度区域数。

| 参数 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `auto-pipeline-slots` | `0` | 非负整数，共享缓冲区版本/槽位数量；`0` 使用循环注解，正值覆盖槽位数。是否能流水仍取决于循环提示、存储与依赖证明。 |
| `auto-pipeline-distance` | `-1` | 整数 `>= -1`。`-1` 使用提示推导距离，通常为提示阶段数减一；`0` 只保留缓冲区版本化，不提前发出后续迭代的拷贝；正值为拷贝提前的循环迭代数，要求已有足够槽位。 |
| `pipeline-optimize` | `true` | 默认分别尝试矩阵拷贝双缓冲和跨迭代首片预取。在 Attention 中对应 V 分片和下一轮 K0。各自通过依赖、生命周期和 LDS 预算检查后才生效。设为 `false` 同时关闭两项。 |
| `qk-interleave` | `0` | `0/1/2/4`，QK 独立 MMA 累加链的调度宽度。`0` 关闭，`1` 串行但使用相应预加载/guard 策略，`2/4` 交错相应数量的输出片段。不是 wave 数。 |
| `qk-guard-group` | `2` | 整数 `-1..32`，QK 调度 guard 分组：`-1` 在每条 MMA 前后加 guard；`0` 不加；正值 N 在每 N 条 MMA 后加一个，末尾不足 N 条也加。 |
| `pv-guard-group` | `-1` | 整数 `-1..32`，PV guard 分组，规则与 QK 相同。对应 interleave 关闭时不独立启用调度。 |
| `qk-prefetch-words` | `32` | 非负整数，QK 交错候选中不同 B 操作数的寄存器占用预算，单位 words/thread；`0` 拒绝所有 QK 交错候选。 |

做消融实验时，在同一份配置的 `options` 中加入 `"pipeline-optimize": false`，其他参数保持不变。省略它与显式设置 `true` 等价。该开关独立于旧的手工流水 `pipeline`，也不关闭动态循环 `num_stages` 请求的通用多版本缓冲和预取。可在 `block-to-llvm.log` 中查找 `V double buffer:` 和 `Cross BN K0 plan: buffer=` 确认物理规划结果。

以下三项由 Pass 自动决定，独立于 `pipeline-optimize`。在 `options` 中加一项即可单独消融，例如 `"ablate": "lds-prefetch"`。直接运行 `weftc` 时可重复传入不同的 `--ablate=...` 组合消融。

| `ablate` 值 | 关闭的优化 | 默认行为 |
| --- | --- | --- |
| `global-prefetch` | 全局内存预取 | 在 ThreadIR 中寻找可安全提前到 exp2 前的普通全局读取。直接 DMA 路径可能没有匹配的读取。 |
| `fragment-retention` | 不变片段常驻 | 同时控制 BlockIR 和 FragmentIR 两个阶段。按循环携带的数据量估算空间，只保留能完整放下的可复用片段。 |
| `lds-prefetch` | LDS 片段预取 | 根据已常驻的数据量和 MMA 操作数宽度估算提前距离，受首次消费者和依赖边界限制。归约处使用更短的窗口。 |

Guard 是约束编译器指令调度的屏障，不是额外的 GPU 线程同步。预取距离和交错宽度增大通常会增加同时存活的值；数值合法并不意味着一定匹配变换或提升性能。

## 5. Softmax、因果掩码与归约

编译器默认检查三角掩码的起点和动态偏移能否在整个工作组内保持一致。若可以判定整个 tile 都不需要遮蔽，则生成快速路径。跨越掩码边界或索引可能回绕时仍按元素计算。strict 模式保留原来的浮点加法，只有允许近似计算时才能旁路零掩码加法。显式 CP-SAT 调度默认跳过这项优化。

在 `math="approx"` 且没有 CP-SAT 显式调度时，编译器独立尝试以下优化。

- Block IR Pass 验证 wave64 行归属、在线归一化递推和最终除法后，以 8 为默认阈值延迟更新指数基准。需要输出行最大值或分母的内核保留原递推。日志中可查找 `Block lazy softmax base`。
- LLVM O3 阶段的局部归约 Pass 对每行至少 16 个输入、带无穷初值的 FP32 `maxnum` / `minnum` 构建三路分组树。它按向量数据流识别归约，不要求 Attention 或特定 shuffle 布局。日志中可查找 `Local reduction trees`。

| 参数 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `causal-mask` | `"auto"` | Pass 在证明坐标范围安全时使用 i32 或 tile 内相对比较。只有 `math="approx"` 且内核声明 `weft.finite_scores`，并且浮点环境允许忽略零的符号时，才自动将匹配的掩码加法改为直接选择分数或 −∞。可用 `"ablate": "causal-mask"` 禁用。旧值 `off/i32/finite` 仍可覆盖自动模式，显式 `finite` 即承诺分数有限且忽略零的符号。因果语义由 DSL 定义。 |
| `mask-add-bypass` | 随 `math` 选择 | `"off"` / `"approx"`，使有效位置的零 mask 加法直通；`approx` 要求 `math="approx"`，允许忽略相应加零的零符号差异。当前不接受旧的 `"legal"` 值。 |
| `softmax-fragments` | `"off"` | `"off"` 不调度；`"fragment"` 按片段安排 exp2、转换等生产者；`"pv"` 进一步按实际 PV MMA 使用点安排这些片段。保留原有 FP32 求和 DAG 与内存/MMA 顺序。 |
| `rounding` | `"rne"` | `"rne"` 舍入到最近值，正好居中时取偶数。`"rtz"` 向零舍入，仅在 `math="approx"` 或 `"mmac-exp2"` 时对匹配的 softmax 权重执行 FP32→FP16 打包转换。 |
| `local-reduce` | 随 `math` 选择 | `"off"` 关闭；`"legal"` 只进行可证明合法的线程内归约重排；`"approx"` 允许近似浮点重结合，要求 `math="approx"`。将长串行归约拆成多条部分累加链后合并。 |
| `local-reduce-chains` | `4` | 整数 `2..16`，部分累加链数量；链数越多通常需要更多寄存器。 |
| `local-reduce-min-inputs` | `16` | 触发局部归约优化的最小输入数，整数，必须满足 `2 * local-reduce-chains <= N <= 2048`。即使 `local-reduce="off"`，该组合仍会被验证。 |
| `local-reduce-ops` | `"all"` | `"all"` 或 `add,mul,and,or,xor,min,max` 的非空逗号分隔子集，例如 `"add,max"`。不能写成 JSON 数组或带空项的字符串。 |
| `defer-lane-sum` | 随 `math` 选择 | `"off"` 关闭；`"legal"` 延后符合条件的整数跨 lane 求和；`"approx"` 允许浮点求和延后到循环外，要求 `math="approx"`。只对可证明符合递推条件的循环生效。 |
| `defer-lane-sum-wave-size` | `0` | `0` 交由驱动确定；启用 `defer-lane-sum` 时当前编译链要求 wave64，因此显式值应为 `64`，`32` 会报错。该值不是 block 的线程数。 |

### 5.1 Attention 主循环的 LLVM 优化

这些优化要求 `math="approx"`、`llvm-opt=3` 且未使用 CP-SAT 显式调度。Pass 在寄存器存活期处理后匹配 wave64 的 Attention 主循环。未匹配的结构保持原状。

以下优化由 LLVM 后期 Pass 自动选择。编译器通过 `HWSpecification` 查询指令支持，目前仅在 BW1000（`gfx936`）上尝试。可用 `"ablate": "acc-init-mov64"` 等配置单独关闭一项。

| `ablate` 值 | 自动决策 | 日志字段 |
| --- | --- | --- |
| `address-hoist` | 根据循环携带值、不变 MMA 输入和地址数量估算寄存器开销。预算允许时，选择性地解除带标记的 DMA 和矩阵读地址限制，交给 LICM 复用。 | `addresses` |
| `acc-init-mov64` | 当目标支持 64 位向量移动及对应的 MMA，且初值来自同一个动态行基准时，用两条 `v_mov_b64_e32` 初始化四个 FP32 元素。 | `qk-init` |
| `pv-pack-interleave` | 在 `softmax-fragments="fragment"` 下检查矩阵读取、MMA、同步点及数据依赖。匹配后将 V 读取和 PV 计算插入 P 打包的后半段。 | `pv-packs` |
| `relative-mask-immediates` | 证明边界范围和列映射后，从行边界减去 lane 列基址和高半区偏移，再与 0 到 63 的立即数比较。 | `Relative mask immediates` |

相对掩码比较独立于 `softmax-fragments` 的模式。旧配置中的 `relative-mask-immediates=0` 仍可禁用该优化，`1` 仍需通过硬件和 IR 检查。

Pass 还会检查能否用各 lane 的局部最大值完成 wave 投票。只有投票结果和空行状态不变、其他路径不依赖数值最大值时，才把跨 lane 的 Max 归约移到需要重缩放的分支。日志中的 `defer-max` 是成功改写的循环数。

可在 `block-to-llvm.log` 搜索 `Attention loop:`。例如 `addresses=3 qk-init=16 defer-max=1 pv-packs=1` 表示移动或移除了 3 处地址标记，优化了 16 个累加器的初始化，并交错调度了 1 个 PV 窗口。关闭一项优化可能改变后续 Pass 的匹配结果。

## 6. Workgroup 顺序

| 参数 | 默认值 | 含义与可选值 |
| --- | --- | --- |
| `workgroup-group-size` | `0` | 非负整数，每个 head 分组处理的 query tile 数量。`0` 关闭重排；正值开启，支持不足一个完整组的尾组。改变逻辑 block ID 映射，不改变 launch grid。 |
| `workgroup-flatten-batch` | `false` | 设为 `1` 将 z 轴 batch 与 y 轴 head 一起分组，要求 query=x、head=y。尾组宽度按剩余 query tile 数计算。仅在 `workgroup-group-size>0` 时生效。 |
| `workgroup-reverse` | `false` | `0/1`、布尔值 `false/true` 或字符串 `"false"/"true"`。启用分组时反转逻辑 query 顺序；`group-size=0` 时不独立生效。 |

DSL 路径下，编译器根据 Q 的分块访问、张量形状和 launch grid 自动推导 query 和 head 轴。无法可靠推导时跳过重排。已有配置中显式指定的轴仍然生效。

重排要求各 workgroup 相互独立。动态 query 轴通过序列长度参数和 query tile 大小得到范围。head 轴需要静态范围，batch 轴可以是静态正整数，也可以直接绑定到 `wl.dim("batch")`。

MHA、GQA、SWA 和 Flash-Decoding 示例都接受 `--batch`，默认值为 `1`。同一份动态 batch 的 HSACO 可以用不同的 batch 大小启动。旧版 MHA、GQA 和 SWA 的 kernel 签名缺少最后一个 `batch` 参数，需重新编译。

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

编译器根据共享内存分配、视图偏移和步长逐个推导 DMA 宽度。外部指针缺少对齐证明时，生成的内核检查 tile 起始地址，未对齐时使用普通拷贝。可在 DSL 中用 `wl.global_mem(..., alignment=16)` 单独声明某个参数的基地址对齐，启动器会检查实际地址。该声明不保证行跨度和切片偏移。

Python `PipelineConfig.load()` 默认补入 `WEFT_GM_TO_SHM_MODE="legacy"`。只有直接调用后端、未设置该环境变量且启用 CP-SAT 时，后端才会默认选择 async；不能假定 Python 入口也自动切换。

## 常见组合约束

- `dma-pack="useKPack"` 或 `"noKPack"` 必须搭配环境中的 `"async"`，不是 `"hybrid"`。
- `mask-add-bypass`、`local-reduce`、`defer-lane-sum` 中任意一个设为 `"approx"`，都要求 `math="approx"`。若将本示例改为 strict，联动会自动取消，还需设 `qk-tile=128` 来保持完整的 QK 归约维度。
- `qk-tile`、`vo-tile` 是 head dimension 上的分块，不是 DSL 的 BM/BN，也不负责修改输入形状。显式值优先于对应 DSL 提示，`0` 才交由自动选择。
- `k-dma="64-swizzle"` 与 `swizzle-k="8:6"` 是两项不同约束；示例已移除这两个手动约束，以便优先使用 DMA128。
- `local-reduce-chains=16` 时，`local-reduce-min-inputs` 至少为 `32`；保留默认 `16` 会报错。
- `pipeline=0`、`auto-pipeline-slots=0`、`auto-pipeline-distance=-1` 都不表示“关闭自动流水”：后两者会读取输入 IR 的循环提示。

## 显式切分 D 的因果 MHA

[`attention.causal.tileD.wmma34.pipeline.json`](attention.causal.tileD.wmma34.pipeline.json) 供 [`mha_causal_dynshape_tileD.py`](mha_causal_dynshape_tileD.py) 单独选用。该预设使用 `wmma-layout="3.4"`、自动 Q/K 行内 XOR 和自动相对掩码比较。不传 `--pipeline` 时示例仍使用默认的 3.3 配置。

在仓库根目录运行以下命令可生成 LLVM IR。

```bash
cmake --build Weft/build --target weftc -j8
PYTHONPATH=Weft/python python3 Weft/python/examples/mha_causal_dynshape_tileD.py \
  --stage compile --compiler Weft/build/bin/weftc --batch 4 --q-len 4096 --kv-len 4096 \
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
