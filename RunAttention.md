# Attention 编译与启动

`RunAttention.py` 根据 BHSD、BM/BN/BK 和 causal 模式生成输入，再调用现有
`TuneAttention.py` 串起 `MyTest → GenHsaco.sh → launchKernel.py`。
默认执行完整流程，包括随机输入、正确性校验和计时。

## 单组配置

### 直接从现有 BlockIR 模板生成

`generate_block_ir.py` 使用仓库根目录的 `blockIR_causal.mlir` 和
`blockIR_noncausal.mlir`，输出可直接传给 `weftc --input_ir=frisk.block_ir`
的输入。固定 `BM=128、BN=128、BK=32`，D 必须是 32 的正整数倍，S 可以不整除 128。
BK 是 QK/VO lowering 提示；BlockIR 中的 Q/K/V 和输出仍保留完整 D。

```bash
# 同时生成 causal/noncausal，默认输出到当前目录
python3 generate_block_ir.py --shape 2,8,4100,64 --mode both

# 指定单个输出文件，维度也可以分别传入
python3 generate_block_ir.py --b 1 --h 32 --s 4100 --d 128 \
  --mode noncausal --output blockIR_noncausal_1x32x4100x128.mlir
bash generate_kernel_noncausal.sh blockIR_noncausal_1x32x4100x128.mlir
```

`--shape`（别名 `--bhsd`）接受 `B,H,S,D` 或 `BxHxSxD`；不指定维度时默认
`1,32,4096,128`。`--mode` 默认 `both`。可用 `--output-dir DIR` 指定输出目录，
或在单个模式下用 `--output FILE.mlir` 指定文件；脚本禁止覆盖两个源模板。

每个 `.mlir` 配套输出同名 `.launch.json`，并在终端和 IR 注释中显示启动维度。
所有维度都按 **(x, y, z)** 排列：

- `gridDims = (ceil(S/128), H, B)`，两个模式相同。
- `blockDims = (256, 1, 1)`，与模板的 `thread_num=256` 一致。
- 例如 `BHSD=(2,8,4100,64)`，对应 `gridDims=(33,8,2)`。

参数顺序为 Q、K、V、O，均使用连续 BHSD 的 FP16 buffer；K 在 IR 中采用逻辑
BHDS 形状和 `[H*S*D,S*D,1,D]` strides，不要求调用方转置物理数据。
脚本同步更新访存掩码、完整 D 的 tile 类型和 `log2(e)/sqrt(D)` 缩放；
D=128 时保留模板原有的近似缩放常量 `0.127531052`。
生成配置对应当前固定线程数；后续编译若覆盖线程数，启动时需与最终 LLVM 保持一致。

### 从图 IR 运行完整流程

在仓库目录执行：

```bash
python3 RunAttention.py --b 1 --h 32 --s 4096 --d 128 --causal true
python3 RunAttention.py --shape 2,8,1024,64 --non-causal --bm 64 --bn 32 --bk 32
```

BHSD 分别是 batch、head 数、序列长度、head 维度。默认 BHSD 为
`1,32,4096,128`，BM/BN/BK 为 `128/128/32`，使用 online softmax。
`--causal` 接受 `true/false/1/0/both`，省略值等同于 `true`；兼容 `--casual` 拼写。

生成的 kernel 通过 `frisk.arg_layouts` 声明各个 launch buffer 的 memref
布局，顺序为输入参数加输出 buffer，轴顺序为 `arg_permutes` 之后的逻辑轴。
Q/V/O 为逻辑 BHSD；K 为逻辑 BHDS，但 strides 为 `[H*S*D, S*D, 1, D]`，
因此四个 buffer 在调用方仍全部按 BHSD 连续存储。布局直接落到输入 memref
类型，不生成 `memref.transpose`，也不运行 `NormalizeAttentionKLayout`。
`frisk.arg_roles` 显式提供 q/k/v 角色，供共享内存规划使用。

`block_ptr_of` 的 `base_offset` 仍编码连续逻辑形状内的坐标：例如 K 的
key 起点为 `headBase + n`。前端先解出逻辑坐标，实际地址由 memref strides
决定，不应再手工把此 offset 乘 D。未声明布局的旧输入仍使用原兼容流程。

## 批量配置

```bash
# 各维度取笛卡尔积，同时测试 causal 和 non-causal
python3 RunAttention.py --b 1 2 --h 8 --s 1024 4096 --d 64 128 --causal both

# 只跑指定的两组 BHSD
python3 RunAttention.py --shape 1,32,4096,128 --shape 2x8x1024x64 --causal both

# 分块也可扫描
python3 RunAttention.py --bm 64 128 --bn 32 64 --bk 32 --causal both
```

`--shape` 不能与 `--b/--h/--s/--d` 混用。重复配置会去重。
S 支持任意正整数，BM/BN 不必整除 S；BK 仍须为 16 的正整数倍且整除 D。
尾块使用固定 BM/BN：Q/K/V 越界读取补零、O 越界行不写回，softmax 屏蔽无效 key。
non-causal 也保留尾块 mask。当前非整除配置使用受保护的同步访存，整除配置保持原路径。
生成合法输入后，分块仍需满足 MyTest 后端的硬件指令和共享内存限制。

```bash
python3 RunAttention.py --s 1 65 129 1000 --bm 64 --bn 32 --bk 32 --causal both --stage ir
```

Attention 生成器仍为每个静态 S 生成独立 IR；当前没有增加运行时 seqLen 的 launch 参数。
非整除配置的 `frisk.checked_global_io` 前端属性在 `ConvertFriskToBase` 中转换为
显式的 `frisk.mem_mask` 和读写 op 的 mask 操作数，随后移除该函数属性。

`frisk.mem_mask` 沿用 `test_graph_varlen.mlir` 的四参数语义：

```mlir
%q_mask = frisk.mem_mask(%q_start, %c0, %q_len, %c128) : tensor<128x128xi1>
frisk.copy %q_view to %q_shared [affine_map<() -> (2)>]
    mask %q_mask : tensor<128x128xi1> other %zero_f16
    : memref<128x128xf16, 1>, memref<128x128xf16, 3>
frisk.copy %o_tile to %o_view [affine_map<() -> (2)>]
    mask %q_mask : tensor<128x128xi1>
    : memref<128x128xf16, 3>, memref<128x128xf16, 1>
```

`mask[i,j] = (0 <= row_origin+i < row_limit && 0 <= col_origin+j < col_limit)`。
四个参数是 index SSA 值，可在运行时计算；结果是静态二维 i1 tensor，op 本身不访问内存。
mask 只影响消费它的读写，可以在多个 op 间复用；同一 buffer 的其他访问不受它影响。
当前 BlockIR 的 IO 由 `frisk.copy` 表达：global→shared 读取必须传 `other`，
无效元素填入该标量；shared/register→global 写入不传 `other`，无效元素不写回。
K 在当前 BlockIR 中为 BHDS，因此 mask 的两个轴为 D、S；Q/V/O 为 S、D。
QK 和 V/O 进一步分块时会同步切分 mask 的 shape 并调整 origin，保持原 limit。

lowering 按实际线程坐标计算谓词，不分配完整布尔 tile；还会检查原始静态 memref
容量，防止跨 head/batch 访问。向量包全部有效时保留向量读写，跨边界时逐元素保护，
不会先越界读取再 select。内部 `frisk.masked_io` 作用域在完成访存保护后消除。
带 mask 的 copy 不提升为 DMA；未带 mask 的 copy 保留原来的选择方式。
旧 `frisk.checked_global_io` 函数属性仍支持原先的全局越界读零、写忽略路径。
当前支持直接由 `mem_mask` 生成的 mask 和静态 global 参数/`frisk.buffer_view`；
这不等于已经实现参考文件中的完整动态 memref ABI、KV-cache 或 varLen attention。

Q/K/V 越界读取都填 **0**，不能填 `-inf`：QK 点积可能出现 `0 * -inf`，
PV 点积也可能出现 `0 * -inf`，造成 NaN。访存补零本身无法排除 softmax 中的无效 key：
无效 K 会产生 0 分数，使 `exp(0)=1` 污染归一化分母。
因此 causal 和 non-causal 的尾块都保留独立的 score mask，在 row-max 和 exp/exp2
**之前**将无效 key 列的分数置为 `-inf`，得到零权重。causal 还排除未来 key。
无效 query 行仍执行 dummy 计算，仅在 O 写回时跳过，避免将整行分数设为 `-inf`
导致 `-inf - -inf`。当前 attention 要求 S>0。
整除配置不会自动生成访存 mask；`blockIR_noncausal.mlir` 中 S=4096 本身整除 tile，
显式展示了 Q/O 复用 mask、K/V 各自生成 mask 并作用于 copy 的写法，
也展示了 softmax 前的独立 key score mask（整除时恒为零）。

回归测试（CPU LLVM 执行模型，不模拟 GPU 时序）：

```bash
python3 Weft/src/test/unittest/check_attention_tails.py
python3 Weft/src/test/unittest/check_checked_global_io.py
python3 Weft/src/test/unittest/check_mem_mask.py
```

attention 测试包含随机输入的 causal/non-causal 尾块，以及 `Q=K=0、V=1`
的定向用例（输出应为 1，用于检测 padding key 污染 softmax 分母）。
另测容量为 65 行、仅 O 的有效范围为 63 行，确认尾部不写且 Q/K/V 读取不变。
访存单测覆盖运行时 SSA limit、负 origin、非零 `other`、空有效范围和独立的未掩码访问。

## 动态 qLen / kvLen causal 内核

`blockIR_causal_dynshape.mlir` 使用六参数 ABI：四个连续 BHSD FP16 指针，
后接 `qLen:i64, kvLen:i64`。固定 B=1、H=32、D=128，两个长度必须为正且与
实际分配匹配。它不经过上述静态 shape 生成器；同一个编译产物服务不同长度。

```bash
bash generate_kernel_causal_dynshape.sh > kernel_causal_dynshape.compile.log 2>&1
# 沿用目标机器的 LLVM_DIR、ROCM_BC；需要支持 gfx936 的 DTK。
GPU_ARCH=gfx936 bash Weft/GenHsaco.sh kernel_causal_dynshape.ll 3 kernel_causal_dynshape.hsaco
python3 launchKernel_ds.py --hsaco kernel_causal_dynshape.hsaco \
  --q-len 4096 --kv-len 4096 --warmup 20 --repeat 100 \
  --json-output kernel_causal_dynshape.benchmark.json
python3 script/validate_dynamic_attention.py --hsaco kernel_causal_dynshape.hsaco \
  --json kernel_causal_dynshape.hardware-validation.json
```

启动器根据 qLen 计算 `(ceil(qLen/128),32,1)` 的 grid，并记录 HSACO SHA256，
避免把旧二进制的时间归到新 LLVM。加速比定义为 PyTorch causal SDPA 中位时间除以
该内核中位时间；0.68 表示内核耗时约为 PyTorch 的 1.47 倍。

2026-12-04 最新 `kernel.amdgcn.bad.log` 的实际指标是 **256 VGPR、104 SGPR、
768 B/thread scratch、335 VGPR spills、6 SGPR spills、occupancy=1**。
它已经使用 16 KiB LDS；不能再用上一版 204 B scratch / 81 VGPR spills 的结论解释
本次 0.68 加速比。对应旧 LLVM 的 SHA256 是
`ea646f32ba8ad5670685b33e0b57b6a52c62f6c317b3ee6bd3387e01502f5dae`，已备份到
`generated_ir/dynshape_regression/before.ll`。

本次修复的动态 shape 漏优化点：

| Pass / 阶段 | 原因 | 修复 |
| --- | --- | --- |
| OptimizeRegisterLifetimes | full/tail 分支里的重复 thread-id 在合流处变成 PHI，纯线程地址的枚举化简与 rematerialization 失去入口 | 用 required workgroup dimensions 证明全路径范围，合并硬件 ID；折叠 PHI 后再做地址分析，不外提分支局部范围假设 |
| SpecializeBlockIO | 完整 K/V 迭代证明只用于 copy，score mask 仍检查 KV padding | 同一关系证明用于主循环 score mask；尾块保留 padding |
| MaskOpTiling / MaskTileElement | finite select 依赖 i32 坐标范围证明，且不匹配 padding OR | 将 finite 融合与索引缩窄分开；未知范围保留原始 64-bit 比较，支持 causal OR padding |
| sinkLoopLayoutConversions | 只接受 splat 初值，动态尾循环从主循环接收的非恒定 O 无法保持 native 布局 | 验证前后布局的完整 lane/register 坐标，直接传递已有 native 累加器 |
| PeelMaskedLoopTails | 尾循环使用原始多结果 min 上界，LLVM 丢失与 rounded start 的关联 | 使用同一个 clamped end SSA；保留空主循环，尾部降为零或一次的无回边路径 |
| AutoPipeline | 把含 frisk.mask 的纯计算条件区域视为未知 region，跨迭代计划失败 | 逐条检查 mask 区域的副作用，允许纯 mask；IO、barrier 和未知效果仍阻断移动 |
| lowerWideAsyncDMAToBufferAsm | 每个包都按整个动态分配生成 4 GiB 容量分支与同步回退 | 提前规范化地址，分离 uniform 64-bit 基址与有界 lane 偏移；对相关 swizzle 枚举完整线程域，使用局部 descriptor；无法证明时保留原回退 |

`RetainInvariantFragments: 0` 在这里不表示 Q retention 失效：较早的
`HoistInvariantBlockInputs` 已保留四个 Q 分片。主循环 cross-BN K0 已成功生成计划；
尾部仍可能打印一次“无跨迭代计划”，它是单次路径，不需要此优化。

以下是 LLVM 结构与 CPU lane/DMA 模型的对比，**不是 GPU 时间或新汇编寄存器指标**：

| 指标 | 本次输入 LLVM | 修复后 LLVM |
| --- | ---: | ---: |
| 包含 MMA 的循环区域数 | 2 | 1 |
| 完整 K/V 主循环基本块数 | 30 | 8 |
| 完整 K/V 主循环同步 global load 数（容量回退） | 24 | 0 |
| 完整 K/V 主循环条件分支数 | 11 | 4 |
| 完整 K/V 主循环每轮静态 barrier 数 | 9 | 8 |
| 4096 最后 query 块执行 barrier 数 | 297 | 265 |
| 4100 最后 query 块执行 barrier 数 | 321 | 289 |
| 4096 最后 query 块与未完成 DMA 重叠的 MMA 次数 | 7,168 | 8,160 |
| 4096 最后 query 块 Q 读取量 | 32,768 B | 32,768 B |
| LDS 分配 | 16,384 B | 16,384 B |

本配置的 68 处 DMA 均使用有界局部 descriptor，未保留整块分配的 4 GiB 容量分支。
其他无法证明偏移范围的地址仍保留容量回退，并有跨 4/16 GiB 虚拟基址及回退专项测试。

修复后 LLVM SHA256：
`dacb87fbcb7fca684b1c9646f431826eb6aad3489c3731a8242288cbf83a53fb`。
LLVM verifier、40 个动态采样 case、6 个 zero/rebase 定向 case、2 个 4 GiB 边界
case 均通过；这些是 CPU lane 模型检查，不是全部 GPU 输出的硬件验证。
数值结果保存在 `kernel_causal_dynshape.validation.json`，编译结构对比保存在
`kernel_causal_dynshape.codegen.json`；专项测试日志索引为
`generated_ir/dynshape_regression/tests.json`。对比 JSON 中的 AMDGCN 数据仍来自
输入的旧汇编 `kernel.amdgcn.bad.log`，不代表修复后寄存器数量。

当前主机没有 AMD GPU/目标 gfx936 DTK，无法据此断言 spill 已消失或加速比超过 1。
必须在目标机器重新生成 HSACO，并用同一个 HSACO 测试 4096、4100：

```bash
GPU_ARCH=gfx936 bash Weft/GenHsaco.sh kernel_causal_dynshape.ll 3 kernel_causal_dynshape.hsaco
for n in 4096 4100; do
  python3 launchKernel_ds.py --hsaco kernel_causal_dynshape.hsaco \
    --q-len "$n" --kv-len "$n" --warmup 20 --repeat 100 \
    --json-output "kernel_causal_dynshape.${n}.benchmark.json"
done
```

仍保守回退的情况包括：不能证明范围的动态索引不强制缩成 i32；无法分离/界定的
DMA 地址继续使用容量检查与同步回退；实际尾块继续检查物理容量与逻辑 mask。
这避免用 4096/4100 的固定长度假设替代动态 ABI。
```bash
python3 script/analyze_attention_codegen.py kernel_causal_dynshape.ll kernel.amdgcn.bad.log \
  --compile-log kernel_causal_dynshape.compile.log --json kernel_causal_dynshape.codegen.json
python3 Weft/src/test/unittest/check_dynamic_attention.py \
  --llvm kernel_causal_dynshape.ll --json kernel_causal_dynshape.validation.json
```

分析工具支持 UTF-8 / UTF-16 汇编，输出寄存器、scratch/spill、LDS、指令数、LLVM
循环区域及实际 pass 命中/跳过信息。数值回归覆盖 1、127、128、129、4096、4100、
qLen 小于/大于 kvLen、零分数、强制 lazy-softmax rebase，以及 4 GiB 分配边界的局部 DMA descriptor。CPU 模型检查采样 workgroup 的每次读取/写入、head 边界、DMA 完成和输出覆盖；
GPU 脚本复用一个 HSACO 检查所有输出行、输入未修改和分配前后保护区。

## 工具与编译参数

文件可以直接平铺到目标机器的同一目录：

```text
RunAttention.py
TuneAttention.py
generate_attention_ir.py
GenHsaco.sh              # 也支持 genHsaco.sh
launchKernel.py
MyTest
test_input.mlir
```

模板优先读取脚本同目录的 `test_input.mlir`，缺失时回退到仓库的
`3rd/deepgengraph/test/test_input.mlir`。MyTest 同样优先使用脚本同目录的二进制。
平铺目录内已有 MyTest 时直接运行，不加 `--build`。

只生成 MLIR 或 LLVM IR 不需要 GPU。默认 MyTest 路径是
`Weft/build/bin/weftc`，可以用 `--tool` 指定或用 `--build` 先构建。

生成 HSACO 需要目标 DTK 的 LLVM 工具及 device bitcode。`GenHsaco.sh` 继承
`LLVM_DIR`、`ROCM_BC`、`GPU_ARCH`、`GPU_FEATURES` 和 `DWARF_VERSION`。
例如，将路径换成目标机器上的安装位置：

```bash
export LLVM_DIR=/path/to/dtk/aillvm/bin
export ROCM_BC=/opt/dtk/amdgcn/bitcode
export GPU_ARCH=gfx936
python3 RunAttention.py --shape 1,32,4096,128 --causal both \
  --launch-python /path/to/hip-python/bin/python --opt-level 3
```

启动需要对应 GPU、HIP runtime 和 HIP 版 PyTorch。
`--launch-python` 默认使用运行脚本的 Python；也可指定 `--gen-hsaco` 和 `--launcher`。

默认采用 `TuneAttention.py` 的 `early-wave-baseline` 编译预设，使用用户提供的
完整已测 non-causal 优化参数：K LDS prefetch=8、softmax fragments=pv、K tail
prefetch=4、cross-BN K0 prefetch、lazy softmax base=8、RTZ 转换和两种 hoist。
MyTest 内部 `llvm-opt=0`，HSACO 阶段 `--opt-level` 默认仍为 3。
输入、shape 或 causal 模式改变后，仍需检查数值与性能。旧的 `baseline`
等预设可显式选择作对照。该设置不重建 MyTest。

已测的 8 个 shape、两种模式的计时、数值检查和优化命中情况见
[2026-11-25 基线汇总](docs/benchmarks/2026-11-25-early-wave-baseline.md)。
配置开关是否实际生效取决于输入 IR；测量数据对应报告注明的编译器版本。

在现有 HIP / LLVM nightly 环境下，测试默认形状的 non-causal 输入：

```bash
python3 RunAttention.py --shape 1,32,4096,128 --non-causal \
  --case early-wave-baseline --timeout 1200 --warmup 20 --repeat 100

# 按完整预设扫描 lazy softmax 阈值
python3 TuneAttention.py --input /path/to/noncausal.mlir \
  --sweep-base early-wave-baseline --sweep 'lazy-softmax-base=off;4;8;12' \
  --benchmark --timeout 1200
```

可以选择其它预设并覆盖参数：

```bash
python3 RunAttention.py --causal false --case online-vdb-k64
python3 RunAttention.py --case baseline --set qk-tile=64 --set vo-tile=32
python3 TuneAttention.py --help
```

预设仅控制编译优化；是否 causal 由生成的输入 IR 决定。
`--k-layout bhds` 仅用于未启用 K normalization 的旧版 MyTest；当前默认是 `bhsd`。

## 执行阶段和结果

```bash
python3 RunAttention.py --causal both --stage ir     # 仅生成输入
python3 RunAttention.py --causal both --stage llvm   # 编译到 LLVM IR
python3 RunAttention.py --causal both --stage hsaco  # 生成 HSACO 和启动配置
python3 RunAttention.py --causal both --stage launch --warmup 10 --repeat 50 --device 0
```

`--stage` 默认 `launch`。`--timeout` 控制每个编译或启动阶段的超时，默认 300 秒。
`--seed` 控制输入随机种子。

每次在 `generated_ir/attention_runs/run-*` 下新建运行目录，也可用 `--output-dir`
指定父目录。启动时打印实际路径。目录内包含：

- `inputs/*.mlir`、`inputs.json`：各配置的原始输入和参数。
- `pipeline.json`：本次交给 TuneAttention 的完整参数。
- `compiled/run-*/.../`：各候选的 `input.mlir`、`kernel.ll`、`lowering.log`、
  `config.json`、`result.json`、可重放的 `command.sh`。
- HSACO 阶段另有 `kernel.hsaco`、汇编文件、`hsaco.log` 和 `launch.json`；
  启动阶段另有 `benchmark.log` 和 `benchmark.json`。
- `summary/summary.json`、`summary/best_by_shape.json`：实时进度和最佳结果。
  最佳结果按 `BxHxSxD-causal` / `BxHxSxD-noncausal` 分开记录。

`launch.json` 从生成的 MLIR 和 LLVM IR 提取启动参数。当前模板的
`gridDim = (S / BM, H, B)`，`blockDim` 从 LLVM 的 `!reqd_work_group_size`
读取，并同步传递 BHSD 和 causal 状态。例如第二条单组命令的 grid 是 `(16,8,2)`。

任一配置编译失败、缺少产物、启动失败或正确性校验失败，最终命令都会返回非零状态；
已完成的结果和失败日志会保留，后续配置仍会继续执行。

## 本地回归检查

```bash
python3 3rd/deepgengraph/test/unittest/check_attention_runner.py
python3 3rd/deepgengraph/test/unittest/check_attention_shapes.py
```

第一组测试使用后端替身验证完整脚本的参数、产物和失败处理，不替代目标 GPU 验证。
