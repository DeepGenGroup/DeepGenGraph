# FP16 因果 attention prefill 变体

实验使用 BW1000、`B=1`、`D=128`。Frisk 每个工作组处理一个 Q head，使用 256 线程和 `4×1` wave 布局。每项预热 20 次，记录 100 次 GPU 延迟并取中位数。表中单位为 ms，加速比按未舍入的海光 FlashAttention 延迟除以 Frisk 延迟计算。

| 变体 | S | Frisk | 海光 FlashAttention | PyTorch SDPA | FlashAttention / Frisk |
| --- | ---: | ---: | ---: | ---: | ---: |
| MHA 32/32 | 1024 | 0.177 | 0.157 | 0.177 | 0.886× |
| MHA 32/32 | 2048 | 0.419 | 0.398 | 0.418 | 0.952× |
| MHA 32/32 | 4096 | 1.179 | 1.081 | 1.103 | 0.917× |
| GQA 32/8 | 1024 | 0.158 | 0.151 | 0.173 | 0.955× |
| GQA 32/8 | 2048 | 0.390 | 0.362 | 0.383 | 0.928× |
| GQA 32/8 | 4096 | 1.082 | 0.965 | 0.988 | 0.892× |
| SWA 512 | 1024 | 0.170 | 0.172 | 1.982 | 1.014× |
| SWA 512 | 2048 | 0.291 | 0.275 | 7.187 | 0.945× |
| SWA 512 | 4096 | 0.544 | 0.482 | 27.640 | 0.886× |

MHA 使用作业 `33607` 中复测的 `MyTest` 归档产物。GQA 的 Frisk 和 FlashAttention 分别取作业 `33679`、`33773`、`33701` 的同场数据，1024 和 4096 的 SDPA 取 `33607`。SWA 三列耗时均来自 `33778`，该环境的 SDPA 对 SWA 使用 math 后端。

## GQA 的数据搬运

`asm128` 导出按 kernel 符号和源参数写入各自的 allocation 大小。GQA 因此可以使用 32 个物理 Q head 和 8 个物理 KV head，每 4 个 Q head 对应同一个 KV head。

2048 的新版使用 `async / useKPack / asm128`。DMA 将 Q、K、V 直接送入 LDS，Q 和 V 每 lane 128 bit，K 每 lane 64 bit 并使用 LDS swizzle。编译日志记录了四片 Q fragment 的循环间保留，以及四个 V slice 的双缓冲。相同分块下，旧版到新版的中位延迟从 0.640235 ms 降到 0.389677 ms。这个 39.1% 降幅对应整套参数切换。

## SWA 的窗口判断

因果 SWA 允许访问 `0 <= q - k < 512` 的 key 位置。输入 IR 将判定改成一次无符号 32 位比较 `uint32(q - k) < 512`。在测试的序列范围内，未来位置 `k > q` 的负差值转换后大于窗口上限。优化前后使用相同的分块、编译参数和 K/V tile 范围。[SWA 输入生成器](../../Frisk/generate_prefill_variants.py)

| S | 旧版（ms） | 窗口改写后（ms） | 延迟下降 |
| ---: | ---: | ---: | ---: |
| 1024 | 0.249928 | 0.169925 | 32.0% |
| 2048 | 0.429934 | 0.291448 | 32.2% |
| 4096 | 0.800665 | 0.544096 | 32.0% |

三个长度的 VGPR spill 和每线程 100 B scratch 均被消除。1024 的 Frisk 和海光 FlashAttention 的 P10–P90 区间重叠。作业 `33773` 和 `33778` 的 12 组对照均通过 FP32 参考检查，`atol=rtol=0.01`。

## 生成和编译

在仓库根目录使用 DTK 环境执行以下命令。GQA 1024 使用 `BM/BN/BK=64/128/32`，其余 GQA 和 SWA 使用 `128/128/32`。PV 输出列分片为 32。[生成器](../../Frisk/generate_prefill_variants.py) · [调优入口](../../TuneAttention.py)

```bash
python3 Frisk/generate_prefill_variants.py --output-dir generated_ir/prefill-variants
python3 TuneAttention.py --input-dir generated_ir/prefill-variants \
  --tool Frisk/build/src/FriskExe --loop-iv qk \
  --case early-wave-baseline --set dump-llvm-passes=0 --timeout 1200
```

在导出目录对 `kernel.ll` 使用 `Frisk/GenHsaco.sh kernel.ll 3 kernel.hsaco` 组装 gfx936 代码对象。GQA 启动传入 BHSD Q、K、V、O 缓冲区，K 和 V 各分配 8 个 head。网格为 `[S / BM, 32, 1]`，工作组尺寸为 `[256, 1, 1]`。
