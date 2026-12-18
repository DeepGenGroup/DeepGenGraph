# Layout传播和协商

## 冲突发生
/data2/xsl/DeepGenGraph/Weft/image_comments/LayoutInfer.png 中给出了传播和冲突的发生过程
首先，选gemm为锚点进行传播。gemmQK和gemmPV由于lhs矩阵的布局规定，必然发生冲突

## 冲突协商策略
此时，对K进行Layout调整：
### 策略1：inner-inst-permute（3.4）
即wmma指令内调整。对于K，只需要以16个thread为一组，单独调整组内的访问规则即可

### 策略2：inter-inst-permute（3.3）
即wmma指令间调整。由于过程复杂，且严格要求 wmmaK 能切分 BK，且循环次数必须为4的倍数，故暂不讨论

### 策略3：warp-shffle（3.2）
依赖warp内线程交换寄存器数据实现布局协调

### 策略4：shm中转（3.1）
无法协商时，通过shm中转，显式插入convert_layout_op

## shm & global 读写分析
global->shm 的数据搬运优先确保dma指令宽度拉满（16B）—— 实测表明，为了避免bank conflict降低dma指令宽度会导致性能回退
shm的Layout ：先定为标准的行优先布局。之后根据其涉及到的wmma 指令，看采用 ldMatrix路径还是 swizzle路径避免bank冲突。- ldMatrix：完全避免bank冲突，但只能用于B矩阵。此时shm采用标准行优先布局；
- swizzle：组宽度一般会和dma不同，优先保证dma指令宽度。该情况下，swizzle会减轻冲突，但不会消除

依据：bw1000的dma指令能自由指定thread的 global地址，以及warp写入shm的基地址，无法修改thread间的写入地址关系
nvidia的cp.async 指令能自由指定thread的 global和shm地址
TMA能指定global地址和warpgroup shm基地址。但能支持swizzle

上述链路均可实现swizzle，减轻bank冲突


