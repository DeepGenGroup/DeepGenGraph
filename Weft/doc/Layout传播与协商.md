# Layout传播和协商

## 冲突发生
/data2/xsl/DeepGenGraph/Weft/image_comments/LayoutInfer.png 中给出了传播和冲突的发生过程
首先，选gemm为锚点进行传播。gemmQK和gemmPV由于lhs矩阵的布局规定，天然发生冲突
此时，对K进行Layout调整：
### 策略1：inner-inst-permute
即wmma指令内调整。对于K，只需要以16个thread为一组，单独调整组内的访问规则即可

### 策略2：inter-inst-permute
即wmma指令间调整。由于过程复杂，且严格要求 wmmaK 能切分 BK，且必须为4的倍数，故暂不讨论

## shm & global 读写分析
对于global，QKV的访存优先确保dma指令宽度打满。尽量128bit


