# /data2/xsl/DeepGenGraph/Frisk/python/examples/swa_attention_causal_dynshape.py : 
baseline：FlexAttention库（Pytorch官方实现）
seqlen=4100 时：
PASS: max_abs_error=0.001953125; HSACO=1.737179 ms; Flex Attention=4.305388 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=1.716779, median=1.737179, p90=1.752123, max=1.768459
PyTorch Flex Attention (ms): min=4.292748, median=4.305388, p90=4.322300, max=4.481386
acc=2.478379x (Flex Attention median / HSACO median)

seqlen=4096时：
PASS: max_abs_error=0.001953125; HSACO=1.657266 ms; Flex Attention=3.282692 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=1.639986, median=1.657266, p90=1.669777, max=1.698225
PyTorch Flex Attention (ms): min=3.256452, median=3.282692, p90=3.295875, max=3.540290
acc=1.980788x (Flex Attention median / HSACO median)

# /data2/xsl/DeepGenGraph/Frisk/python/examples/mha_attention_causal_dynshape.py
qkvlen=4096:
PASS: max_abs_error=0.001953125; HSACO=1.067119 ms; SDPA=1.103279 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=1.051838, median=1.067119, p90=1.074526, max=1.082719
PyTorch SDPA (ms): min=1.087678, median=1.103279, p90=1.109646, max=1.120958
acc=1.033886x (SDPA median / HSACO median)

qkvlen=4100:
PASS: max_abs_error=0.001953125; HSACO=1.112160 ms; SDPA=1.181120 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=1.096160, median=1.112160, p90=1.128655, max=1.140000
PyTorch SDPA (ms): min=1.115840, median=1.181120, p90=1.192719, max=1.205599
acc=1.062005x (SDPA median / HSACO median)


# /data2/xsl/DeepGenGraph/Frisk/python/examples/gqa_attention_causal_dynshape.py
qkvlen=4100 :
PASS: max_abs_error=0.001953125; HSACO=0.941921 ms; SDPA=1.078560 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=0.932801, median=0.941921, p90=0.949280, max=0.956481
PyTorch SDPA (ms): min=1.022401, median=1.078560, p90=1.088001, max=1.094720
acc=1.145065x (SDPA median / HSACO median)

qkvlen=4096:
PASS: max_abs_error=0.001953125; HSACO=0.902641 ms; SDPA=0.990721 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=0.890081, median=0.902641, p90=0.911233, max=0.916961
PyTorch SDPA (ms): min=0.981761, median=0.990721, p90=0.995793, max=1.013441
acc=1.097580x (SDPA median / HSACO median)

