# 测试数据 qkv f16，bhsd = 1,32,?,128 

# /data2/xsl/DeepGenGraph/Frisk/python/examples/swa_attention_causal_dynshape.py : 
baseline：FlexAttention库（Pytorch官方实现）+ torch.compile 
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

qkvlen=1024
PASS: max_abs_error=0.001953125; HSACO=0.190481 ms; Flex Attention=0.918481 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=0.184960, median=0.190481, p90=0.194880, max=0.203841
PyTorch Flex Attention (ms): min=0.909602, median=0.918481, p90=0.929026, max=0.963842
acc=4.821919x (Flex Attention median / HSACO median)


# /data2/xsl/DeepGenGraph/Frisk/python/examples/mha_attention_causal_dynshape.py
Baseline=torch.sdpa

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

qkvlen=1024
PASS: max_abs_error=0.001953125; HSACO=0.130240 ms; SDPA=0.178560 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=0.124800, median=0.130240, p90=0.136657, max=0.138080
PyTorch SDPA (ms): min=0.169281, median=0.178560, p90=0.180513, max=0.182241
acc=1.371007x (SDPA median / HSACO median)

qkvlen=2048
PASS: max_abs_error=0.001953125; HSACO=0.330561 ms; SDPA=0.423441 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=0.320481, median=0.330561, p90=0.339313, max=0.342881
PyTorch SDPA (ms): min=0.400801, median=0.423441, p90=0.426785, max=0.428801
acc=1.280979x (SDPA median / HSACO median)

qkvlen=512
PASS: max_abs_error=0.001953125; HSACO=0.070078 ms; SDPA=0.114077 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=0.065278, median=0.070078, p90=0.076158, max=0.076638
PyTorch SDPA (ms): min=0.106717, median=0.114077, p90=0.115693, max=0.128476
acc=1.627858x (SDPA median / HSACO median)

qkvlen=1100
PASS: max_abs_error=0.0029296875; HSACO=0.147277 ms; SDPA=0.193356 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=0.139197, median=0.147277, p90=0.153293, max=0.162557
PyTorch SDPA (ms): min=0.183036, median=0.193356, p90=0.195996, max=0.196476
acc=1.312876x (SDPA median / HSACO median)

qkvlen=8192
PASS: max_abs_error=0.001953125; HSACO=3.716097 ms; SDPA=3.158507 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=3.646179, median=3.716097, p90=3.746545, max=3.804896
PyTorch SDPA (ms): min=3.143467, median=3.158507, p90=3.167722, max=3.285065
acc=0.849953x (SDPA median / HSACO median)

-------
baseline=Hygon FA
(dtk) xushilong@dcu0:~/DeepGenGraph/Frisk/python/examples$ PYTHONPATH=$PYTHONPATH:`pwd`/.. python mha_attention_causal_dynshape.py --stage run --hsaco ~/deepgengraph/mha_causal.hsaco --q-len 1024 --kv-len 1024      
baseline=FlashAttention, causal_alignment=bottom-right
==== Pass =====
maxerror=0.00048828125 (max absolute error)
ours (ms): min=0.130400, median=0.136240, p90=0.139424, max=0.148480
baseline (ms): min=0.148960, median=0.157280, p90=0.159200, max=0.186400
ours_ms=0.136240, baseline_ms=0.157280, acc=1.154429125407623
(dtk) xushilong@dcu0:~/DeepGenGraph/Frisk/python/examples$ PYTHONPATH=$PYTHONPATH:`pwd`/.. python mha_attention_causal_dynshape.py --stage run --hsaco ~/deepgengraph/mha_causal.hsaco --q-len 4096  --kv-len 4096      
baseline=FlashAttention, causal_alignment=bottom-right
==== Pass =====
maxerror=0.00048828125 (max absolute error)
ours (ms): min=1.111041, median=1.121121, p90=1.131297, max=1.134401
baseline (ms): min=1.068801, median=1.080961, p90=1.086657, max=1.096961
ours_ms=1.121121, baseline_ms=1.080961, acc=0.9641782844635967
(dtk) xushilong@dcu0:~/DeepGenGraph/Frisk/python/examples$ PYTHONPATH=$PYTHONPATH:`pwd`/.. python mha_attention_causal_dynshape.py --stage run --hsaco ~/deepgengraph/mha_causal.hsaco --q-len 2048  --kv-len 2048      
baseline=FlashAttention, causal_alignment=bottom-right
==== Pass =====
maxerror=0.00048828125 (max absolute error)
ours (ms): min=0.340001, median=0.351360, p90=0.358289, max=0.364961
baseline (ms): min=0.386081, median=0.400080, p90=0.405344, max=0.418240
ours_ms=0.351360, baseline_ms=0.400080, acc=1.1386612534601221
(dtk) xushilong@dcu0:~/DeepGenGraph/Frisk/python/examples$ PYTHONPATH=$PYTHONPATH:`pwd`/.. python mha_attention_causal_dynshape.py --stage run --hsaco ~/deepgengraph/mha_causal.hsaco --q-len 512  --kv-len 2048      
baseline=FlashAttention, causal_alignment=bottom-right
==== Pass =====
maxerror=0.00048828125 (max absolute error)
ours (ms): min=0.176640, median=0.181120, p90=0.184032, max=0.191040
baseline (ms): min=0.241440, median=0.262960, p90=0.266576, max=0.267040
ours_ms=0.181120, baseline_ms=0.262960, acc=1.4518551275087141
(dtk) xushilong@dcu0:~/DeepGenGraph/Frisk/python/examples$ PYTHONPATH=$PYTHONPATH:`pwd`/.. python mha_attention_causal_dynshape.py --stage run --hsaco ~/deepgengraph/mha_causal.hsaco --q-len 555  --kv-len 2222       
baseline=FlashAttention, causal_alignment=bottom-right
==== Pass =====
maxerror=0.00048828125 (max absolute error)
ours (ms): min=0.202080, median=0.207920, p90=0.212000, max=0.217120
baseline (ms): min=0.339520, median=0.349520, p90=0.352176, max=0.353440
ours_ms=0.207920, baseline_ms=0.349520, acc=1.6810311557680904

# /data2/xsl/DeepGenGraph/Frisk/python/examples/mha_attention_noncausal_dynshape.py
Baseline=torch.sdpa

qkvlen=4096
PASS: max_abs_error=0.0003662109375; HSACO=1.505902 ms; SDPA=1.552861 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=1.498861, median=1.505902, p90=1.508670, max=1.522381
PyTorch SDPA (ms): min=1.547821, median=1.552861, p90=1.557117, max=1.559341
acc=1.031184x (SDPA median / HSACO median)

qkvlen=2048
PASS: max_abs_error=0.00048828125; HSACO=0.459995 ms; SDPA=0.509115 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=0.454395, median=0.459995, p90=0.463994, max=0.464954
PyTorch SDPA (ms): min=0.502394, median=0.509115, p90=0.511403, max=0.512794
acc=1.106784x (SDPA median / HSACO median)

qkvlen=4100
PASS: max_abs_error=0.000244140625; HSACO=1.705342 ms; SDPA=1.684622 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=1.697582, median=1.705342, p90=1.709278, max=1.714701
PyTorch SDPA (ms): min=1.677422, median=1.684622, p90=1.688174, max=1.692142
acc=0.987850x (SDPA median / HSACO median)

qkvlen=1024
PASS: max_abs_error=0.000732421875; HSACO=0.170318 ms; SDPA=0.208478 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=0.166398, median=0.170318, p90=0.175214, max=0.176958
PyTorch SDPA (ms): min=0.203198, median=0.208478, p90=0.210894, max=0.211038
acc=1.224048x (SDPA median / HSACO median)

qkvlen=512
PASS: max_abs_error=0.001953125; HSACO=0.068639 ms; SDPA=0.103439 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=0.064639, median=0.068639, p90=0.072656, max=0.073119
PyTorch SDPA (ms): min=0.099519, median=0.103439, p90=0.105455, max=0.106559
acc=1.507000x (SDPA median / HSACO median)

qkvlen=1100
PASS: max_abs_error=0.0009765625; HSACO=0.195438 ms; SDPA=0.227678 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=0.189758, median=0.195438, p90=0.199518, max=0.199679
PyTorch SDPA (ms): min=0.223838, median=0.227678, p90=0.230078, max=0.238238
acc=1.164960x (SDPA median / HSACO median)

qkvlen=8192
PASS: max_abs_error=0.00030517578125; HSACO=5.655155 ms; SDPA=5.630835 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=5.649075, median=5.655155, p90=5.659491, max=5.661715
PyTorch SDPA (ms): min=5.624115, median=5.630835, p90=5.636483, max=5.638355
acc=0.995700x (SDPA median / HSACO median)


# /data2/xsl/DeepGenGraph/Frisk/python/examples/gqa_attention_causal_dynshape.py
Baseline=torch.sdpa, enable_gqa=True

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

qkvlen=1024
PASS: max_abs_error=0.001953125; HSACO=0.128160 ms; SDPA=0.171840 ms
Benchmark: warmup=10, repeat=50, alternating order
HSACO (ms): min=0.122400, median=0.128160, p90=0.134240, max=0.134880
PyTorch SDPA (ms): min=0.167681, median=0.171840, p90=0.174897, max=0.189921
acc=1.340824x (SDPA median / HSACO median)

