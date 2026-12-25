BASELINE=flash
for B in 1 8 ; do
    for LEN in 512 1024 2048 4096 8192; do
        python3 mha_causal_dynshape_nv.py   --stage=run --cubin=ktest.cubin   --q-len=$LEN --kv-len=$LEN --batch=$B  --baseline=$BASELINE 
    done
done
