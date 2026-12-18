#!/bin/bash
set -euo pipefail

dsl_file=$1
hsaco_file=$2
repeat=20
# python mha_causal_dynshape_tileD.py --stage=run --hsaco=~/deepgengraph/mha_causal_3.4.hsaco  --q-len=4096 --kv-len=4096
python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=1 --q-len=512 --kv-len=512 --repeat=$repeat
python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=1 --q-len=1024 --kv-len=1024 --repeat=$repeat
python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=1 --q-len=2048 --kv-len=2048 --repeat=$repeat
python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=1 --q-len=4096 --kv-len=4096 --repeat=$repeat
python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=1 --q-len=8192 --kv-len=8192 --repeat=$repeat
python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=1 --q-len=1000 --kv-len=1000 --repeat=$repeat
python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=1 --q-len=4100 --kv-len=4100 --repeat=$repeat

python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=8 --q-len=512 --kv-len=512 --repeat=$repeat
python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=8 --q-len=1024 --kv-len=1024 --repeat=$repeat
python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=8 --q-len=2048 --kv-len=2048 --repeat=$repeat
python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=8 --q-len=4096 --kv-len=4096 --repeat=$repeat
python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=8 --q-len=8192 --kv-len=8192 --repeat=$repeat
python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=8 --q-len=1000 --kv-len=1000 --repeat=$repeat
python ${dsl_file} --stage=run --hsaco=${hsaco_file}  --batch=8 --q-len=4100 --kv-len=4100 --repeat=$repeat

echo "\n---- Finish ------\n"