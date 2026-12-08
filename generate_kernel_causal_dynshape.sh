#!/usr/bin/env bash
# One dynamic causal kernel: retained Q, full K/V DMA and checked tails.
set -euo pipefail
if [[ $# -gt 2 ]]; then
  echo "Usage: bash $0 [INPUT.mlir [OUTPUT.ll]]" >&2
  exit 1
fi
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
input_mlir="${1:-$repo_root/blockIR_causal_dynshape.mlir}"
output_llvm="${2:-$repo_root/kernel_causal_dynshape.ll}"
env FRISK_GM_TO_SHM_MODE=async FRISK_GM_TO_SHM_ALIGNMENT=16 \
  "$repo_root/Frisk/build/src/FriskExe" \
  --input_ir=frisk.block_ir --input="$input_mlir" --output="$output_llvm" \
  --pipeline=0 --reorder=1 --pack-shared=1 --wmma-layout=3.3 \
  --math=approx --threads=256 --block-warps=4,1 \
  --register-lifetimes=1 --uniform-masks=1 --prefetch-packets=1 \
  --fuse-mask-add=1 --lds-reuse-words=0 \
  --dma-pack=useKPack --dma-export=asm128 --qk-tile=32 --vo-tile=32 \
  --retain-fragment-words=32 --pv-interleave=4 --v-double-buffer=1 \
  --k-dma=64-swizzle --k-dma-arg=1 --k-lds-prefetch=8 \
  --simplify-loop-control=1 --coalesce-waits=0 --mask-add-bypass=approx \
  --defer-lane-sum=approx --local-reduce=approx --local-reduce-chains=4 \
  --local-reduce-min-inputs=16 --local-reduce-ops=all \
  --swizzle-q=off --swizzle-k=8:6 --swizzle-v=off \
  --workgroup-group-size=4 --workgroup-reverse=1 \
  --workgroup-query-axis=x --workgroup-head-axis=y \
  --softmax-fragments=pv --k-tail-prefetch=4 --cross-bn-k0=1 \
  --simplify-bounded-affine=1 --hoist-lds-bases=1 --hoist-lane-shuffles=1 \
  --elide-backedge-barrier=1 --lazy-softmax-base=8 --softmax-cvt-pack=rtz \
  --causal-mask=finite --llvm-opt=3
