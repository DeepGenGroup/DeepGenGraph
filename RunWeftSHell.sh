#!/bin/bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
weft="$repo_dir/Weft/build/bin/weftc"
input_ir="$repo_dir/Weft/src/test/test_input.mlir"
final_ll="$repo_dir/Weft/build/final.ll"

"$weft" --input="$input_ir" --output="$final_ll" "$@" > "$repo_dir/Weft/build/lowering.log" 2>&1
