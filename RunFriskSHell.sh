#!/bin/bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
frisk="$repo_dir/Frisk/build/src/FriskExe"
input_ir="$repo_dir/Frisk/src/test/test_input.mlir"
final_ll="$repo_dir/Frisk/build/final.ll"

"$frisk" --input="$input_ir" --output="$final_ll" "$@" > "$repo_dir/Frisk/build/lowering.log" 2>&1
