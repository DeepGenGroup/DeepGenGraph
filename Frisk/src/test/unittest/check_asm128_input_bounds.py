#!/usr/bin/env python3
"""Check asm128 allocation bounds for explicit block-IR memory layouts."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    tool = str(Path(sys.argv[1]).resolve())
    # A malformed tile hint stops accepted inputs immediately after the bounds
    # check, so this test does not depend on downstream attention lowering.
    accepted = "attention tiles require two QK/VO hints"
    rejected = "asm128 requires dense input allocation bounds"
    cases = [
        ("identity", "2x4xf16, 1", True),
        ("explicit-row-major", "2x4xf16, strided<[4, 1]>, 1", True),
        ("transposed", "2x4xf16, strided<[1, 2]>, 1", True),
        ("singleton", "1x2x4xf16, strided<[99, 1, 2]>, 1", True),
        ("padded", "2x4xf16, strided<[8, 1]>, 1", False),
        ("overlapping", "2x4xf16, strided<[1, 1]>, 1", False),
        ("negative-stride", "2x4xf16, strided<[-4, 1]>, 1", False),
        ("unknown-stride", "2x4xf16, strided<[?, 1]>, 1", False),
        ("nonzero-offset", "2x4xf16, strided<[4, 1], offset: 2>, 1", False),
        ("unknown-offset", "2x4xf16, strided<[4, 1], offset: ?>, 1", False),
    ]
    with tempfile.TemporaryDirectory(prefix="asm128-bounds-") as directory:
        source = Path(directory) / "input.mlir"
        for name, layout, dense in cases:
            args = ", ".join(f"%arg{i}: memref<{layout}>" for i in range(3))
            source.write_text(
                f"module {{ func.func @Attn_p2({args}) attributes "
                "{frisk.attention_tiles = array<i64: 32>} { return } }\n")
            result = subprocess.run(
                [tool, f"--input={source}", "--input_ir=frisk.block_ir",
                 "--dma-export=asm128"], cwd=directory,
                env={**os.environ, "FRISK_GM_TO_SHM_MODE": "legacy"},
                capture_output=True, text=True, timeout=30)
            assert result.returncode == 1, (name, result.stderr)
            assert (accepted if dense else rejected) in result.stderr, (
                name, result.stderr)
            print(f"PASS {name}")


if __name__ == "__main__":
    main()
