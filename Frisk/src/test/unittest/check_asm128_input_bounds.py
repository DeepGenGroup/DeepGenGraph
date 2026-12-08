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
        ("different-input-sizes", ("2x8xf16, 1", "2x4xf16, strided<[1, 2]>, 1",
                                   "2x2xf16, 1"), True),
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

        def check(name, text, input_ir, diagnostic):
            source.write_text(text)
            result = subprocess.run(
                [tool, f"--input={source}", f"--input_ir={input_ir}",
                 "--dma-export=asm128"], cwd=directory,
                env={**os.environ, "FRISK_GM_TO_SHM_MODE": "legacy"},
                capture_output=True, text=True, timeout=30)
            assert result.returncode == 1, (name, result.stderr)
            assert diagnostic in result.stderr, (name, result.stderr)
            print(f"PASS {name}")

        for name, layout, dense in cases:
            layouts = (layout,) * 3 if isinstance(layout, str) else layout
            args = ", ".join(f"%arg{i}: memref<{shape}>" for i, shape in enumerate(layouts))
            check(name, f"module {{ func.func @Attn_p2({args}) attributes "
                  "{frisk.attention_tiles = array<i64: 32>} { return } }\n",
                  "frisk.block_ir", accepted if dense else rejected)
        check("standalone-graph-kernel", """
module {
  deepgengraph.kernel @Attn_p2(%q: tensor<2x8xf16>, %k: tensor<2x4xf16>, %v: tensor<2x2xf16>)
      -> tensor<2x8xf16> attributes {frisk.attention_tiles = array<i64: 32>} {
    deepgengraph.return %q : tensor<2x8xf16>
  }
}
""", "frisk.graph_ir", accepted)


if __name__ == "__main__":
    main()
