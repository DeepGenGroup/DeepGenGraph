#!/usr/bin/env python3
"""Run with: python3 -m unittest discover -s script -p test_generate_block_ir.py"""

import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from generate_block_ir import generate_ir


class GenerateBlockIRTest(unittest.TestCase):
    def test_shapes_strides_and_grid(self):
        for shape in ((1, 32, 4096, 128), (2, 8, 4100, 64), (3, 2, 1, 32),
                      (2, 3, 128, 128), (2, 1, 129, 96), (1, 2, 256, 256)):
            b, h, s, d = shape
            for mode in ("causal", "noncausal"):
                with self.subTest(shape=shape, mode=mode):
                    ir, config = generate_ir(*shape, mode)
                    self.assertEqual(config["gridDims"], [(s + 127) // 128, h, b])
                    self.assertEqual(config["blockDims"], [256, 1, 1])
                    self.assertIn(f"memref<{b}x{h}x{s}x{d}xf16, strided<[{h*s*d}, {s*d}, {d}, 1]>", ir)
                    self.assertIn(f"memref<{b}x{h}x{d}x{s}xf16, strided<[{h*s*d}, {s*d}, 1, {d}]>", ir)
                    self.assertIn("frisk.attention_tiles = array<i64: 32, 32>", ir)
                    scale = float(re.search(r"%cst = arith.constant (\S+) : f32", ir)[1])
                    expected = 0.127531052 if d == 128 else math.log2(math.e) / math.sqrt(d)
                    self.assertAlmostEqual(scale, expected, places=8)

    def test_batch_addressing(self):
        for mode in ("causal", "noncausal"):
            ir, _ = generate_ir(3, 8, 4100, 64, mode)
            self.assertIn("%arg0[%block_id_z, %block_id_y, %block_id_x * 128, 0]", ir)
            self.assertIn("%arg1[%block_id_z, %block_id_y, 0, %arg4]", ir)
            self.assertIn("%arg2[%block_id_z, %block_id_y, %arg4, 0]", ir)
            self.assertIn("affine_map<(d0, d1, d2) -> (d2, d1, d0 * 128, 0)>", ir)
            self.assertNotIn("mod ", ir)

    def test_tail_masks_and_score_tiles(self):
        for mode in ("causal", "noncausal"):
            ir, _ = generate_ir(2, 3, 129, 64, mode)
            self.assertEqual(ir.count("mask %q_mem_mask : tensor<128x64xi1>"), 2)
            self.assertEqual(ir.count("mask %k_mem_mask : tensor<64x128xi1>"), 1)
            self.assertEqual(ir.count("mask %v_mem_mask : tensor<128x64xi1>"), 1)
            self.assertIn("%mem_seq_len = arith.constant 129 : index", ir)
            self.assertIn("sizes = [128, 128], type = f32", ir)
            gemms = [line for line in ir.splitlines() if "frisk.gemm(" in line]
            self.assertIn("memref<128x64xf16, 3>, memref<64x128xf16, 3>, memref<128x128xf32>", gemms[0])
            self.assertIn("memref<128x128xf16, 3>, memref<128x64xf16, 3>, memref<128x64xf32>", gemms[1])
            if mode == "causal":
                self.assertIn("(s0 * 128 + 128)", ir)
                self.assertIn("arith.cmpi ule, %36, %arg9", ir)
            else:
                self.assertIn("affine.for %arg4 = 0 to 129 step 128", ir)
                self.assertIn("arith.cmpi uge, %ki, %mem_seq_len", ir)

    def test_invalid_shape(self):
        for shape in ((0, 1, 128, 64), (1, -1, 128, 64), (1, 1, 0, 64),
                      (1, 1, 128, 0), (1, 1, 128, 48)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                generate_ir(*shape, "causal")

    def test_cli_and_json_from_another_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run([sys.executable, str(ROOT / "generate_block_ir.py"),
                                   "--shape", "2x8x4100x64", "--mode", "both"],
                                  cwd=tmp, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for mode in ("causal", "noncausal"):
                path = Path(tmp) / f"blockIR_{mode}_2x8x4100x64.mlir"
                self.assertTrue(path.is_file())
                config = json.loads(path.with_suffix(".launch.json").read_text())
                self.assertEqual(config["gridDims"], [33, 8, 2])
                self.assertEqual(config["input"], str(path))
                self.assertEqual(config["causal"], mode == "causal")

    @unittest.skipUnless((ROOT / "Frisk/build/src/test/ThreadTilingTest").is_file(),
                         "Frisk MLIR verifier is not built")
    def test_mlir_verifier(self):
        tool = ROOT / "Frisk/build/src/test/ThreadTilingTest"
        for shape in ((1, 32, 4096, 128), (2, 8, 4100, 64), (3, 2, 1, 32),
                      (2, 3, 128, 128), (2, 1, 129, 96), (1, 2, 256, 256)):
            for mode in ("causal", "noncausal"):
                with self.subTest(shape=shape, mode=mode):
                    ir, _ = generate_ir(*shape, mode)
                    result = subprocess.run([str(tool), "--verify-each", "-o", "/dev/null"],
                                            input=ir, capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
