"""Explicit D tiling, compile-time loops and register snapshot regressions."""
import ast
from pathlib import Path
import runpy
import re
import subprocess
import unittest

import weft.language as wl

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "Weft/python/examples/mha_causal_dynshape_tileD.py"
TOOL = ROOT / "Weft/build/src/test/WeftGraphOpt"
THREAD_TOOL = ROOT / "Weft/build/src/test/ThreadTilingTest"


class ExplicitSplitDTests(unittest.TestCase):
    def kernel(self):
        return runpy.run_path(str(EXAMPLE))[EXAMPLE.stem]

    def test_partition_shapes_and_q_load_dominance(self):
        module = wl.compile(self.kernel(), verify=TOOL.is_file(), locations=False)
        before, body = module.text.split("affine.for", 1)
        self.assertEqual(before.count("weftgraph.load %Q["), 4)
        self.assertEqual(before.count("weftgraph.to_register"), 4)
        self.assertNotIn("weftgraph.load %Q[", body)
        self.assertEqual(body.count("weftgraph.load %K["), 4)
        self.assertEqual(body.count("weftgraph.load %V["), 4)
        self.assertEqual(body.count("weftgraph.gemm"), 8)
        self.assertEqual(body.count("weftgraph.online_softmax"), 1)
        # Let AutoPipeline schedule the KV stream without versioning the loop.
        self.assertNotIn("weft.pipeline_hint", body)
        self.assertNotIn("weft.static_pipeline", before)
        self.assertEqual(body.count("weft.static_pipeline"), 8)
        for group, name in enumerate(("K", "V")):
            loads = [line for line in body.splitlines() if f"weftgraph.load %{name}[" in line]
            for i, load in enumerate(loads):
                self.assertIn(f"weft.static_pipeline = array<i64: {group}, {i}, 4, 2>", load)
        # Keep all four stores together so they can share the full-row guard.
        epilogue = body.split("affine.yield", 1)[1]
        self.assertEqual(epilogue.count("weftgraph.store"), 4)
        self.assertEqual(epilogue.split("weftgraph.store", 1)[0].count("weftgraph.div"), 4)
        for line in module.text.splitlines():
            if "weftgraph.load " in line:
                self.assertNotIn("tensor<128x128xf16>", line)
        self.assertIn("weft.disable_attention_tiling", module.text)
        self.assertIn("weft.finite_scores", module.text)
        self.assertNotIn("weft.attention_tiles =", module.text)
        if TOOL.is_file():
            result = subprocess.run(
                [str(TOOL), "--lower-weft-graph", "--verify-each"],
                input=module.text, text=True, capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("weft.finite_scores", result.stdout)
            self.assertEqual(result.stdout.count("weft.static_pipeline"), 8)
            before = result.stdout.split("affine.for", 1)[0]
            self.assertEqual(before.count("-> vector<128x32xf16>"), 4)

    def test_static_range_hint_diagnostics(self):
        for hint in ("True", "qLen", "0", "3", "2.0"):
            with self.subTest(hint=hint):
                kernel = self.kernel()
                first = next(n for n in kernel._ast.body if isinstance(n, ast.For))
                first.iter = ast.parse(f"wl.static_range(4, pipeline_hint={hint})", mode="eval").body
                with self.assertRaisesRegex(wl.CompileError, "pipeline_hint"):
                    wl.compile(kernel, verify=False)

    def test_static_range_rejects_runtime_or_invalid_bounds(self):
        for argument in ("qLen", "True", "0, 4, 0", "1.5"):
            with self.subTest(argument=argument):
                kernel = self.kernel()
                first = next(n for n in kernel._ast.body if isinstance(n, ast.For))
                first.iter = ast.copy_location(ast.parse(
                    f"wl.static_range({argument})", mode="eval").body, first.iter)
                with self.assertRaisesRegex(wl.CompileError, "compile-time integer"):
                    wl.compile(kernel, verify=False)

    @unittest.skipUnless(TOOL.is_file() and THREAD_TOOL.is_file(), "requires compiler tools")
    def test_lazy_softmax_split_qk_and_duplicate_alpha(self):
        graph = wl.compile(self.kernel(), verify=False, locations=False).text
        def run(tool, source, *passes):
            p = subprocess.run([str(tool), *passes, "--verify-each"],
                               input=source, text=True, capture_output=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            return p
        base = run(TOOL, graph, "--lower-weft-graph").stdout
        base = run(THREAD_TOOL, base, "--weft-op-fuse=allow-reassociation=true").stdout
        lazy = "--weft-block-lazy-softmax-base=threshold=8"
        out = run(THREAD_TOOL, base, lazy)
        self.assertIn("scaled-state=5", out.stderr)
        self.assertIn("weft.softmax_rebase_required", out.stdout)
        self.assertEqual(out.stdout.count("weft.gemm("), 8)
        self.assertEqual(run(THREAD_TOOL, out.stdout, lazy).stdout, out.stdout)
        # Intermediate QK/alpha values must not have observers outside the
        # proven softmax recurrence. Rejection leaves the complete input intact.
        partial = re.search(r"(%\w+) = weft.gemm\([^\n]+ -> (memref<128x128xf32>)", base)
        alpha = re.search(r"(%\w+) = weft.exp2 [^\n]+ -> (memref<128x1xf32>)", base)
        for value in (partial, alpha):
            self.assertIsNotNone(value)
            name, ty = value.groups()
            modified = base.replace("module {", f"module {{\nfunc.func private @observe({ty})", 1)
            line_end = modified.index("\n", modified.index(value[0]))
            modified = modified[:line_end] + f"\nfunc.call @observe({name}) : ({ty}) -> ()" + modified[line_end:]
            rejected = run(THREAD_TOOL, modified, lazy)
            self.assertNotIn("weft.softmax_rebase_required", rejected.stdout)
            self.assertEqual(rejected.stdout, run(THREAD_TOOL, modified).stdout)

    def test_static_range_tuple_recurrence_and_negative_step(self):
        kernel = self.kernel()
        # Reversing just the Q preload loop must preserve four distinct tiles.
        first = next(n for n in kernel._ast.body if isinstance(n, ast.For))
        first.iter = ast.copy_location(ast.parse(
            "wl.static_range(3, -1, -1)", mode="eval").body, first.iter)
        text = wl.compile(kernel, verify=TOOL.is_file(), locations=False).text
        before = text.split("affine.for", 1)[0]
        self.assertEqual(before.count("weftgraph.to_register"), 4)
        self.assertLess(before.index("arith.constant 96 : index"),
                        before.index("arith.constant 64 : index"))


if __name__ == "__main__":
    unittest.main()
