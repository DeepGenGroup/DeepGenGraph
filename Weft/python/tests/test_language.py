"""Regression tests for AST capture, type checking, regions and GraphIR emission."""
import ast
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import textwrap
import unittest

import weft.language as fr

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "Weft/build/src/test/WeftGraphOpt"
PIPELINE_TOOL = ROOT / "Weft/build/src/test/ThreadTilingTest"


class LanguageTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="weft-language-")
        self.addCleanup(self.directory.cleanup)
        self.number = 0

    def source(self, body):
        path = Path(self.directory.name) / f"case_{self.number}.py"
        self.number += 1
        path.write_text(
            "from __future__ import annotations\n"
            "import weft.language as fr\n"
            "from weft import kernel_global\n"
            "from weft.language import _BlockIdx, _ThreadIdx, _BlockDim, _GridDim\n"
            + textwrap.dedent(body), encoding="utf-8")
        return path, runpy.run_path(str(path))

    def kernel(self, body):
        return self.source(body)[1]["test"]

    def compile(self, body):
        module = fr.compile(self.kernel(body), verify=TOOL.is_file())
        return module

    def test_capture_without_execution_or_arbitrary_calls(self):
        path, ns = self.source("""
            calls = []
            def forbidden():
                calls.append("executed")
                return 1
            @kernel_global()
            def test():
                value = forbidden()
        """)
        kernel = ns["test"]
        self.assertEqual(ns["calls"], [])
        self.assertIsInstance(kernel.ast, ast.FunctionDef)
        tree = kernel.ast
        tree.body.clear()
        self.assertTrue(kernel.ast.body, "AST mutation must not affect the captured kernel")
        with self.assertRaisesRegex(fr.CompileError, "arbitrary Python functions"):
            kernel(stage="compile")
        with self.assertRaisesRegex(fr.CompileError, "arbitrary Python functions") as error:
            fr.compile(kernel, verify=False)
        self.assertIn(str(path), str(error.exception))
        self.assertIn("value = forbidden()", str(error.exception))
        self.assertEqual(ns["calls"], [])

    def test_dynamic_attention_end_to_end(self):
        example = runpy.run_path(str(ROOT / "Weft/python/examples/mha_causal_dynshape.py"))
        kernel = example["mha_causal_dynshape"]
        module = fr.compile(kernel, verify=TOOL.is_file())
        text = module.text
        self.assertIn("weft.finite_scores", text)
        for op, count in (("weftgraph.load ", 3), ("weftgraph.store ", 1),
                          ("weftgraph.gemm ", 2), ("weftgraph.online_softmax ", 1),
                          ("affine.for ", 1), ("scf.if ", 1)):
            self.assertEqual(text.count(op), count, op)
        self.assertNotIn("vector<", text)
        self.assertNotIn("alloc_shm", text)
        self.assertIn("strided<[?, ?, 1, 128]>", text)
        self.assertIn("weftgraph.dim_args = {batch = 6 : i64, kvLen = 5 : i64, qLen = 4 : i64}", text)
        self.assertIn("weftgraph.buffer_bindings", text)
        self.assertIn("0xFF800000 : f32", text)
        self.assertEqual(module.launch_config(qLen=4100, kvLen=4097, batch=3)["gridDims"], [33 * 32 * 3, 1, 1])
        self.assertEqual(module.launch_config(qLen=1, kvLen=1, batch=1)["gridDims"], [32, 1, 1])
        with self.assertRaisesRegex(ValueError, "missing runtime"):
            module.launch_config(qLen=32, kvLen=32)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            module.launch_config(qLen=0, kvLen=32, batch=1)
        self.assertEqual(fr.compile(kernel, verify=False).text, text)
        self.assertNotIn(" loc(", fr.compile(kernel, verify=False, locations=False).text)
        path = Path(self.directory.name) / "attention.mlir"
        self.assertEqual(module.write(path), path)
        self.assertEqual(path.read_text(), text)
        if TOOL.is_file():
            optimized = subprocess.run([str(TOOL), "--canonicalize", "--cse", "--verify-each"],
                                       input=text, text=True, capture_output=True, timeout=30)
            self.assertEqual(optimized.returncode, 0, optimized.stderr)
            self.assertIn("weftgraph.online_softmax", optimized.stdout)

    def test_noncausal_attention_full_kv_loop_and_score_tail_mask(self):
        kernel = runpy.run_path(str(ROOT / "Weft/python/examples/mha_noncausal_dynshape.py"))["mha_noncausal_dynshape"]
        text = fr.compile(kernel, verify=TOOL.is_file(), locations=False).text
        self.assertNotIn("weft.finite_scores", text)
        loop = next(line for line in text.splitlines() if "affine.for " in line)
        self.assertIn("to affine_map<(d0) -> (d0)>(%kvLen) step 128", loop)
        self.assertNotIn("%qLen", loop)
        self.assertNotIn("min ", loop)
        # Every row sees all valid keys; only padded keys are excluded.
        comparisons = [line for line in text.splitlines() if "arith.cmpi" in line]
        self.assertEqual(len(comparisons), 1)
        self.assertRegex(comparisons[0], r"arith.cmpi uge, %\w+, %kvLen : index")
        self.assertIn("0xFF800000 : f32", text)
        self.assertLess(text.index("weftgraph.mask"), text.index("weftgraph.online_softmax"))
        addition = next(line for line in text.splitlines() if "weftgraph.add " in line)
        masked_scores = addition.strip().split(" = ")[0]
        self.assertIn(f"weftgraph.online_softmax {masked_scores},", text)

    def test_scalar_types_and_constants(self):
        for dtype in ("f16", "bf16", "f32", "f64"):
            with self.subTest(dtype=dtype):
                self.compile(f"""
                    @kernel_global()
                    def test():
                        a = fr.constant(0.1, fr.{dtype})
                        b = fr.constant(float("-inf"), fr.{dtype})
                        c = fr.constant(float("nan"), fr.{dtype})
                        x = fr.full((2, 3), a, fr.{dtype})
                        y = fr.add(x, b)
                        z = fr.cast(y, fr.f32)
                        w = fr.add(z, 1.0)
                """)

    def test_gemm_broadcast_reduce_and_annotation(self):
        text = self.compile("""
            @kernel_global()
            def test():
                a = fr.zeros((8, 4), fr.f16)
                b = fr.zeros((16, 8), fr.f16)
                c = fr.zeros((4, 16), fr.f32)
                product: fr.tile[(4, 16), fr.f32] = fr.gemm(a, b, c, transA=True, transB=True)
                rows = fr.reduce(product, axis=1, kind="max")
                shifted = fr.sub(product, rows)
                weights = fr.exp2(shifted)
                total = fr.reduce(weights, axis=0, kind="add")
                scaled = weights * 0.5
                normal = fr.div(scaled, total)
                high = fr.max(normal, 0.0)
                alias = fr.add
                result = alias(high, 1.0)
                p = fr.matmul(fr.zeros((4, 8), fr.bf16), fr.zeros((8, 16), fr.bf16))
        """).text
        self.assertIn("transA = true, transB = true", text)
        self.assertIn("tensor<1x16xf32>", text)
        self.assertIn("weftgraph.matmul", text)

    def test_dynamic_dimensions_and_shape_queries(self):
        module = self.compile("""
            N = fr.dim("N")
            @kernel_global(grid=(fr.cdiv(N, 4), 1, 1), block=(32, 1, 1))
            def test(A: fr.global_mem((N, 8), fr.f32), N: fr.index):
                length = A.shape[0]
                mask = fr.mem_mask(starts=(0, 0), limits=(length, 8), shape=(4, 8))
                x = fr.load(A, starts=(0, 0), shape=(4, 8), mask=mask, other=0.0)
                fr.store(A, x, starts=(0, 0), mask=mask)
        """)
        self.assertEqual(module.launch_config(N=9)["gridDims"], [3, 1, 1])
        self.assertNotIn("weft.seq_len_args", module.text)
        self.assertIn("memref<?x8xf32, 1>", module.text)
        self.assertIn("weftgraph.dim_args = {N = 1 : i64}", module.text)

    def test_all_gpu_builtin_forms(self):
        text = self.compile("""
            @kernel_global(block=(32, 2, 1))
            def test():
                bx, by, bz = _BlockIdx()
                tx, ty, tz = _ThreadIdx()
                dx, dy, dz = _BlockDim()
                gx, gy, gz = _GridDim()
                x = _BlockIdx().x
                y = _ThreadIdx().y
                z = _GridDim().z
        """).text
        for op in ("block_id", "thread_id", "block_dim", "grid_dim"):
            self.assertIn(f"gpu.{op} x", text)
            self.assertIn(f"gpu.{op} y", text)
            self.assertIn(f"gpu.{op} z", text)
        self.assertIn("thread_num = 64 : i32", text)

    def test_index_bitwise_arithmetic(self):
        text = self.compile("""
            @kernel_global()
            def test(N: fr.index):
                low = (N - 1) & 0xFFFFFFFF
                flags = low | 512
                predicate = fr.uge(flags, 512)
        """).text
        self.assertIn("arith.andi", text)
        self.assertIn("arith.ori", text)
        self.assertIn("4294967295 : index", text)
        # Loop-dependent bitwise operations cannot be represented as affine loop bounds.
        with self.assertRaisesRegex(fr.CompileError, "not affine"):
            self.compile("""
                @kernel_global()
                def test(N: fr.index):
                    for i in fr.PipelinedFor(0, N):
                        with fr.affine_for(0, i & 255) as loop:
                            pass
            """)

    def test_custom_1d_block_mapping_and_index_ops(self):
        text = self.compile("""
            @kernel_global(grid=(fr.cdiv(fr.dim("qLen"), 128) * 32 * fr.dim("batch"), 1, 1))
            def test(qLen: fr.index, batch: fr.index):
                bx = _BlockIdx().x
                num_q = fr.cdiv(qLen, 128)
                g_shift = fr.select(num_q <= 4, 0, 2)
                g = fr.constant(1, fr.index) << g_shift
                span = (32 * batch) << g_shift
                gid = fr.udiv(bx >> (g_shift + 5), batch)
                start = gid << g_shift
                within = bx - gid * span
                width = fr.umin(g, num_q - start)
                hb = fr.udiv(within, width)
                q_bid = fr.in_bounds((num_q - 1) - (start + (within - hb * width)), num_q)
                by = hb % 32
                bz = fr.in_bounds(fr.udiv(hb, 32), batch)
                q0 = q_bid * 128
                for kv0 in fr.PipelinedFor(0, fr.minimum(q0 + 128, qLen), step=128):
                    pass
        """).text
        for op in ("arith.select", "arith.shli", "arith.shrui", "arith.divui", "arith.remui", "arith.minui", "affine.for"):
            self.assertIn(op, text)
        self.assertNotIn("gpu.block_id y", text)
        self.assertNotIn("gpu.block_id z", text)

    def test_pipelined_for_matches_explicit_state(self):
        def graph(body):
            return fr.compile(self.kernel(body), verify=TOOL.is_file(), locations=False).text

        implicit = graph("""
            @kernel_global()
            def test(N: fr.index):
                acc = fr.zeros((2, 3), fr.f32)
                for i in fr.PipelinedFor(0, N, step=4, num_stages=2):
                    acc = fr.add(acc, 1.0)
                result = fr.mul(acc, 2.0)
        """)
        explicit = graph("""
            @kernel_global()
            def test(N: fr.index):
                acc = fr.zeros((2, 3), fr.f32)
                with fr.affine_for(0, N, step=4, iter_args=(acc,),
                                   attrs={"weft.pipeline_hint": 2}) as loop:
                    fr.yield_(fr.add(loop.iter_args[0], 1.0))
                result = fr.mul(loop.results[0], 2.0)
        """)
        self.assertEqual(implicit, explicit)

    def test_pipelined_for_nested_tuple_and_zero_trip(self):
        text = self.compile("""
            @kernel_global()
            def test(N: fr.index):
                count = 0
                pair = (fr.zeros((2, 3), fr.f32), (count,))
                for i in fr.PipelinedFor(N):
                    for j in fr.PipelinedFor(i, i + 4):
                        count += 1
                        pair = (fr.add(pair[0], 1.0), (pair[1][0] + j,))
                for k in fr.PipelinedFor(0):
                    count = count + 7
                result = count + pair[1][0]
                for i in fr.PipelinedFor(4):
                    tmp = i * 2
        """).text
        # Only the N-trip loop survives, even though j has a dynamic base.
        self.assertEqual(text.count("affine.for "), 1)
        self.assertEqual(text.count("iter_args("), 1)
        self.assertEqual(text.count("affine.yield"), 1)
        self.assertEqual(text.count("weftgraph.add "), 4)
        self.assertNotIn("arith.constant 7 : index", text)
        self.assertNotIn("weft.pipeline_hint", text)

    def test_pipelined_for_fixed_trips_and_hints(self):
        def graph(loop):
            kernel = self.kernel(f"""
                @kernel_global()
                def test(A: fr.global_mem((8, 8), fr.f32)):
                    parts = ()
                    for i in {loop}:
                        part = fr.load(A, starts=(i, 0), shape=(1, 8))
                        parts += (part,)
                    fr.store(A, parts[2], starts=(0, 0))
            """)
            return fr.compile(kernel, verify=TOOL.is_file(), locations=False).text

        for bounds in ("1, 8, 3", "7, 0, -3"):
            expected = graph(f"fr.static_range({bounds}, pipeline_hint=2)")
            self.assertNotIn("affine.for", expected)
            for option in ("num_stages=2", "pipeline_hint=2", 'attrs={"weft.pipeline_hint": 2}'):
                with self.subTest(bounds=bounds, option=option):
                    self.assertEqual(graph(f"fr.PipelinedFor({bounds}, {option})"), expected)
        self.assertEqual(graph("fr.PipelinedFor(fr.maximum(0, 1), fr.minimum(8, 12), 3)"),
                         graph("fr.static_range(1, 8, 3)"))

    def test_pipelined_for_affine_base_and_runtime_fallback(self):
        text = self.compile("""
            @kernel_global()
            def test(N: fr.index, M: fr.index):
                step = fr.constant(3, fr.index)
                acc = fr.zeros((1, 1), fr.f32)
                for i in fr.PipelinedFor(N + 1, 8 + N, step=step):
                    acc = fr.add(acc, 1.0)
                for j in fr.PipelinedFor(N, M + 8, step=step, pipeline_hint=2):
                    acc = fr.mul(acc, 2.0)
                for k in fr.PipelinedFor(4, attrs={"weft.buffer_slots": 3}, num_stages=3):
                    acc = fr.add(acc, 2.0)
        """).text
        self.assertEqual(text.count("affine.for "), 2)
        self.assertEqual(text.count("weftgraph.add "), 4)
        self.assertIn("weft.pipeline_hint = 2 : i64", text)
        self.assertIn("weft.pipeline_hint = 3 : i64", text)
        self.assertIn("weft.buffer_slots = 3 : i64", text)

    def test_unrolled_loop_scope_and_diagnostics(self):
        for options, body, message in [
            (", step=0", "pass", "nonzero i64"),
            (", num_stages=True", "pass", "positive i64"),
            (", num_stages=2, pipeline_hint=2", "pass", "cannot both"),
            ("", "fr.yield_()", "automatically"),
            ("", "temp = i\n    x = temp", "out-of-scope"),
            ("", "pass\n    x = i", "out-of-scope"),
        ]:
            with self.subTest(options=options, body=body), self.assertRaisesRegex(fr.CompileError, message):
                self.compile("@kernel_global()\ndef test():\n"
                             f"    for i in fr.PipelinedFor(4{options}):\n        {body}\n")

    def test_pipelined_for_errors(self):
        for options, body, message in [
            (", num_stages=0", "pass", "positive i64"),
            (", num_stages=N", "pass", "positive i64"),
            (', num_stages=2, attrs={"weft.pipeline_hint": 2}', "pass", "cannot both"),
            (", step=-1", "pass", "positive i64"),
            ("", "fr.yield_(x)", "automatically"),
            ("", "x = 1.0", "types must match"),
            ("", "pair = (x,)", "tuple structure"),
            ("", "temp = i\n    x = temp", "out-of-scope"),
        ]:
            with self.subTest(options=options, body=body), self.assertRaisesRegex(fr.CompileError, message):
                self.compile("@kernel_global()\ndef test(N: fr.index):\n"
                             "    x = 0\n    pair = (x, x)\n"
                             f"    for i in fr.PipelinedFor(N{options}):\n        {body}\n")

    def test_nested_loops_and_scope(self):
        text = self.compile("""
            @kernel_global()
            def test(N: fr.index):
                init = fr.zeros((2, 3), fr.f32)
                with fr.affine_for(0, fr.cdiv(N, 4), iter_args=(init,)) as outer:
                    i = outer.iv
                    state = outer.iter_args[0]
                    with fr.affine_for(i, i + 4, iter_args=(state,)) as inner:
                        value = inner.iter_args[0]
                        fr.yield_(fr.add(value, 1.0))
                    fr.yield_(inner.results[0])
                result = outer.results[0]
        """).text
        self.assertEqual(text.count("affine.for "), 2)
        self.assertIn("ceildiv 4", text)

    def test_if_regions_are_lazy_and_scope_safe(self):
        text = self.compile("""
            @kernel_global()
            def test(A: fr.global_mem((4, 8), fr.f32), cond: fr.i1):
                value = fr.if_value(cond,
                    fr.load(A, starts=(0, 0), shape=(4, 8)),
                    fr.zeros((4, 8), fr.f32))
                fr.store(A, value, starts=(0, 0))
                scalar = fr.if_value(cond, 0, fr.constant(1.0, fr.f32))
        """).text
        self.assertLess(text.index("scf.if"), text.index("weftgraph.load"))
        self.assertLess(text.index("weftgraph.load"), text.index("} else {"))
        self.assertLess(text.index("} else {"), text.index("weftgraph.full"))
        # f32 is inferred from the other arm; a Python 0 is not made an index.
        self.assertIn("scf.yield", text)

    def test_affine_maximum_lower_bound(self):
        text = self.compile("""
            @kernel_global()
            def test(N: fr.index):
                with fr.affine_for(fr.maximum(0, ((N - 511) // 128) * 128),
                                   fr.minimum(N + 128, N + 256), step=128) as loop:
                    pass
                with fr.affine_for(fr.maximum(-128, 0, 128), fr.minimum(512, 256)) as loop:
                    pass
                with fr.affine_for(fr.maximum(N), N + 128) as loop:
                    pass
        """).text
        self.assertIn(" = max affine_map<", text)
        self.assertIn("floordiv 128", text)
        self.assertIn(" to min affine_map<", text)
        self.assertIn(" = 128 to 256", text)

    def test_loop_attributes_survive_graph_lowering(self):
        module = self.compile('''
            STAGES = 2
            INNER_ATTRS = {"weft.loopUnrollFull": True, "weft.test_marker": None}
            @kernel_global()
            def test(N: fr.index):
                init = fr.zeros((2, 3), fr.f32)
                with fr.affine_for(0, N, iter_args=(init,), attrs={
                        "weft.pipeline_hint": STAGES,
                        "weft.buffer_slots": 3,
                        "weft.test_label": 'a"b',
                        "weft.test_order": [0, 1]}) as outer:
                    with fr.affine_for(0, 2, attrs=INNER_ATTRS) as inner:
                        pass
                    fr.yield_(fr.add(outer.iter_args[0], 1.0))
        ''')
        texts = [module.text]
        if TOOL.is_file():
            result = subprocess.run([str(TOOL), "--lower-weft-graph", "--verify-each"],
                                    input=module.text, text=True, capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            texts.append(result.stdout)
        for text in texts:
            for attribute in ("weft.pipeline_hint = 2 : i64", "weft.buffer_slots = 3 : i64",
                              "weft.loopUnrollFull = true", "weft.test_marker",
                              'weft.test_label = "a\\22b"',
                              "weft.test_order = array<i64: 0, 1>"):
                self.assertIn(attribute, text)
            self.assertEqual(text.count("weft.pipeline_hint ="), 1)

    @unittest.skipUnless(TOOL.is_file() and PIPELINE_TOOL.is_file(), "build GraphIR and pipeline tools")
    def test_loop_pipeline_hint_reaches_backend(self):
        graph = self.compile('''
            @kernel_global(shm_max_budget=2048)
            def test(A: fr.global_mem((16, 64), fr.f16),
                     B: fr.global_mem((64, 16), fr.f16)):
                initial = fr.zeros((16, 16), fr.f32)
                with fr.affine_for(0, 64, step=16, iter_args=(initial,),
                                   attrs={"weft.pipeline_hint": 2}) as loop:
                    a = fr.load(A, starts=(0, loop.iv), shape=(16, 16))
                    b = fr.load(B, starts=(loop.iv, 0), shape=(16, 16))
                    fr.yield_(fr.gemm(a, b, loop.iter_args[0]))
        ''')
        block = subprocess.run([str(TOOL), "--lower-weft-graph", "--verify-each"],
                               input=graph.text, text=True, capture_output=True, timeout=60)
        self.assertEqual(block.returncode, 0, block.stderr)
        result = subprocess.run([str(PIPELINE_TOOL),
                                 "--weft-promote-gm-to-shm-async",
                                 "--weft-multiversion-buffer",
                                 "--weft-auto-pipeline", "--verify-each"],
                                input=block.stdout, text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("pipeline.scheduled", result.stdout)
        self.assertIn("pipeline.slots = 2 : i64", result.stdout)
        self.assertEqual(result.stdout.count("weft.alloc_buffer"), 4)
        self.assertNotIn("weft.pipeline_hint", result.stdout)
        # Four 16x16xf16 slots fit exactly; one byte less must retain the
        # serial loop. The budget survives GraphIR-to-BlockIR lowering.
        self.assertIn("weft.shm_max_budget = 2048 : i64", block.stdout)
        limited = subprocess.run(
            [str(PIPELINE_TOOL), "--weft-promote-gm-to-shm-async",
             "--weft-multiversion-buffer", "--weft-auto-pipeline", "--verify-each"],
            input=block.stdout.replace("weft.shm_max_budget = 2048", "weft.shm_max_budget = 2047"),
            text=True, capture_output=True, timeout=60)
        self.assertEqual(limited.returncode, 0, limited.stderr)
        self.assertIn("post-pipeline total shared storage exceeds", limited.stderr)
        self.assertNotIn("pipeline.scheduled", limited.stdout)
        self.assertNotIn("pipeline.buffer_versioned", limited.stdout)
        self.assertEqual(limited.stdout.count("weft.alloc_buffer"), 2)

    def test_finite_score_contract(self):
        for value in ('', 'finite_scores=False', 'finite_scores=True'):
            graph = self.compile(f"""
                @kernel_global({value})
                def test():
                    pass
            """)
            self.assertEqual('weft.finite_scores' in graph.text, value == 'finite_scores=True')
        with self.assertRaisesRegex(fr.CompileError, "finite_scores must be a boolean"):
            self.compile("""
                @kernel_global(finite_scores=1)
                def test():
                    pass
            """)

    def test_kernel_shared_memory_budget(self):
        for value in (None, 0, 16384, 2**63 - 1):
            with self.subTest(value=value):
                graph = self.compile(f"""
                    @kernel_global(shm_max_budget={value})
                    def test():
                        pass
                """)
                if value is None:
                    self.assertNotIn("weft.shm_max_budget", graph.text)
                else:
                    self.assertIn(f"weft.shm_max_budget = {value} : i64", graph.text)
        for value in (-1, True, 1.5, "16384", 2**63):
            with self.subTest(value=value), self.assertRaisesRegex(
                    fr.CompileError, "shm_max_budget must be a nonnegative i64"):
                self.compile(f"""
                    @kernel_global(shm_max_budget={value!r})
                    def test():
                        pass
                """)

    def test_loop_unit_hint_and_no_implicit_hint(self):
        for attrs, expected in (("None", None), ("{}", None),
                                ('{"weft.pipeline_hint": None}', "weft.pipeline_hint}"),
                                ('{"weft.pipeline_hint": 1}', "weft.pipeline_hint = 1 : i64")):
            with self.subTest(attrs=attrs):
                text = self.compile(f'''
                    @kernel_global()
                    def test(N: fr.index):
                        with fr.affine_for(0, N, attrs={attrs}) as loop:
                            pass
                ''').text
                if expected is None:
                    self.assertNotIn("weft.pipeline_hint", text)
                else:
                    self.assertIn(expected, text)

    def test_invalid_loop_attributes(self):
        cases = [
            ('{"weft.pipeline_hint": N}', "positive i64"),
            ('{"weft.pipeline_hint": True}', "positive i64"),
            ('{"weft.pipeline_hint": 0}', "positive i64"),
            ('{"weft.pipeline_hint": -1}', "positive i64"),
            ('{"weft.pipeline_hint": 9223372036854775808}', "positive i64"),
            ('{"weft.buffer_slots": None}', "positive i64"),
            ('{"weft.pipeline_hint": 2, "weft.pipeline_hint": 3}', "duplicate"),
            ('{1: 2}', "names must be strings"),
            ('{"pipeline_hint": 2}', "dialect-qualified"),
            ('{"weft.bad} return": 2}', "dialect-qualified"),
            ('{"weft.test": N}', "compile-time"),
            ('{"weft.test": [N]}', "compile-time"),
            ('{"weft.test": 9223372036854775808}', "compile-time"),
            ('{**{}}', "dictionary expansion"),
            ('[]', "compile-time dictionary"),
        ]
        for attrs, message in cases:
            with self.subTest(attrs=attrs):
                kernel = self.kernel(f'''
                    @kernel_global()
                    def test(N: fr.index):
                        with fr.affine_for(0, N, attrs={attrs}) as loop:
                            pass
                ''')
                with self.assertRaisesRegex(fr.CompileError, message):
                    fr.compile(kernel, verify=False)

    def test_mask_uses_global_indices_and_scf_if(self):
        text = self.compile("""
            @kernel_global()
            def test(N: fr.index):
                bias = fr.mask(starts=(8, 16), sizes=(4, 8), dtype=fr.f32,
                    body=lambda qi, kj: fr.if_value(
                        (qi < kj) | fr.uge(kj, N), float("-inf"), 0.0))
        """).text
        self.assertIn("arith.cmpi slt", text)
        self.assertIn("arith.cmpi uge", text)
        self.assertIn("weftgraph.mask_yield", text)

    def test_explicit_shared_storage(self):
        text = self.compile("""
            @kernel_global()
            def test():
                b = fr.alloc_buffer(fr.shm[(4, 8), fr.f32], alignment=32)
                x = fr.full((4, 8), 1.0, fr.f32)
                fr.store(b, x, starts=(0, 0))
                y = fr.load(b, starts=(0, 0), shape=(4, 8))
        """).text
        self.assertIn("alignment = 32 : i64", text)
        self.assertIn("memref<4x8xf32, 3>", text)

    def test_closure_and_compile_time_if(self):
        path, ns = self.source("""
            def factory():
                M = 4
                @kernel_global()
                def test():
                    if M == 4:
                        x = fr.zeros((M, 8), fr.f32)
                    else:
                        unsupported_helper()
                    y = fr.add(x, 1.0)
                return test
            test = factory()
        """)
        self.assertIn("tensor<4x8xf32>", fr.compile(ns["test"], verify=TOOL.is_file()).text)

    def test_negative_frontend_cases(self):
        cases = [
            ("with fr.affine_for(fr.maximum(), N) as loop:\n    pass", "requires at least one bound"),
            ("with fr.affine_for(fr.minimum(0, N), N) as loop:\n    pass", "only as an affine upper bound"),
            ("with fr.affine_for(0, fr.maximum(0, N)) as loop:\n    pass", "only as an affine lower bound"),
            ("for i in fr.PipelinedFor(0, N):\n    with fr.affine_for(fr.maximum(0, i * N), N) as loop:\n        pass", "not affine"),
            ("x = fr.add(fr.zeros((4, 8), fr.f32), fr.zeros((3, 1), fr.f32))", "broadcast"),
            ("x = fr.add(fr.zeros((4, 8), fr.f32), fr.constant(1.0, fr.f16))", "element types"),
            ("x: fr.tile[(4, 7), fr.f32] = fr.zeros((4, 8), fr.f32)", "annotation expects"),
            ("x = fr.zeros((N, 8), fr.f32)", "positive static"),
            ("x = fr.gemm(fr.zeros((4, 8), fr.f16), fr.zeros((7, 8), fr.f16), fr.zeros((4, 8), fr.f32))", "contracting"),
            ("x = fr.gemm(fr.zeros((4, 8), fr.f16), fr.zeros((8, 8), fr.f16), fr.zeros((5, 8), fr.f32))", "accumulator"),
            ("x = fr.gemm(fr.zeros((4, 8), fr.f32), fr.zeros((8, 8), fr.f32), fr.zeros((4, 8), fr.f16))", "accumulation"),
            ("x = fr.online_softmax(fr.zeros((4, 8), fr.f32), fr.zeros((4, 2), fr.f32), fr.zeros((4, 1), fr.f32), fr.zeros((4, 8), fr.f32))", "sum/max"),
            ("x = fr.cast(A, fr.f16)", "floating-point scalar or tile"),
            ("x = fr.add(A, 1.0)", "buffer arithmetic"),
            ("x = fr.load(A, starts=(0,), shape=(4, 8))", "one start"),
            ("x = fr.load(A, starts=(0, 0), shape=(4, 8), other=0.0)", "unmasked load"),
            ("m = fr.mem_mask(starts=(0, 0), limits=(N, 8), shape=(4, 8))\nx = fr.load(A, starts=(0, 0), shape=(4, 8), mask=m)", "requires other"),
            ("m = fr.mem_mask(starts=(0, 0), limits=(N, 8), shape=(4, 7))\nx = fr.load(A, starts=(0, 0), shape=(4, 8), mask=m, other=0.0)", "mask shape"),
            ("fr.store(A, fr.zeros((4, 8), fr.f16), starts=(0, 0))", "element types"),
            ("x = fr.alloc_buffer(fr.shm[(4, 8), fr.f32], alignment=3)", "alignment"),
            ("x = fr.alloc_buffer(fr.global_mem((4, 8), fr.f32))", "static identity-layout"),
            ("x = fr.reduce(fr.zeros((4, 8), fr.f32), axis=2, kind='max')", "reduce requires"),
            ("x = fr.cast(fr.zeros((4, 8), fr.f32), fr.shm[(4, 8), fr.f16])", "dtype, not a storage"),
            ("x = fr.if_value(N, 1.0, 0.0)", "expected i1"),
            ("x = fr.if_value(N > 0, fr.zeros((4, 8), fr.f32), fr.zeros((4, 7), fr.f32))", "expected tensor"),
            ("x = fr.mask(starts=(0, 0), sizes=(4, 8), dtype=fr.f32, body=lambda i, j: fr.load(A, starts=(i,j), shape=(4,8)))", "memory-effect-free"),
            ("x = fr.mask(starts=(0, 0), sizes=(4, 8), dtype=fr.f32, body=lambda i: 0.0)", "exactly two"),
            ("if N > 0:\n    x = fr.zeros((4, 8), fr.f32)", "runtime 'if'"),
            ("x = (N > 0) and (N < 8)", "runtime and/or"),
            ("for i in range(3):\n    pass", "unknown or out-of-scope name 'range'"),
            ("x = N / 2", "use //"),
            ("x = fr.cdiv(N, 0)", "positive constant divisor"),
            ("fr.yield_()", "only valid inside"),
            ("return fr.zeros((4, 8), fr.f32)", "return without a value"),
            ("x = fr.add(unknown_name, 1.0)", "unknown or out-of-scope"),
            ("x = fr.zeros((4, 8), fr.f32, unexpected=True)", "unexpected keyword"),
        ]
        for body, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic, body=body):
                source = ("@kernel_global()\ndef test(A: fr.global_mem((4, 8), fr.f32), N: fr.index):\n"
                          + textwrap.indent(body, "    ") + "\n")
                with self.assertRaisesRegex(fr.CompileError, diagnostic):
                    fr.compile(self.kernel(source), verify=False)

    def test_negative_loop_cases(self):
        cases = [
            ("for i in fr.PipelinedFor(0, N):\n    with fr.affine_for(0, i * N) as loop:\n        pass", "not affine"),
            ("with fr.affine_for(0, N, step=0) as loop:\n    pass", "positive i64"),
            ("with fr.affine_for(0, N, iter_args=(init,)) as loop:\n    pass", "final fr.yield_"),
            ("with fr.affine_for(0, N, iter_args=(init,)) as loop:\n    fr.yield_(fr.zeros((2, 4), fr.f32))", "yield count and types"),
            ("with fr.affine_for(0, N) as loop:\n    x = loop.results", "available after"),
            ("with fr.affine_for(0, N) as loop:\n    x = loop.iv\ny = x", "out-of-scope"),
            ("with fr.affine_for(0, N) as loop:\n    pass\ny = loop.iv", "only inside"),
            ("with fr.affine_for(0, N) as loop:\n    fr.yield_()\n    x = N + 1", "after region terminator"),
        ]
        for body, diagnostic in cases:
            with self.subTest(body=body):
                source = ("@kernel_global()\ndef test(N: fr.index):\n"
                          "    init = fr.zeros((2, 3), fr.f32)\n"
                          + textwrap.indent(body, "    ") + "\n")
                with self.assertRaisesRegex(fr.CompileError, diagnostic):
                    fr.compile(self.kernel(source), verify=False)

    def test_shape_binding_errors_and_type_constructors(self):
        kernel = self.kernel("""
            N = fr.dim("N")
            @kernel_global(grid=(fr.cdiv(N, 4), 1, 1))
            def test(A: fr.global_mem((N, 8), fr.f32)):
                pass
        """)
        with self.assertRaisesRegex(fr.CompileError, "same-named fr.index"):
            fr.compile(kernel, verify=False)
        for shape in ((0, 8), (fr.dim("N"), 8), (8,), (4, 8, 16)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                fr.tile[shape, fr.f32]
        with self.assertRaises(ValueError):
            fr.global_mem((4, 8), fr.f32, strides=(1,))
        with self.assertRaises(ValueError):
            fr.dim("invalid name")
        with self.assertRaises(TypeError):
            bool(fr.dim("N"))
        with self.assertRaises(ValueError):
            fr.cdiv(fr.dim("N"), 0)

    def test_unsupported_stage_and_missing_verifier(self):
        kernel = self.kernel("@kernel_global()\ndef test():\n    pass\n")
        with self.assertRaisesRegex(ValueError, "only stage='graph_ir'"):
            fr.compile(kernel, stage="block_ir")
        with self.assertRaisesRegex(fr.GraphVerificationError, "cannot run"):
            fr.compile(kernel, tool="/nonexistent/weft-graph-opt")
        with self.assertRaisesRegex(RuntimeError, "only valid inside"):
            fr.zeros((4, 8), fr.f32)

    @unittest.skipUnless(TOOL.is_file(), "build WeftGraphOpt for CLI integration")
    def test_cli_outputs(self):
        source, _ = self.source("""
            N = fr.dim("N")
            @kernel_global(grid=(fr.cdiv(N, 4), 1, 1), block=(32, 1, 1))
            def test(N: fr.index):
                pass
        """)
        output = Path(self.directory.name) / "output.mlir"
        ast_path = Path(self.directory.name) / "output.ast.txt"
        launch = Path(self.directory.name) / "launch.json"
        result = subprocess.run(
            [sys.executable, "-m", "weft.language", str(source), "--kernel", "test",
             "-o", str(output), "--dump-ast", str(ast_path),
             "--dim", "N=9", "--launch-config", str(launch)],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("func.func @test", output.read_text())
        self.assertIn("FunctionDef(", ast_path.read_text())
        self.assertIn('"gridDims"', launch.read_text())


if __name__ == "__main__":
    unittest.main()
