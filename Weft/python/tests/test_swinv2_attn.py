"""TRITON_INTERPRET=1 PYTHONPATH=Weft/python python -m unittest discover -s Weft/python/tests -p test_swinv2_attn.py

Set WEFT_TEST_GFX936=1 to also compile both kernels with weftc, without a GPU.
"""
import json
import os
import re
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from contextvars import Context
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from examples import swinv2_attn as swin


@unittest.skipIf(torch is None, "requires PyTorch")
class SwinV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(min(4, threads))
        cls.addClassCleanup(torch.set_num_threads, threads)

    def setUp(self):
        state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, state)

    def test_default_pipeline(self):
        expected = Path(swin.__file__).with_name("mha.causal.pipeline.json")
        self.assertTrue(expected.is_file())
        for kernel in swin.KERNELS:
            self.assertEqual(kernel.options["pipeline"], expected)

    def test_fused_graph(self):
        fwd, bwd = (swin.wl.compile(k, verify=False).text for k in swin.KERNELS)
        blocks = [(m, n) for m in (64, 16) for n in (64, 16)]
        scores = [(m, n, 64) for m, n in blocks]
        pv = [(m, 64, n) for m, n in blocks]
        transposed = [(64, n, m) for m, n in blocks]
        for graph, expected in ((fwd, scores + pv), (bwd, scores * 2 + pv + transposed * 2)):
            self.assertIn("weft.block_warps = array<i64: 4, 1>", graph)
            self.assertIn("thread_num = 256", graph)
            operands = re.findall(r"weftgraph.gemm .*?tensor<(\d+)x(\d+)xf16>, tensor<(\d+)x(\d+)xf16>", graph)
            self.assertEqual(len(operands), graph.count("weftgraph.gemm "))
            self.assertCountEqual([(int(m), int(n), int(k)) for m, k, _, n in operands], expected)
            self.assertNotIn("weftgraph.online_softmax ", graph)
            self.assertEqual(graph.count("weftgraph.exp2 "), 4)
            self.assertEqual(graph.count("weftgraph.mask("), 4)
            self.assertEqual(graph.count("weft.philox_rand4x "), 4)
            self.assertNotIn("arith.mului_extended", graph)
            self.assertIn("%LSE:", graph)
            self.assertNotIn("%T:", graph)
            self.assertNotIn("x80xf", graph)
            for m in (64, 16):
                for n in (64, 16):
                    self.assertIn(f"tensor<{m}x{n}xf32>", graph)
        self.assertEqual(fwd.count("weftgraph.rsqrt "), 4)
        self.assertEqual(fwd.count("weftgraph.log2 "), 2)
        self.assertEqual(swin._num_chunks(900, 12), 64)
        self.assertEqual(swin._num_chunks(225, 24), 32)
        self.assertEqual(swin._num_chunks(4, 12), 4)
        self.assertNotIn("%OT:", bwd)
        for name in ("DQ", "DK", "DV", "DS", "DR"):
            self.assertIn(f"%{name}:", bwd)

    def test_constexpr_specialization_prunes_mask_and_dropout(self):
        for kernel in swin.KERNELS:
            ids = set()
            for has_mask, use_dropout in swin.SPECIALIZATIONS:
                specialized = swin._specialize(kernel, has_mask, use_dropout)
                meta = specialized.metadata
                self.assertEqual(meta.constexpr_map, {"HAS_MASK": has_mask, "USE_DROPOUT": use_dropout})
                self.assertNotIn("HAS_MASK", [arg.name for arg in meta.arguments])
                self.assertNotIn("USE_DROPOUT", [arg.name for arg in meta.arguments])
                ids.add(meta.specialization_id)
                graph = swin.wl.compile(specialized, verify=False).text
                if has_mask:
                    self.assertIn("weftgraph.load %A[", graph)
                else:
                    self.assertNotIn("weftgraph.load %A[", graph)
                if use_dropout:
                    self.assertIn("memref.load %SeedPtr[", graph)
                    self.assertEqual(graph.count("weftgraph.mask("), 4)
                    self.assertEqual(graph.count("weft.philox_rand4x "), 4)
                else:
                    self.assertNotIn("memref.load %SeedPtr[", graph)
                    self.assertEqual(graph.count("weftgraph.mask("), 0)
                    self.assertEqual(graph.count("weft.philox_rand4x "), 0)
            self.assertEqual(len(ids), 4)

    @unittest.skipUnless(os.getenv("WEFT_TEST_GFX936") == "1", "requires weftc")
    def test_offline_gfx936(self):
        with TemporaryDirectory() as tmp:
            for kernel in swin.KERNELS:
                with self.subTest(kernel=kernel.__name__):
                    path = Path(kernel(stage="compile", output_dir=tmp, gpu_arch="gfx936"))
                    build = json.loads(path.with_name("build.json").read_text())
                    self.assertEqual(build["target"]["GPU_ARCH"], "gfx936")
                    ir = path.read_text()
                    self.assertIn(f"amdgpu_kernel void @{kernel.__name__}", ir)
                    group = re.search(r"!reqd_work_group_size !(\d+)", ir)
                    self.assertIsNotNone(group)
                    self.assertIn(f"!{group[1]} = !{{i32 256, i32 1, i32 1}}", ir)
                    self.assertIn("v_mmac_f32_16x16x16_f16", ir)
                    self.assertIn("@llvm.amdgcn.exp2.f32", ir)
                    self.assertIn("@__weft_philox_rand4x(", ir)
                    self.assertIn("noinline", ir)
                    self.assertLessEqual(ir.count("call <4 x float> @__weft_philox_rand4x("), 10)
                    if kernel is swin.KERNELS[0]:
                        self.assertIn("@llvm.amdgcn.rsq.f32", ir)
                        self.assertIn("@llvm.amdgcn.log.f32", ir)

    def test_scaled_dk(self):
        # The unscaled dZ peak is ~100000, but dK fits easily after normalization.
        for row, col in ((0, 0), (16, 71), (32, 0), (63, 71), (71, 71)):
            with self.subTest(row=row):
                x = torch.zeros(1, 72, 3, 1, 64, dtype=torch.float16)
                x[:, :, 0, :, 0] = 4
                x[:, :, 1, :, 1] = -4
                x[:, col, 1, :, 1] = 4
                x[:, col, 2, :, 0] = 10
                bias = torch.zeros(1, 72, 72)
                bias[:, :, col] = 4.25
                grad = torch.zeros(1, 72, 64, dtype=torch.float16)
                grad[:, row, 0] = 40000
                args = (x.requires_grad_(), torch.ones(1, 1, 1), bias.requires_grad_())
                out = swin.swinv2_fused_qkv_attention(*args)
                ref = swin._baseline(*args, None, 0.)
                dx, db = torch.autograd.grad(out, (x, bias), grad)
                expected, = torch.autograd.grad(ref, x, grad)
                self.assertGreater(db.abs().max(), torch.finfo(torch.float16).max)
                self.assertTrue(dx.isfinite().all())
                torch.testing.assert_close(dx, expected, atol=0.01, rtol=0.002)

    def test_fused_chunk_tail(self):
        with patch.object(swin, "_launch", wraps=swin._launch) as launch:
            swin._check(67, 12, 3, "cpu", drop_p=0.25)
        self.assertEqual([call.args[0] for call in launch.call_args_list], list(swin.KERNELS))

    def test_fused_forward_outputs(self):
        qkv = torch.randn(2, 72, 3, 2, 64, dtype=torch.float16, requires_grad=True)
        out, lse, rq, rk = swin._forward(
            qkv, torch.ones(2, 1, 1), torch.zeros(2, 72, 72), torch.empty(0, 72, 72),
            0., torch.zeros(1, dtype=torch.int32), "", "")
        self.assertEqual(out.shape, (2, 72, 128))
        self.assertTrue(out.requires_grad)
        for stat in (lse, rq, rk):
            self.assertEqual(stat.shape, (2, 2, 72, 1))
            self.assertEqual(stat.dtype, torch.float32)
            self.assertFalse(stat.requires_grad)

    def test_zero_norm_tail_and_periodic_mask(self):
        # Reuse three masks across all 33 windows and include both tail keys.
        x = torch.zeros(33, 72, 3, 2, 64, dtype=torch.float16)
        x[:, :, 2] = torch.arange(72).view(1, 72, 1, 1)
        mask = torch.full((3, 72, 72), -100.)
        picked = torch.tensor([0, 64, 71])
        mask[torch.arange(3), :, picked] = 0.
        out = swin.swinv2_fused_qkv_attention(x, torch.ones(2), torch.zeros(2, 72, 72), mask)
        expected = picked[torch.arange(33) % 3].half().view(33, 1, 1).expand(33, 72, 128)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)

    def test_gradients_and_dropout(self):
        swin._check(4, 12, 2, "cpu", drop_p=0.25)
        swin._check(4, 24, 2, "cpu", drop_p=0.25, training=False)

    def test_gpu_check_without_module_reuse(self):
        # The deployment runtime may only expose the original Launcher API.
        tensor = Mock(is_cuda=True, device=torch.device("cuda:1"))
        times = {"weft": (1., 2., 3.), "baseline": (2., 4., 6.)}
        def capture_forward_only(*args):
            swin._CAPTURE.get().append((Mock(), (tensor,)))
            return "ok"

        with (patch("weft.runtime.Launcher", object),
              patch.object(torch, "randn", return_value=tensor),
              patch.object(torch, "linspace"),
              patch.object(torch.cuda, "device") as device,
              patch.object(swin, "_validate", side_effect=capture_forward_only),
              patch.object(swin, "_kernel_medians") as replay,
              patch.object(swin, "_benchmark", return_value=times),
              redirect_stdout(StringIO()) as output):
            self.assertEqual(swin._check(4, 12, 0, "cuda:1", repeat=3), times)
        device.assert_called_once_with(tensor.device)
        replay.assert_not_called()
        self.assertIn("kernel-only skipped", output.getvalue())

    def test_gpu_benchmark_captures_backward_in_caller_context(self):
        tensor = Mock(is_cuda=True, device=torch.device("cuda:1"))
        binaries = {kernel: Mock() for kernel in swin.KERNELS}
        captured = []

        def validate(*args):
            fwd, bwd = swin.KERNELS
            swin._launch(fwd, tensor)
            # A GPU autograd worker starts with a separate Python context.
            if torch.autograd.is_multithreading_enabled():
                Context().run(swin._launch, bwd, tensor)
            else:
                swin._launch(bwd, tensor)
            return "ok"

        def replay(calls, *args):
            captured.extend(calls)
            return (1., 2., 3.)

        def benchmark(*args):
            self.assertFalse(torch.autograd.is_multithreading_enabled())
            return {"weft": (1., 2., 3.), "baseline": (2., 4., 6.)}

        with (torch.autograd.set_multithreading_enabled(True),
              patch.object(torch, "randn", return_value=tensor),
              patch.object(torch, "linspace"),
              patch.object(torch.cuda, "device"),
              patch("weft.runtime.Launcher.reuse_modules"),
              patch.object(swin, "_compiled", side_effect=lambda k, path: binaries[k]),
              patch.object(swin, "_validate", side_effect=validate),
              patch.object(swin, "_kernel_medians", side_effect=replay),
              patch.object(swin, "_benchmark", side_effect=benchmark),
              redirect_stdout(StringIO())):
            swin._check(4, 12, 0, "cuda:1", repeat=3)
            self.assertTrue(torch.autograd.is_multithreading_enabled())
        self.assertIsNone(swin._CAPTURE.get())
        self.assertEqual(captured, [(binaries[k], (tensor,)) for k in swin.KERNELS])

    def test_event_medians(self):
        # Fwd and bwd outliers occur on different iterations. The total must
        # come from paired measurements, not from adding the phase medians.
        stream = Mock()
        grad = Mock(is_cuda=True, device="cuda:1")
        clock = 0
        calls = []
        durations = {"weft": iter([(99, 99), (1, 10), (10, 1), (2, 2)]),
                     "baseline": iter([(99, 99), (3, 6), (4, 7), (5, 8)])}

        def forward(name):
            nonlocal clock
            calls.append(name)
            fwd, bwd = next(durations[name])
            clock += fwd
            return bwd

        def backward(bwd, inputs, seed):
            nonlocal clock
            clock += bwd

        class Event:
            def record(self, current):
                assert current is stream
                self.time = clock

            def synchronize(self):
                stream.synchronize()

            def elapsed_time(self, other):
                return other.time - self.time

        def create_event(*, device, enable_timing):
            self.assertEqual(device, grad.device)
            self.assertTrue(enable_timing)
            return Event()

        with (patch.object(torch.cuda, "current_stream", return_value=stream) as current,
              patch.object(torch, "Event", side_effect=create_event),
              patch.object(torch.autograd, "grad", backward)):
            times = swin._benchmark(lambda: forward("weft"), lambda: forward("baseline"),
                                    (), grad, warmup=1, repeat=3)
        current.assert_called_once_with("cuda:1")
        self.assertEqual(times, {"weft": (2, 2, 11), "baseline": (4, 7, 11)})
        self.assertEqual(calls, ["weft", "baseline"] * 2 + ["baseline", "weft", "weft", "baseline"])
        self.assertEqual(stream.synchronize.call_count, 7)

    def test_kernel_medians_keep_bound_arguments(self):
        clock = 0
        calls = []
        stream = Mock()

        class Event:
            def record(self, current):
                self.time = clock

            def synchronize(self):
                stream.synchronize()

            def elapsed_time(self, other):
                return other.time - self.time

        @contextmanager
        def bind(duration):
            def launch():
                nonlocal clock
                clock += duration
                calls.append(duration)
            yield launch

        kernel = Mock()
        kernel.launch.side_effect = bind
        with (patch.object(torch.cuda, "current_stream", return_value=stream),
              patch.object(torch, "Event", side_effect=lambda **kwargs: Event())):
            result = swin._kernel_medians([(kernel, (1,)), (kernel, (7,))], "cuda:0", 2, 3)
        self.assertEqual(result, (1, 7, 8))
        self.assertEqual(calls, [1, 7] * 5)
        self.assertEqual(kernel.launch.call_count, 2)
        stream.synchronize.assert_called_once()

    def test_run_hsaco_dispatch(self):
        # Keep the actual Weft loader and ABI metadata. Substitute CPU tile
        # execution only at launch so the test needs neither HIP nor weftc.
        self.addCleanup(swin._compiled.cache_clear)
        calls = []
        kernels = {k.__name__: k for k in swin.KERNELS}
        self.assertEqual(list(kernels), ["swinv2_fused_fwd_v3", "swinv2_fused_bwd_v3"])
        check = swin._check

        def simulate_launch(binary, *args):
            self.assertEqual(binary.metadata.block, (256, 1, 1))
            calls.append((binary.metadata.name, str(binary.hsaco)))
            cmap = binary.metadata.constexpr_map
            swin._launch(kernels[binary.metadata.name], *args,
                         has_mask=cmap.get("HAS_MASK"), use_dropout=cmap.get("USE_DROPOUT"))

        def check_on_cpu(batch, heads, windows, device, **kwargs):
            self.assertEqual(device, "cuda:1")
            check(batch, heads, windows, "cpu", **kwargs)

        with (TemporaryDirectory() as tmp,
              patch("weft.runtime.require_hip"),
              patch.object(torch.cuda, "device_count", return_value=2),
              patch.object(swin, "compile_kernel", side_effect=AssertionError("unexpected compile")),
              patch("weft.CompiledKernel.__call__", simulate_launch),
              patch.object(swin, "_check", check_on_cpu)):
            paths = [str(Path(tmp).resolve() / f"{name}.hsaco") for name in kernels]
            for path in paths:
                Path(path).write_bytes(b"test")
            with redirect_stdout(StringIO()) as output:
                swin.run(["--stage", "run", "--device", "1", "--hsaco", *paths,
                          "--warmup", "1", "--repeat", "2"])
            self.assertEqual(calls, list(zip(kernels, paths)) * 6 * (1 + 1 + 2))
            rows = [line for line in output.getvalue().splitlines() if "median |" in line]
            self.assertEqual([line.split()[0] for line in rows], ["fwd", "bwd", "total"] * 6)
            for line in rows:
                for field in ("weft_ms=", "baseline_ms=", "speedup="):
                    self.assertIn(field, line)
            calls.clear()
            with redirect_stdout(StringIO()):
                check(33, 12, 3, "cpu", drop_p=0.25, hsaco_paths=paths)
            self.assertEqual(calls, list(zip(kernels, paths)))
            with patch.object(swin, "_check") as check_named, redirect_stdout(StringIO()):
                swin.run(["--stage", "run", "--fwd-hsaco", paths[0], "--bwd-hsaco", paths[1], "--full"])
                self.assertEqual(check_named.call_args_list[0].args[:2], (900, 12))
                self.assertEqual(check_named.call_args_list[2].args[:2], (225, 24))
                for call in check_named.call_args_list:
                    self.assertEqual(call.kwargs["hsaco_paths"], tuple(paths))
                    self.assertEqual((call.kwargs["warmup"], call.kwargs["repeat"]), (10, 50))

    def test_run_hsaco_dir_dispatches_by_constexpr_metadata(self):
        self.addCleanup(swin._compiled.cache_clear)
        self.addCleanup(swin._discover_hsaco_variants.cache_clear)
        kernels = {k.__name__: k for k in swin.KERNELS}
        dispatched = []
        check = swin._check

        def simulate_launch(binary, *args):
            cmap = binary.metadata.constexpr_map
            dispatched.append((binary.metadata.name, cmap["HAS_MASK"], cmap["USE_DROPOUT"], str(binary.hsaco)))
            swin._launch(kernels[binary.metadata.name], *args,
                         has_mask=cmap["HAS_MASK"], use_dropout=cmap["USE_DROPOUT"])

        def check_on_cpu(batch, heads, windows, device, **kwargs):
            check(batch, heads, windows, "cpu", **kwargs)

        with (TemporaryDirectory() as tmp,
              patch("weft.runtime.require_hip"),
              patch.object(torch.cuda, "device_count", return_value=1),
              patch.object(swin, "compile_kernel", side_effect=AssertionError("unexpected compile")),
              patch("weft.CompiledKernel.__call__", simulate_launch),
              patch.object(swin, "_check", check_on_cpu)):
            expected_paths = {}
            for kernel in swin.KERNELS:
                for has_mask, use_dropout in swin.SPECIALIZATIONS:
                    spec = swin._specialize(kernel, has_mask, use_dropout)
                    sub = Path(tmp) / f"{kernel.__name__}-{spec.metadata.variant_suffix}"
                    sub.mkdir()
                    spec.metadata.write(sub / "metadata.json")
                    binary = sub / "kernel.hsaco"
                    binary.write_bytes(b"test")
                    expected_paths[(kernel.__name__, has_mask, use_dropout)] = str(binary.resolve())
            with redirect_stdout(StringIO()):
                swin.run(["--stage", "run", "--hsaco-dir", tmp, "--repeat", "0"])
            # 6 check cases: (F,F), (T,F), (F,F), (T,F), (T,T), (T,F) for fwd+bwd each
            expected_specs = [(False, False), (True, False), (False, False),
                              (True, False), (True, True), (True, False)]
            expected = []
            for hm, ud in expected_specs:
                for name in ("swinv2_fused_fwd_v3", "swinv2_fused_bwd_v3"):
                    expected.append((name, hm, ud, expected_paths[(name, hm, ud)]))
            self.assertEqual(dispatched, expected)

    def test_invalid_hsaco_options(self):
        with self.assertRaisesRegex(ValueError, "requires FWD BWD"):
            swin._hsaco_paths(["a", "b", "c"])
        for argv, message in (
            (["--repeat", "-1"], "nonnegative"),
            (["--warmup", "-1"], "nonnegative"),
            (["--stage", "run"], "requires --hsaco"),
            (["--stage", "run", "--fwd-hsaco", "a"], "requires --hsaco"),
            (["--stage", "run", "--hsaco", "a", "b", "--fwd-hsaco", "d"], "use either"),
            (["--stage", "run", "--hsaco", "a", "b", "c"], "unrecognized arguments"),
            (["--stage", "check", "--hsaco", "a", "b"], "require --stage run"),
            (["--stage", "run", "--hsacopath", __file__, __file__ + ".missing"], "swinv2_fused_bwd_v3"),
        ):
            with self.subTest(argv=argv), redirect_stderr(StringIO()) as err:
                with self.assertRaises(SystemExit) as raised:
                    swin.run(argv)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, err.getvalue())

    def test_fullgraph(self):
        x = torch.randn(2, 72, 3, 2, 64, dtype=torch.float16, requires_grad=True)
        scale = torch.ones(2, 1, 1, requires_grad=True)
        bias = torch.randn(2, 72, 72, requires_grad=True)

        def evaluate(fn):
            torch.manual_seed(121)
            out = fn(x, scale, bias, drop_p=0.25)
            return (out, *torch.autograd.grad(out.sum(), (x, scale, bias)))

        fn = swin.swinv2_fused_qkv_attention
        compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
        torch.testing.assert_close(evaluate(compiled), evaluate(fn), atol=0., rtol=0.)

    @unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1", "set TRITON_INTERPRET=1 for CPU Triton")
    def test_original_triton(self):
        from examples.triton_swinv2_attn import swinv2_fused_qkv_attention as triton_attn

        for batch, heads, masked in ((2, 12, False), (4, 24, True)):
            with self.subTest(heads=heads, masked=masked):
                torch.manual_seed(42)
                x = torch.randn(batch, 72, 3, heads, 64, dtype=torch.float16, requires_grad=True)
                scale = torch.linspace(1., 10., heads).view(heads, 1, 1).requires_grad_()
                bias = torch.randn(heads, 72, 72, requires_grad=True)
                mask = (torch.rand(2, 72, 72) < 0.25).float() * -100. if masked else None
                grad = torch.randn(batch, 72, heads * 64, dtype=torch.float16)
                inputs = (x, scale, bias)
                actual = swin.swinv2_fused_qkv_attention(*inputs, mask, 0.)
                expected = triton_attn(*inputs, mask, 0.)
                torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
                grads = torch.autograd.grad(actual, inputs, grad)
                refs = torch.autograd.grad(expected, inputs, grad)
                for got, ref in zip(grads, refs):
                    torch.testing.assert_close(got, ref, atol=2e-3, rtol=1e-3)
