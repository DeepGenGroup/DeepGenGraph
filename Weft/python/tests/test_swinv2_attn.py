"""TRITON_INTERPRET=1 PYTHONPATH=Weft/python python -m unittest discover -s Weft/python/tests -p test_swinv2_attn.py"""
import os
from contextlib import contextmanager, redirect_stderr, redirect_stdout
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
        for graph in (fwd, bwd):
            self.assertIn("weft.block_warps = array<i64: 4, 1>", graph)
            self.assertIn("thread_num = 256 : i32", graph)
        self.assertEqual(fwd.count("weftgraph.online_softmax "), 4)
        self.assertIn("tensor<64x16xf32>", fwd)
        self.assertNotIn("weftgraph.exp2 ", fwd)
        self.assertEqual(bwd.count("weftgraph.gemm "), 10)
        self.assertEqual(bwd.count("weftgraph.exp2 "), 2)
        self.assertEqual(bwd.count("tensor<64x16xf16>, tensor<16x80xf16>"), 2)
        self.assertNotIn("%OT:", bwd)
        for name in ("DQ", "DK", "DV", "DS", "DR"):
            self.assertIn(f"%{name}:", bwd)

    def test_fused_chunk_tail(self):
        with patch.object(swin, "_launch", wraps=swin._launch) as launch:
            swin._check(33, 12, 3, "cpu", drop_p=0.25)
        self.assertEqual([call.args[0] for call in launch.call_args_list], list(swin.KERNELS))

    def test_v1_binary_dispatch(self):
        self.addCleanup(swin._compiled.cache_clear)
        self.addCleanup(swin._is_v1.cache_clear)
        calls = []

        def check_abi(binary, *args):
            meta = binary.metadata
            values = dict(zip((arg.name for arg in meta.arguments), args, strict=True))
            dims = {name: values[name] for name in meta.symbols}
            calls.append((meta.name, meta.launch_config(**dims)["gridDims"]))
            if meta.name == "swinv2_fused_bwd":
                self.assertEqual(values["DR"].shape, (3, 2, 72, 72))
                self.assertEqual(values["DK"].shape, (33, 2, 72, 64))
                self.assertEqual(values["OT"].shape, (33, 2, 64, 72))

        with TemporaryDirectory() as tmp, patch("weft.CompiledKernel.__call__", check_abi):
            paths = [Path(tmp) / "fwd.hsaco", Path(tmp) / "bwd.hsaco"]
            for path, phase in zip(paths, ("fwd", "bwd")):
                path.write_bytes(f"swinv2_fused_{phase}\0".encode())
            x = torch.randn(33, 72, 3, 2, 64, dtype=torch.float16, requires_grad=True)
            out = swin.swinv2_fused_qkv_attention(x, torch.ones(2), torch.zeros(2, 72, 72),
                                                 hsaco_paths=paths)
            torch.autograd.grad(out, x, torch.ones_like(out))
        self.assertEqual(calls, [("swinv2_fused_fwd", [2, 2, 33]), ("swinv2_fused_bwd", [2, 2, 3])])

    def test_zero_norm_tail_and_periodic_mask(self):
        # Chunk boundaries at 16 and 32 are not multiples of nW=3.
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
        with (patch("weft.runtime.Launcher", object),
              patch.object(torch, "randn", return_value=tensor),
              patch.object(torch, "linspace"),
              patch.object(torch.cuda, "device") as device,
              patch.object(swin, "_validate", return_value="ok"),
              patch.object(swin, "_benchmark", return_value=times),
              redirect_stdout(StringIO())):
            self.assertEqual(swin._check(4, 12, 0, "cuda:1", repeat=3), times)
        device.assert_called_once_with(tensor.device)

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
            result = swin._kernel_medians([(kernel, (1,)), (kernel, (3,)), (kernel, (4,))], "cuda:0", 2, 3)
        self.assertEqual(result, (1, 7, 8))
        self.assertEqual(calls, [1, 3, 4] * 5)
        self.assertEqual(kernel.launch.call_count, 3)
        stream.synchronize.assert_called_once()

    def test_run_hsaco_dispatch(self):
        # Keep the actual Weft loader and ABI metadata. Substitute CPU tile
        # execution only at launch so the test needs neither HIP nor weftc.
        self.addCleanup(swin._compiled.cache_clear)
        calls = []
        kernels = {k.__name__: k for k in (*swin.KERNELS, *swin.LEGACY_KERNELS)}
        check = swin._check

        def simulate_launch(binary, *args):
            calls.append((binary.metadata.name, str(binary.hsaco)))
            swin._launch(kernels[binary.metadata.name], *args)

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
            fused, legacy = paths[:2], paths[2:]
            with redirect_stdout(StringIO()) as output:
                swin.run(["--stage", "run", "--device", "1", "--hsaco", *fused,
                          "--warmup", "1", "--repeat", "2"])
            self.assertEqual(calls, list(zip(kernels, fused)) * 6 * (1 + 1 + 2))
            rows = [line for line in output.getvalue().splitlines() if "median |" in line]
            self.assertEqual([line.split()[0] for line in rows], ["fwd", "bwd", "total"] * 6)
            for line in rows:
                for field in ("weft_ms=", "baseline_ms=", "speedup="):
                    self.assertIn(field, line)
            calls.clear()
            with redirect_stdout(StringIO()):
                swin.run(["--stage", "run", "--device", "1", "--hsaco", *legacy, "--repeat", "0"])
            self.assertEqual(calls, [(k.__name__, path) for k, path in zip(swin.LEGACY_KERNELS, legacy)] * 6)
            # Cross the old 32-window launch boundary for both binary formats.
            for binaries, entries in ((fused, swin.KERNELS), (legacy, swin.LEGACY_KERNELS)):
                calls.clear()
                with self.subTest(binaries=len(binaries)), redirect_stdout(StringIO()):
                    check(33, 12, 3, "cpu", drop_p=0.25, hsaco_paths=binaries)
                    self.assertEqual(calls, [(k.__name__, path) for k, path in zip(entries, binaries)])
            with patch.object(swin, "_check") as check_named, redirect_stdout(StringIO()):
                swin.run(["--stage", "run", "--fwd-hsaco", fused[0], "--bwd-hsaco", fused[1]])
                self.assertEqual(check_named.call_args.kwargs["hsaco_paths"], tuple(fused))
                check_named.reset_mock()
                paths = legacy
                swin.run(["--stage", "run", "--bwd-kv-hsaco", paths[2],
                          "--fwd-hsaco", paths[0], "--bwd-q-hsaco", paths[1], "--full"])
                self.assertEqual(check_named.call_args_list[0].args[:2], (900, 12))
                self.assertEqual(check_named.call_args_list[2].args[:2], (225, 24))
                for call in check_named.call_args_list:
                    self.assertEqual(call.kwargs["hsaco_paths"], tuple(paths))
                    self.assertEqual((call.kwargs["warmup"], call.kwargs["repeat"]), (10, 50))

    def test_invalid_hsaco_options(self):
        for argv, message in (
            (["--repeat", "-1"], "nonnegative"),
            (["--warmup", "-1"], "nonnegative"),
            (["--stage", "run"], "requires --hsaco"),
            (["--stage", "run", "--fwd-hsaco", "a"], "requires --hsaco"),
            (["--stage", "run", "--hsaco", "a", "b", "c", "--fwd-hsaco", "d"], "use either"),
            (["--stage", "check", "--hsaco", "a", "b", "c"], "require --stage run"),
            (["--stage", "run", "--hsacopath", __file__, __file__, __file__ + ".missing"], "swinv2_bwd_kv"),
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
                actual = swin.swinv2_fused_qkv_attention(*inputs, mask)
                expected = triton_attn(*inputs, mask)
                torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
                grads = torch.autograd.grad(actual, inputs, grad)
                refs = torch.autograd.grad(expected, inputs, grad)
                for got, ref in zip(grads, refs):
                    torch.testing.assert_close(got, ref, atol=2e-3, rtol=1e-3)
