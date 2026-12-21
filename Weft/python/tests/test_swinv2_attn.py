"""TRITON_INTERPRET=1 PYTHONPATH=Weft/python python -m unittest discover -s Weft/python/tests -p test_swinv2_attn.py"""
import os
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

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

    def test_zero_norm_tail_and_periodic_mask(self):
        # The second chunk starts at 32, which isn't a multiple of nW=3.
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

    def test_run_hsaco_dispatch(self):
        # Keep the actual Weft loader and ABI metadata. Substitute CPU tile
        # execution only at launch so the test needs neither HIP nor weftc.
        self.addCleanup(swin._compiled.cache_clear)
        calls = []
        kernels = {k.__name__: k for k in swin.KERNELS}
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
            swin.run(["--stage", "run", "--device", "1", "--hsaco", *paths])
            self.assertEqual(calls, list(zip(kernels, paths)) * 6)
            with patch.object(swin, "_check") as check_named:
                swin.run(["--stage", "run", "--bwd-kv-hsaco", paths[2],
                          "--fwd-hsaco", paths[0], "--bwd-q-hsaco", paths[1], "--full"])
                self.assertEqual(check_named.call_args_list[0].args[:2], (900, 12))
                self.assertEqual(check_named.call_args_list[2].args[:2], (225, 24))
                for call in check_named.call_args_list:
                    self.assertEqual(call.kwargs["hsaco_paths"], tuple(paths))

    def test_invalid_hsaco_options(self):
        for argv, message in (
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
