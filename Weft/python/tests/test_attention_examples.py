"""Exercise example entry points without a GPU or the FlashAttention extension."""
from contextlib import nullcontext, redirect_stdout
import io
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


class AttentionExampleTests(unittest.TestCase):
    def test_execution_modes_and_flash_attention_arguments(self):
        variants = (
            ('mha_attention_causal_dynshape.py', 32, True, -1, -1),
            ('mha_attention_causal_dynshape_tileD.py', 32, True, -1, -1),
            ('mha_attention_noncausal_dynshape.py', 32, False, -1, -1),
            ('gqa_attention_causal_dynshape.py', 8, True, -1, -1),
            ('swa_attention_causal_dynshape.py', 32, True, 511, 0),
        )
        for filename, kv_heads, causal, left, right in variants:
            for stage in ('compile-run', 'run'):
                with self.subTest(example=filename, stage=stage), tempfile.TemporaryDirectory() as directory:
                    extension = Path(directory) / 'flash_attn_2_cuda.so'
                    extension.touch()
                    example = runpy.run_path(str(EXAMPLES / filename))
                    q, k, v, out, reference = (MagicMock() for _ in range(5))
                    batch = example['B']
                    kvlen = 11
                    q.shape = (batch, 32, 129, 128)
                    k.shape = v.shape = (batch, kv_heads, kvlen, 128)
                    # Tensor arithmetic is mocked; this test checks dispatch and reporting.
                    error = MagicMock()
                    error.abs.return_value.max.return_value.item.return_value = 0.25
                    out.float.return_value = MagicMock()
                    out.float.return_value.__sub__.return_value = error
                    torch = SimpleNamespace(
                        cuda=SimpleNamespace(device_count=lambda: 1, device=lambda _: nullcontext()),
                        float16='half', manual_seed=Mock(), inference_mode=nullcontext,
                        rand=Mock(side_effect=[q, k]), rand_like=Mock(return_value=v),
                        full_like=Mock(return_value=out), allclose=Mock(return_value=True),
                    )
                    flash = SimpleNamespace(__file__=str(extension), fwd=Mock(return_value=(reference,)))
                    invoke = Mock(return_value=out)
                    invoke.benchmark.side_effect = lambda baseline, **_: (baseline(), [2., 4., 6.], [1., 2., 3.])
                    kernel = MagicMock()
                    kernel.__getitem__.return_value = invoke
                    argv = ['--stage', stage, '--q-len', '129', '--kv-len', str(kvlen),
                            '--warmup', '2', '--repeat', '3',
                            '--compiler', '/external/build/bin/weftc',
                            '--codegen', '/external/tools/GenHsaco.sh']
                    if stage == 'run':
                        argv += ['--hsaco', str(Path(directory) / 'kernel.hsaco')]
                    output = io.StringIO()
                    with patch.dict(example['run'].__globals__, Attn_p2=kernel), \
                         patch.dict(sys.modules, torch=torch, flash_attn_2_cuda=flash), \
                         patch.dict(os.environ, FA_SO_PATH=str(extension)), \
                         patch.object(sys, 'path', sys.path[:]), redirect_stdout(output):
                        result = example['run'](argv)
                    self.assertIs(result, out)
                    self.assertEqual(kernel.__getitem__.call_args.args[0]['stage'], stage)
                    self.assertEqual(kernel.__getitem__.call_args.args[0]['compiler'],
                                     '/external/build/bin/weftc')
                    self.assertEqual(kernel.__getitem__.call_args.args[0]['codegen'],
                                     '/external/tools/GenHsaco.sh')
                    if stage == 'run':
                        self.assertEqual(kernel.__getitem__.call_args.args[0]['hsacopath'], argv[-1])
                    self.assertEqual(torch.rand.call_args_list[0].args[0], (batch, 32, 129, 128))
                    self.assertEqual(torch.rand.call_args_list[1].args[0], (batch, kv_heads, kvlen, 128))
                    torch.rand_like.assert_called_once_with(k)
                    invoke.assert_called_once_with(q, k, v, out, 129, kvlen)
                    self.assertEqual(flash.fwd.call_count, 2)
                    for call in flash.fwd.call_args_list:
                        self.assertEqual(call.args[:3], (q, k, v))
                        self.assertEqual(call.args[6:10], (128 ** -0.5, causal, left, right))
                        self.assertIs(call.args[13], True)  # BHSD layout
                    self.assertEqual(invoke.benchmark.call_args.kwargs, dict(warmup=2, repeat=3))
                    self.assertIn('maxerror=0.25', output.getvalue())
                    self.assertIn('ours (ms): min=1.000000, median=2.000000, p90=2.800000, max=3.000000', output.getvalue())
                    self.assertIn('baseline (ms): min=2.000000, median=4.000000, p90=5.600000, max=6.000000', output.getvalue())
                    self.assertIn('acc=2.0', output.getvalue())


class AttentionMaskTests(unittest.TestCase):
    def test_bottom_right_masks_and_empty_rows(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch is required for numerical validation')
        from weft._attention_runner import attention_mask
        cases = (
            (5, 2, None, [[0, 0], [0, 0], [0, 0], [1, 0], [1, 1]]),
            (2, 5, None, [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]),
            (2, 5, 2, [[0, 0, 1, 1, 0], [0, 0, 0, 1, 1]]),
            (3, 3, 2, [[1, 0, 0], [1, 1, 0], [0, 1, 1]]),
        )
        for qlen, kvlen, window, expected in cases:
            with self.subTest(q_len=qlen, kv_len=kvlen, window=window):
                mask = attention_mask(qlen, kvlen, causal=True, window=window)
                torch.testing.assert_close(mask, torch.tensor(expected, dtype=torch.bool))
                q = torch.zeros(1, 1, qlen, 8)
                k = torch.zeros(1, 1, kvlen, 8)
                v = torch.ones_like(k)
                actual = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                torch.testing.assert_close(actual[0, 0, :, 0], mask.any(dim=1).float())
                self.assertTrue(torch.isfinite(actual).all())
        self.assertIsNone(attention_mask(5, 2, causal=False))


if __name__ == '__main__':
    unittest.main()
