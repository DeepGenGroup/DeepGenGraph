"""Validate cache reuse and example dispatch on CPU; GPU numerics need HIP."""
from contextlib import contextmanager, nullcontext, redirect_stdout
import io
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from weft.metadata import evaluate
import weft.language as wl


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples/mha_attention_causal_kvcache.py'


class KVCacheTests(unittest.TestCase):
    def setUp(self):
        self.example = runpy.run_path(str(EXAMPLE))

    def test_capacity_strides_and_effective_length_are_independent(self):
        kernel = self.example['Attn_kvcache']
        metadata = kernel.metadata
        dimensions = dict(qLen=129, cacheCapacity=512, batch=2)
        self.assertEqual(metadata.launch_config(**dimensions)['gridDims'], [3, 32, 2])
        for qlen, tiles in ((1, 1), (64, 1), (65, 2), (128, 2)):
            launch = metadata.launch_config(**{**dimensions, 'qLen': qlen})
            self.assertEqual(launch['gridDims'], [tiles, 32, 2])
            self.assertEqual(launch['blockDims'], [256, 1, 1])
        k_type = metadata.arguments[1].type
        self.assertEqual(tuple(evaluate(x, dimensions) for x in k_type.shape), (2, 32, 128, 512))
        self.assertEqual(tuple(evaluate(x, dimensions) for x in k_type.physical_strides),
                         (32 * 512 * 128, 512 * 128, 1, 128))
        ir = wl.compile(kernel, verify=False, locations=False).text
        self.assertIn('%kvLen', ir)
        self.assertIn('%cacheCapacity', ir)
        self.assertIn('arith.subi %kvLen, %qLen', ir)
        loop = next(line for line in ir.splitlines() if 'affine.for' in line)
        self.assertIn('%kvLen', loop)
        self.assertIn('%cacheCapacity', loop)
        # Valid-length limits must survive lowering even with a larger allocation.
        masks = [line for line in ir.splitlines() if 'weftgraph.mem_mask(' in line]
        self.assertEqual(sum('%kvLen' in line for line in masks), 2)

    def test_append_preserves_history_and_rejects_overflow(self):
        import torch
        append = self.example['append_kv_cache']
        k_cache = torch.full((2, 3, 8, 4), float('nan'))
        v_cache = torch.full_like(k_cache, float('nan'))
        pointers = k_cache.data_ptr(), v_cache.data_ptr()
        history_k, history_v = [], []
        length = 0
        for size in (3, 1, 4):
            k, v = torch.rand(2, 3, size, 4), torch.rand(2, 3, size, 4)
            length = append(k_cache, v_cache, k, v, length)
            history_k.append(k)
            history_v.append(v)
            torch.testing.assert_close(k_cache[:, :, :length], torch.cat(history_k, dim=2))
            torch.testing.assert_close(v_cache[:, :, :length], torch.cat(history_v, dim=2))
            self.assertEqual((k_cache.data_ptr(), v_cache.data_ptr()), pointers)
            self.assertTrue(torch.isnan(k_cache[:, :, length:]).all())
        before = k_cache.clone()
        with self.assertRaisesRegex(ValueError, 'capacity'):
            append(k_cache, v_cache, k, v, length)
        torch.testing.assert_close(k_cache, before)
        with self.assertRaisesRegex(ValueError, 'shapes'):
            append(k_cache, v_cache, k[:1], v[:1], 0)

    def test_multistep_dispatch_and_prefill_match_full_causal_attention(self):
        import torch
        for stage, initial, chunk in (('compile-run', 3, 1), ('run', 0, 129)):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                extension = Path(directory) / 'flash_attn_2_cuda.so'
                extension.touch()
                calls, queries, keys, values = [], [], [], []

                @contextmanager
                def launch(q, k, v, o, qlen, kvlen, capacity, batch):
                    self.assertEqual((qlen, capacity, batch), (chunk, initial + 2 * chunk + 7, 2))
                    self.assertEqual(kvlen, initial + (len(calls) + 1) * chunk)
                    calls.append((k.data_ptr(), v.data_ptr(), kvlen))
                    self.assertTrue(torch.isnan(k[:, :, kvlen:]).all())
                    if not keys and initial:
                        queries.append(torch.zeros(2, 32, initial, 128, dtype=q.dtype))
                        keys.append(k[:, :, :initial].clone())
                        values.append(v[:, :, :initial].clone())
                    queries.append(q.clone())
                    keys.append(k[:, :, kvlen - qlen:kvlen].clone())
                    values.append(v[:, :, kvlen - qlen:kvlen].clone())
                    # Independent full-sequence reference validates chunk alignment.
                    expected = torch.nn.functional.scaled_dot_product_attention(
                        torch.cat(queries, 2), torch.cat(keys, 2), torch.cat(values, 2), is_causal=True)
                    yield lambda: o.copy_(expected[:, :, -qlen:])

                compiled = SimpleNamespace(launch=launch)
                compile_mock, load_mock = Mock(return_value=compiled), Mock(return_value=compiled)
                # Real CPU tensors with GPU context/allocation calls redirected.
                class CPUTorch(SimpleNamespace):
                    def __getattr__(self, name):
                        return getattr(torch, name)

                cpu_torch = CPUTorch(**{name: getattr(torch, name) for name in
                    ('float16', 'manual_seed', 'inference_mode', 'rand_like', 'full_like', 'allclose')})
                cpu_torch.manual_seed = torch.default_generator.manual_seed
                cpu_torch.cuda = SimpleNamespace(device_count=lambda: 1, device=lambda _: nullcontext())
                cpu_torch.rand = lambda *a, **kw: torch.rand(*a, **{**kw, 'device': 'cpu'})
                cpu_torch.full = lambda *a, **kw: torch.full(*a, **{**kw, 'device': 'cpu'})

                def fwd(q, k, v, *args):
                    qlen, kvlen = q.shape[2], k.shape[2]
                    mask = torch.arange(kvlen)[None, :] <= torch.arange(qlen)[:, None] + kvlen - qlen
                    return (torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask),)

                def benchmark(baseline, kernel, **kwargs):
                    kernel()
                    kernel()
                    return baseline(), [2.0], [1.0]

                argv = ['--stage', stage, '--batch', '2', '--q-len', str(chunk),
                        '--kv-len', str(initial), '--decode-steps', '2',
                        '--cache-capacity', str(initial + 2 * chunk + 7), '--repeat', '1']
                if stage == 'run':
                    argv += ['--hsaco', 'cached.hsaco']
                with patch.dict(self.example['run'].__globals__, compile_kernel=compile_mock, load_kernel=load_mock), \
                     patch.dict(sys.modules, torch=cpu_torch,
                                flash_attn_2_cuda=SimpleNamespace(__file__=str(extension), fwd=fwd)), \
                     patch.dict(os.environ, FA_SO_PATH=str(extension)), \
                     patch.object(sys, 'path', sys.path[:]), \
                     patch('weft.runtime.benchmark_attention', side_effect=benchmark), \
                     redirect_stdout(io.StringIO()) as output:
                    result = self.example['run'](argv)
                self.assertEqual(result.shape, (2, 32, chunk, 128))
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0][:2], calls[1][:2])
                self.assertEqual(compile_mock.call_count, int(stage == 'compile-run'))
                self.assertEqual(load_mock.call_count, int(stage == 'run'))
                self.assertEqual(output.getvalue().count('==== Pass ====='), 2)
                summaries = [line for line in output.getvalue().splitlines() if line.startswith('ours_ms=')]
                self.assertEqual(len(summaries), 2)
                for step, summary in enumerate(summaries, 1):
                    self.assertIn(f'B=2, H=32, S_q={chunk}, D=128', summary)
                    self.assertIn(f'step={step}, S_kv={initial + step * chunk},', summary)
                    self.assertIn(f'cache_capacity={initial + 2 * chunk + 7}', summary)

    def test_invalid_capacity_rejected_before_build(self):
        with self.assertRaisesRegex(ValueError, 'cache_capacity'):
            self.example['run'](['--stage', 'compile', '--kv-len', '3', '--q-len', '2',
                                 '--decode-steps', '2', '--cache-capacity', '6'])


if __name__ == '__main__':
    unittest.main()
