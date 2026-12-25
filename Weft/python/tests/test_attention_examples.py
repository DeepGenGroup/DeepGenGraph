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
    def test_cubin_uses_matching_entry_and_block(self):
        example = runpy.run_path(str(EXAMPLES / 'mha_causal_dynshape.py'))
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / 'kernel.cubin'
            for suffix, threads in (('', 128), ('_tileD', 256)):
                name = 'mha_causal_dynshape' + suffix
                binary.write_bytes(b'\x7fELF\0.text.' + name.encode() + b'\0')
                metadata = example['_select_kernel']('auto', binary).metadata
                self.assertEqual(metadata.name, name)
                launch = metadata.launch_config(qLen=129, kvLen=11, batch=3)
                self.assertEqual(launch['gridDims'], [192, 1, 1])
                self.assertEqual(launch['blockDims'], [threads, 1, 1])

    def test_cubin_compares_cudnn_and_configured_flash_attention(self):
        run = runpy.run_path(str(EXAMPLES / 'mha_causal_dynshape.py'))['run']
        with tempfile.TemporaryDirectory() as directory:
            extension = Path(directory) / 'flash_attn_2_cuda.so'
            extension.touch()
            cubin = Path(directory) / 'kernel.cubin'
            cubin.write_bytes(b'.text.mha_causal_dynshape\0')
            out = MagicMock()
            (out.float() - out.float()).abs().max().item.return_value = 0.
            flash = SimpleNamespace(__file__=str(extension), fwd=Mock(return_value=(out,)))
            sdpa = Mock(return_value=out)
            attention = SimpleNamespace(SDPBackend=SimpleNamespace(CUDNN_ATTENTION='cudnn'),
                                        sdpa_kernel=Mock(return_value=nullcontext()))
            torch = SimpleNamespace(
                version=SimpleNamespace(cuda='12', hip=None),
                cuda=SimpleNamespace(device_count=lambda: 1, device=lambda _: nullcontext()),
                nn=SimpleNamespace(functional=SimpleNamespace(scaled_dot_product_attention=sdpa)),
                float16='half', manual_seed=Mock(), inference_mode=nullcontext,
                rand=Mock(side_effect=lambda shape, **_: SimpleNamespace(shape=shape)),
                rand_like=Mock(), full_like=Mock(return_value=out), allclose=Mock(return_value=True),
            )
            invoke = Mock(return_value=out)
            invoke.benchmark.side_effect = lambda baseline, **_: (baseline(), [2.], [1.])
            kernel = MagicMock()
            kernel.__getitem__.return_value = invoke
            modules = {'torch': torch, 'torch.nn.attention': attention, 'flash_attn_2_cuda': flash}
            with patch.dict(run.__globals__, mha_causal_dynshape=kernel), \
                 patch.dict(sys.modules, modules), patch.dict(os.environ, FA_SO_PATH=str(extension)), \
                 redirect_stdout(io.StringIO()) as output:
                run(['--stage', 'run', '--cubin', str(cubin), '--q-len', '32', '--kv-len', '32'])
            self.assertEqual(kernel.__getitem__.call_args.args[0]['cubin'], str(cubin))
            attention.sdpa_kernel.assert_called_once_with('cudnn')
            self.assertTrue(sdpa.call_args.kwargs['is_causal'])
            self.assertIsNone(sdpa.call_args.kwargs['attn_mask'])
            self.assertEqual(sdpa.call_count, 2)
            self.assertEqual(flash.fwd.call_count, 2)
            self.assertEqual(invoke.benchmark.call_count, 2)
            self.assertIn('baseline=NVIDIA cuDNN', output.getvalue())
            self.assertIn('baseline=FlashAttention', output.getvalue())

    def test_execution_modes_and_flash_attention_arguments(self):
        variants = (
            ('mha_causal_dynshape.py', 32, True, -1, -1),
            ('mha_causal_dynshape_tileD.py', 32, True, -1, -1),
            ('mha_noncausal_dynshape.py', 32, False, -1, -1),
            ('mha_noncausal_dynshape_tileD.py', 32, False, -1, -1),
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
                    kernel_name = Path(filename).stem.replace('_attention_causal', '')
                    batch = 3 if stage == 'run' else 1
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
                        argv += ['--batch', str(batch), '--hsaco', str(Path(directory) / 'kernel.hsaco')]
                    output = io.StringIO()
                    with patch.dict(example['run'].__globals__, {kernel_name: kernel}), \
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
                    invoke.assert_called_once_with(q, k, v, out, 129, kvlen, batch)
                    self.assertEqual(flash.fwd.call_count, 2)
                    for call in flash.fwd.call_args_list:
                        self.assertEqual(call.args[:3], (q, k, v))
                        self.assertEqual(call.args[6:10], (128 ** -0.5, causal, left, right))
                        self.assertIs(call.args[13], True)  # BHSD layout
                    self.assertEqual(invoke.benchmark.call_args.kwargs, dict(warmup=2, repeat=3))
                    self.assertIn('maxerror=0.25', output.getvalue())
                    self.assertIn('ours (ms): min=1.000000, median=2.000000, p90=2.800000, max=3.000000', output.getvalue())
                    self.assertIn('baseline (ms): min=2.000000, median=4.000000, p90=5.600000, max=6.000000', output.getvalue())
                    summary = next(line for line in output.getvalue().splitlines() if line.startswith('ours_ms='))
                    self.assertIn('acc=2.0', summary)
                    self.assertIn(f'B={batch}, H=32, S_q=129, S_kv={kvlen}, D=128', summary)
                    self.assertIn(f'causal={causal}', summary)
                    if kv_heads != 32:
                        self.assertIn(f'H_kv={kv_heads}', summary)
                    if left >= 0:
                        self.assertIn(f'window={left + 1}', summary)
                    if 'tileD' in filename:
                        self.assertIn('split_d=4, BD=32', summary)

    def test_invalid_batch_rejected_before_compile(self):
        for path in (*EXAMPLES.glob('*dynshape*.py'), EXAMPLES / 'flash_decoding_mha_causal.py'):
            run = runpy.run_path(str(path))['run']
            for batch in ('0', '-1'):
                with self.subTest(example=path.name, batch=batch), self.assertRaisesRegex(ValueError, 'batch'):
                    run(['--stage', 'compile', '--batch', batch])

    def test_flash_decoding_batch_is_shared_by_both_stages(self):
        from weft.metadata import evaluate
        example = runpy.run_path(str(EXAMPLES / 'flash_decoding_mha_causal.py'))
        split_blocks = (513 + example['SPLIT'] - 1) // example['SPLIT']
        for name, blocks in (('FlashDecodeSplit', split_blocks), ('FlashDecodeMerge', 1)):
            metadata = example[name].metadata
            for batch in (1, 3):
                with self.subTest(kernel=name, batch=batch):
                    dims = dict(kvLen=513, cacheCapacity=1024, batch=batch)
                    self.assertEqual(metadata.launch_config(**dims)['gridDims'], [blocks, 32, batch])
                    for arg in metadata.arguments:
                        if arg.abi == 'pointer':
                            self.assertEqual(evaluate(arg.type.shape[0], dims), batch)

    def test_compile_reports_requested_shapes_without_a_gpu(self):
        cases = (
            ('gemm_dyn_shape.py', ['--m', '31', '--n', '67', '--k', '19'],
             ('M=31, N=67, K=19', 'BM={BM}, BN={BN}, BK={BK}')),
            ('flash_decoding_mha_causal.py', ['--batch', '3', '--kv-len', '511', '--decode-steps', '2'],
             ('B=3, H=32, S_q=1, D=128', 'cache_capacity=513', 'initial_kv_len=511', 'decode_steps=2')),
        )
        for filename, args, fields in cases:
            with self.subTest(filename=filename), redirect_stdout(io.StringIO()) as output:
                run = runpy.run_path(str(EXAMPLES / filename))['run']
                compiled = SimpleNamespace(llvm_ir=Path('kernel.ll'))
                gemm = MagicMock()
                gemm.__getitem__.return_value.return_value = compiled.llvm_ir
                with patch.dict(run.__globals__, Gemm=gemm, compile_kernel=Mock(return_value=compiled)), \
                     patch.dict(sys.modules, torch=None, flash_attn_2_cuda=None):
                    run(['--stage', 'compile', *args])
                for field in fields:
                    self.assertIn(field.format_map(run.__globals__), output.getvalue())
                self.assertIn('kernel.ll', output.getvalue())


class AttentionMaskTests(unittest.TestCase):
    def test_mha_sdpa_bottom_right_alignment(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch is required for numerical validation')
        baseline = runpy.run_path(str(EXAMPLES / 'mha_causal_dynshape.py'))['_sdpa_baseline']
        for m, n, expected in ((4, 2, [0., 0., 1., 1.5]), (2, 4, [2., 2.5]), (2, 2, [1., 1.5])):
            q, k = (torch.zeros(1, 1, length, 128) for length in (m, n))
            v = torch.arange(1., n + 1).view(1, 1, n, 1).expand_as(k)
            result = baseline(q, k, v)()
            torch.testing.assert_close(result[0, 0, :, 0], torch.tensor(expected))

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
