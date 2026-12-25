"""Portable runners must work without Weft, torch, HIP or a compiler at export."""
import ast
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from weft import KernelMetadata, parse_and_get_ast
from weft.export import export_attention_runner

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.output = self.directory / 'run_attention.py'

    def metadata(self, name):
        kernel_name = {'gqa_attention_causal_dynshape.py': 'gqa_dynshape',
                       'swa_attention_causal_dynshape.py': 'swa_dynshape'}.get(name, Path(name).stem)
        return parse_and_get_ast(runpy.run_path(str(EXAMPLES / name))[kernel_name]).metadata

    def describe(self, *args):
        # -I -S excludes PYTHONPATH, the checkout, site packages and torch.
        result = subprocess.run([sys.executable, '-I', '-S', str(self.output), '--describe', *args],
                                cwd=self.directory, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_four_variants_export_and_describe_without_dependencies(self):
        for name, causal, window, heads, grid_1d in (
                ('mha_causal_dynshape.py', True, None, 32, True),
                ('mha_noncausal_dynshape.py', False, None, 32, False),
                ('gqa_attention_causal_dynshape.py', True, None, 8, True),
                ('swa_attention_causal_dynshape.py', True, 512, 32, True)):
            with self.subTest(name=name):
                batch = 3
                metadata = self.metadata(name)
                export_attention_runner(metadata, self.output, causal=causal, window=window,
                                        q_len=4100, kv_len=4097)
                report = self.describe('--batch', str(batch), '--q-len', '129', '--kv-len', '131')
                self.assertEqual(report['shapes']['q'], [batch, 32, 129, 128])
                self.assertEqual(report['shapes']['k'], [batch, heads, 131, 128])
                expected_grid = [2 * 32 * batch, 1, 1] if grid_1d else [2, 32, batch]
                self.assertEqual(report['grid'], expected_grid)
                self.assertEqual(report['block'], list(metadata.block))
                self.assertEqual(report['window'], window)
                self.assertIs(report['causal'], causal)
                defaults = self.describe()
                self.assertEqual(defaults['kv_len'], 4097)
                self.assertEqual(defaults['grid'][2], 1)
                for node in ast.walk(ast.parse(self.output.read_text())):
                    if isinstance(node, ast.ImportFrom):
                        self.assertEqual(node.level, 0)
                        self.assertFalse(node.module.startswith('weft'))
                self.assertTrue((self.directory / 'GenHsaco.sh').is_file())

    def test_cuda_standalone_contains_dynamic_launch_support(self):
        metadata = replace(self.metadata('mha_causal_dynshape_tileD.py'), gpu_arch='sm_80',
                           dynamic_shared_bytes=16384)
        export_attention_runner(metadata, self.output, causal=True)
        report = self.describe()
        self.assertEqual(report['shared_memory'], {'static_bytes': 0, 'dynamic_bytes': 16384})
        self.assertEqual(report['gpu_arch'], 'sm_80')
        self.assertTrue((self.directory / 'GenCubin.sh').is_file())
        self.assertIn('_CUDA', runpy.run_path(str(self.output)))

    def test_reordered_signature_and_standalone_launcher_binding(self):
        original = self.metadata('gqa_attention_causal_dynshape.py')
        metadata = KernelMetadata(original.name, tuple(original.arguments[i] for i in (5, 2, 0, 4, 3, 1, 6)),
                                  original.grid, original.block)
        saved = metadata.to_dict()
        saved['arguments'][2]['alignment'] = 16
        export_attention_runner(saved, self.output, causal=True, q_len=17, kv_len=11)
        report = self.describe()
        self.assertEqual([arg['name'] for arg in report['abi']], ['kvLen', 'V', 'Q', 'qLen', 'O', 'K', 'batch'])
        ns = runpy.run_path(str(self.output))
        metadata = ns['KernelMetadata'].from_dict(ns['BUNDLE_METADATA'])
        roles, dimensions, shapes, config = ns['attention_layout'](metadata, 17, 11, batch=3)

        class Tensor:
            dtype, device, is_cuda = 'half', 0, True
            def __init__(self, shape): self.shape = shape
            def data_ptr(self): return 0x1000
            def stride(self):
                b, h, s, d = self.shape
                return (h*s*d, s*d, d, 1)
            def is_contiguous(self): return True
            def element_size(self): return 2
            def storage_offset(self): return 0
            def untyped_storage(self):
                import math
                return SimpleNamespace(nbytes=lambda: math.prod(self.shape)*2)

        tensors = {role: Tensor(shape) for role, shape in shapes.items()}
        values = {**dimensions, **{roles[role].name: tensor for role, tensor in tensors.items()}}
        # Functions share their generated module globals, not runpy's result copy.
        globals_ = ns['Launcher'].bind.__globals__
        globals_['_torch'] = lambda: SimpleNamespace(Tensor=Tensor, float16='half')
        captures = []
        @contextmanager
        def loaded(binary, name, args, grid, block):
            captures.append((binary, name, args, grid, block))
            yield lambda: None
        globals_['loaded_hsaco'] = loaded
        with ns['Launcher'](metadata).launch_binary('kernel.hsaco', **values) as launch:
            launch()
        _, name, bound, grid, block = captures[0]
        self.assertEqual(name, metadata.name)
        self.assertEqual((bound[0].value, bound[3].value), (11, 17))
        self.assertIs(bound[1], tensors['v'])
        self.assertIs(bound[2], tensors['q'])
        self.assertIs(bound[4], tensors['o'])
        self.assertIs(bound[5], tensors['k'])
        self.assertEqual(bound[6].value, 3)
        self.assertEqual(grid, config['gridDims'])
        self.assertEqual(block, config['blockDims'])
        tensors['q'].data_ptr = lambda: 0x1002
        with self.assertRaisesRegex(ValueError, 'Q requires 16-byte pointer alignment'):
            ns['Launcher'](metadata).bind(**values)

    def test_invalid_semantics_and_missing_binary_fail(self):
        metadata = self.metadata('swa_attention_causal_dynshape.py')
        for causal, window in ((False, 512), (True, 0), (True, -1)):
            with self.assertRaises(ValueError):
                export_attention_runner(metadata, self.output, causal=causal, window=window)
        export_attention_runner(metadata, self.output, causal=True, window=512)
        result = subprocess.run([sys.executable, '-I', '-S', str(self.output)],
                                capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('FileNotFoundError', result.stderr)
        self.assertNotIn('No module named', result.stderr)


if __name__ == '__main__':
    unittest.main()
