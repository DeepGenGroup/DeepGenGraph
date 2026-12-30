"""A shared declaration contract for AST capture, metadata, launcher and LLVM."""
import ast
from copy import copy
import ctypes
from pathlib import Path
import re
import runpy
import subprocess
import tempfile
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import weft.language as fr
from weft import KernelMetadata, build_launcher, parse_and_get_ast

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / 'Weft/build/src/test/ThreadTilingTest'


class SignatureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'kernel.py'

    def kernel(self, source):
        self.path.write_text('from __future__ import annotations\n'
                             'import weft.language as fr\n'
                             'from weft import kernel_global\n' + textwrap.dedent(source))
        return runpy.run_path(str(self.path))['test']

    def test_signature_resolves_annotations_without_executing_body(self):
        kernel = self.kernel('''
            N = fr.dim("N")
            T = fr.global_mem((N, 4), fr.f32)
            @kernel_global(grid=(fr.cdiv(N, 4), 1, 1))
            def test(gain: fr.f32, output: "T", N: fr.index, enabled: fr.i1):
                unsupported_body_call()
        ''')
        signature = kernel.signature
        self.assertIsInstance(signature, tuple)
        self.assertEqual([(p.name, p.abi) for p in signature],
                         [('gain', 'f32'), ('output', 'pointer'), ('N', 'i64'), ('enabled', 'i1')])
        metadata = parse_and_get_ast(kernel).metadata
        self.assertEqual(kernel.metadata, metadata)
        self.assertEqual(signature, metadata.arguments)
        self.assertEqual(KernelMetadata.from_dict(metadata.to_dict()).to_dict(), metadata.to_dict())
        self.assertEqual(build_launcher(kernel).metadata, metadata)
        self.assertEqual(signature[1].to_dict()['shape'][0], {'op': 'symbol', 'args': ['N']})
        # AST transforms must not leave a cached, stale signature behind.
        changed = copy(kernel)
        changed._ast = kernel.ast
        changed._ast.args.args[0].annotation = ast.parse('fr.f64', mode='eval').body
        self.assertEqual(changed.signature[0].abi, 'f64')
        self.assertEqual(kernel.signature[0].abi, 'f32')
        self.assertEqual(changed.metadata.arguments[0].abi, 'f64')
        self.assertEqual(kernel.metadata.arguments[0].abi, 'f32')
        with self.assertRaisesRegex(fr.CompileError, 'unsupported_body_call'):
            fr.compile(kernel, verify=False)

    def test_annotation_calls_are_not_evaluated(self):
        kernel = self.kernel('''
            def forbidden():
                raise AssertionError("annotation was executed")
            @kernel_global()
            def test(value: forbidden()):
                pass
        ''')
        with self.assertRaisesRegex(fr.CompileError, 'arbitrary Python'):
            _ = kernel.signature

    def test_constexpr_specialization_prunes_ir_and_distinguishes_metadata(self):
        from weft import load_kernel_variants
        kernel = self.kernel('''
            T = fr.global_mem((16, 16), fr.f32)
            @kernel_global(grid=(1, 1, 1), block=(64, 1, 1), outputs=("dst",))
            def test(src: T, dst: T, gain: fr.f32,
                     USE_GAIN: fr.constexpr = True,
                     MODE: fr.constexpr = 1):
                x = fr.load(src, starts=(0, 0), shape=(16, 16))
                if USE_GAIN:
                    x = x * gain
                if MODE == 2:
                    x = x + x
                fr.store(dst, x, starts=(0, 0))
        ''')
        # Runtime ABI excludes constexpr parameters.
        self.assertEqual([arg.name for arg in kernel.signature], ['src', 'dst', 'gain'])
        self.assertEqual(kernel.constexprs, (('USE_GAIN', True), ('MODE', 1)))

        k_no_gain = kernel.specialize(USE_GAIN=False, MODE=1)
        k_gain_m2 = kernel.specialize(USE_GAIN=True, MODE=2)
        g_no_gain = fr.compile(k_no_gain, verify=False).text
        g_gain_m2 = fr.compile(k_gain_m2, verify=False).text
        self.assertNotIn('weftgraph.mul', g_no_gain)
        self.assertNotIn('weftgraph.add', g_no_gain)
        self.assertIn('weftgraph.mul', g_gain_m2)
        self.assertIn('weftgraph.add', g_gain_m2)

        # Metadata carries constexprs + specialization_id, distinguishes bool vs int.
        m0 = k_no_gain.metadata
        m1 = k_gain_m2.metadata
        m_int_flag = kernel.specialize(USE_GAIN=1, MODE=1).metadata
        m_bool_flag = kernel.specialize(USE_GAIN=True, MODE=1).metadata
        self.assertNotEqual(m0.specialization_id, m1.specialization_id)
        self.assertNotEqual(m_int_flag, m_bool_flag)
        self.assertNotEqual(m_int_flag.specialization_id, m_bool_flag.specialization_id)
        saved = m0.to_dict()
        self.assertEqual(saved['symbol'], 'test__USE_GAIN_False__MODE_1')
        self.assertEqual(saved['constexprs'], {'USE_GAIN': False, 'MODE': 1})
        self.assertEqual(saved['specialization_id'], m0.specialization_id)
        self.assertEqual(KernelMetadata.from_dict(saved).to_dict(), saved)
        self.assertEqual(KernelMetadata.from_dict(saved).constexprs, m0.constexprs)
        self.assertEqual(KernelMetadata.from_dict(saved).specialization_id, m0.specialization_id)
        self.assertIn('func.func @test__USE_GAIN_False__MODE_1(', g_no_gain)
        self.assertIn('func.func @test__USE_GAIN_True__MODE_2(', g_gain_m2)

        # Variant discovery distinguishes both multi-file and single-HSACO bundled metadata.json.
        with tempfile.TemporaryDirectory() as tmp:
            for tag, meta in (('v0', m0), ('v1', m1)):
                sub = Path(tmp) / tag
                sub.mkdir()
                meta.write(sub / 'metadata.json')
                (sub / 'kernel.hsaco').write_bytes(b'hsaco-' + tag.encode())
            variants = load_kernel_variants(tmp, kernel=kernel)
            self.assertEqual(set(variants.keys()), {m0.constexpr_key, m1.constexpr_key})
            self.assertEqual(variants[m0.constexpr_key].hsaco.read_bytes(), b'hsaco-v0')
            self.assertEqual(variants[m1.constexpr_key].hsaco.read_bytes(), b'hsaco-v1')

        with tempfile.TemporaryDirectory() as tmp:
            import json
            bundle_dir = Path(tmp) / 'bundle'
            bundle_dir.mkdir()
            (bundle_dir / 'kernel.hsaco').write_bytes(b'single-hsaco-bundle')
            (bundle_dir / 'metadata.json').write_text(json.dumps({
                'version': 1, 'bundle': True, 'kernel': 'test',
                'variants': [m0.to_dict(), m1.to_dict()],
            }))
            variants = load_kernel_variants(bundle_dir, kernel=kernel)
            self.assertEqual(set(variants.keys()), {m0.constexpr_key, m1.constexpr_key})
            self.assertEqual(variants[m0.constexpr_key].hsaco, variants[m1.constexpr_key].hsaco)
            self.assertEqual(variants[m0.constexpr_key].metadata.symbol, 'test__USE_GAIN_False__MODE_1')
            self.assertEqual(variants[m1.constexpr_key].metadata.symbol, 'test__USE_GAIN_True__MODE_2')

        # Required constexpr without default raises CompileError; runtime default rejected.
        req_kernel = self.kernel('''
            @kernel_global()
            def test(FLAG: fr.constexpr):
                pass
        ''')
        with self.assertRaisesRegex(fr.CompileError, "missing value for constexpr parameter 'FLAG'"):
            fr.compile(req_kernel, verify=False)
        self.assertEqual(req_kernel.specialize(FLAG=False).constexprs, (('FLAG', False),))

        bad_default = self.kernel('''
            @kernel_global()
            def test(x: fr.f32 = 1.0):
                pass
        ''')
        with self.assertRaisesRegex(fr.CompileError, 'only constexpr'):
            _ = bad_default.signature

    def test_output_declarations_and_legacy_metadata(self):
        kernel = self.kernel('''
            T = fr.global_mem((4, 4), fr.f32)
            @kernel_global(outputs=("dst",))
            def test(src: T, dst: T, N: fr.index):
                pass
        ''')
        self.assertEqual(kernel.metadata.outputs, ('dst',))
        legacy = kernel.metadata.to_dict()
        legacy.pop('outputs')
        self.assertEqual(KernelMetadata.from_dict(legacy).outputs, ())
        for outputs in (('unknown',), ('N',), ('dst', 'dst')):
            kernel.options['outputs'] = outputs
            with self.subTest(outputs=outputs), self.assertRaisesRegex(ValueError, 'global buffer'):
                _ = kernel.metadata

    def test_launcher_preserves_scalar_order_and_types(self):
        kernel = self.kernel('''
            @kernel_global()
            def test(gain: fr.f64, enabled: fr.i1, count: fr.index, half: fr.f16):
                pass
        ''')
        values, config = build_launcher(kernel).bind(2.5, half=1.0, count=7, enabled=True)
        self.assertEqual([type(value) for value in values],
                         [ctypes.c_double, ctypes.c_bool, ctypes.c_int64, ctypes.c_uint16])
        self.assertEqual([value.value for value in values], [2.5, True, 7, 0x3c00])
        self.assertEqual(config['gridDims'], [1, 1, 1])

    def test_global_pointer_alignment_contract(self):
        for invalid in (0, -1, 3, True, 16.0, 2**63):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'alignment'):
                fr.global_mem((8, 8), fr.f16, alignment=invalid)
        with self.assertRaisesRegex(ValueError, 'global_mem'):
            fr.shm((8, 8), fr.f16, alignment=16)
        kernel = self.kernel('''
            @kernel_global()
            def test(A: fr.global_mem((8, 8), fr.f16, role="q", alignment=16),
                     B: fr.global_mem((8, 8), fr.f16)):
                pass
        ''')
        graph = fr.compile(kernel, verify=False)
        self.assertIn('weft.shared_role = "q", weft.base_alignment = 16 : i64', graph.text)
        self.assertEqual(graph.text.count('weft.base_alignment'), 1)
        saved = kernel.metadata.to_dict()
        self.assertNotIn('alignment', saved['arguments'][1])
        launcher = build_launcher(saved)
        self.assertEqual(launcher.metadata.arguments[0].type.alignment, 16)

        class Tensor:
            dtype, is_cuda, device, shape = 'half', True, 0, (8, 8)
            def __init__(self, offset): self.offset = offset
            def data_ptr(self): return 0x1000 + self.offset * 2
            def stride(self): return (8, 1)
            def is_contiguous(self): return True
            def element_size(self): return 2
            def storage_offset(self): return self.offset
            def untyped_storage(self): return SimpleNamespace(nbytes=lambda: 256)

        with patch('weft.runtime._torch', return_value=SimpleNamespace(Tensor=Tensor, float16='half')):
            launcher.bind(Tensor(8), Tensor(1))
            with self.assertRaisesRegex(ValueError, 'A requires 16-byte pointer alignment'):
                launcher.bind(Tensor(1), Tensor(0))

    def test_launcher_binds_interleaved_buffers_and_runtime_strides(self):
        kernel = self.kernel('''
            N, M = fr.dim("N"), fr.dim("M")
            Source = fr.global_mem((N, M), fr.f32, strides=(M + 3, 1))
            Output = fr.global_mem((N * M, 1), fr.f32)
            @kernel_global(grid=(N, 1, 1))
            def test(scale: fr.f32, dst: Output, M: fr.index, src: Source, N: fr.index):
                pass
        ''')

        class Tensor:
            dtype, is_cuda, device = 'float32', True, 0

            def __init__(self, shape, strides):
                self.shape, self.strides = shape, strides

            def stride(self): return self.strides
            def is_contiguous(self): return self.strides == (self.shape[1], 1)
            def element_size(self): return 4
            def storage_offset(self): return 0
            def untyped_storage(self):
                span = 1 + sum((size - 1) * stride for size, stride in zip(self.shape, self.strides))
                return SimpleNamespace(nbytes=lambda: span * 4)

        source, output = Tensor((3, 5), (8, 1)), Tensor((15, 1), (1, 1))
        launcher = build_launcher(kernel)
        with patch('weft.runtime._torch', return_value=SimpleNamespace(Tensor=Tensor, float32='float32')):
            bound, config = launcher.bind(2.0, output, 5, source, 3)
            self.assertIs(bound[1], output)
            self.assertIs(bound[3], source)
            self.assertEqual([bound[i].value for i in (0, 2, 4)], [2.0, 5, 3])
            self.assertEqual(config['gridDims'], [3, 1, 1])
            with self.assertRaisesRegex(ValueError, 'shape/strides'):
                launcher.bind(2.0, output, 6, source, 3)

    def general_ir(self):
        kernel = self.kernel('''
            N, M = fr.dim("N"), fr.dim("M")
            Source = fr.global_mem((N, M), fr.f32, strides=(M + 3, 1))
            Output = fr.global_mem((N * M, 1), fr.f32)
            @kernel_global(block=(64, 1, 1))
            def test(scale: fr.f32, dst: Output, M: fr.index, enabled: fr.i1,
                     src: Source, N: fr.index, half: fr.f16, double: fr.f64, bf: fr.bf16):
                pass
        ''')
        text = fr.compile(kernel, verify=False, locations=False).text
        self.assertNotIn('weft.seq_len_args', text)
        # Exercise descriptor reconstruction with live loads/stores, including
        # a padded source and a flattened output whose extent is N*M.
        text = text.replace('    return', '''
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : index
    %row = arith.subi %N, %one : index
    %col = arith.subi %M, %one : index
    %count = arith.muli %N, %M : index
    %last = arith.subi %count, %one : index
    %x = memref.load %src[%row, %col] : memref<?x?xf32, strided<[?, 1]>, 1>
    %y = arith.mulf %x, %scale : f32
    memref.store %y, %dst[%last, %zero] : memref<?x1xf32, 1>
    return''')
        return text

    @unittest.skipUnless(TOOL.is_file(), 'requires ThreadTilingTest')
    def test_general_signature_lowers_to_ordered_bare_pointer_abi(self):
        result = subprocess.run([str(TOOL), '--test-async-to-llvm', '--verify-each'],
                                input=self.general_ir(), text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        signature = next(line for line in result.stdout.splitlines() if 'llvm.func @test(' in line)
        types = re.findall(r'%arg\d+: ([^,)]+)', signature)
        self.assertEqual(types, ['f32', '!llvm.ptr<1>', 'i64', 'i1', '!llvm.ptr<1>',
                                 'i64', 'f16', 'f64', 'bf16'])
        self.assertIn('llvm.load', result.stdout)
        self.assertIn('llvm.store', result.stdout)
        self.assertNotIn('weft.kernel_signature', result.stdout)

    @unittest.skipUnless(TOOL.is_file(), 'requires ThreadTilingTest')
    def test_malformed_signature_is_rejected(self):
        text = self.general_ir()
        cases = [
            (text.replace('argument = 2 : i64', 'argument = 0 : i64'), 'reference index arguments'),
            (text.replace('argument = 2 : i64', 'argument = 99 : i64'), 'reference index arguments'),
            (text.replace('name = "dst"', 'name = "src"'), 'names must be unique'),
            (text.replace('op = "+"', 'op = "unknown"'), 'supported integer operators'),
            (text.replace('op = "+"', 'op = "//"').replace('3 : i64', '3 : i128'),
             'supported integer operators'),
            (text.replace('}, 1 : i64], strides', '}, 2 : i64], strides'),
             'disagree with static memref'),
            (text.replace('type = f32}', 'type = f64}'), 'declared types must match'),
        ]
        for source, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic):
                self.assertNotEqual(source, text)
                result = subprocess.run([str(TOOL), '--test-async-to-llvm', '--verify-each'],
                                        input=source, text=True, capture_output=True, timeout=60)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(diagnostic, result.stderr)


if __name__ == '__main__':
    unittest.main()
