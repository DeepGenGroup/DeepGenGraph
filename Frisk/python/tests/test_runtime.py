"""CPU tests of the build pipeline and HIP ABI/lifetime/stream contracts."""
from contextlib import nullcontext
import ctypes
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from frisk import compiler, runtime

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / 'Frisk/python/examples/mha_attention_causal_dynshape.py'


class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = runpy.run_path(str(EXAMPLE))

    def test_import_has_no_torch_dependency(self):
        subprocess.run([sys.executable, '-c',
                        'import frisk; import frisk.runtime; import sys; assert "torch" not in sys.modules'],
                       check=True, capture_output=True)

    def test_stages_commands_environment_and_isolation(self):
        commands = []
        def invoke(command, directory, log_name, timeout, env):
            commands.append((command, directory, env))
            output = next((str(x).removeprefix('--output=') for x in command
                           if str(x).startswith('--output=')), command[-1])
            Path(output).write_text('artifact')
        with tempfile.TemporaryDirectory() as directory:
            tool, codegen = Path(directory) / 'compiler', Path(directory) / 'codegen.sh'
            tool.touch()
            codegen.touch()
            with patch.object(compiler, '_invoke', side_effect=invoke):
                compiled = compiler.compile_kernel(self.example['Attn_p2'], stage='hsaco',
                    output_dir=directory, compiler=tool, codegen=codegen, opt_level=2,
                    env={'GPU_ARCH': 'gfx936', 'FRISK_GM_TO_SHM_MODE': 'async'})
                second = compiler.compile_kernel(self.example['Attn_p2'], stage='block_ir',
                    output_dir=directory, compiler=tool)
            self.assertNotEqual(compiled.directory, second.directory)
            self.assertEqual(compiled.launch_config(qLen=129, kvLen=11)['gridDims'], [2, 32, 1])
            self.assertIn('--input_ir=frisk.graph_ir', commands[0][0])
            self.assertIn('--emit=block-ir', commands[0][0])
            self.assertIn('--input_ir=frisk.block_ir', commands[1][0])
            self.assertIn('--llvm-opt=0', commands[1][0])
            self.assertEqual(commands[2][0][0], 'bash')
            self.assertEqual(commands[2][0][-2], '2')
            self.assertEqual(commands[2][1], compiled.directory)
            self.assertEqual(commands[2][2]['GPU_ARCH'], 'gfx936')
            self.assertEqual(commands[2][2]['FRISK_GM_TO_SHM_MODE'], 'legacy')
            self.assertTrue(compiled.hsaco.is_file())
            self.assertIsNone(second.hsaco)

    def test_failure_log_and_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            with self.assertRaisesRegex(compiler.KernelBuildError, 'diagnostic'):
                compiler._invoke([sys.executable, '-c', 'import sys; print("diagnostic"); sys.exit(2)'],
                                 directory, 'failure.log', 10, None)
            self.assertIn('diagnostic', (directory / 'failure.log').read_text())
            with self.assertRaisesRegex(compiler.KernelBuildError, 'timeout.log'):
                compiler._invoke([sys.executable, '-c', 'import time; time.sleep(10)'],
                                 directory, 'timeout.log', 0.05, None)

    def test_example_compile_only_and_argument_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.example['run'](stage='graph_ir', q_len=17, kv_len=11, output_dir=directory)
            self.assertEqual(result['grid'], [1, 32, 1])
            self.assertEqual(result['block'], [256, 1, 1])
            self.assertNotIn('hsaco', result['artifacts'])
            self.assertTrue(Path(result['artifacts']['graph_ir']).is_file())
        with self.assertRaisesRegex(ValueError, 'positive signed i64'):
            self.example['run'](q_len=0, stage='graph_ir')
        with self.assertRaisesRegex(ValueError, 'stage'):
            compiler.compile_kernel(self.example['Attn_p2'], stage='unknown')


    def test_noncausal_report_for_rectangular_and_tail_shapes(self):
        import json
        example = runpy.run_path(str(EXAMPLE.with_name('mha_attention_noncausal_dynshape.py')))
        with tempfile.TemporaryDirectory() as directory:
            for q_len, kv_len in ((1, 129), (129, 1), (4100, 4097)):
                with self.subTest(q_len=q_len, kv_len=kv_len):
                    report = example['run'](stage='graph_ir', q_len=q_len, kv_len=kv_len,
                                            output_dir=directory)
                    self.assertIs(report['causal'], False)
                    persisted = json.loads((Path(report['directory']) / 'launch.json').read_text())
                    self.assertIs(persisted['causal'], False)
                    self.assertEqual(persisted['grid'], [(q_len + 127) // 128, 32, 1])
                    self.assertEqual(persisted['kv_len'], kv_len)


class Tensor:
    def __init__(self, length=17, ptr=0x100000, device=0, gpu=True):
        self.shape, self.ndim = (1, 32, length, 128), 4
        self.dtype, self.device, self.is_cuda = 'half', device, gpu
        self.ptr, self.contiguous = ptr, True

    def data_ptr(self): return self.ptr
    def is_contiguous(self): return self.contiguous
    def numel(self): return 32 * self.shape[2] * 128
    def element_size(self): return 2
    def stride(self):
        return (32 * self.shape[2] * 128, self.shape[2] * 128, 128, 1)
    def storage_offset(self): return 0
    def untyped_storage(self):
        return SimpleNamespace(nbytes=lambda: self.numel() * self.element_size())


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.stream = SimpleNamespace(cuda_stream=1234,
                                      synchronize=lambda: self.events.append('sync'))
        self.torch = SimpleNamespace(Tensor=Tensor, float16='half',
            cuda=SimpleNamespace(device=lambda d: nullcontext(), current_device=lambda: 0,
                                 current_stream=lambda: self.stream))
        self.inputs = [Tensor(ptr=(i + 1) * 0x100000) for i in range(4)]
        self.inputs[1].shape = self.inputs[2].shape = (1, 32, 11, 128)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.hsaco = Path(self.directory.name) / 'kernel.hsaco'
        self.hsaco.write_bytes(b'fake code object')
        owner = self
        class HIP:
            lib = None
            def __init__(self): self.lib = self
            def check(self, value):
                if value: raise RuntimeError('HIP failure')
            def hipModuleLoad(self, module, path):
                owner.events.append('load')
                module._obj.value = 7
                return 0
            def hipModuleGetFunction(self, function, module, name):
                owner.events.append('lookup')
                function._obj.value = 8
                return 0
            def hipModuleLaunchKernel(self, fn, gx, gy, gz, bx, by, bz, shm, stream, params, extra):
                owner.events.append('launch')
                owner.assertEqual((gx, gy, gz, bx, by, bz, shm), (1, 32, 1, 256, 1, 1, 0))
                owner.assertEqual(stream.value, 1234)
                pointers = [ctypes.cast(params[i], ctypes.POINTER(ctypes.c_void_p)).contents.value
                            for i in range(4)]
                lengths = [ctypes.cast(params[i], ctypes.POINTER(ctypes.c_int64)).contents.value
                           for i in (4, 5)]
                owner.assertEqual(pointers, [x.ptr for x in owner.inputs])
                owner.assertEqual(lengths, [17, 11])
                return 0
            def hipModuleUnload(self, module):
                owner.events.append('unload')
                return 0
        for name, value in (('_torch', lambda: self.torch), ('require_hip', lambda: self.torch), ('_HIP', HIP)):
            patcher = patch.object(runtime, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_six_argument_abi_stream_and_lifetime(self):
        args = runtime.build_attention_args(*self.inputs)
        with runtime.loaded_hsaco(self.hsaco, 'Attn_p2', args, (1, 32, 1), (256, 1, 1)) as launch:
            launch()
            launch()
            self.assertNotIn('unload', self.events)
        self.assertEqual(self.events, ['load', 'lookup', 'launch', 'launch', 'sync', 'unload'])
        with self.assertRaisesRegex(RuntimeError, 'unloaded'):
            launch()

    def test_unload_after_caller_error(self):
        args = runtime.build_attention_args(*self.inputs)
        with self.assertRaisesRegex(RuntimeError, 'caller'):
            with runtime.loaded_hsaco(self.hsaco, 'Attn_p2', args, (1, 32, 1), (256, 1, 1)):
                raise RuntimeError('caller')
        self.assertEqual(self.events[-2:], ['sync', 'unload'])

    def test_launch_from_saved_metadata_and_physical_k_layout(self):
        kernel = runpy.run_path(str(EXAMPLE))['Attn_p2']
        metadata = compiler.parse_and_get_ast(kernel).metadata
        path = metadata.write(Path(self.directory.name) / 'metadata.json')
        launcher = runtime.build_launcher(path)
        q, k, v, out = self.inputs
        with launcher.launch_binary(self.hsaco, kvLen=11, O=out, Q=q, V=v, K=k, qLen=17) as launch:
            launch()
        self.assertEqual(self.events, ['load', 'lookup', 'launch', 'sync', 'unload'])
        with self.assertRaisesRegex(ValueError, 'shape/strides'):
            launcher.bind(q, k, v, out, 17, 12)
        with self.assertRaisesRegex(ValueError, 'signed i64'):
            launcher.bind(q, k, v, out, 2**63, 11)
        with self.assertRaisesRegex(TypeError, 'duplicate'):
            launcher.bind(q, Q=q)
        with self.assertRaisesRegex(TypeError, 'missing'):
            launcher.bind(Q=q)
        k.contiguous = False
        with self.assertRaisesRegex(ValueError, 'shape/strides'):
            launcher.bind(q, k, v, out, 17, 11)

    def test_metadata_driven_arbitrary_scalar_argument_order(self):
        from frisk.metadata import KernelArgument, KernelMetadata
        import frisk.language as fr
        metadata = KernelMetadata('other_kernel', (
            KernelArgument('scale', fr.f32), KernelArgument('N', fr.index),
            KernelArgument('enabled', fr.i1), KernelArgument('half', fr.f16),
            KernelArgument('bfloat', fr.bf16), KernelArgument('double', fr.f64)),
            (fr.cdiv(fr.dim('N'), 8), 1, 1), (64, 1, 1))
        launcher = runtime.build_launcher(metadata.to_dict())
        args, config = launcher.bind(double=2.5, half=1.0, enabled=True, N=17,
                                     scale=0.5, bfloat=1.0)
        self.assertEqual([type(arg) for arg in args], [ctypes.c_float, ctypes.c_int64,
                         ctypes.c_bool, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_double])
        self.assertEqual([arg.value for arg in args], [0.5, 17, True, 0x3c00, 0x3f80, 2.5])
        self.assertEqual(config['kernel'], 'other_kernel')
        self.assertEqual(config['gridDims'], [3, 1, 1])
        self.assertEqual(config['blockDims'], [64, 1, 1])

    def test_optional_hip_probe(self):
        with patch.object(runtime, 'require_hip', side_effect=ImportError('no torch')):
            self.assertEqual(runtime.hip_available(), (False, 'no torch'))

    def test_invalid_buffers_and_aliasing(self):
        for mutate in (lambda: setattr(self.inputs[1], 'contiguous', False),
                       lambda: setattr(self.inputs[1], 'device', 1),
                       lambda: setattr(self.inputs[1], 'is_cuda', False),
                       lambda: setattr(self.inputs[3], 'ptr', self.inputs[0].ptr)):
            saved = [x.__dict__.copy() for x in self.inputs]
            mutate()
            with self.assertRaises(ValueError):
                runtime.build_attention_args(*self.inputs)
            for tensor, state in zip(self.inputs, saved): tensor.__dict__.update(state)
        with self.assertRaises(ValueError):
            with runtime.loaded_hsaco(self.hsaco, 'Attn_p2', [], (0, 1, 1), (256, 1, 1)):
                self.fail('invalid launch was accepted')
        with self.assertRaises(TypeError):
            with runtime.loaded_hsaco(self.hsaco, 'Attn_p2', [17], (1, 1, 1), (256, 1, 1)):
                self.fail('untyped integer was accepted')
        self.assertEqual(self.events, [])

    def test_benchmark_zero_warmup_and_alternation(self):
        calls = []
        class Event:
            def __init__(self, enable_timing): pass
            def record(self, stream): self.stream = stream
            def synchronize(self): pass
            def elapsed_time(self, end): return 0.25
        self.torch.cuda.Event = Event
        self.torch.inference_mode = nullcontext
        def baseline():
            calls.append('b')
            return 'reference'
        result, base, kernel = runtime.benchmark_attention(
            baseline, lambda: calls.append('k'), warmup=0, repeat=3)
        self.assertEqual(calls, ['b', 'k', 'k', 'b', 'b', 'k'])
        self.assertEqual(result, 'reference')
        self.assertEqual(base, [0.25] * 3)
        self.assertEqual(kernel, [0.25] * 3)
