"""CPU tests of the build pipeline and HIP ABI/lifetime/stream contracts."""
from contextlib import nullcontext
from dataclasses import replace
import ctypes
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from weft import compiler, runtime

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / 'Weft/python/examples/mha_causal_dynshape.py'
BATCH = 3


class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = runpy.run_path(str(EXAMPLE))

    def test_import_has_no_torch_dependency(self):
        subprocess.run([sys.executable, '-c',
                        'import weft; import weft.runtime; import sys; assert "torch" not in sys.modules'],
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
                compiled = compiler.compile_kernel(self.example[EXAMPLE.stem], stage='hsaco',
                    output_dir=directory, compiler=tool, codegen=codegen, opt_level=2,
                    pipeline={},
                    env={'GPU_ARCH': 'gfx936', 'WEFT_GM_TO_SHM_MODE': 'async'})
                second = compiler.compile_kernel(self.example[EXAMPLE.stem], stage='block_ir',
                    output_dir=directory, compiler=tool)
            self.assertNotEqual(compiled.directory, second.directory)
            self.assertEqual(compiled.launch_config(qLen=129, kvLen=11, batch=BATCH)['gridDims'], [2 * 32 * BATCH, 1, 1])
            self.assertIn('--input_ir=weft.graph_ir', commands[0][0])
            self.assertIn('--emit=block-ir', commands[0][0])
            self.assertIn('--input_ir=weft.block_ir', commands[1][0])
            self.assertIn('--llvm-opt=0', commands[1][0])
            self.assertEqual(commands[2][0][0], 'bash')
            self.assertEqual(commands[2][0][-2], '2')
            self.assertEqual(commands[2][1], compiled.directory)
            self.assertEqual(commands[2][2]['GPU_ARCH'], 'gfx936')
            self.assertEqual(commands[2][2]['WEFT_GM_TO_SHM_MODE'], 'legacy')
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
            built = compiler.ast_to_graphir(compiler.parse_and_get_ast(self.example[EXAMPLE.stem]),
                                           output_dir=directory)
            built.llvm_ir = built.directory / 'kernel.ll'
            built.llvm_ir.write_text('artifact')
            with patch('weft.compile_kernel', return_value=built) as compile_, \
                 patch.object(runtime, 'require_hip', side_effect=AssertionError('compile requires no GPU')):
                result = self.example['run'](['--stage', 'compile', '--q-len', '17', '--kv-len', '11'])
            self.assertEqual(result, built.llvm_ir)
            self.assertEqual(compile_.call_args.kwargs['stage'], 'llvm')
        with self.assertRaisesRegex(ValueError, 'positive signed i64'):
            self.example['run'](['--q-len', '0', '--stage', 'compile'])
        with self.assertRaisesRegex(ValueError, 'stage'):
            compiler.compile_kernel(self.example[EXAMPLE.stem], stage='unknown')

    def test_attention_variants_compile_without_gpu_dependencies(self):
        variants = (
            ('mha_noncausal_dynshape.py', 'attention.noncausal', False),
            ('gqa_attention_causal_dynshape.py', 'gqa', True),
            ('swa_attention_causal_dynshape.py', 'attention.swa', True),
        )
        for filename, pipeline, grid_1d in variants:
            with self.subTest(example=filename), tempfile.TemporaryDirectory() as directory, \
                 patch.dict(sys.modules, {'torch': None, 'flash_attn_2_cuda': None}):
                example = runpy.run_path(str(EXAMPLE.with_name(filename)))
                kernel = example[Path(filename).stem.replace('_attention_causal', '')]
                built = compiler.ast_to_graphir(compiler.parse_and_get_ast(kernel),
                                               output_dir=directory)
                built.llvm_ir = built.directory / 'kernel.ll'
                built.llvm_ir.write_text('artifact')
                self.assertEqual(built.metadata.outputs, ('O',))
                for q_len, kv_len in ((1, 129), (129, 1), (4100, 4097)):
                    with patch('weft.compile_kernel', return_value=built) as compile_:
                        result = example['run'](['--stage', 'compile', '--q-len', str(q_len),
                                                 '--kv-len', str(kv_len)])
                    self.assertEqual(result, built.llvm_ir)
                    self.assertEqual(compile_.call_args.kwargs['stage'], 'llvm')
                    if grid_1d:
                        self.assertEqual(kernel.options['pipeline'].options['workgroup-group-size'], 0)
                        self.assertFalse(kernel.options['pipeline'].options['workgroup-reverse'])
                        expected_grid = [((q_len + 127) // 128) * 32, 1, 1]
                    else:
                        self.assertEqual(Path(kernel.options['pipeline']).name,
                                         f'{pipeline}.pipeline.json')
                        expected_grid = [(q_len + 127) // 128, 32, 1]
                    self.assertEqual(built.launch_config(qLen=q_len, kvLen=kv_len, batch=1)['gridDims'],
                                     expected_grid)


class Tensor:
    def __init__(self, length=17, ptr=0x100000, device=0, gpu=True, batch=BATCH):
        self.shape, self.ndim = (batch, 32, length, 128), 4
        self.dtype, self.device, self.is_cuda = 'half', device, gpu
        self.ptr, self.contiguous = ptr, True

    def data_ptr(self): return self.ptr
    def is_contiguous(self): return self.contiguous
    def numel(self): return self.shape[0] * 32 * self.shape[2] * 128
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
        self.inputs[1].shape = self.inputs[2].shape = (BATCH, 32, 11, 128)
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
                self.name = name
                owner.events.append('lookup')
                function._obj.value = 8
                return 0
            def hipModuleLaunchKernel(self, fn, gx, gy, gz, bx, by, bz, shm, stream, params, extra):
                owner.events.append('launch')
                expected = ((1, 32, 1, 256, 1, 1, 0) if self.name == b'Attn_p2' else
                            (32 * owner.inputs[0].shape[0], 1, 1, 128, 1, 1, 0))
                owner.assertEqual((gx, gy, gz, bx, by, bz, shm), expected)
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

    def use_single_batch_inputs(self):
        # The legacy six-argument helper has a fixed B=1 contract.
        for tensor in self.inputs:
            tensor.shape = (1, *tensor.shape[1:])

    def test_six_argument_abi_stream_and_lifetime(self):
        self.use_single_batch_inputs()
        args = runtime.build_attention_args(*self.inputs)
        with runtime.loaded_hsaco(self.hsaco, 'Attn_p2', args, (1, 32, 1), (256, 1, 1)) as launch:
            launch()
            launch()
            self.assertNotIn('unload', self.events)
        self.assertEqual(self.events, ['load', 'lookup', 'launch', 'launch', 'sync', 'unload'])
        with self.assertRaisesRegex(RuntimeError, 'unloaded'):
            launch()

    def test_unload_after_caller_error(self):
        self.use_single_batch_inputs()
        args = runtime.build_attention_args(*self.inputs)
        with self.assertRaisesRegex(RuntimeError, 'caller'):
            with runtime.loaded_hsaco(self.hsaco, 'Attn_p2', args, (1, 32, 1), (256, 1, 1)):
                raise RuntimeError('caller')
        self.assertEqual(self.events[-2:], ['sync', 'unload'])

    def test_resident_modules_rebind_and_cleanup(self):
        self.use_single_batch_inputs()
        args = runtime.build_attention_args(*self.inputs)
        with self.assertRaisesRegex(RuntimeError, 'caller'):
            with runtime.Launcher.reuse_modules(self.inputs[0].device):
                for offset in (16, 32):
                    self.inputs[0].ptr += offset
                    with runtime.loaded_hsaco(self.hsaco, 'Attn_p2', args, (1, 32, 1), (256, 1, 1)) as launch:
                        launch()
                self.assertEqual(self.events, ['load', 'lookup', 'launch', 'launch'])
                raise RuntimeError('caller')
        self.assertEqual(self.events[-2:], ['sync', 'unload'])
        self.assertIsNone(runtime.Launcher._session.get())

    def test_resident_compiled_kernel_fast_path(self):
        from weft import load_kernel
        kernel = runpy.run_path(str(EXAMPLE))[EXAMPLE.stem]
        built = load_kernel(self.hsaco, metadata=kernel.metadata)
        q, k, v, out = self.inputs
        with runtime.Launcher.reuse_modules(q.device):
            self.assertIs(built(q, k, v, out, 17, 11, BATCH), out)
            q.ptr += 16
            self.assertIs(built(q, k, v, out, 17, 11, BATCH), out)
            # Dynamic shape change still validates and updates cached layout plan.
            with self.assertRaisesRegex(ValueError, 'shape/strides'):
                built(q, k, v, out, 17, 12, BATCH)
            self.assertEqual(self.events, ['load', 'lookup', 'launch', 'launch'])
        self.assertEqual(self.events, ['load', 'lookup', 'launch', 'launch', 'sync', 'unload'])
        self.assertIsNone(runtime.Launcher._session.get())

    def test_resident_single_hsaco_shares_module_across_specialized_symbols(self):
        from weft import load_kernel, KernelMetadata
        kernel = runpy.run_path(str(EXAMPLE))[EXAMPLE.stem]
        m0 = replace(kernel.metadata, constexprs=(('HAS_MASK', False),))
        m1 = replace(kernel.metadata, constexprs=(('HAS_MASK', True),))
        self.assertEqual(m0.symbol, f'{kernel.__name__}__HAS_MASK_False')
        self.assertEqual(m1.symbol, f'{kernel.__name__}__HAS_MASK_True')
        b0 = load_kernel(self.hsaco, metadata=m0)
        b1 = load_kernel(self.hsaco, metadata=m1)
        q, k, v, out = self.inputs
        with runtime.Launcher.reuse_modules(q.device):
            b0(q, k, v, out, 17, 11, BATCH)
            b1(q, k, v, out, 17, 11, BATCH)
            b0(q, k, v, out, 17, 11, BATCH)
            # One hipModuleLoad for the shared HSACO, two hipModuleGetFunction lookups.
            self.assertEqual(self.events, ['load', 'lookup', 'launch', 'lookup', 'launch', 'launch'])
        self.assertEqual(self.events[-2:], ['sync', 'unload'])

    def test_split_d_checks_dma_input_alignment_at_launch(self):
        path = EXAMPLE.with_name('mha_causal_dynshape_tileD.py')
        kernel = runpy.run_path(str(path))[path.stem]
        launcher = runtime.build_launcher(kernel.metadata)
        launcher.bind(*self.inputs, 17, 11, BATCH)
        for name, tensor in zip(('Q', 'K', 'V'), self.inputs):
            with self.subTest(name=name), patch.object(tensor, 'ptr', tensor.ptr + 2):
                with self.assertRaisesRegex(ValueError, f'{name} requires 16-byte pointer alignment'):
                    launcher.bind(*self.inputs, 17, 11, BATCH)

    def test_dynamic_metadata_and_legacy_launch(self):
        from weft import KernelMetadata
        metadata = runpy.run_path(str(EXAMPLE))[EXAMPLE.stem].metadata
        saved = metadata.to_dict()
        saved.pop('shared_memory')
        saved.pop('gpu_arch')
        self.assertEqual(KernelMetadata.from_dict(saved), metadata)
        for size in (-1, True, 2**32):
            with self.assertRaisesRegex(ValueError, 'shared memory'):
                replace(metadata, dynamic_shared_bytes=size)
        dynamic = replace(metadata, dynamic_shared_bytes=98304, gpu_arch='sm_80')
        launcher = runtime.build_launcher(dynamic.to_dict())
        with patch.object(runtime, 'loaded_hsaco') as load:
            launcher.launch_binary(self.hsaco, *self.inputs, 17, 11, BATCH)
            self.assertEqual(load.call_args.kwargs['shared_mem_bytes'], 98304)

    def test_cuda_opt_in_and_detached_cubin(self):
        def lookup(address, size, module, symbol):
            self.assertEqual(symbol, b'__weft_dynamic_shared_bytes')
            size._obj.value = 4
            return 0

        def copy(value, address, size):
            value._obj.value = 98304
            return 0

        def get_limit(value, attr, function):
            value._obj.value = 49152
            return 0

        cuda = runtime._CUDA.__new__(runtime._CUDA)
        cuda.lib = SimpleNamespace(cuModuleGetGlobal_v2=lookup, cuMemcpyDtoH_v2=copy,
                                   cuModuleGetFunction=Mock(return_value=0),
                                   cuFuncGetAttribute=get_limit,
                                   cuFuncSetAttribute=Mock(return_value=0))
        cuda.module_get_function(None, 7, b'kernel')
        self.assertEqual(cuda.configure_shared_memory(8, 0), 98304)
        self.assertEqual(cuda.configure_shared_memory(8, 98304), 98304)
        cuda.lib.cuFuncSetAttribute.assert_called_once_with(8, 8, 98304)
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            cuda.configure_shared_memory(8, 16384)
        cuda.lib.cuModuleGetGlobal_v2 = Mock(return_value=500)
        cuda.module_get_function(None, 7, b'legacy')
        self.assertEqual(cuda.configure_shared_memory(8, 0), 0)
        self.assertEqual(cuda.configure_shared_memory(8, 16384), 16384)
        self.assertEqual(cuda.lib.cuFuncSetAttribute.call_count, 1)

    def test_launch_from_saved_metadata_and_physical_k_layout(self):
        kernel = runpy.run_path(str(EXAMPLE))[EXAMPLE.stem]
        metadata = compiler.parse_and_get_ast(kernel).metadata
        path = metadata.write(Path(self.directory.name) / 'metadata.json')
        launcher = runtime.build_launcher(path)
        q, k, v, out = self.inputs
        with launcher.launch_binary(self.hsaco, kvLen=11, O=out, Q=q, V=v, K=k, qLen=17, batch=BATCH) as launch:
            launch()
        self.assertEqual(self.events, ['load', 'lookup', 'launch', 'sync', 'unload'])
        with self.assertRaisesRegex(ValueError, 'shape/strides'):
            launcher.bind(q, k, v, out, 17, 12, BATCH)
        with self.assertRaisesRegex(ValueError, 'shape/strides'):
            launcher.bind(q, k, v, out, 17, 11, BATCH + 1)
        with self.assertRaisesRegex(ValueError, 'signed i64'):
            launcher.bind(q, k, v, out, 2**63, 11, BATCH)
        with self.assertRaisesRegex(TypeError, 'duplicate'):
            launcher.bind(q, Q=q)
        with self.assertRaisesRegex(TypeError, 'missing'):
            launcher.bind(Q=q)
        k.contiguous = False
        with self.assertRaisesRegex(ValueError, 'shape/strides'):
            launcher.bind(q, k, v, out, 17, 11, BATCH)

    def test_callable_kernel_builds_and_runs_without_metadata_file(self):
        from weft import load_kernel
        kernel = runpy.run_path(str(EXAMPLE))[EXAMPLE.stem]
        metadata = compiler.parse_and_get_ast(kernel).metadata
        metadata.write(self.hsaco.parent / 'metadata.json')
        compiled = load_kernel(self.hsaco)
        q, k, v, out = self.inputs
        commands = []
        def invoke(command, directory, log_name, timeout, env):
            commands.append(command)
            output = next((str(x).removeprefix('--output=') for x in command
                           if str(x).startswith('--output=')), command[-1])
            Path(output).write_text('artifact')
        with patch.object(compiler, '_invoke', side_effect=invoke):
            result = kernel[dict(stage="compile-run", compiler=self.hsaco, codegen=self.hsaco,
                                output_dir=self.hsaco.parent)](q, k, v, out, qLen=17, kvLen=11, batch=BATCH)
        self.assertIs(result, out)
        built = compiler.CompiledKernel.load(Path(commands[-1][-1]).parent)
        self.assertEqual(len(commands), 3)  # graph -> block -> LLVM -> HSACO
        self.assertEqual(commands[-1][0], 'bash')
        self.assertTrue(built.hsaco.is_file())
        self.assertIsNotNone(built.llvm_ir)
        self.assertEqual(self.events, ['load', 'lookup', 'launch', 'sync', 'unload'])
        self.events.clear()
        (self.hsaco.parent / 'metadata.json').unlink()
        # Run parses the DSL declaration, but never lowers/compiles the body.
        with patch('weft.compile_kernel', side_effect=AssertionError('must not compile')), \
             patch.object(compiler, 'ast_to_graphir', side_effect=AssertionError('must not lower')), \
             patch.object(compiler, '_invoke', side_effect=AssertionError('must not invoke tools')):
            offline = kernel[dict(stage='run', hsacopath=self.hsaco)]
            self.assertIs(offline(q, k, v, out, 17, 11, BATCH), out)
            self.assertEqual(replace(kernel.metadata, gpu_arch=built.metadata.gpu_arch), built.metadata)
            self.assertIs(offline(q, k, v, out, 17, 11, BATCH), out)
            compiled(q, k, v, out, 17, 11, BATCH)
        self.assertEqual(self.events, ['load', 'lookup', 'launch', 'sync', 'unload'] * 3)
        self.assertFalse((self.hsaco.parent / 'metadata.json').exists())

    def test_callable_binary_recomputes_dynamic_grid(self):
        from contextlib import contextmanager
        kernel = runpy.run_path(str(EXAMPLE))[EXAMPLE.stem]
        invoke = kernel[dict(stage='run', hsacopath=self.hsaco)]
        launches = []
        @contextmanager
        def loaded(binary, name, args, grid, block):
            yield lambda: launches.append((grid, block, *(arg.value for arg in args[4:])))
        with patch.object(runtime, 'loaded_hsaco', side_effect=loaded):
            for q_len, kv_len, batch in ((17, 11, 1), (129, 131, 3), (4100, 4097, 2)):
                q, k, v, out = [Tensor(length=n, batch=batch) for n in (q_len, kv_len, kv_len, q_len)]
                invoke(q, k, v, out, q_len, kv_len, batch)
        self.assertEqual(launches, [([32, 1, 1], [128, 1, 1], 17, 11, 1),
                                    ([192, 1, 1], [128, 1, 1], 129, 131, 3),
                                    ([2112, 1, 1], [128, 1, 1], 4100, 4097, 2)])

    def test_run_ignores_stale_or_invalid_metadata_file(self):
        kernel = runpy.run_path(str(EXAMPLE))[EXAMPLE.stem]
        path = self.hsaco.parent / 'metadata.json'
        path.write_text('invalid stale JSON')
        with patch('weft.metadata.KernelMetadata.read', side_effect=AssertionError('must not read sidecar')):
            result = kernel[dict(stage='run', hsacopath=self.hsaco)](*self.inputs, 17, 11, BATCH)
        self.assertIs(result, self.inputs[3])
        self.assertEqual(path.read_text(), 'invalid stale JSON')
        self.assertEqual(self.events, ['load', 'lookup', 'launch', 'sync', 'unload'])

    def test_invocation_benchmark_reuses_last_arguments_without_compiling(self):
        kernel = runpy.run_path(str(EXAMPLE))[EXAMPLE.stem]
        invoke = kernel[dict(stage='run', hsacopath=self.hsaco)]
        with self.assertRaisesRegex(RuntimeError, 'successful'):
            invoke.benchmark(lambda: None)
        q, k, v, out = self.inputs
        self.assertIs(invoke(Q=q, K=k, V=v, O=out, qLen=17, kvLen=11, batch=BATCH), out)
        def benchmark(baseline, launch, warmup, repeat):
            self.assertEqual((warmup, repeat), (0, 2))
            launch()
            launch()
            return baseline(), [2.0, 3.0], [1.0, 1.5]
        self.events.clear()
        with patch('weft.compile_kernel', side_effect=AssertionError('must not compile')), \
             patch.object(runtime, 'benchmark_attention', side_effect=benchmark):
            self.assertEqual(invoke.benchmark(lambda: 'reference', warmup=0, repeat=2),
                             ('reference', [2.0, 3.0], [1.0, 1.5]))
        self.assertEqual(self.events, ['load', 'lookup', 'launch', 'launch', 'sync', 'unload'])
        with self.assertRaises(ValueError):
            invoke(Q=q, K=k, V=v, O=out, qLen=17, kvLen=12, batch=BATCH)
        with self.assertRaisesRegex(RuntimeError, 'successful'):
            invoke.benchmark(lambda: None)

    def test_outputs_return_none_single_tensor_or_tuple_in_declared_order(self):
        from weft import load_kernel, KernelMetadata
        kernel = runpy.run_path(str(EXAMPLE))[EXAMPLE.stem]
        q, k, v, out = self.inputs
        for outputs, expected in (((), None), (('O',), out), (('O', 'Q'), (out, q))):
            with self.subTest(outputs=outputs):
                metadata = replace(kernel.metadata, outputs=outputs)
                metadata = KernelMetadata.from_dict(metadata.to_dict())
                built = load_kernel(self.hsaco, metadata=metadata)
                actual = built(q, k, v, O=out, qLen=17, kvLen=11, batch=BATCH)
                if isinstance(expected, tuple):
                    self.assertEqual(actual, expected)
                else:
                    self.assertIs(actual, expected)

    def test_metadata_driven_arbitrary_scalar_argument_order(self):
        from weft.metadata import KernelArgument, KernelMetadata
        import weft.language as fr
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
        self.use_single_batch_inputs()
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
