"""Contracts for independent stages, persisted metadata and JSON tuning."""
import ast
from copy import copy
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from weft import (CompiledKernel, PipelineConfig, ast_to_graphir, autotune,
                   compile_candidates, parse_and_get_ast)
from weft import compiler

EXAMPLE = Path(__file__).resolve().parents[1] / 'examples/mha_causal_dynshape.py'


class StagedCompilerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = runpy.run_path(str(EXAMPLE))
        cls.kernel = cls.example[EXAMPLE.stem]

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.tool = self.directory / 'compiler'
        self.tool.touch()
        self.commands = []

    def invoke(self, command, directory, log_name, timeout, env):
        self.commands.append((command, env))
        output = next((str(x).removeprefix('--output=') for x in command
                       if str(x).startswith('--output=')), command[-1])
        Path(output).write_text('artifact')

    def graph(self):
        return ast_to_graphir(parse_and_get_ast(self.kernel), output_dir=self.directory)

    def test_parse_does_not_lower_body_and_ast_is_consumed(self):
        broken = copy(self.kernel)
        broken._ast = self.kernel.ast
        broken._ast.body = ast.parse('unsupported_python_call()').body
        parsed = parse_and_get_ast(broken)
        self.assertEqual(parsed.metadata.name, EXAMPLE.stem)
        self.assertEqual([a.abi for a in parsed.metadata.arguments],
                         ['pointer'] * 4 + ['i64'] * 3)
        with self.assertRaises(ValueError):
            ast_to_graphir(parsed, output_dir=self.directory)
        parsed.ast.body = [ast.copy_location(ast.Pass(), parsed.ast.body[0])]
        compiled = ast_to_graphir(parsed, output_dir=self.directory)
        self.assertNotIn('weftgraph.gemm', compiled.graph_ir.read_text())
        reopened = CompiledKernel.load(compiled.directory)
        self.assertIsNone(reopened.module)
        self.assertEqual(reopened.metadata, compiled.metadata)
        self.assertEqual(reopened.launch_config(qLen=129, kvLen=11, batch=3)['gridDims'],
                         [2 * self.example['H'] * 3, 1, 1])
        self.assertTrue((compiled.directory / 'kernel.ast.txt').is_file())

    def test_pipeline_json_and_rebuild_failure_invalidates_artifacts(self):
        path = self.directory / 'pipeline.json'
        path.write_text(json.dumps({'options': {'math': 'approx', 'qk-tile': 64},
                                    'environment': {'WEFT_GM_TO_SHM_MODE': 'async'}}))
        compiled = self.graph()
        with patch.object(compiler, '_invoke', side_effect=self.invoke):
            compiler.graphir_to_llvmir(compiled, compiler=self.tool, pipeline=path)
        flags, env = self.commands[-1]
        self.assertIn('--qk-tile=64', flags)
        self.assertIn('--math=approx', flags)
        self.assertNotIn('--math=strict', flags)
        for key in ('mask-add-bypass', 'local-reduce', 'defer-lane-sum'):
            self.assertIn(f'--{key}=approx', flags)
        self.assertEqual(env['WEFT_GM_TO_SHM_MODE'], 'async')
        with patch.object(compiler, '_invoke', side_effect=compiler.KernelBuildError('failed')):
            with self.assertRaises(compiler.KernelBuildError):
                compiler.graphir_to_llvmir(compiled, compiler=self.tool)
        reopened = CompiledKernel.load(compiled.directory)
        self.assertEqual(reopened.completed_stage, 'graph_ir')
        self.assertIsNone(reopened.llvm_ir)
        self.assertIsNone(reopened.hsaco)

    def test_pipeline_math_defaults_and_boolean_flags(self):
        config = PipelineConfig.load({'options': {
            'math': 'approx', 'local-reduce': 'legal', 'defer-lane-sum': 'off',
            'uniform-masks': True, 'fuse-mask-add': False,
        }})
        flags = config.flags(3)
        self.assertIn('--mask-add-bypass=approx', flags)
        self.assertIn('--local-reduce=legal', flags)
        self.assertIn('--defer-lane-sum=off', flags)
        self.assertNotIn('--local-reduce=approx', flags)
        self.assertNotIn('--defer-lane-sum=approx', flags)
        self.assertIn('--uniform-masks=1', flags)
        self.assertIn('--fuse-mask-add=0', flags)
        self.assertNotIn('mask-add-bypass', config.options)
        for mode in ('strict', 'mmac', 'mmac-exp2', 'mmac-recip'):
            flags = PipelineConfig({'math': mode}).flags(3)
            self.assertFalse(any(flag.endswith('=approx') for flag in flags))

    def test_a100_causal_lazy_rebase_preserves_row_ownership(self):
        if not compiler.DEFAULT_COMPILER.is_file():
            self.skipTest('requires weftc')
        # With 128 rows on four warps, block_repeat and warp_inst_unroll
        # can both produce a 4x1 register tile but assign different rows.
        built = compiler.compile_kernel(self.kernel, stage='llvm', gpu_arch='sm_80',
                                        compiler=compiler.DEFAULT_COMPILER,
                                        output_dir=self.directory)
        log = (built.directory / 'block-to-llvm.log').read_text()
        self.assertRegex(log, r'Block lazy softmax base: scaled-state=[1-9]')
        self.assertIn('@llvm.nvvm.vote.any.sync', built.llvm_ir.read_text())
        self.assertGreater(built.metadata.dynamic_shared_bytes, 0)
        self.assertLessEqual(built.metadata.dynamic_shared_bytes,
                             self.kernel.options['shm_max_budget'])

    def test_shared_memory_tracks_final_storage_across_targets(self):
        if not compiler.DEFAULT_COMPILER.is_file():
            self.skipTest('requires weftc')
        kernel = runpy.run_path(str(EXAMPLE.with_name('gemm_dyn_shape.py')))['Gemm']
        for arch, override, budget, static, dynamic in (
                ('sm_80', {}, 131072, 0, 16384),
                ('sm_80', {}, 8192, 0, 8192),  # Reject double buffering, then retry.
                ('sm_80', {'dynamic-shm': False}, 131072, 16384, 0),
                ('gfx936', {}, 131072, 16384, 0)):
            with self.subTest(arch=arch, override=override, budget=budget):
                kernel.options['shm_max_budget'] = budget
                config = PipelineConfig.load(kernel.options['pipeline'])
                config.options.update({'dump-llvm-passes': False, **override})
                built = compiler.compile_kernel(kernel, stage='llvm', gpu_arch=arch,
                                               pipeline=config, output_dir=self.directory)
                metadata = CompiledKernel.load(built.directory).metadata
                self.assertEqual(metadata, built.metadata)
                self.assertEqual(metadata.gpu_arch, arch)
                self.assertEqual(metadata.dynamic_shared_bytes, dynamic)
                self.assertEqual(metadata.static_shared_bytes, static)
                ir = built.llvm_ir.read_text()
                self.assertIn('!weft.shared_memory', ir)
                if dynamic:
                    self.assertRegex(ir, r'@__weft_dynamic_shared = external .*addrspace\(3\) global \[0 x i8\]')
                    self.assertIn('@__weft_dynamic_shared_bytes', ir)
                    self.assertNotIn('@shm_', ir)
                else:
                    self.assertIn('@shm_', ir)
                    self.assertNotIn('@__weft_dynamic_shared', ir)

    def test_pass_managed_scheduling(self):
        internal = {'prefetch-packets', 'retain-fragment-words',
                    'pv-interleave', 'lazy-softmax-base', 'local-reduce-tree',
                    'uniform-masks', 'defer-lane-max',
                    'workgroup-query-axis', 'workgroup-head-axis',
                    'k-lds-prefetch', 'k-tail-prefetch', 'selective-address-hoist',
                    'qk-init-mov64', 'interleave-pv-packs',
                    'relative-mask-immediates', 'causal-mask'}
        for path in EXAMPLE.parent.rglob('*.json'):
            self.assertFalse(internal & json.loads(path.read_text()).get('options', {}).keys(), path)
        for path in EXAMPLE.parent.glob('*.pipeline*.json'):
            flags = PipelineConfig.load(path).flags(3)
            self.assertFalse(internal & {flag[2:].split('=')[0] for flag in flags}, path)
        for group in ('global-prefetch', 'fragment-retention', 'lds-prefetch',
                      'address-hoist', 'acc-init-mov64', 'pv-pack-interleave',
                      'relative-mask-immediates', 'causal-mask'):
            config = PipelineConfig({'ablate': group, 'pipeline-optimize': False})
            self.assertIn(f'--ablate={group}', config.flags(3))
            self.assertIn('--pipeline-optimize=0', config.flags(3))

    def test_workgroup_axes_survive_io_specialization(self):
        weftc = EXAMPLE.parents[2] / 'build/bin/weftc'
        if not weftc.is_file():
            self.skipTest('requires weftc')
        # Stop at FragmentIR to check the early reorder path without GPU codegen.
        # The causal example now computes its own flattened workgroup order.
        path = EXAMPLE.with_name('mha_noncausal_dynshape.py')
        kernel = runpy.run_path(str(path))[path.stem]
        built = compiler.compile_kernel(kernel, stage='block_ir', compiler=weftc,
                                        output_dir=self.directory, gpu_arch='gfx936')
        config = PipelineConfig.load(kernel.options['pipeline'])
        dump = self.directory / 'fragment.mlir'
        result = subprocess.run(
            [weftc, '--input_ir=weft.block_ir', f'--input={built.block_ir}',
             '--output=kernel.ll', *config.flags(3), '--cpsat-export=problem.json',
             f'--cpsat-dump-ir={dump}', '--cpsat-stop-after=1'],
            cwd=self.directory, text=True, capture_output=True, timeout=60,
            env={**os.environ, 'GPU_ARCH': 'gfx936', **config.environment})
        self.assertEqual(result.returncode, 0, result.stderr)
        group = config.options['workgroup-group-size']
        self.assertTrue(f'weft.workgroup_order = array<i64: {group}, 0, 1,' in dump.read_text(),
                        'expected query=x and head=y after IO specialization')

    def test_target_arch_reaches_llvm_passes_and_resumed_codegen(self):
        with patch.object(compiler, '_invoke', side_effect=self.invoke):
            compiled = compiler.compile_kernel(self.kernel, stage='llvm', gpu_arch='gfx942',
                                               compiler=self.tool, output_dir=self.directory,
                                               env={'GPU_ARCH': 'gfx936'})
            self.assertEqual(self.commands[-1][1]['GPU_ARCH'], 'gfx942')
            reopened = CompiledKernel.load(compiled.directory)
            with patch.dict(os.environ, {'GPU_ARCH': 'gfx936'}):
                compiler.graphir_to_llvmir(reopened, compiler=self.tool)
                self.assertEqual(self.commands[-1][1]['GPU_ARCH'], 'gfx942')
                compiler.llvmir_to_binary(reopened, codegen=self.tool)
                self.assertEqual(self.commands[-1][1]['GPU_ARCH'], 'gfx942')

    def test_standalone_lowering_records_arch_for_codegen(self):
        compiled = self.graph()
        with patch.object(compiler, '_invoke', side_effect=self.invoke):
            compiler.graphir_to_llvmir(compiled, compiler=self.tool, env={'GPU_ARCH': 'gfx942'})
            self.assertEqual(self.commands[-1][1]['GPU_ARCH'], 'gfx942')
            compiler.llvmir_to_binary(compiled, codegen=self.tool)
            self.assertEqual(self.commands[-1][1]['GPU_ARCH'], 'gfx942')

    def test_pipeline_optimize_ablation(self):
        preset = PipelineConfig.load(self.kernel.options['pipeline'])
        self.assertFalse({'pipeline-optimize', 'v-double-buffer', 'cross-bn-k0'}
                         & preset.options.keys())
        space = {'options': {'pipeline-optimize': [True, False]}}
        configs = autotune(space)(copy(self.kernel)).autotune.configs(preset)
        enabled, disabled = (cfg.flags(3) for cfg in configs)
        self.assertCountEqual(enabled, [*preset.flags(3), '--pipeline-optimize=1'])
        self.assertCountEqual(disabled, [*preset.flags(3), '--pipeline-optimize=0'])

    def test_direct_compile_and_relocated_bundle_resume_without_frontend(self):
        with patch.object(compiler, '_invoke', side_effect=self.invoke), \
             patch('weft.runtime._torch', side_effect=AssertionError('compile imported torch')):
            llvm = self.kernel[dict(stage='compile', compiler=self.tool, output_dir=self.directory,
                                    gpu_arch='gfx936')]()
        self.assertIsInstance(llvm, Path)
        compiled = CompiledKernel.load(llvm.parent)
        self.assertEqual(compiled.completed_stage, 'llvm')
        self.assertTrue(compiled.llvm_ir.is_file())
        self.assertTrue((compiled.directory / 'GenHsaco.sh').is_file())
        manifest = json.loads((compiled.directory / 'build.json').read_text())
        self.assertEqual(manifest['pipeline'], PipelineConfig.load(self.kernel.options['pipeline']).to_dict())
        self.assertTrue(all(not Path(p).is_absolute() for p in manifest['artifacts'].values()))
        for legacy in (False, True):
            if legacy:
                manifest['artifacts'] = {k: str(compiled.directory / v)
                                         for k, v in manifest['artifacts'].items()}
                (compiled.directory / 'build.json').write_text(json.dumps(manifest))
            moved = self.directory / ('legacy' if legacy else 'moved')
            shutil.copytree(compiled.directory, moved)
            reopened = CompiledKernel.load(moved)
            self.assertEqual(reopened.llvm_ir, moved / 'kernel.ll')
            self.commands.clear()
            with patch.object(compiler, '_invoke', side_effect=self.invoke), \
                 patch.object(compiler, 'graphir_to_llvmir', side_effect=AssertionError('weftc')):
                compiler.llvmir_to_binary(reopened, codegen=self.tool)
            self.assertEqual(len(self.commands), 1)
            self.assertEqual(self.commands[0][0][0], 'bash')
            self.assertEqual(reopened.hsaco, moved / 'kernel.hsaco')

    def test_new_execution_stages_validate_options_and_missing_binary(self):
        for options in ({'stage': 'invalid'}, {'stage': 'run'},
                        {'stage': 'compile', 'hsaco': 'ignored.hsaco'}):
            with self.subTest(options=options), self.assertRaises(ValueError), \
                 patch('weft.compile_kernel', side_effect=AssertionError('must not compile')):
                self.kernel(**options)
        compiled = self.graph()
        compiled.skip_reasons.append('toolchain unavailable')
        with patch('weft.compile_kernel', return_value=compiled), \
             self.assertRaisesRegex(compiler.KernelBuildError, 'toolchain unavailable'):
            self.kernel(stage='compile-run')

    def test_call_pipeline_overrides_decorator_default(self):
        pipeline = {'options': {'qk-tile': 16}}
        with patch.object(compiler, '_invoke', side_effect=self.invoke):
            llvm = self.kernel(stage='compile', compiler=self.tool,
                                output_dir=self.directory, pipeline=pipeline)
        self.assertEqual(json.loads((llvm.parent / 'build.json').read_text())['pipeline'],
                         PipelineConfig.load(pipeline).to_dict())

    def test_bracket_options_are_independent_and_do_not_compile_until_called(self):
        options = dict(stage='compile', compiler=self.tool, output_dir=self.directory)
        with patch('weft.compile_kernel', side_effect=AssertionError('eager compilation')):
            invoke = self.kernel[options]
            run = self.kernel[dict(stage='run', hsacopath='missing.hsaco')]
        options['stage'] = 'run'
        with patch.object(compiler, '_invoke', side_effect=self.invoke):
            llvm = invoke(None, None, None, None, 17, 11)
        self.assertEqual(CompiledKernel.load(llvm.parent).completed_stage, 'llvm')
        with self.assertRaisesRegex(RuntimeError, 'successful'):
            invoke.benchmark(lambda: None)
        with self.assertRaises(compiler.KernelBuildError):
            run()
        for invalid in ('compile', (1, 32, 1), {'grid': (1, 32, 1)}, {'stgae': 'compile'},
                        {'stage': 'run', 'metadata': 'metadata.json'}):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                self.kernel[invalid]
        with self.assertRaisesRegex(TypeError, 'duplicate'):
            invoke(stage='compile-run')
        with self.assertRaisesRegex(ValueError, 'only one'):
            self.kernel[dict(stage='run', hsaco='a', hsacopath='b')]()


    def test_pipeline_rejects_routing_geometry_and_malformed_values(self):
        for data in ({'options': {'output': 'elsewhere'}}, {'options': {'threads': 64}},
                     {'options': {'math': []}}, {'unknown': {}}, {'options': []},
                     {'environment': {'PATH': '/bad'}}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                PipelineConfig.load(data)

    def test_compiler_environment_is_late_bound_and_explicit_path_wins(self):
        alternate = self.directory / 'alternate compiler'
        alternate.touch()
        # Import already happened, and even bracket configuration precedes the
        # environment change: resolution must happen when compiling.
        invoke = self.kernel[dict(stage='compile', output_dir=self.directory)]
        with patch.dict(os.environ, WEFT_EXE_PATH=str(self.tool)), \
             patch.object(compiler, '_invoke', side_effect=self.invoke):
            invoke()
            self.assertEqual(self.commands[-1][0][0], self.tool)
            invoke(env={'WEFT_EXE_PATH': str(alternate)})
            self.assertEqual(self.commands[-1][0][0], alternate)
            self.kernel(stage='compile', compiler=alternate, output_dir=self.directory)
            self.assertEqual(self.commands[-1][0][0], alternate)
        with patch.dict(os.environ, WEFT_EXE_PATH=str(self.directory / 'missing')), \
             patch.object(compiler, '_invoke') as backend:
            with self.assertRaisesRegex(compiler.KernelBuildError, 'WEFT_EXE_PATH'):
                invoke()
            backend.assert_not_called()  # No silent fallback from an invalid override.

    def test_compiler_discovery_prefers_build_bin_then_legacy_then_path(self):
        preferred = self.directory / 'build/bin/weftc'
        legacy = self.directory / 'build/src/weftc'
        on_path = self.directory / 'tools/weftc'
        for path in (preferred, legacy, on_path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('#!/bin/sh\nexit 0\n')
            path.chmod(0o755)
        with patch.object(compiler, 'DEFAULT_COMPILER', preferred), \
             patch.object(compiler, 'LEGACY_COMPILER', legacy):
            env = {'WEFT_EXE_PATH': '', 'PATH': str(on_path.parent)}
            self.assertEqual(compiler._resolve_compiler(env=env), preferred)
            preferred.unlink()
            self.assertEqual(compiler._resolve_compiler(env=env), legacy)
            legacy.unlink()
            self.assertEqual(compiler._resolve_compiler(env=env), on_path)
        self.assertEqual(compiler._resolve_compiler('~/build/bin/weftc'),
                         Path.home() / 'build/bin/weftc')

    def test_copied_frontend_compiles_without_a_repository(self):
        python_root = self.directory / 'frontend/python'
        shutil.copytree(EXAMPLE.parents[1] / 'weft', python_root / 'weft',
                        ignore=shutil.ignore_patterns('__pycache__'))
        examples = python_root / 'examples'
        examples.mkdir()
        shutil.copyfile(EXAMPLE, examples / EXAMPLE.name)
        shutil.copyfile(EXAMPLE.with_name('attention.causal.pipeline.json'),
                        examples / 'attention.causal.pipeline.json')
        backend = self.directory / 'backend/build/bin/weftc'
        backend.parent.mkdir(parents=True)
        backend.write_text(
            f'#!{sys.executable}\n'
            'from pathlib import Path\nimport sys\n'
            'output = next(x.split("=", 1)[1] for x in sys.argv if x.startswith("--output="))\n'
            'Path(output).write_text("backend artifact")\n')
        backend.chmod(0o755)
        codegen = self.directory / 'external GenHsaco.sh'
        codegen.write_text('#!/bin/sh\nexit 0\n')
        work = self.directory / 'work'
        work.mkdir()
        env = {**os.environ, 'PYTHONPATH': str(python_root), 'GPU_ARCH': 'gfx936',
               'WEFT_EXE_PATH': str(backend), 'WEFT_CODEGEN_PATH': str(codegen)}
        result = subprocess.run(
            [sys.executable, str(examples / EXAMPLE.name), '--stage', 'compile'],
            cwd=work, env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        manifests = list((work / 'weft-build').glob('*/build.json'))
        self.assertEqual(len(manifests), 1)
        manifest = json.loads(manifests[0].read_text())
        self.assertEqual(manifest['compiler'], str(backend))
        self.assertEqual(manifest['completed_stage'], 'llvm')
        self.assertEqual((manifests[0].parent / 'GenHsaco.sh').read_text(), codegen.read_text())

    def test_codegen_environment_and_explicit_override(self):
        script = self.directory / 'external-codegen.sh'
        script.touch()
        compiled = self.graph()
        with patch.object(compiler, '_invoke', side_effect=self.invoke):
            compiler.graphir_to_llvmir(compiled, compiler=self.tool)
            compiler.llvmir_to_binary(compiled, env={'WEFT_CODEGEN_PATH': str(script)})
            self.assertEqual(self.commands[-1][0][1], script)
            compiler.llvmir_to_binary(compiled, codegen=self.tool,
                                     env={'WEFT_CODEGEN_PATH': str(script)})
            self.assertEqual(self.commands[-1][0][1], self.tool)

    def test_optional_toolchain_and_binary_failure(self):
        compiled = self.graph()
        with patch.object(compiler, '_invoke', side_effect=self.invoke):
            compiler.graphir_to_llvmir(compiled, compiler=self.tool)
        with patch.object(compiler, '_invoke') as invoke:
            compiler.llvmir_to_binary(compiled, toolchain=compiler.Toolchain(None, None, 'gfx936'))
        invoke.assert_not_called()
        self.assertEqual(compiled.completed_stage, 'llvm')
        self.assertIn('LLVM_DIR/llc', compiled.skip_reasons[0])
        self.assertIsNone(compiled.hsaco)
        script = self.directory / 'codegen.sh'
        script.touch()
        with patch.object(compiler, '_invoke', side_effect=self.invoke):
            compiler.llvmir_to_binary(compiled, toolchain=compiler.Toolchain(None, None, 'gfx936'),
                                      codegen=script)
        self.assertEqual(compiled.completed_stage, 'hsaco')
        self.assertEqual(compiled.skip_reasons, [])
        with patch.object(compiler, '_invoke', side_effect=compiler.KernelBuildError('bad target')):
            with self.assertRaisesRegex(compiler.KernelBuildError, 'bad target'):
                compiler.llvmir_to_binary(compiled, codegen=script)
        self.assertIsNone(CompiledKernel.load(compiled.directory).hsaco)

    def test_autotune_cartesian_product_and_isolated_builds(self):
        space = self.directory / 'space.json'
        space.write_text(json.dumps({'options': {'qk-tile': [32, 64], 'vo-tile': [32, 64]}}))
        kernel = autotune(space)(copy(self.kernel))
        with patch.object(compiler, '_invoke', side_effect=self.invoke):
            builds = compile_candidates(kernel, pipeline={'options': {'math': 'approx'}},
                                        stage='llvm', compiler=self.tool, output_dir=self.directory)
        self.assertEqual(len({b.directory for b in builds}), 4)
        options = [json.loads((b.directory / 'build.json').read_text())['pipeline']['options']
                   for b in builds]
        self.assertEqual([(x['qk-tile'], x['vo-tile']) for x in options],
                         [(32, 32), (32, 64), (64, 32), (64, 64)])
        self.assertTrue(all(x['math'] == 'approx' for x in options))
        with self.assertRaisesRegex(ValueError, 'nonempty'):
            list(autotune({'options': {'qk-tile': []}})(copy(self.kernel)).autotune.configs())


if __name__ == '__main__':
    unittest.main()
