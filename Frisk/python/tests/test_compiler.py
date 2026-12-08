"""Contracts for independent stages, persisted metadata and JSON tuning."""
import ast
from copy import copy
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

from frisk import (CompiledKernel, PipelineConfig, ast_to_graphir, autotune,
                   compile_candidates, parse_and_get_ast)
from frisk import compiler

EXAMPLE = Path(__file__).resolve().parents[1] / 'examples/mha_attention_causal_dynshape.py'


class StagedCompilerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = runpy.run_path(str(EXAMPLE))
        cls.kernel = cls.example['Attn_p2']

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
        self.assertEqual(parsed.metadata.name, 'Attn_p2')
        self.assertEqual([a.abi for a in parsed.metadata.arguments],
                         ['pointer'] * 4 + ['i64', 'i64'])
        with self.assertRaises(ValueError):
            ast_to_graphir(parsed, output_dir=self.directory)
        parsed.ast.body = [ast.copy_location(ast.Pass(), parsed.ast.body[0])]
        compiled = ast_to_graphir(parsed, output_dir=self.directory)
        self.assertNotIn('friskgraph.gemm', compiled.graph_ir.read_text())
        reopened = CompiledKernel.load(compiled.directory)
        self.assertIsNone(reopened.module)
        self.assertEqual(reopened.metadata, compiled.metadata)
        self.assertEqual(reopened.launch_config(qLen=129, kvLen=11)['gridDims'], [2, 32, 1])
        self.assertTrue((compiled.directory / 'kernel.ast.txt').is_file())

    def test_pipeline_json_and_rebuild_failure_invalidates_artifacts(self):
        path = self.directory / 'pipeline.json'
        path.write_text(json.dumps({'options': {'math': 'approx', 'qk-tile': 64},
                                    'environment': {'FRISK_GM_TO_SHM_MODE': 'async'}}))
        compiled = self.graph()
        with patch.object(compiler, '_invoke', side_effect=self.invoke):
            compiler.graphir_to_llvmir(compiled, compiler=self.tool, pipeline=path)
        flags, env = self.commands[-1]
        self.assertIn('--qk-tile=64', flags)
        self.assertIn('--math=approx', flags)
        self.assertNotIn('--math=strict', flags)
        self.assertEqual(env['FRISK_GM_TO_SHM_MODE'], 'async')
        with patch.object(compiler, '_invoke', side_effect=compiler.KernelBuildError('failed')):
            with self.assertRaises(compiler.KernelBuildError):
                compiler.graphir_to_llvmir(compiled, compiler=self.tool)
        reopened = CompiledKernel.load(compiled.directory)
        self.assertEqual(reopened.completed_stage, 'graph_ir')
        self.assertIsNone(reopened.llvm_ir)
        self.assertIsNone(reopened.hsaco)

    def test_pipeline_rejects_routing_geometry_and_malformed_values(self):
        for data in ({'options': {'output': 'elsewhere'}}, {'options': {'threads': 64}},
                     {'options': {'math': []}}, {'unknown': {}}, {'options': []},
                     {'environment': {'PATH': '/bad'}}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                PipelineConfig.load(data)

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
            compiler.llvmir_to_binary(compiled, codegen=script)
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

    def test_example_skips_launch_without_binary_and_without_hip(self):
        compiled = self.graph()
        compiled.skip_reasons.append('binary unavailable')
        with patch('frisk.compile_kernel', return_value=compiled), \
             patch('frisk.runtime.hip_available') as probe:
            report = self.example['run'](stage='launch', q_len=17, kv_len=11)
        probe.assert_not_called()
        self.assertIn('launch skipped: no binary was generated', report['skip_reasons'])
        compiled.hsaco = self.directory / 'fake.hsaco'
        compiled.completed_stage = 'hsaco'
        with patch('frisk.compile_kernel', return_value=compiled), \
             patch('frisk.runtime.hip_available', return_value=(False, 'no GPU')):
            report = self.example['run'](stage='launch', q_len=17, kv_len=11)
        self.assertIn('launch skipped: no GPU', report['skip_reasons'])

    def test_example_tuning_without_gpu_does_not_select_winner(self):
        report = self.example['run'](stage='graph_ir', q_len=17, kv_len=11,
                                    output_dir=self.directory,
                                    tune_space={'options': {'qk-tile': [32, 64]}})
        self.assertEqual(len(report['candidates']), 2)
        self.assertIsNone(report['best_directory'])

    def test_tuning_selects_only_passing_runs_and_records_failures(self):
        tune = self.example['_tune']
        results = [RuntimeError('compile failed'),
                   {'passed': True, 'kernel_median_ms': 2.0, 'directory': 'slower'},
                   {'passed': False, 'kernel_median_ms': 0.1, 'directory': 'wrong'},
                   {'passed': True, 'kernel_median_ms': 1.0, 'directory': 'best'}]
        with patch.dict(tune.__globals__, run=lambda **kwargs: next_result(results)):
            report = tune({'output_dir': self.directory, 'pipeline': None,
                           'tune_space': {'options': {'qk-tile': [16, 32, 64, 128]}}})
        self.assertEqual(report['best_directory'], 'best')
        self.assertEqual(report['candidates'][0]['error'], 'compile failed')


def next_result(results):
    result = results.pop(0)
    if isinstance(result, Exception):
        raise result
    return result


if __name__ == '__main__':
    unittest.main()
