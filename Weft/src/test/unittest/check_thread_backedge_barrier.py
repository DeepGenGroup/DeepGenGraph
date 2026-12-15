#!/usr/bin/env python3
"""ThreadIR reader handoff elision: hazards, task SSA, and cyclic ownership."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from check_shared_cross_iteration import fixture as planned_fixture, run as plan, simulate

TOOL = Path(__file__).resolve().parents[1] / 'build/test/ThreadTilingTest'
PASS = '--weft-thread-elide-backedge-barrier'


def run(source, *flags):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/'input.mlir'
        path.write_text(source)
        result = subprocess.run([str(TOOL), str(path), '--allow-unregistered-dialect',
                                 '--verify-each', *flags], text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        return result.stdout, result.stderr


def fixture(loop='affine', prefix='', tail='', exit_prefix='', head=True,
            drain=True, marker=True, bound='4', step=1):
    header = (f'affine.for %iv = 0 to {bound} step {step}' if loop == 'affine' else
              'scf.for %iv = %zero to %bound step %step')
    return f'''module {{
func.func @kernel(%shm: memref<64xi32, 3>, %gm: memref<64xi32, 1>, %bound: index)
attributes {{thread_num = 64 : i32{', weft.cross_bn_k0 = "shared-plan-v1"' if marker else ''}}} {{
  %zero = arith.constant 0 : index
  %step = arith.constant {step} : index
  %c0 = arith.constant 0 : i32
  %c16 = arith.constant 16 : i32
  %c64 = arith.constant 64 : i32
  %tid = gpu.thread_id x
  %done = weft.async_task_completed : !weft.async_task
  %result = {header} iter_args(%task = %done) -> (!weft.async_task) {{
    {prefix}
    {'weft.wait_buffer_ready %task : !weft.async_task' if head else ''}
    %read = memref.load %shm[%zero] : memref<64xi32, 3>
    gpu.barrier
    {tail}
    {loop}.yield %done : !weft.async_task
  }} {{weft.cross_bn_k0}}
  {exit_prefix}
  {'weft.wait_buffer_ready %result : !weft.async_task' if drain else ''}
  return
}}
}}
'''


class ThreadBackedgeBarrier(unittest.TestCase):
    def check(self, source, allowed):
        before, _ = run(source)
        after, log = run(source, PASS)
        self.assertEqual('removed 1 per iteration' in log, allowed, log)
        self.assertEqual(after.count('gpu.barrier'), before.count('gpu.barrier') - int(allowed))
        self.assertEqual(after.count('weft.wait_buffer_ready'), before.count('weft.wait_buffer_ready'))
        self.assertEqual(after.count('weft.async_copy_gm_to_shm'), before.count('weft.async_copy_gm_to_shm'))
        again, _ = run(after, PASS)
        self.assertEqual(again, after, 'pass must be idempotent')
        return after

    def test_affine_scf_zero_single_dynamic_and_step(self):
        for loop in ('affine', 'scf'):
            for bound in ('0', '1', '4', '%bound'):
                for step in (1, 3):
                    with self.subTest(loop=loop, bound=bound, step=step):
                        self.check(fixture(loop, bound=bound, step=step), True)

    def test_register_only_exit_reduction(self):
        self.check(fixture(exit_prefix='''
          %peer, %valid = gpu.shuffle xor %c0, %c16, %c64 : i32
          %sum = arith.addi %peer, %c0 : i32
        '''), True)

    def test_uniform_outer_branch_and_divergent_rejection(self):
        for loop in ('affine', 'scf'):
            for predicate, allowed in (('%bound', True), ('%tid', False)):
                source = fixture(loop).replace('  %result =',
                    f'  %guard = arith.cmpi slt, %zero, {predicate} : index\n'
                    '  scf.if %guard {\n  %result =', 1)
                source = source.replace('  return', '  }\n  return', 1)
                with self.subTest(loop=loop, predicate=predicate):
                    self.check(source, allowed)

    def test_memory_dma_unknown_effects_and_control_rejected(self):
        hazards = [
            '%bad = memref.load %shm[%zero] : memref<64xi32, 3>',
            'memref.store %c0, %shm[%zero] : memref<64xi32, 3>',
            'memref.store %c0, %gm[%zero] : memref<64xi32, 1>',
            '%copy = weft.async_copy_gm_to_shm %gm to %shm {alignment = 16 : i64} : memref<64xi32, 1>, memref<64xi32, 3> -> !weft.async_task',
            '"test.unknown"() : () -> ()',
            'scf.execute_region { scf.yield }',
        ]
        for place in ('prefix', 'tail', 'exit_prefix'):
            for hazard in hazards:
                with self.subTest(place=place, hazard=hazard):
                    self.check(fixture(**{place: hazard}), False)

    def test_requires_plan_head_uniformity_and_matching_drain(self):
        for source in (fixture(marker=False), fixture(head=False), fixture(drain=False),
                       fixture(bound='%tid'),
                       fixture().replace('weft.wait_buffer_ready %task', 'weft.wait_buffer_ready %done'),
                       fixture().replace('weft.wait_buffer_ready %result', 'weft.wait_buffer_ready %done'),
                       fixture().replace('shared-plan-v1', 'sum-anchor-v1')):
            with self.subTest(source=source):
                self.check(source, False)

    def test_readiness_barrier_is_not_a_reader_barrier(self):
        self.check(fixture().replace('    gpu.barrier',
                   '    weft.wait_buffer_ready %done : !weft.async_task'), False)

    def test_legacy_exporter_rejects_removed_option(self):
        result = subprocess.run([str(TOOL.with_name('LegacyLLVMExportTest')),
                                 '--elide-backedge-barrier=1', '/dev/null'],
                                text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('backedge barrier elision moved to ThreadIR', result.stderr)

    def test_real_execution_plan_and_ownership(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'plan.mlir'
            for loop in ('affine', 'scf'):
                for trips, step, dynamic, lower in ((0,1,False,0), (1,1,False,0),
                        (4,1,False,0), (4,3,False,0), (4,1,True,0), (4,1,False,2)):
                    with self.subTest(loop=loop, trips=trips, step=step, dynamic=dynamic, lower=lower):
                        source, _ = plan(path, planned_fixture(trips, step, loop, dynamic, lower=lower))
                        after = self.check(source, True)
                        for bound in ((0, 1, 3, 4) if dynamic else (None,)):
                            simulate(after, bound)
                        lowered, _ = run(after, '--weft-lower-async-copy')
                        self.assertNotIn('!weft.async_task', lowered)
                        before_lowering, _ = run(source, '--weft-lower-async-copy')
                        self.assertEqual(lowered.count('gpu.barrier'), before_lowering.count('gpu.barrier') - 1)

    def test_guarded_execution_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'guarded.mlir'
            source = planned_fixture(dynamic=True).replace('affine.for %iv =',
                '%guard = arith.cmpi slt, %c0, %bound : index\n'
                'scf.if %guard {\naffine.for %iv =', 1)
            source = source.replace('} {weft.cross_iteration_plan}',
                                    '} {weft.cross_iteration_plan}\n} else {\n}', 1)
            planned, _ = plan(path, source)
            after = self.check(planned, True)
            for bound in (0, 1, 4):
                simulate(after, bound)


if __name__ == '__main__':
    unittest.main()
