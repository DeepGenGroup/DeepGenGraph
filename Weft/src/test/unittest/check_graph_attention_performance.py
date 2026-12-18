#!/usr/bin/env python3
"""Graph attention: SSA rebase/layouts, dynamic IO scheduling and LLVM numerics.

Build WeftGraphOpt/ThreadTilingTest first. --llvm accepts the noncausal example's
256-thread kernel (group-size=32, reverse=0). The delayed-DMA model checks values
and readiness, not GPU timing or independently scheduled waves.
"""
import argparse
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
BUILD = ROOT / 'Weft/build/src'
LAZY = '--weft-block-lazy-softmax-base'
SPECIALIZE = '--weft-specialize-block-io=bypass-zero-score-add=true'


def run(tool, source, *passes):
    p = subprocess.run([str(tool), '--verify-each', *passes], input=source,
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr[-8000:]
    return p.stdout, p.stderr


def contracts():
    source = (ROOT / 'Weft/src/test/weft_graph_causal_dynshape.mlir').read_text()
    source = source.replace('to min affine_map<()[s0, s1, s2] -> (s0 * 128 + 128, s1, s2)>()[%bx, %qLen, %kvLen]',
                            'to affine_map<(d0) -> (d0)>(%kvLen)')
    source = source.replace('        %next_q = arith.addi %qi, %c1 : index\n'
                            '        %future = arith.cmpi ule, %next_q, %kj : index\n', '')
    source = source.replace('        %masked = arith.ori %future, %tail : i1\n', '')
    source = source.replace('scf.if %masked', 'scf.if %tail')
    tool = BUILD / 'test/ThreadTilingTest'
    block, _ = run(BUILD / 'test/WeftGraphOpt', source, '--cse', '--lower-weft-graph')
    tiled, _ = run(tool, block, '--weft-op-fuse=allow-reassociation=true',
                   '--weft-tile-attention=qk-tile=32 vo-tile=32 allow-reassociation=true')
    optimized, log = run(tool, tiled, LAZY)
    assert 'scaled-state=5' in log, log
    assert 'weft.lazy_softmax_base' in optimized
    assert 'Whole softmax NaN elimination: row-max=1' in log, log
    assert 'weft.nan_propagate' not in optimized
    preserved, preserved_log = run(tool, tiled, LAZY + '=eliminate-nan-guards=false')
    assert preserved.count('weft.nan_propagate') == 1
    assert 'Whole softmax NaN elimination:' not in preserved_log
    assert run(tool, optimized, LAZY)[0] == run(tool, optimized)[0]

    # A whole-softmax proof cannot tolerate observers of intermediate weights
    # (including after f32 -> f16 conversion) or unnormalized PV products.
    for pattern in (r'(%\w+) = weft.cast .*? -> (memref<128x128xf16[^>]*>)',
                    r'(%\w+) = weft.gemm\(.*? -> (memref<128x32xf32[^>]*>)'):
        observations = list(re.finditer(pattern, tiled))
        assert observations, pattern
        observed = observations[-1]
        extra = tiled.replace('module {', f'module {{\nfunc.func private @observe({observed[2]})', 1)
        extra = extra.replace(observed[0], observed[0] +
                              f'\nfunc.call @observe({observed[1]}) : ({observed[2]}) -> ()', 1)
        rejected, rejected_log = run(tool, extra, LAZY)
        assert 'scaled-state=' not in rejected_log and 'Whole softmax NaN elimination:' not in rejected_log
        assert rejected.count('weft.nan_propagate') == tiled.count('weft.nan_propagate')
    for attr in ('strictfp', 'llvm.optnone'):
        protected = tiled.replace('thread_num = 256 : i32', f'thread_num = 256 : i32, {attr}')
        assert protected != tiled
        rejected, rejected_log = run(tool, protected, LAZY)
        assert 'Whole softmax NaN elimination:' not in rejected_log
        assert rejected.count('weft.nan_propagate') == tiled.count('weft.nan_propagate')
    unnormalized = tiled.replace('weft.div', 'weft.add')
    assert unnormalized != tiled
    rejected, rejected_log = run(tool, unnormalized, LAZY)
    assert 'Whole softmax NaN elimination:' not in rejected_log
    assert rejected.count('weft.nan_propagate') == tiled.count('weft.nan_propagate')
    print('PASS whole-softmax NaN proof, opt-out, intermediate observers, '
          'normalization requirement and protected functions', flush=True)

    # Swapped SSA slots and extra observers must not authorize rebasing.
    line = next(x for x in tiled.splitlines() if 'affine.yield' in x and x.count('vector<') == 6)
    operands = re.findall(r'%\w+', line.split(' : ')[0])
    swapped = line.replace(', '.join(operands), ', '.join([*operands[:4], operands[5], operands[4]]))
    swapped_outputs = line.replace(', '.join(operands),
                                   ', '.join([operands[1], operands[0], *operands[2:]]))
    duplicate_max = line.replace(', '.join(operands),
                                ', '.join([*operands[:4], operands[5], operands[5]]))
    for bad in [tiled.replace(line, swapped), tiled.replace(line, swapped_outputs),
                tiled.replace(line, duplicate_max),
                tiled.replace('module {', 'module {\nfunc.func private @observe(vector<128x1xf32>)')
                     .replace(line, f'      func.call @observe({operands[-1]}) : (vector<128x1xf32>) -> ()\n{line}')]:
        rejected, log = run(tool, bad, LAZY)
        assert 'scaled-state=' not in log and 'weft.lazy_softmax_base' not in rejected, log
    # Existing mutable-carrier BlockIR must continue to match.
    legacy, log = run(tool, (ROOT / 'blockIR_noncausal.mlir').read_text().replace('frisk.', 'weft.'),
                      '--weft-op-fuse=allow-reassociation=true',
                      '--weft-tile-attention=qk-tile=32 vo-tile=32 allow-reassociation=true', LAZY)
    assert 'scaled-state=5' in log, log
    print('PASS SSA/legacy lazy rebase, swapped states, escaped maximum and idempotence', flush=True)

    # Exercise both representations of the same scalar choice.
    for name, text in [('if', optimized), ('select', re.sub(
            r'(%\w+) = scf.if (%\w+) -> \(f32\) \{\s*scf.yield (%\w+) : f32\s*'
            r'} else \{\s*scf.yield (%\w+) : f32\s*}',
            r'\1 = arith.select \2, \3, \4 : f32', optimized))]:
        peeled, _ = run(tool, text, '--weft-peel-masked-loop-tails')
        cleared, log = run(tool, peeled, SPECIALIZE)
        assert 'score-masks-folded=1' in log and 'zero-score-adds-bypassed=1' in log, log
        assert 'Incomplete tile IO: 5 full-copy alternatives proven unreachable' in log, log
        assert cleared.count('weft.mask starts') == 1, 'tail mask must survive'
        unchanged, log = run(tool, text, SPECIALIZE)
        assert 'score-masks-folded=0' in log, 'unpeeled dynamic loop is not complete'
        # A score limit unrelated to the KV loop cannot use the IO proof.
        wrong_limit = re.sub(r'(arith.cmpi uge, %\w+, )%arg5', r'\1%arg4', peeled)
        assert wrong_limit != peeled
        _, log = run(tool, wrong_limit, SPECIALIZE)
        assert 'score-masks-folded=0' in log, log
        _, log = run(tool, peeled, '--weft-specialize-block-io=bypass-zero-score-add=false')
        assert 'score-masks-folded=1' in log and 'zero-score-adds-bypassed=0' in log, log
        print(f'PASS {name} complete-key mask, tail/unrelated-length rejection and strict +0', flush=True)

    # An apparently constant selected arm must not erase an effect in the
    # scalar region. Check this before any canonicalizer can move that effect.
    effectful = optimized.replace('scf.yield %cst_1 : f32',
                                 'gpu.barrier\n          scf.yield %cst_1 : f32')
    assert effectful != optimized
    _, log = run(tool, effectful, '--weft-peel-masked-loop-tails', SPECIALIZE)
    assert 'score-masks-folded=0' in log, log
    print('PASS effectful mask is not discarded', flush=True)


def codegen(path, logpath):
    sys.path.insert(0, str(ROOT / 'script'))
    from analyze_attention_codegen import llvm_report
    log = logpath.read_text()
    for marker in ('Block lazy softmax base: scaled-state=5',
                   'Invariant tail inputs: 4 tiles reuse retained values',
                   # The production pipeline retains the four-step QK loop
                   # until after IO specialization: one K copy plus four V.
                   'Incomplete tile IO: 5 full-copy alternatives proven unreachable',
                   'Incomplete tile IO: 8 planned alternatives folded',
                   'score-masks-folded=1', 'zero-score-adds-bypassed=1',
                   'AutoPipeline cross-iteration plan:', 'Cross BN K0 plan: buffer=',
                   '8 groups, 256 inputs, 4 chains (approx)',
                   'Whole softmax NaN elimination: row-max=1, propagation=denominator',
                   '32 fragments, mode=pv',
                   'Thread elide backedge barrier: removed 1 per iteration'):
        assert marker in log, marker
    # Removing the DMA arm before planning changes K's fallback layout and
    # revives expensive inverse-address arithmetic. Keep the planned layout.
    assert log.count('axis=1 pack=1 rows=0 xor=7:4,8:5, '
                     'copy=16B/256threads/2rounds copy=0B/256threads/0rounds') == 4
    report = llvm_report(path.read_text())
    assert report['total']['dma64'] == 0
    assert report['total']['conditional_branches'] <= 36
    loops = report['repeated_mma_regions']
    assert len(loops) == 1 and loops[0]['mma'] == 256, loops
    assert loops[0]['dma128'] == 16, loops  # Four 8 KiB slices each for K and V.
    assert loops[0]['barriers'] <= 8 and loops[0]['global_loads'] == 0, loops
    assert loops[0]['lane_shuffles'] == 4, loops
    assert loops[0]['dma_resources'] <= 4, loops
    assert loops[0]['loop_carried_dma_offsets'] == 0, loops
    assert llvm_report(path.read_text())['total']['lane_shuffles'] == 80
    text = path.read_text()
    assert 'Scalar NaN guards:' not in log
    assert '@llvm.vector.reduce.fmaximum' not in text
    assert not re.search(r'fcmp (?:ord|uno)\b', text), 'redundant NaN guards remain'
    assert not re.search(r'\b(?:nnan|ninf)\b', text), 'NaN/Inf propagation must remain defined'
    # Only dispatch remapping needs runtime division. Q/V tail layout inverses
    # must fold over the complete thread domain despite their dynamic origins.
    assert len(re.findall(r'\b[su]div\b', text)) <= 1, 'tail layout inverse was not simplified'
    assert not re.search(r'bitcast <\d+ x i1>', text), 'bounds guards must not pack vector i1s'
    print('PASS complete GraphIR pipeline: rebase, mask elimination, K0 overlap, '
          f"{loops[0]['barriers']} barriers per KV iteration", flush=True)


def numerics(path, nan_baseline=None):
    import numpy as np
    from check_auto_pipeline_attention import DelayedDMA
    from check_attention_llvm_numerics import split_args
    from check_tail_loop_specialization import check_steady_loop

    class Model(DelayedDMA):
        def __init__(self, *args, **kwargs):
            self.q_bytes = 0
            super().__init__(*args, **kwargs)

        def memory(self, ptr, ty, write=None):
            if write is None and np.any(self.active):
                addresses = ptr[self.active]
                if np.all(addresses // (1 << 32) == 1):
                    self.q_bytes += len(addresses) * self.size(ty)
            return super().memory(ptr, ty, write)

        def call(self, body):
            queries = (self.q_len + 127) // 128
            base = self.block // 32 * 32
            width = min(32, queries - base)
            linear = base * 32 + self.head * width + self.block - base
            for axis, value in zip('xyz', (linear % queries, linear // queries, 0)):
                if f'@llvm.amdgcn.workgroup.id.{axis}(' in body:
                    return np.full(self.t, value, dtype=np.int64)
            if '@llvm.vector.reduce.fmaximum.' in body:
                args = re.search(r'@llvm.vector.reduce.fmaximum.[\w.]+\((.*)\)', body)[1]
                return np.maximum.reduce(self.typed(args), axis=1)
            if '@llvm.vector.reduce.fmax.' in body:
                args = re.search(r'@llvm.vector.reduce.fmax.[\w.]+\((.*)\)', body)[1]
                return np.fmax.reduce(self.typed(args), axis=1)
            if '@llvm.maximum.' in body:
                args = re.search(r'@llvm.maximum.[\w.]+\((.*)\)', body)[1]
                return np.maximum(*[self.typed(x) for x in split_args(args)])
            return super().call(body)

    text = path.read_text()
    rng = np.random.default_rng(42)
    for ql, kl, head, block, kind in [(17, 11, 31, 0, 'random'), (129, 129, 0, 1, 'random'),
            (128, 256, 0, 0, 'random'), (4096, 4096, 31, 31, 'random'),
            (4100, 4100, 31, 32, 'random'), (4100, 4100, 0, 0, 'random'),
            (4100, 4096, 31, 32, 'random'), (129, 4100, 31, 1, 'zero'),
            (129, 129, 31, 1, 'zero'), (128, 512, 0, 0, 'rebase')]:
        q = rng.normal(size=(32, ql, 128)).astype(np.float16)
        k = rng.normal(size=(32, kl, 128)).astype(np.float16)
        v = rng.normal(size=k.shape).astype(np.float16)
        if kind == 'zero':
            q.fill(0); k.fill(0); v.fill(1)
        elif kind == 'rebase':
            q.fill(1)
            k[:] = np.repeat(np.array([-16, -16, 1, 1], np.float16), 128)[None, :, None]
        model = Model(text, q, k, v, head=head, block=block, scalar_args=(ql, kl))
        if ql == 17:
            check_steady_loop(model.blocks)
        model.q_len = ql
        start, end = block * 128, min(block * 128 + 128, ql)
        with np.errstate(all='ignore'):
            result = model.run().reshape(q.shape)
        scores = q[head, start:end].astype(np.float32) @ k[head].astype(np.float32).T / np.sqrt(128)
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        expected = weights @ v[head].astype(np.float32) / weights.sum(axis=1, keepdims=True)
        actual = result[head, start:end].astype(np.float32)
        np.testing.assert_allclose(actual, expected, atol=.01, rtol=.01)
        untouched = np.ones(q.shape, dtype=bool); untouched[head, start:end] = False
        assert np.isnan(result[untouched]).all(), 'stores escaped the selected tile/head'
        assert not model.pending
        assert model.q_bytes == (end - start) * 128 * 2, \
            f'Q must be read once across main and tail: {model.q_bytes}'
        print(f'PASS {kind} q={ql} kv={kl} head={head} block={block}: '
              f'error={np.max(abs(actual-expected)):.6g}, Q_bytes={model.q_bytes}, '
              f'overlapped MMA={model.overlapped_mma}', flush=True)

    if nan_baseline:
        baseline = nan_baseline.read_text()
        # Three KV tiles exercise initial poisoning, a loop-carried NaN, and
        # the one-element masked tail. Other rows share the rebase wave.
        ql, kl = 128, 257
        for kind in ('q_nan', 'k_nan_first', 'k_nan_middle', 'k_nan_tail',
                     'v_nan', 'q_inf', 'scores_neg_inf', 'large_finite'):
            q = rng.normal(size=(32, ql, 128)).astype(np.float16)
            k = rng.normal(size=(32, kl, 128)).astype(np.float16)
            v = rng.normal(size=k.shape).astype(np.float16)
            if kind == 'q_nan': q[0, 7, 5] = np.nan
            elif kind.startswith('k_nan'):
                k[0, {'k_nan_first': 0, 'k_nan_middle': 128, 'k_nan_tail': 256}[kind], 5] = np.nan
            elif kind == 'v_nan': v[0, 128, 3] = np.nan
            elif kind == 'q_inf': q[0, 7, 5] = np.inf
            elif kind == 'scores_neg_inf': q.fill(1); k.fill(-np.inf)
            elif kind == 'large_finite':
                q.fill(1); k[:, :128] = -16; k[:, 128:] = 1
                # Force a NaN row to coexist with finite rows that rebase.
                q[0, 7, 5] = np.nan
            results = []
            for ir in (baseline, text):
                model = Model(ir, q, k, v, head=0, block=0, scalar_args=(ql, kl))
                model.q_len = ql
                with np.errstate(all='ignore'):
                    results.append(model.run().reshape(q.shape)[0].astype(np.float32))
                assert not model.pending
            before, after = results
            np.testing.assert_array_equal(np.isnan(after), np.isnan(before))
            np.testing.assert_allclose(after, before, atol=.01, rtol=.01, equal_nan=True)
            if kind in ('q_nan', 'q_inf', 'large_finite'):
                assert np.isnan(after[7]).all() and np.isfinite(np.delete(after, 7, axis=0)).all()
            elif kind == 'v_nan':
                assert np.isnan(after[:, 3]).all() and np.isfinite(np.delete(after, 3, axis=1)).all()
            else:
                assert np.isnan(after).all()
            print(f'PASS NaN/Inf baseline equivalence: {kind}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--llvm', type=Path)
    parser.add_argument('--compile-log', type=Path)
    parser.add_argument('--nan-baseline', type=Path)
    args = parser.parse_args()
    contracts()
    if args.llvm:
        if args.compile_log:
            codegen(args.llvm, args.compile_log)
        numerics(args.llvm, args.nan_baseline)
