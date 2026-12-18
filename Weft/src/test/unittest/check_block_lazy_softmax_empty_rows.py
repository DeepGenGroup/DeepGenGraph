#!/usr/bin/env python3
"""Empty-row lazy softmax: matcher contracts and exported LLVM numerics.

Build weftc, WeftGraphOpt and ThreadTilingTest first. The CPU lane model
checks numerical results, DMA readiness and writes, not GPU performance.
"""
import argparse
import json
from pathlib import Path
import re
import runpy
import sys
import tempfile

from check_graph_attention_performance import BUILD, LAZY, ROOT, run

sys.path.insert(0, str(ROOT / 'Weft/python'))
from weft import compile_kernel


def contracts(work):
    kernel = runpy.run_path(str(ROOT / 'Weft/python/examples/mha_causal_dynshape.py'))['mha_causal_dynshape']
    compiled = compile_kernel(kernel, output_dir=work, stage='graph_ir')
    block, _ = run(BUILD / 'test/WeftGraphOpt', compiled.graph_ir.read_text(), '--cse', '--lower-weft-graph')
    tool = BUILD / 'test/ThreadTilingTest'
    tiled, _ = run(tool, block, '--weft-op-fuse=allow-reassociation=true',
                   '--weft-tile-attention=qk-tile=32 vo-tile=32 allow-reassociation=true')
    optimized, log = run(tool, tiled, LAZY)
    assert 'scaled-state=5' in log, log
    assert 'weft.softmax_rebase_delta' in optimized
    # Empty-row observations use an independent peak carrier, so deferring the
    # denominator never turns a lane with zero local mass into an empty row.
    assert optimized.count('weft.empty_row_peak') == 2
    required = next(line for line in optimized.splitlines() if 'weft.softmax_rebase_required' in line)
    delta = next(line for line in optimized.splitlines() if 'weft.softmax_rebase_delta' in line)
    state = re.search(r'weft.softmax_rebase_required %\w+, %\w+, (%\w+)', required)[1]
    assert f', {state} ' in delta
    state_uses = [line for line in optimized.splitlines() if re.search(re.escape(state) + r'\b', line)]
    assert len(state_uses) == 4, state_uses  # loop arg, predicate, delta, peak update
    assert any('weft.max' in line for line in state_uses)
    assert run(tool, optimized, LAZY)[0] == run(tool, optimized)[0]
    # The guard must remain; normal rows still have mass >= 1 after rebasing.
    guard = next(line for line in tiled.splitlines()
                 if 'weft.max' in line and 'weft.softmax_role' not in line)
    match = re.search(r'(%\w+) = weft.max (%[\w#]+), (%[\w#]+)(.*)', guard)
    assert match, guard
    name, lhs, rhs, suffix = match.groups()
    swapped = tiled.replace(guard, f'    {name} = weft.max {rhs}, {lhs}{suffix.replace("vector<128x1xf32>, f32", "f32, vector<128x1xf32>")}')
    assert 'scaled-state=5' in run(tool, swapped, LAZY)[1]
    one = re.search(r'(%\w+) = arith.constant 1\.000000e\+00 : f32', tiled)
    assert one
    rejected = [
        tiled.replace(one[0], one[0].replace('1.000000e+00', '2.000000e+00')),
        tiled.replace('-3.40282347E+38', '0.000000e+00'),
        tiled.replace('-3.40282347E+38', '-1.000000e+02'),
    ]
    # An observer of either raw or guarded mass invalidates the normalization proof.
    guard_type = re.search(r'-> (memref<[^>]+>|vector<[^>]+>)', guard)[1]
    for value, ty in ((name, guard_type), (lhs, 'vector<128x1xf32>')):
        extra = tiled.replace('module {', f'module {{\nfunc.func private @observe({ty})', 1)
        extra = extra.replace(guard, guard + f'\nfunc.call @observe({value}) : ({ty}) -> ()', 1)
        rejected.append(extra)
    for source in rejected:
        assert source != tiled
        after, log = run(tool, source, LAZY)
        assert 'scaled-state=' not in log, log
        assert after == run(tool, source)[0], 'rejection changed IR'
    print('PASS empty-row matcher, commuted guard, idempotence and observer rejection', flush=True)


def numerics(work, variants):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from check_gqa_dynamic_attention import GQAModel

    class ExampleModel(GQAModel):
        def __init__(self, *args, variant, **kwargs):
            self.variant = variant
            super().__init__(*args, **kwargs)

        def call(self, body):
            # SWA's prefill pipeline keeps query=x/head=y; MHA/GQA reorder.
            if self.variant == 'swa':
                for axis, value in zip('xyz', (self.block, self.head, 0)):
                    if f'@llvm.amdgcn.workgroup.id.{axis}(' in body:
                        return np.full(self.t, value, dtype=np.int64)
            return super().call(body)

    rng = np.random.default_rng(2026)
    for variant in variants:
        example = ROOT / f'Weft/python/examples/{variant}_attention_causal_dynshape.py'
        kernel = runpy.run_path(str(example))['Attn_p2']
        config = json.loads(kernel.options['pipeline'].read_text())
        exported = {}
        for mode in ('off', 8):
            config['options']['lazy-softmax-base'] = mode
            # The model uses the causal examples' standard workgroup mapping.
            compiled = compile_kernel(kernel, output_dir=work, stage='llvm', pipeline=config,
                                      compiler=ROOT / 'Weft/build/bin/weftc')
            log = (compiled.directory / 'block-to-llvm.log').read_text()
            assert ('Block lazy softmax base: scaled-state=5' in log) == (mode == 8)
            exported[mode] = compiled.llvm_ir.read_text()
            print(f'PASS {variant} compile lazy={mode}: {compiled.llvm_ir}', flush=True)
        cases = [
            (257, 1, 4, 0, 'random'),       # zero KV iterations
            (129, 127, 3, 0, 'random'),     # empty + populated rows in one wave
            (129, 127, 4, 1, 'zero'),       # query/key tails and GQA head boundary
            (127, 129, 31, 0, 'random'),
            (1, 1, 0, 0, 'negative'),
            (1, 1, 0, 0, 'nan'),
            (128, 512, 0, 0, 'rebase'),     # negative first peak, slow + fast paths
        ]
        if variant == 'swa':
            cases += [(1, 1024, 31, 0, 'negative'),  # nonzero first_kv, initially masked tile
                      (129, 1025, 4, 0, 'random')]
        for qlen, kvlen, head, block, kind in cases:
            heads = 8 if variant == 'gqa' else 32
            kvhead = head // (32 // heads)
            q = rng.normal(size=(32, qlen, 128)).astype(np.float16)
            k = rng.normal(size=(heads, kvlen, 128)).astype(np.float16)
            v = rng.normal(size=k.shape).astype(np.float16)
            if kind == 'zero':
                q.fill(0); k.fill(0); v.fill(1)
            elif kind == 'negative':
                q.fill(1); k.fill(-16)
            elif kind == 'nan':
                q[head].fill(np.nan)
            elif kind == 'rebase':
                q.fill(1)
                k[:] = np.repeat(np.array([-16, -16, 1, 1], np.float16), 128)[None, :, None]
            start, stop = block * 128, min((block + 1) * 128, qlen)
            rows = torch.arange(start, stop)[:, None] + kvlen - qlen
            keys = torch.arange(kvlen)[None, :]
            mask = keys <= rows
            if variant == 'swa':
                mask &= rows - keys < 512
            expected = F.scaled_dot_product_attention(
                torch.from_numpy(q[head, start:stop]).float(),
                torch.from_numpy(k[kvhead]).float(),
                torch.from_numpy(v[kvhead]).float(), attn_mask=mask).numpy()
            baseline = None
            for mode, llvm in exported.items():
                model = ExampleModel(llvm, q, k, v, head, block, variant=variant)
                with np.errstate(all='ignore'):
                    output = model.run().reshape(q.shape)
                actual = output[head, start:stop].astype(np.float32)
                np.testing.assert_allclose(actual, expected, atol=.01, rtol=.01)
                if kind == 'nan':
                    assert np.isnan(actual).all(), 'normalization must retain NaN propagation'
                else:
                    assert np.isfinite(actual).all()
                assert (actual[~mask.any(dim=1).numpy()] == 0).all()
                assert not model.pending
                writes = np.zeros(q.shape, dtype=bool)
                writes[head, start:stop] = True
                np.testing.assert_array_equal(model.written.reshape(q.shape), writes)
                assert np.isnan(output[~writes]).all()
                if baseline is not None:
                    np.testing.assert_allclose(actual, baseline, atol=.01, rtol=.01)
                baseline = actual
            print(f'PASS {variant} {qlen=} {kvlen=} {head=} {block=} {kind=}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--numerics', action='store_true')
    parser.add_argument('--variant', choices=('mha', 'gqa', 'swa'), action='append')
    parser.add_argument('--work-dir', type=Path)
    args = parser.parse_args()
    def check(work):
        contracts(work)
        if args.numerics:
            numerics(work, args.variant or ('mha', 'gqa', 'swa'))
    if args.work_dir:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        check(args.work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix='lazy-empty-') as directory:
            check(Path(directory))
