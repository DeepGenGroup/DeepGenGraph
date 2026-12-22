#!/usr/bin/env python3
"""Execute the explicit split-D example's exported LLVM using the CPU lane model.

Usage: OPENBLAS_NUM_THREADS=1 python3 check_explicit_split_d.py kernel.ll
Checks addresses, Q preload ordering, delayed DMA, MMAC/softmax numerics and
empty rows. This does not model independent waves or GPU performance.
"""
import json
from pathlib import Path
import re
import sys

import numpy as np

from check_attention_llvm_numerics import split_args
from check_auto_pipeline_attention import DelayedDMA
from check_packed_lds_banks import multiplicity

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'script'))
from analyze_attention_codegen import llvm_report


class Model(DelayedDMA):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen_k = False
        self.k0_issues = []
        self.q_reads = 0
        self.check_banks = False
        self.b64_phases = [0, 0]
        self.peak_shuffles = []

    def memory(self, ptr, ty, write=None):
        if write is None:
            regions = np.asarray(ptr)[self.active] >> 32
            # Only the Q preload and K use ordinary b64 reads in this
            # full-tile fixture. V uses a collective matrix instruction.
            if self.check_banks and ty == '<4 x half>' and np.all(regions == 0):
                assert self.active.all()
                for phase in ptr.reshape(-1, 16):
                    assert multiplicity(phase, 8) == 2, phase
                    self.b64_phases[int(self.seen_k)] += 1
            if np.any(regions == 1):
                assert not self.seen_k, "Q global load occurred after KV processing began"
                self.q_reads += 1
            if self.issuing and np.any(regions == 2):
                # K has 128 half elements per row. Record the MMAC count
                # when a packet of the first 32 columns is issued.
                if np.all(np.asarray(ptr)[self.active] % 256 < 64):
                    self.k0_issues.append(self.mmac_count)
            self.seen_k |= bool(np.any(regions == 2))
        return super().memory(ptr, ty, write)

    def call(self, body):
        # The QK half of each full tile ends after 128 of its 256 MMACs.
        if '@llvm.amdgcn.ds.bpermute(' in body and self.mmac_count % 256 == 128:
            self.peak_shuffles.append((self.mmac_count // 256, int(self.active.sum())))
        if '@llvm.amdgcn.workgroup.id.x(' in body:
            return np.full(self.t, self.block, dtype=np.int64)
        if '@llvm.amdgcn.workgroup.id.y(' in body:
            return np.full(self.t, self.head, dtype=np.int64)
        if '@llvm.vector.reduce.fmaximum.' in body:
            operands = re.search(r'@llvm\.vector\.reduce\.fmaximum\.[\w.]+\((.*)\)', body)[1]
            return np.maximum.reduce(self.typed(operands), axis=1)
        if '@llvm.maximum.' in body:
            operands = re.search(r'@llvm\.maximum\.[\w.]+\((.*)\)', body)[1]
            return np.maximum(*[self.typed(x) for x in split_args(operands)])
        return super().call(body)


def check_pv_overlap(text):
    # The first 32 RTZ pairs pack the full-tile P. The peeled tail has
    # another set, so only inspect the window within the first 32 pairs.
    packs = [m.start() for m in re.finditer('v_cvt_pkrtz_f16_f32', text)]
    assert len(packs) >= 32, 'missing packed P conversions'
    window = text[packs[0]:packs[31]]
    assert '@llvm.hcu.ds.read.m32x16.b16' in window, 'V reads delayed until after P packing'
    assert 'v_mmac_f32' in window, 'PV updates delayed until after P packing'
    print('PASS V reads and PV MMAC overlap P packing')


def check_relative_mask(text):
    comparisons = re.findall(r'icmp (slt|sgt) <64 x i32> [^,]+, <(i32 [^>]+)>', text)
    assert {pred for pred, _ in comparisons} == {'slt', 'sgt'}, 'missing relative mask'
    if '@llvm.smin.v2i32(' in text:
        assert len(comparisons) == len(re.findall(r'icmp s[lg]t <64 x i32>', text)), \
            'partial tile still compares against a column vector'
    for _, rhs in comparisons:
        offsets = [int(x) for x in re.findall(r'i32 (-?\d+)', rhs)]
        assert len(offsets) == 64 and min(offsets) >= 0 and max(offsets) < 64, offsets
    print('PASS relative mask comparisons use immediates in [0, 63]')


def check_noncausal_loop(text, schedule, defer):
    from check_attention_loop import check_prefetch_offsets
    assert 'score-masks-folded=1' in schedule and 'zero-score-adds-bypassed=1' in schedule
    assert re.search(rf'Attention loop: .*addresses=[1-9]\d* qk-init=16 defer-max={int(defer)} ', schedule)
    assert text.count('v_mov_b64_e32') == 32
    check_prefetch_offsets(text, 256)
    vote = text.index('call i64 @llvm.amdgcn.ballot.i64(')
    shuffle = text.index('call i32 @llvm.amdgcn.ds.bpermute(')
    if defer:
        assert vote < shuffle and 'br i1' in text[vote:shuffle]
    else:
        assert shuffle < vote
    print(f'PASS noncausal mask, DMA offsets, QK init and scalar max (defer={defer})')


def check(text, k_dma=None, auto_rows=False, defer=None, check_tail=False, cross_loop=None):
    noncausal = '@mha_noncausal_dynshape_tileD(' in text
    pools = re.findall(r'^@\w+ = .*addrspace\(3\) global \[(\d+) x i8\]', text, re.M)
    assert pools and sum(map(int, pools)) <= 16384, f'expected at most 16 KiB shared, got {pools}'
    print(f'Shared pool: {sum(map(int, pools))} bytes', flush=True)
    report = llvm_report(text)
    loops = report['repeated_mma_regions']
    assert len(loops) == 1, f'expected one full-tile KV loop, got {loops}'
    loop = loops[0]
    assert loop['lane_shuffles'] == 4, loop  # row max only; sum is at exit
    assert loop['mma'] == 256 and loop['barriers'] == 8, loop
    # Per-slice alignment fallbacks introduce inner loops and prevent the
    # attention scheduler from recognizing the full-tile KV loop.
    assert loop['global_loads'] == 0, loop
    transfers = loop['dma64'], loop['dma128']
    # Static SCC counts include both alternative K0 branches. Dynamic
    # packet counts and the exact overlap window are checked below.
    if cross_loop is None:
        cross_loop = transfers in ((0, 18), (20, 8))
    expected = {'128': (0, 18 if cross_loop else 16), '64': (20 if cross_loop else 16, 8)}
    if k_dma is None:
        assert transfers in expected.values(), loop
    else:
        assert transfers == expected['128' if k_dma == '128' else '64'], loop
    # The peeled KV tail should consume all four native PV accumulators.
    # Allow 4 exit sum shuffles, 8 tail reductions and 64 final O exchanges.
    total = report['total']
    assert total['mma'] == 2 * loop['mma'], total
    assert total['lane_shuffles'] - loop['lane_shuffles'] <= 4 + 8 + 64, total
    print('PASS single KV loop and native accumulator handoff to the tail', flush=True)
    # The current kernel takes batch after the two lengths. Older exports
    # specialize batch=1 and have only six arguments.
    params = re.search(r'^define amdgpu_kernel void @[\w.]+\((.*)\)', text, re.M)[1]
    dynamic_batch = len(split_args(params)) == 7
    rng = np.random.default_rng(20261211)
    # Includes KV tails, multiple KV iterations, query tails, unequal lengths,
    # completely masked rows, a zero-trip KV loop, distinct head data, the
    # reported 4096 case, and large score changes that force lazy rebasing.
    cases = [(17, 11, 31, 0), (129, 257, 7, 0), (129, 129, 0, 1),
             (257, 257, 7, 1), (257, 11, 0, 0), (257, 11, 0, 2),
             (1, 1, 0, 0), (33, 33, 2, 0), (384, 384, 7, 0),
             (128, 512, 0, 0),
             (4096, 4096, 7, 0)]
    if dynamic_batch and not noncausal:
        cases.extend([(1000, 1000, 0, 0), (4100, 4100, 0, 0)])
    if noncausal:
        cases.append((128, 384, 0, 0))
    for qlen, kvlen, head, block in cases:
        q = (rng.standard_normal((32, qlen, 128)) * 0.4).astype(np.float16)
        k = (rng.standard_normal((32, kvlen, 128)) * 0.4).astype(np.float16)
        v = rng.standard_normal((32, kvlen, 128)).astype(np.float16)
        if qlen == kvlen == 384:
            q.fill(1)
            k[:, :128] = 0
            k[:, 128:256] = 2
            k[:, 256:] = 4
        if (qlen, kvlen) == (128, 384):
            # First tile rebases, second skips the XOR rounds. In the last
            # tile just one key exceeds the limit for one query row.
            q.fill(0)
            q[:, 0] = 1
            k.fill(0)
            k[:, 319] = 16
        if (qlen, kvlen) == (128, 512):
            # Only one lane group owns nonzero mass in the first tile. The
            # second tile underflows; the third rebases far enough that old
            # mass underflows too. Local zero mass must not mean empty row.
            q.fill(1)
            k.fill(-64)
            k[:, 0] = -16
            k[:, 256:] = 1
        if qlen == kvlen == 33:
            # NaN in the first QK partial must survive the accumulation chain
            # and poison its output row even when row-max NaN guards are elided.
            q[:, -1, 0] = np.nan
        # Workgroup (0, 0, 0) accesses only batch zero. Exercise the true
        # flattened launch dimensions without allocating seven unused batches.
        batch = 8 if qlen in (1000, 4100) else 1
        scalars = (qlen, kvlen, batch) if dynamic_batch else (qlen, kvlen)
        model = Model(text, q, k, v, head=head, block=block, scalar_args=scalars,
                      buffers=[q, k, v, np.full_like(q, np.inf)])
        model.check_banks = auto_rows and qlen == kvlen == 384
        with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
            out = model.run().reshape(q.shape)
        assert not model.pending, 'outstanding DMA on kernel exit'
        if cross_loop and qlen == kvlen == 1000:
            rounds = 4 if loop['dma64'] else 2
            # The 104-row tail uses every packet round. Its K0 must be
            # pending throughout the preceding full tile's last 32 MMACs.
            starts = [0] + [i * 256 - 32 for i in range(1, 8)]
            assert model.k0_issues == [n for n in starts for _ in range(rounds)], model.k0_issues
            assert model.overlapped_mma == 8 * 256 - 32
            print('PASS tail K0 issued before the final full-tile matrix slice')
        if check_tail and qlen == kvlen == 33:
            # Only the peeled tile executes. K1..3 and V1..3 each cover
            # 32 MMACs even if the K-to-V handoff is scheduled separately.
            assert model.overlapped_mma >= 6 * 32, 'serialized tail DMA'
        if (qlen, kvlen) == (128, 384) and defer is not None:
            # All four waves, then none, then only the wave owning query 0.
            expected_waves = [(0, 256), (2, 64)] if defer else [(i, 256) for i in range(3)]
            assert model.peak_shuffles == [pair for pair in expected_waves for _ in range(4)]
        if model.check_banks:
            assert all(model.b64_phases), 'missing Q or K b64 reads'
            print('PASS two-way Q/K b64 phases', model.b64_phases)
        written = ~np.isinf(out)  # Keep written NaN rows observable.
        rows = written.all(axis=2)
        assert np.array_equal(written.any(axis=2), rows), 'partially written output row'
        heads = np.flatnonzero(rows.any(axis=1))
        assert len(heads) == 1, 'expected exactly one workgroup output head'
        h = heads[0]  # Workgroup ordering may remap the requested x/y indices.
        indices = np.flatnonzero(rows[h])
        assert len(indices) == min(128, qlen - indices[0]) and indices[0] % 128 == 0
        scores = q[h, indices].astype(np.float32) @ k[h].astype(np.float32).T / np.sqrt(128)
        mask = (np.ones_like(scores, dtype=bool) if noncausal else
                np.arange(kvlen)[None, :] <= indices[:, None] + kvlen - qlen)
        scores = np.where(mask, scores, -np.inf)
        peak = np.max(scores, axis=1, keepdims=True)
        peak = np.where(np.isfinite(peak), peak, 0)
        weights = np.exp(scores - peak)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1)
        expected = weights @ v[h].astype(np.float32)
        actual = out[h, indices].astype(np.float32)
        np.testing.assert_allclose(actual, expected, atol=1e-2, rtol=1e-2)
        assert np.all(actual[~mask.any(axis=1)] == 0), 'empty rows must be exactly zero'
        if not noncausal and indices[-1] + kvlen - qlen < 0:
            assert model.mmac_count == 0, 'entirely masked block must skip the KV loop'
        assert model.q_reads > 0
        print(f'PASS qLen={qlen} kvLen={kvlen} head={h} rows={indices[0]}..{indices[-1]} '
              f'maxerror={np.nanmax(np.abs(actual - expected)):.6g} Q-read-packets={model.q_reads} '
              f'overlapped-MMAC={model.overlapped_mma}',
              flush=True)


if __name__ == '__main__':
    path = Path(sys.argv[1])
    text = path.read_text()
    build = path.with_name('build.json')
    block = path.with_name('kernel.block.mlir')
    log = path.with_name('block-to-llvm.log')
    check_tail = False
    cross_loop = None
    if block.exists() and log.exists() and 'weft.static_pipeline' in block.read_text():
        schedule = log.read_text()
        check_tail = 'Partial tile DMA: 12 prefix copies' in schedule
        if check_tail:
            cross_loop = 'Cross-loop DMA:' in schedule
            assert cross_loop, 'missing cross-loop opening DMA'
            assert llvm_report(text)['total']['global_loads'] == 0, 'unexpected ordinary tail load'
        for group in (0, 1):
            stream = f'Static group {group} double buffer: 4 slices, slot-bytes=8192'
            assert schedule.count(stream) >= (2 if check_tail else 1), stream
        assert 'Cross BN K0 plan: buffer=' in schedule
        assert 'Shared budget rollback' not in schedule
        print('PASS both static pipelines and cross-iteration K0 prefetch')
    options = {}
    defer = None
    if build.exists():
        manifest = json.loads(build.read_text())
        noncausal = manifest['kernel'] == 'mha_noncausal_dynshape_tileD'
        options = manifest['pipeline']['options']
        arch = manifest.get('target', {}).get('GPU_ARCH', 'gfx936')
        if (noncausal and log.exists() and arch == 'gfx936' and not options.get('ablate') and
                options.get('math') == 'approx' and options.get('llvm-opt') == 3 and
                options.get('wmma-layout') == '3.4' and options.get('register-lifetimes', True) and
                options.get('softmax-fragments') in ('pv', 'fragment') and
                options.get('lazy-softmax-base', 8) not in (0, '0', 'off') and
                options.get('k-dma', '128') == '128'):
            defer = options.get('defer-lane-max', True) not in (False, '0')
            check_noncausal_loop(text, log.read_text(), defer)
        if (not noncausal and block.exists() and log.exists() and options.get('causal-mask', 'auto') == 'auto' and
                options.get('ablate') != 'causal-mask'):
            finite = options.get('math') == 'approx' and 'weft.finite_scores' in block.read_text()
            mode = 'finite' if finite else 'i32'
            assert f'Causal mask lowering: mode={mode},' in log.read_text()
            if finite:
                assert re.search(r'direct-selects=[1-9]', log.read_text())
        expected = {'math': 'approx', 'llvm-opt': 3,
                    'softmax-fragments': 'fragment', 'rounding': 'rtz'}
        if (all(options.get(k) == v for k, v in expected.items()) and
                options.get('pv-guard-group', -1) == -1 and options.get('pv-interleave', 4) == 4 and
                options.get('lazy-softmax-base', 8) not in (0, '0', 'off') and
                not options.get('ablate') and arch == 'gfx936'):
            check_pv_overlap(text)
            if log.exists() and options.get('register-lifetimes', True):
                assert re.search(r'Attention loop: .*addresses=[1-9]\d* qk-init=16 .*pv-packs=1',
                                 log.read_text()), 'expected automatic BW1000 loop rewrites'
                assert text.count('v_mov_b64_e32') == 32
                schedule = log.read_text()
                if 'defer-lane-max' not in options and 'uniform-masks' not in options:
                    assert re.search(r'Attention loop: .*defer-max=[1-9]', schedule)
                    if not noncausal and options.get('mask-add-bypass', 'approx') == 'approx' and options.get('fuse-mask-add', True):
                        assert re.search(r'MaskAddBypassBlock: .*: [1-9]\d* groups', schedule)
                if 'pv-interleave' not in options:
                    assert re.search(r'width=auto \(2=\d+, 4=[1-9]', schedule)
                if 'lazy-softmax-base' not in options:
                    assert 'Block lazy softmax base: scaled-state=' in schedule
                if not noncausal and 'local-reduce-tree' not in options:
                    assert re.search(r'Local reduction trees: .*max-tree=[1-9]', schedule)
        if arch != 'gfx936' or options.get('ablate') == 'acc-init-mov64':
            assert 'v_mov_b64_e32' not in text
        if (not noncausal and arch == 'gfx936' and options.get('wmma-layout') == '3.4' and
                options.get('math') == 'approx' and options.get('llvm-opt') == 3 and
                options.get('causal-mask', 'auto') != 'off' and
                options.get('relative-mask-immediates', True) and not options.get('ablate')):
            check_relative_mask(text)
        if log.exists() and (arch != 'gfx936' or not options.get('relative-mask-immediates', True)
                             or options.get('ablate') == 'relative-mask-immediates'):
            assert 'Relative mask immediates:' not in log.read_text()
    auto_rows = (options.get('wmma-layout') == '3.4' and options.get('qk-tile') == 32
                 and options.get('swizzle-q', 'auto') == options.get('swizzle-k', 'auto') == 'auto'
                 and not options.get('shared-copy-constraints') and 'k-dma' not in options)
    if auto_rows and log.exists():
        schedule = log.read_text()
        for axis in (0, 1):
            assert f'axis={axis} pack=1 rows=0 xor=7:4,8:5, copy=16B/' in schedule
        assert 'buffer_load_dwordx2' not in text
        print('PASS automatic Q/K row XOR and full-width DMA')
    check(text, options.get('k-dma'), auto_rows, defer, check_tail, cross_loop)
