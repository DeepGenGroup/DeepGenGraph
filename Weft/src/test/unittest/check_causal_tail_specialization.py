#!/usr/bin/env python3
"""Causal tail specialization: main-loop scheduling and delayed-DMA numerics."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from check_attention_llvm_numerics import LLVMWorkgroupModel
from check_auto_pipeline_attention import DelayedDMA

ROOT = Path(__file__).resolve().parents[4]


def options():
    return [
        '--input-ir=weft.block_ir', '--pipeline=0', '--reorder=1', '--pack-shared=1',
        '--wmma-layout=3.3', '--math=approx', '--threads=256', '--block-warps=4,1',
        '--register-lifetimes=1', '--uniform-masks=1', '--prefetch-packets=1',
        '--fuse-mask-add=1', '--lds-reuse-words=0', '--dma-pack=useKPack',
        '--dma-export=asm128', '--qk-tile=32', '--vo-tile=32', '--llvm-opt=3',
        '--retain-fragment-words=32', '--pv-interleave=4', '--v-double-buffer=1',
        '--k-dma=64-swizzle', '--k-dma-arg=1', '--k-lds-prefetch=8',
        '--simplify-loop-control=1', '--mask-add-bypass=approx',
        '--defer-lane-sum=approx', '--local-reduce=approx', '--local-reduce-chains=4',
        '--local-reduce-min-inputs=16', '--local-reduce-ops=all', '--swizzle-q=off',
        '--swizzle-k=8:6', '--swizzle-v=off', '--workgroup-group-size=4',
        '--workgroup-reverse=1', '--workgroup-query-axis=x', '--workgroup-head-axis=y',
        '--softmax-fragments=pv', '--k-tail-prefetch=4', '--cross-bn-k0=1',
        '--hoist-lds-bases=1', '--hoist-lane-shuffles=1',
        '--lazy-softmax-base=8', '--softmax-cvt-pack=rtz',
        '--causal-mask=finite',
    ]


def source(sequence):
    text = (ROOT / 'blockIR_causal.mlir').read_text().replace('frisk.', 'weft.')
    text = text.replace('16777216', str(32 * sequence * 128))
    text = text.replace('524288', str(sequence * 128)).replace('4096', str(sequence))
    return re.sub(r'(gpu.block_id x \{range = )32',
                  lambda m: m[1] + str((sequence + 127) // 128), text)


def check_main_loop(blocks):
    # The peeled tail is acyclic after LLVM optimization. Inspect the cyclic
    # component containing MMA, excluding cold IO and final output handling.
    graph = {name: re.findall(r'label %([\w.]+)', '\n'.join(lines))
             for name, lines in blocks.items()}
    reachable = {}
    for start in graph:
        seen, pending = set(), list(graph[start])
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(graph[node])
        reachable[start] = seen
    components = {frozenset(n for n in reachable[k] if k in reachable[n]) for k in graph}
    repeated = ['\n'.join('\n'.join(blocks[k]) for k in component)
                for component in components]
    bodies = [body for body in repeated if 'v_mmac_f32' in body]
    assert len(bodies) == 1, 'expected one repeated full K/V loop'
    body = bodies[0]
    assert body.count('v_mmac_f32') == 256
    assert body.count('call void @llvm.amdgcn.s.barrier') <= 9
    assert not re.search(r'load .*ptr addrspace\(1\)', body), 'checked load in main loop'
    print('PASS causal main loop: 256 MMA, <=9 barriers, no synchronous global loads', flush=True)


def numerics(text, sequence):
    class Model(DelayedDMA):
        def __init__(self, *args, **kwargs):
            self.q_bytes = 0
            super().__init__(*args, **kwargs)

        def call(self, body):
            queries = (sequence + 127) // 128
            group_size = min(4, queries)
            logical = queries - 1 - self.block  # reverse dispatch
            start = logical // group_size * group_size
            width = min(group_size, queries - start)
            linear = start * 32 + self.head * width + logical - start
            if 'workgroup.id.x()' in body:
                return np.full(self.t, linear % queries, dtype=np.int64)
            if 'workgroup.id.y()' in body:
                return np.full(self.t, linear // queries, dtype=np.int64)
            if 'buffer_load_dwordx2' in body:
                self.issuing = True
                try:
                    return LLVMWorkgroupModel.call(self, body)
                finally:
                    self.issuing = False
            return super().call(body)

        def memory(self, ptr, ty, write=None):
            if write is None and np.any(self.active):
                live = ptr[self.active]
                if np.all(live // (1 << 32) == 1):
                    self.q_bytes += len(live) * self.size(ty)
            return super().memory(ptr, ty, write)

    rng = np.random.default_rng(42)
    last = (sequence - 1) // 128
    cases = [(0, 0), (31, min(1, last)), (0, max(0, last - 1)), (31, last)]
    for kind in ('random', 'zero', 'rebase'):
        q, k, v = [rng.normal(size=(1, 32, sequence, 128)).astype(np.float16)
                   for _ in range(3)]
        if kind == 'zero':
            q.fill(0); k.fill(0); v.fill(1)
        elif kind == 'rebase':
            q.fill(1); k[:, :, :128].fill(-1)
            k[:, :, 128:last * 128].fill(1); k[:, :, last * 128:].fill(2)
        for head, block in dict.fromkeys(cases):
            model = Model(text, q, k, v, threads=256, head=head, block=block)
            if kind == 'random' and head == 0 and block == 0 and sequence > 256:
                check_main_loop(model.blocks)
            actual = model.run().reshape(q.shape)
            assert not model.pending, 'outstanding DMA at kernel exit'
            start, end = block * 128, min((block + 1) * 128, sequence)
            scores = (q[0, head, start:end].astype(np.float32) @
                      k[0, head, :end].astype(np.float32).T / np.sqrt(128))
            scores[np.arange(end)[None, :] > np.arange(start, end)[:, None]] = -np.inf
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            expected = weights @ v[0, head, :end].astype(np.float32)
            expected /= weights.sum(axis=1, keepdims=True)
            np.testing.assert_allclose(actual[0, head, start:end], expected, atol=.01, rtol=.01)
            untouched = np.ones(q.shape, dtype=bool)
            untouched[0, head, start:end] = False
            assert np.isnan(actual[untouched]).all(), 'overwrote another query/head'
            if block < last:
                assert model.q_bytes == 128 * 128 * 2, model.q_bytes
            if block > 0:
                assert model.overlapped_mma > 0, 'no computation overlapped DMA'
            print(f'PASS causal {kind} S={sequence} head={head} block={block}: '
                  f'max_abs={np.max(np.abs(actual[0, head, start:end] - expected)):.6g}, '
                  f'Q_bytes={model.q_bytes}, overlap={model.overlapped_mma}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', type=int, default=516)
    parser.add_argument('--llvm', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.llvm:
        numerics(args.llvm.read_text(), args.sequence)
        return
    assert args.sequence > 128 and args.sequence % 128
    with tempfile.TemporaryDirectory(prefix='causal-tail-') as tmp:
        work = args.output_dir.resolve() if args.output_dir else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        inp, out, log = [work / ('kernel' + suffix) for suffix in ('.mlir', '.ll', '.log')]
        inp.write_text(source(args.sequence))
        with log.open('w') as stream:
            proc = subprocess.run([str(ROOT / 'Weft/build/bin/weftc'), *options(),
                f'--input={inp}', f'--output={out}'], cwd=work, stdout=stream,
                stderr=subprocess.STDOUT, timeout=600,
                env={**os.environ, 'WEFT_GM_TO_SHM_MODE': 'async',
                     'WEFT_GM_TO_SHM_ALIGNMENT': '16'})
        diagnostic = log.read_text()
        assert proc.returncode == 0, diagnostic[-12000:]
        for marker in ('Masked loop tails: 1 iterations peeled',
                       'Invariant block inputs: 4 guarded tiles retained',
                       'V double buffer: 4 slices',
                       'Thread elide backedge barrier: removed 1 per iteration'):
            assert marker in diagnostic, marker
        subprocess.run(['/data2/xsl/install/bin/opt', '-passes=verify', '-disable-output', str(out)], check=True)
        numerics(out.read_text(), args.sequence)


if __name__ == '__main__':
    main()
