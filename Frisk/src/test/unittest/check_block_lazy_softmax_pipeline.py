#!/usr/bin/env python3
"""Block lazy rebasing must retain K0 overlap and a single rescale branch.

Runs without a GPU; delayed DMA checks ownership/readiness, not ISA timing.
"""
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
from check_auto_pipeline_attention import DelayedDMA, module_after
from check_block_lazy_softmax_base import BUILD, ROOT, OPT, QueryXModel, run


class Model(QueryXModel, DelayedDMA):
    pass


def assert_lazy_triangle(llvm):
    """The vote's fast edge must go straight to the rescale join.

    A copy-only else block becomes an extra AMDGPU Flow branch despite doing
    no arithmetic. Check the exported CFG, rather than intermediate markers.
    """
    kernel = re.search(r'^define[^\n]*@Attn_p2\([^\n]*\n.*?^}', llvm, re.M | re.S)[0]
    blocks = {}
    label = 'entry'
    for line in kernel.splitlines()[1:]:
        match = re.match(r'^([\w.]+):', line)
        if match:
            label = match[1]
        blocks.setdefault(label, []).append(line)
    head = next('\n'.join(lines) for lines in blocks.values()
                if 'call i64 @llvm.amdgcn.ballot.i64' in '\n'.join(lines))
    branch = re.search(r'br i1 %[^,]+, label %([\w.]+), label %([\w.]+)', head)
    assert branch, head
    a, b = branch.groups()
    exits = lambda block: re.findall(r'br label %([\w.]+)', '\n'.join(blocks[block]))
    assert exits(a) == [b] or exits(b) == [a], \
        'lazy fast path still has a separate vector-assembly block'


def main():
    with tempfile.TemporaryDirectory(prefix='block-lazy-pipeline-') as tmp:
        work = Path(tmp)
        source, output = work / 'input.mlir', work / 'kernel.ll'
        run([sys.executable, ROOT / 'generate_attention_ir.py', '--b', 1, '--h', 1,
             '--s', 512, '--d', 128, '--bm', 128, '--bn', 128, '--bk', 32,
             '--non-causal', '--output', source])
        args = [BUILD / 'MyTest', '--input=' + str(source), '--output=' + str(output),
                '--pipeline=0', '--reorder=1', '--pack-shared=1', '--wmma-layout=3.3',
                '--math=approx', '--threads=256', '--block-warps=4,1',
                '--dma-pack=useKPack', '--dma-export=asm128', '--qk-tile=32', '--vo-tile=32',
                '--llvm-opt=0', '--lazy-softmax-base=8', '--defer-lane-sum=approx',
                '--local-reduce=approx', '--local-reduce-chains=4',
                '--local-reduce-min-inputs=16', '--local-reduce-ops=all',
                '--pv-interleave=4', '--v-double-buffer=1', '--cross-bn-k0=1',
                '--k-dma=64-swizzle', '--k-dma-arg=1', '--k-lds-prefetch=8',
                '--k-tail-prefetch=4', '--softmax-fragments=pv', '--softmax-cvt-pack=rtz',
                '--retain-fragment-words=32', '--prefetch-packets=1',
                '--swizzle-q=off', '--swizzle-k=8:6', '--swizzle-v=off',
                '--coalesce-waits=0', '--uniform-masks=1', '--fuse-mask-add=0',
                '--workgroup-query-axis=x', '--workgroup-head-axis=y',
                '--workgroup-group-size=1', '--workgroup-reverse=0']
        log = work / 'lowering.log'
        with log.open('w') as stream:
            proc = subprocess.run(list(map(str, args)), stdout=stream, stderr=stream,
                                  cwd=work, timeout=300,
                                  env={**os.environ, 'FRISK_GM_TO_SHM_MODE': 'async',
                                       'FRISK_GM_TO_SHM_ALIGNMENT': '16'})
        text = log.read_text()
        assert proc.returncode == 0, text[-16000:]
        for marker in ('Block lazy softmax base: scaled-state=5',
                       'AutoPipeline cross-iteration plan:', 'Cross BN K0 plan: buffer=',
                       'Thread elide backedge barrier: removed 1 per iteration'):
            assert marker in text, marker + '\n' + '\n'.join(
                line for line in text.splitlines()
                if line.startswith(('AutoPipeline', 'Cross BN', 'Shared ', 'Thread elide')))
        fragment = module_after(text, '---- after frisk-fragment-scheduling -----')
        assert 'frisk.wave_any' in fragment and 'frisk.lazy_rebase' in fragment
        assert not re.search(r'^        .*scf.if', fragment, re.M), \
            'first-iteration choices must become selects inside the rescale branch'
        assert 'arith.select' in fragment
        llvm = output.read_text()
        optimized = run([OPT, '-S', '-passes=default<O3>,verify', output, '-o', '-']).stdout
        assert_lazy_triangle(optimized)
        print('PASS BlockIR rebase + K0 overlap + reader barrier removal + O3', flush=True)

        rng = np.random.default_rng(42)
        random = [rng.normal(size=(1, 512, 128)).astype(np.float16) for _ in range(3)]
        # exp2(-first_peak) would overflow without the bounded alpha exponent.
        # Later tiles exercise a rebase and then the fast path, with split O.
        q = np.ones((1, 512, 128), dtype=np.float16)
        k = np.broadcast_to(np.repeat(np.array([-16, -16, 1, 1], np.float16), 128)
                            [None, :, None], q.shape).copy()
        for case, (q, k, v) in enumerate((random, [q, k, random[2]])):
            scores = q[0, :128].astype(np.float32) @ k[0].astype(np.float32).T / np.sqrt(128)
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            expected = weights @ v[0].astype(np.float32) / weights.sum(axis=1, keepdims=True)
            model = Model(llvm, q, k, v, threads=256, head=0, block=0)
            actual = model.run().reshape(q.shape)[0, :128].astype(np.float32)
            error = np.max(np.abs(actual - expected))
            assert np.isfinite(actual).all() and error < 0.02, (case, error)
            assert not model.pending and model.overlapped_mma > 0
            print(f'PASS delayed-DMA numeric case={case} error={error:.6g}, '
                  f'overlapped MMAs={model.overlapped_mma}', flush=True)


if __name__ == '__main__':
    main()
