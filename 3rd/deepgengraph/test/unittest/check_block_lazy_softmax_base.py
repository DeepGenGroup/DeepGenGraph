#!/usr/bin/env python3
"""Block lazy rebase: frontend hints, split O, rejection and causal numerics.

The LLVM workgroup model validates math, not target GPU performance/timing.
"""
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
from check_attention_llvm_numerics import LLVMWorkgroupModel
from check_auto_pipeline_attention import module_after

ROOT = Path(__file__).resolve().parents[4]
BUILD = ROOT / '3rd/deepgengraph/build/test'
OPT = '/data2/xsl/install/bin/opt'
PASS = '--frisk-block-lazy-softmax-base'


class QueryXModel(LLVMWorkgroupModel):
    def call(self, body):
        if '@llvm.amdgcn.workgroup.id.x(' in body:
            return np.full(self.t, self.block, dtype=np.int64)
        if '@llvm.amdgcn.workgroup.id.y(' in body:
            return np.full(self.t, self.head, dtype=np.int64)
        return super().call(body)


def run(args, source=None, ok=True):
    p = subprocess.run(list(map(str, args)), input=source, text=True,
                       capture_output=True, timeout=300,
                       env={**os.environ, 'FRISK_GM_TO_SHM_MODE': 'async',
                            'FRISK_GM_TO_SHM_ALIGNMENT': '16'})
    assert (p.returncode == 0) == ok, p.stderr[-12000:]
    return p


def transform(source, *passes, ok=True):
    return run([BUILD / 'ThreadTilingTest', '--verify-each', *passes], source, ok).stdout


def main():
    with tempfile.TemporaryDirectory(prefix='block-lazy-') as tmp:
        work = Path(tmp)
        source = work / 'input.mlir'
        run([sys.executable, ROOT / 'generate_attention_ir.py', '--b', 1, '--h', 1,
             '--s', 512, '--d', 64, '--bm', 128, '--bn', 128, '--bk', 32,
             '--causal', '--output', source])
        assert 'frisk.online_softmax = "exp2-v1"' in source.read_text()
        hinted = work / 'hinted.mlir'
        hinted.write_text(source.read_text().replace('frisk.attention_tiles =',
            'frisk.qk_pipeline_hint = 2 : i64, frisk.attention_tiles =', 1))
        exported = {}
        for mode in ('off', '8', 'off+bypass', '8+bypass'):
            lazy_mode = mode.split('+')[0]
            bypass = mode.endswith('+bypass')
            out = work / (mode + '.ll')
            args = [BUILD / 'MyTest', '--input=' + str(hinted if bypass else source), '--output=' + str(out),
                    '--pipeline=0', '--reorder=1', '--pack-shared=1', '--wmma-layout=3.3',
                    '--math=approx', '--threads=256', '--block-warps=4,1',
                    '--dma-pack=useKPack', '--dma-export=asm128', '--qk-tile=32', '--vo-tile=32',
                    '--llvm-opt=0', '--lazy-softmax-base=' + lazy_mode, '--causal-mask=finite',
                    '--mask-add-bypass=' + ('approx' if bypass else 'off'),
                    '--workgroup-query-axis=x', '--workgroup-head-axis=y',
                    '--workgroup-group-size=1', '--workgroup-reverse=0',
                    '--defer-lane-sum=approx', '--uniform-masks=1', '--fuse-mask-add=1']
            log = work / (mode + '.log')
            with log.open('w') as stream:
                p = subprocess.run(list(map(str, args)), stdout=stream, stderr=stream,
                                   cwd=work, timeout=300, env={**os.environ, 'FRISK_GM_TO_SHM_MODE': 'async',
                                                    'FRISK_GM_TO_SHM_ALIGNMENT': '16'})
            text = log.read_text()
            assert p.returncode == 0, text[-16000:]
            if mode == 'off':
                block = module_after(text, '---------- after frisk-op-fuse ---------')
            if lazy_mode != 'off':
                assert 'Block lazy softmax base: scaled-state=3' in text, text[-16000:]
                early = module_after(text, '---------- after frisk-block-lazy-softmax-base ---------')
                assert 'frisk.softmax_rebase_required' in early
                assert 'frisk.wave_any' not in early
                assert 'frisk.block_uniform = false' in early and 'frisk.block_uniform = true' in early
                fragment = module_after(text, '---- after frisk-fragment-scheduling -----')
                assert 'frisk.softmax_rebase_required' not in fragment
                assert 'frisk.wave_any' in fragment
                assert 'frisk.lane_reduce_frag' in fragment, 'conditional recurrence did not defer lane sums'
                layouts = [line for line in fragment.splitlines() if 'frisk.convert_layout_frag' in line]
                assert len(layouts) == 2 and all(line.startswith('    %') for line in layouts), \
                    'PV layout conversions must stay outside the key loop'
                assert 'Fragment lazy softmax base:' not in text
            if bypass:
                scheduled = module_after(text, '---------- after frisk-auto-pipeline ---------')
                assert 'pipeline.scheduled' in scheduled, 'bypass disabled QK prefetch'
                assert 'MaskAddBypassBlock: Attn_p2: 1 groups' in text
                if lazy_mode != 'off':
                    assert text.index('after frisk-block-lazy-softmax-base') < text.index('after frisk-block-mask-add-bypass')
                assert 'MaskAddBypassFragment:' not in text
                fragment = module_after(text, '---- after frisk-fragment-scheduling -----')
                assert fragment.count('frisk.mask_add_bypass') == 1
            exported[mode] = out.read_text()
            run([OPT, '-passes=default<O3>,verify', '-disable-output', out])
            print('PASS causal pipeline, split output and LLVM/O3:', mode, flush=True)

        changed = transform(block, PASS)
        assert 'frisk.lazy_softmax_base = "block-v1"' in changed
        assert 'frisk.softmax_rebase_required' in changed and 'frisk.wave_any' not in changed
        assert transform(changed, PASS) == changed
        for threshold in ('0', '-1', '16', 'nan', 'inf'):
            transform(block, PASS + '=threshold=' + threshold, ok=False)
        rejected = [
            block.replace('frisk.online_softmax = "exp2-v1"', 'frisk.online_softmax = "unknown"'),
            block.replace('0xFF800000', '0.0'),
            block.replace('thread_num = 256', 'thread_num = 32'),
            block.replace('frisk.block_warps = array<i64: 4, 1>', 'frisk.block_warps = array<i64: 2, 2>'),
            block.replace('thread_num = 256 : i32', 'thread_num = 256 : i32, strictfp'),
            block.replace('frisk.mul', 'frisk.add'),
        ]
        before, flag, after = block.rpartition('transA = false')
        assert flag
        rejected.append(before + 'transA = true' + after)
        for candidate in rejected:
            assert transform(candidate, PASS) == transform(candidate), 'rejection changed IR'
        # A semantic hint cannot authorize an observable extra use of alpha.
        alpha = re.search(r'(%\w+) = frisk.exp2 .*? -> (memref<[^>]+>)', block)
        assert alpha
        observed = block.replace('module {', f'module {{\nfunc.func private @observe({alpha[2]})', 1)
        observed = observed.replace(alpha[0], alpha[0] + f'\nfunc.call @observe({alpha[1]}) : ({alpha[2]}) -> ()', 1)
        assert transform(observed, PASS) == transform(observed)
        # Forged uniformity hints cannot authorize a lane-varying branch, or
        # hide a workgroup barrier in a wave-uniform conditional.
        unsafe = '''func.func @unsafe(%p: i1, %x: !frisk.fragment<vector<1x1xf32>, {}>)
            -> !frisk.fragment<vector<1x1xf32>, {}> {
          %r = scf.if %p -> (!frisk.fragment<vector<1x1xf32>, {}>) {
            %e = frisk.elementwise_frag "exp2" %x : (!frisk.fragment<vector<1x1xf32>, {}>)
                -> !frisk.fragment<vector<1x1xf32>, {}>
            scf.yield %e : !frisk.fragment<vector<1x1xf32>, {}>
          } else { scf.yield %x : !frisk.fragment<vector<1x1xf32>, {}> }
            {frisk.lazy_rebase, frisk.block_uniform = true, frisk.wave_uniform = true}
          return %r : !frisk.fragment<vector<1x1xf32>, {}>
        }'''
        transform(unsafe, '--fuse-fragment-accumulator', ok=False)
        barrier = unsafe.replace('%r = scf.if %p',
            '%vote = frisk.wave_any %p {wave_size = 64 : i64}\n%r = scf.if %vote')
        barrier = barrier.replace('%e = frisk.elementwise_frag', 'gpu.barrier\n%e = frisk.elementwise_frag')
        transform(barrier, '--fuse-fragment-accumulator', ok=False)
        print('PASS annotations, idempotence, threshold and escaped-state rejection', flush=True)

        rng = np.random.default_rng(42)
        inputs = [[rng.normal(size=(1, 512, 64)).astype(np.float16) for _ in range(3)]]
        # Negative first peak, followed by a large positive jump: exercise both
        # first-iteration handling and a later rebase, with idle fast iterations.
        q = np.ones((1, 512, 64), dtype=np.float16)
        k = np.broadcast_to(np.repeat(np.array([-1, -1.2, 1, 1.1], np.float16), 128)[None, :, None], q.shape).copy()
        inputs.append([q, k, rng.normal(size=q.shape).astype(np.float16)])
        for case, (q, k, v) in enumerate(inputs):
            for block_id in (0, 3):
                lo, hi = block_id * 128, (block_id + 1) * 128
                scores = q[0, lo:hi].astype(np.float32) @ k[0].astype(np.float32).T / np.sqrt(64)
                scores[np.arange(512)[None, :] > np.arange(lo, hi)[:, None]] = -np.inf
                p = np.exp(scores - scores.max(axis=1, keepdims=True))
                expected = p @ v[0].astype(np.float32) / p.sum(axis=1, keepdims=True)
                baseline = None
                for mode, llvm in exported.items():
                    actual = QueryXModel(llvm, q, k, v, threads=256, head=0, block=block_id).run()
                    actual = actual.reshape(q.shape)[0, lo:hi].astype(np.float32)
                    error = np.max(np.abs(actual - expected))
                    assert np.isfinite(actual).all() and error < 0.02, (case, block_id, mode, error)
                    if baseline is not None:
                        assert np.max(np.abs(actual - baseline)) < 0.008
                    baseline = actual
                    print(f'PASS numeric case={case} block={block_id} mode={mode} error={error:.6g}', flush=True)


if __name__ == '__main__':
    main()
