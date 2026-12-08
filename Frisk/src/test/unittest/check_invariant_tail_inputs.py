#!/usr/bin/env python3
"""Reuse retained Q across a dynamic main/tail handoff, with effect guards."""
import re
from check_graph_attention_performance import ROOT, BUILD, run, LAZY, SPECIALIZE

HOIST = '--frisk-hoist-invariant-block-inputs'
TOOL = BUILD / 'test/ThreadTilingTest'


def main():
    source = (ROOT / 'Frisk/src/test/frisk_graph_causal_dynshape.mlir').read_text()
    # Both causal and noncausal dynamic tails must share the same invariant Q.
    for causal in (True, False):
        graph = source if causal else source.replace(
            'to min affine_map<()[s0, s1, s2] -> (s0 * 128 + 128, s1, s2)>()[%bx, %qLen, %kvLen]',
            'to affine_map<(d0) -> (d0)>(%kvLen)')
        block, _ = run(BUILD / 'test/FriskGraphOpt', graph, '--cse', '--lower-frisk-graph')
        prepared, _ = run(TOOL, block, '--frisk-op-fuse=allow-reassociation=true',
            '--frisk-tile-attention=qk-tile=32 vo-tile=32 allow-reassociation=true',
            LAZY, '--frisk-peel-masked-loop-tails', SPECIALIZE,
            '--frisk-promote-gm-to-shm-async=assume-alignment=16', '--frisk-prepare-pipeline')
        optimized, log = run(TOOL, prepared, HOIST)
        assert '4 guarded tiles retained' in log, log
        assert 'Invariant tail inputs: 4 tiles reuse retained values' in log, log
        assert prepared.count('frisk.async_copy_gm_to_shm') - optimized.count('frisk.async_copy_gm_to_shm') == 4
        assert prepared.count('frisk.wait_buffer_ready') - optimized.count('frisk.wait_buffer_ready') == 4
        assert run(TOOL, optimized, HOIST)[0] == optimized

        loops = list(re.finditer(r'^    .* = affine.for ', prepared, re.M))
        assert len(loops) == 2
        boundary = loops[1].start()
        prefix, tail = prepared[:boundary], prepared[boundary:]
        # Unknown effects between loops invalidate retained contents even if
        # both source coordinate trees still match exactly.
        opaque = (prefix.replace('module {', 'module {\nfunc.func private @opaque()', 1)
                  + '    func.call @opaque() : () -> ()\n' + tail)
        assert 'Invariant tail inputs: 0 tiles' in run(TOOL, opaque, HOIST)[1]
        # A write through another global argument may alias Q.
        qtype = 'memref<1x32x?x128xf16, strided<[?, ?, 128, 1]>, 1>'
        store = ('    %reuse_idx = arith.constant 0 : index\n'
                 '    %reuse_value = arith.constant 1.0 : f16\n'
                 '    memref.store %reuse_value, %arg3[%reuse_idx, %reuse_idx, %reuse_idx, %reuse_idx] : '
                 + qtype + '\n')
        assert 'Invariant tail inputs: 0 tiles' in run(TOOL, prefix + store + tail, HOIST)[1]
        # Changing only a scaling coefficient must leave that slice alone.
        scale = re.search(r'(= frisk.mul %\w+, )(%\w+)( : memref<128x32xf16)', tail)
        assert scale
        changed = tail[:scale.start(2)] + '%reuse_scale' + tail[scale.end(2):]
        changed = prefix + '    %reuse_scale = arith.constant 1.0 : f16\n' + changed
        assert 'Invariant tail inputs: 3 tiles' in run(TOOL, changed, HOIST)[1]
        # A different query source is not equivalent even with identical shape.
        changed = prefix + tail.replace('frisk.buffer_view %arg0[', 'frisk.buffer_view %arg3[', 1)
        assert changed != prepared
        assert 'Invariant tail inputs: 3 tiles' in run(TOOL, changed, HOIST)[1]
        # Respect an already scheduled epilogue.
        index = tail.rindex('frisk.peeled_tail')
        scheduled = prefix + tail[:index] + 'pipeline.scheduled, ' + tail[index:]
        assert 'Invariant tail inputs: 0 tiles' in run(TOOL, scheduled, HOIST)[1]
        print(f'PASS causal={causal}: four Q slices reused; idempotence, writes, '
              'opaque effects, changed source/scale and schedule rejection', flush=True)


if __name__ == '__main__':
    main()
