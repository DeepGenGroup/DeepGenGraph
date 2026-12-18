#!/usr/bin/env python3
"""SWA padding proof and optional numerical execution of the emitted LLVM.

The lane interpreter checks values, address bounds and DMA completion; it is
not a substitute for DCU correctness/performance measurements.
"""
import argparse
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
TOOL = ROOT / 'Weft/build/src/test/ThreadTilingTest'


def check_padding():
    source = '''module {
      func.func @window(%src: memref<1x?xf16, 1>, %length: index,
                        %other_limit: index, %start: index)
          attributes {thread_num = 64 : i32} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %window = arith.constant 512 : index
        %low_bits = arith.constant 4294967295 : index
        %zero = arith.constant 0.0 : f16
        %clear = arith.constant 0.0 : f32
        %masked = arith.constant 0xFF800000 : f32
        affine.for %iv = max affine_map<()[s0] -> (0, (s0 floordiv 8) * 8)>()[%start]
            to %length step 8 {
          %mask = weft.mem_mask(%c0, %iv, %c1, %length) : tensor<1x8xi1>
          %tile = weft.alloc_buffer {scope = "shared", alignment = 16} -> memref<1x8xf16, 3>
          %view = weft.buffer_view %src[0, %iv], ranges = [1, 8]
            : memref<1x?xf16, 1> -> memref<1x8xf16, 1>
          weft.copy %view to %tile [affine_map<() -> (2)>] mask %mask : tensor<1x8xi1> other %zero
            : memref<1x8xf16, 1>, memref<1x8xf16, 3>
          %score_mask = weft.mask starts = [%c0, %iv], sizes = [1, 8], type = f32 {
          ^bb0(%row: index, %key: index):
            %diff = arith.subi %row, %key : index
            %low = arith.andi %diff, %low_bits : index
            %expired = arith.cmpi uge, %low, %window : index
            %padding = arith.cmpi uge, %key, %length : index
            %either = arith.ori %expired, %padding : i1
            %value = arith.select %either, %masked, %clear : f32
            weft.mask_yield %value : f32
          } : (index, index) -> memref<1x8xf32>
        }
        return
      }
    }'''

    def run(text):
        result = subprocess.run([str(TOOL), '--weft-peel-masked-loop-tails',
                                 '--weft-specialize-block-io', '--verify-each'],
                                input=text, text=True, capture_output=True, timeout=120)
        assert result.returncode == 0, result.stderr
        return result.stdout, result.stderr

    for reverse in (False, True):
        text = source.replace('%expired, %padding', '%padding, %expired') if reverse else source
        out, log = run(text)
        assert 'score-padding-folded=1' in log, log
        assert out.count('arith.ori') == 1, 'only the partial tail retains padding'
        assert out.count('arith.andi') == 2, 'both window predicates must survive'
    unrelated = source.replace('%key, %length : index', '%key, %other_limit : index')
    assert 'score-padding-folded=0' in run(unrelated)[1]
    unaligned = source.replace('(s0 floordiv 8) * 8', '(s0 floordiv 8) * 8 + 1')
    assert 'score-padding-folded=0' in run(unaligned)[1]
    print('PASS SWA padding: full tiles, checked tail, reversed OR, unrelated limit, unaligned lower', flush=True)


def check_window_range():
    # Every residue and relative tile position allowed by the actual loop.
    # Wide origins demonstrate that this proof does not narrow qLen/kvLen.
    local = np.arange(128, dtype=np.int64)
    offsets = local[:, None] - local[None, :]
    for base in range(-127, 639):
        delta = base + offsets
        np.testing.assert_array_equal((delta & 0xFFFFFFFF) < 512,
                                      (delta >= 0) & (delta < 512))
    for aligned_row in (0, 128, 512, 4096, 2**32, 2**40):
        first = max(0, ((aligned_row - 512 + 1) // 128) * 128)
        for kv0 in range(first, aligned_row + 128, 128):
            delta = (aligned_row + local[:, None]) - (kv0 + local[None, :])
            assert delta.min() >= -254 and delta.max() <= 765
            np.testing.assert_array_equal((delta & 0xFFFFFFFF) < 512,
                                          (delta >= 0) & (delta < 512))
    print('PASS bounded relative mask: all 766 base offsets, all 128x128 elements, wide origins', flush=True)


def check_lazy_contract():
    import runpy
    import sys
    sys.path.insert(0, str(ROOT / 'Weft/python'))
    from weft.language import compile
    kernel = runpy.run_path(str(ROOT / 'Weft/python/examples/swa_attention_causal_dynshape.py'))['swa_dynshape']
    graph = compile(kernel).text

    def run(tool, source, *args):
        result = subprocess.run([str(tool), *args, '--verify-each'], input=source,
                                text=True, capture_output=True, timeout=120)
        assert result.returncode == 0, result.stderr
        return result.stdout, result.stderr

    block, _ = run(ROOT / 'Weft/build/src/test/WeftGraphOpt', graph, '--cse', '--lower-weft-graph')
    tiled, _ = run(TOOL, block, '--weft-op-fuse=allow-reassociation=true',
                   '--weft-tile-attention=qk-tile=32 vo-tile=32 allow-reassociation=true')
    from check_graph_attention_performance import LAZY
    optimized, log = run(TOOL, tiled, LAZY)
    assert 'scaled-state=5' in log, log
    assert optimized.count('weft.empty_row_peak') == 2
    assert 'affine.max' in optimized
    assert run(TOOL, optimized, LAZY)[0] == run(TOOL, optimized)[0]
    divergent = tiled.replace('gpu.block_id x', 'gpu.thread_id x')
    assert 'scaled-state=' not in run(TOOL, divergent, LAZY)[1]
    print('PASS SWA lazy softmax: dynamic lower bound, empty-row state, idempotence, divergent rejection', flush=True)


def check_llvm(path):
    from check_gqa_dynamic_attention import GQAModel

    class SWAModel(GQAModel):
        def call(self, body):
            for axis, value in zip('xyz', (self.block, self.head, 0)):
                if f'@llvm.amdgcn.workgroup.id.{axis}(' in body:
                    return np.full(self.t, value, dtype=np.int64)
            return super().call(body)

    text = path.read_text()
    rng = np.random.default_rng(20261214)
    cases = ((1, 1, 0), (1, 1024, 0), (128, 1024, 0),
             (129, 127, 0), (129, 127, 1), (127, 129, 0),
             (257, 1, 0), (257, 1, 2), (1, 257, 0),
             (769, 769, 5), (769, 770, 5), (4100, 2048, 16),
             (4100, 2048, 32), (4096, 4096, 31))
    for qlen, kvlen, block in cases:
        q = rng.normal(size=(32, qlen, 128)).astype(np.float16)
        k, v = [rng.normal(size=(32, kvlen, 128)).astype(np.float16) for _ in range(2)]
        if kvlen == 1024:
            q.fill(1)
            k.fill(-16)
            if qlen == 128:
                k[:, 768:].fill(1)  # Force a later lazy-softmax rebase.
        head = 31
        model = SWAModel(text, q, k, v, head, block)
        result = model.run().reshape(q.shape)
        start, end = block * 128, min((block + 1) * 128, qlen)
        delta = np.arange(start, end)[:, None] + kvlen - qlen - np.arange(kvlen)[None, :]
        valid = (delta >= 0) & (delta < 512)
        scores = q[head, start:end].astype(np.float32) @ k[head].astype(np.float32).T / np.sqrt(128)
        scores = np.where(valid, scores, -np.inf)
        maximum = np.max(scores, axis=1, keepdims=True)
        weights = np.exp(scores - np.where(np.isfinite(maximum), maximum, 0))
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1)
        expected = weights @ v[head].astype(np.float32)
        actual = result[head, start:end]
        np.testing.assert_allclose(actual, expected, atol=.01, rtol=.01)
        writes = np.zeros_like(q, dtype=bool)
        writes[head, start:end] = True
        assert np.array_equal(model.written.reshape(q.shape), writes)
        assert np.all(np.isnan(result[~writes]))
        assert not model.pending
        print(f'PASS LLVM q={qlen} kv={kvlen} block={block}: '
              f'maxerror={np.max(np.abs(actual - expected)):.6g}, '
              f'Q bytes={model.global_reads[0] * 2}, barriers={model.barriers}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--llvm', type=Path)
    args = parser.parse_args()
    check_padding()
    check_window_range()
    check_lazy_contract()
    if args.llvm:
        check_llvm(args.llvm)
