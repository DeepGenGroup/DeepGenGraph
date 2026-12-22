#!/usr/bin/env python3
"""Compare a B8 group16 compiler export with a same-mapping LLVM reference.

Use the same launch shape for both. To make a reference, leave the grouped
dispatch enabled, set --local-reduce-tree=0 and --defer-lane-max=0, and pass
--ablate=address-hoist --ablate=acc-init-mov64 --ablate=pv-pack-interleave.
"""
import argparse
from pathlib import Path
import re
import numpy as np

from check_gqa_dynamic_attention import GQAModel, llvm_report


class BatchModel(GQAModel):
    def __init__(self, text, q, k, v, head, block):
        # Older B8 exports specialize the batch, while the DSL now passes it.
        header = next(line for line in text.splitlines()
                      if line.startswith('define amdgpu_kernel void '))
        lengths = (q.shape[1], k.shape[1])
        if len(re.findall(r'\bi64\b', header)) == 3:
            lengths += (8,)
        super().__init__(text, q, k, v, head, block, runtime_lengths=lengths)
        self.dma_sources = []

    def memory(self, ptr, ty, write=None):
        if self.issuing and write is None:
            self.dma_sources.append(ptr[self.active].tobytes())
        return super().memory(ptr, ty, write)

    def call(self, body):
        if '@llvm.amdgcn.workgroup.id.' in body:
            n = (self.runtime_lengths[0] + 127) // 128
            start, rank = divmod(n - 1 - self.block, 16)
            width = min(16, n - 16 * start)
            i = start * 16 * 256 + self.head * width + rank
            for axis, value in zip('xyz', (i % n, i // n % 32, i // (32 * n))):
                if f'workgroup.id.{axis}(' in body:
                    return np.full(self.t, value, dtype=np.int64)
        return super().call(body)


def check_prefetch_offsets(code, mma_count):
    # The full K prefetch is a pair of issues in the same block. A peeled
    # successor can have two additional, individually predicated packets
    # in the mutually exclusive last-iteration arm.
    mma = list(re.finditer('v_mmac_f32', code))
    start = code.rfind('\n\n', 0, mma[0].start())
    loop = code[start:mma[mma_count - 1].start()]
    packets = [re.findall(r'buffer_load_dwordx4[^\n]*\(i32 [^,]+, i32 (%[\w.$-]+),', bb)
               for bb in loop.split('\n\n')]
    assert sum(len(group) == 1 for group in packets) in (0, 2)
    offsets = [offset for group in packets if len(group) > 1 for offset in group]
    assert len(offsets) == 16, offsets
    for offset in offsets[-2:]:
        assert f'  {offset} = ' in code[:start], f'K prefetch recomputes {offset} inside KV'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--long', action='store_true')
    args = parser.parse_args()
    code = args.candidate.read_text()
    reference = args.reference.read_text()
    info = llvm_report(code)
    loop, = info['repeated_mma_regions']
    assert loop['mma'] == 256 and loop['barriers'] == 8 and not loop['global_loads']
    assert info['lds_bytes'] == 16384 and code.count('v_mov_b64_e32') == 32
    vote = code.index('call i64 @llvm.amdgcn.ballot.i64(')
    shuffle = code.index('call i32 @llvm.amdgcn.ds.bpermute(')
    assert vote < shuffle and 'br i1' in code[vote:shuffle]
    assert '"weft.attention_loop"="v1"' in code
    if loop['dma128'] in (16, 18) and '@mha_causal_dynshape_tileD(' in code:
        check_prefetch_offsets(code, loop['mma'])
    rng = np.random.default_rng(20261215)
    cases = [(129, 131, 255, 1), (257, 1, 0, 0), (384, 384, 1, 2), (2200, 2200, 37, 0)]
    if args.long:
        cases.extend([(4100, 2048, 7, 32), (4096, 4096, 0, 31)])
    for qlen, klen, head, block in cases:
        q, k, v = [np.zeros((head + 1, n, 128), np.float16) for n in (qlen, klen, klen)]
        for a in q, k, v:
            a[head] = rng.random(a[head].shape)
        if qlen == 384:
            # A single large K vector in tile two must trigger a wave vote.
            q[head] = 1
            k[head] = 0
            k[head, 228] = 16
        start = block * 128
        outputs, counts = [], []
        for ir in (reference, code):
            model = BatchModel(ir, q, k, v, head, block)
            tile = model.run().reshape(q.shape)[head, start:start+128].copy()
            writes = model.written.reshape(q.shape)
            assert writes[head, start:start+128].all() and writes.sum() == tile.size
            assert np.isfinite(tile).all() and not model.pending
            outputs.append(tile.view(np.uint16))
            assert len(model.dma_sources) == model.dma_calls
            counts.append((model.global_reads, model.dma_calls, model.barriers, model.dma_sources))
        np.testing.assert_array_equal(*outputs)
        assert counts[0] == counts[1]
        print('PASS B8 G16', qlen, klen, head, block, flush=True)


if __name__ == '__main__':
    main()
