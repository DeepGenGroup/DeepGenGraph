#!/usr/bin/env python3
"""Check the default KV-cache LLVM export with delayed DMA and BHSD bounds.

Run with the kernel.ll produced by mha_attention_causal_kvcache.py --stage compile.
The lane model checks sampled workgroups, not independent wave timing.
"""
import argparse
from pathlib import Path

import numpy as np

from check_gqa_dynamic_attention import GQAModel, llvm_report


class CacheModel(GQAModel):
    def call(self, body):
        # The parent bounds checker sees the combined batch/head index.
        for axis, value in zip('xyz', (self.block, self.head % 32, self.head // 32)):
            if f'@llvm.amdgcn.workgroup.id.{axis}(' in body:
                return np.full(self.t, value, dtype=np.int64)
        return super().call(body)

    def memory(self, ptr, ty, write=None):
        if write is None and self.active.any():
            live = ptr[self.active]
            base = live[0] >> 32
            if base in (2, 3):
                _, length, capacity, _ = self.runtime_lengths
                count = np.prod(self.shape(ty), dtype=int)
                offsets = ((live - (base << 32)) // 2) % (capacity * 128)
                assert np.all(offsets + count <= length * 128), 'read unused cache slots'
        return super().memory(ptr, ty, write)


def check(text, qlen, length, capacity, head, block):
    rng = np.random.default_rng(20261215)
    batch = head // 32 + 1
    q, k, v = [np.full((batch * 32, n, 128), np.nan, dtype=np.float16)
               for n in (qlen, capacity, capacity)]
    for buffer, n in ((q, qlen), (k, length), (v, length)):
        buffer[head, :n] = rng.normal(size=(n, 128))
    model = CacheModel(text, q, k, v, head, block, (qlen, length, capacity, batch))
    result = model.run().reshape(q.shape)
    start, end = block * 64, min((block + 1) * 64, qlen)
    expected = np.zeros((end - start, 128), np.float32)
    for i in range(start, end):
        visible = i + 1 + length - qlen
        if visible > 0:
            scores = k[head, :visible].astype(np.float32) @ q[head, i].astype(np.float32)
            p = np.exp((scores - scores.max()) / np.sqrt(128))
            expected[i - start] = p @ v[head, :visible].astype(np.float32) / p.sum()
    actual = result[head, start:end].astype(np.float32)
    np.testing.assert_allclose(actual, expected, atol=1e-2, rtol=1e-2)
    writes = model.written.reshape(q.shape)
    assert writes.sum() == actual.size and writes[head, start:end].all()
    assert not model.pending
    if qlen == 1:
        assert model.global_reads == [128, length * 128, length * 128]
        if length >= 256:
            assert model.overlapped_mma > 0
    print(f'PASS q={qlen} kv={length}/{capacity} head={head} block={block} '
          f'error={np.abs(actual - expected).max():.6g} reads={model.global_reads} '
          f'barriers={model.barriers} dma={model.dma_calls}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('llvm', type=Path)
    args = parser.parse_args()
    text = args.llvm.read_text()
    loop, = llvm_report(text)['repeated_mma_regions']
    assert loop['mma'] == 128 and loop['barriers'] <= 8, loop
    assert loop['global_loads'] == 0 and loop['loop_carried_dma_offsets'] == 0, loop
    for length in (1, 127, 128, 129, 257):
        check(text, 1, length, 513, 63, 0)
    for length in range(4097, 4101):
        check(text, 1, length, 4100, 31, 0)
    for block in range(3):
        check(text, 129, 259, 273, 36, block)
    check(text, 129, 1, 32, 0, 0)
