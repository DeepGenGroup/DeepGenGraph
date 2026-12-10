#!/usr/bin/env python3
"""Check compiled example DSLs against bottom-right SDPA on a CPU.

Usage: python check_attention_dsl_alignment.py --variant mha --llvm kernel.ll
Compile each example with its default pipeline first. This samples workgroups
with allocation/head bounds, exact stores and delayed DMA checks; it does not
validate GPU timing or the target machine's FA extension.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from check_gqa_dynamic_attention import GQAModel


class ExampleModel(GQAModel):
    def __init__(self, *args, variant, **kwargs):
        self.variant = variant
        super().__init__(*args, **kwargs)

    def call(self, body):
        # MHA/GQA default to reversed groups of four. SWA's prefill pipeline
        # leaves the DSL's query=x, head=y workgroup coordinates unchanged.
        if self.variant == 'swa':
            for axis, value in zip('xyz', (self.block, self.head, 0)):
                if f'@llvm.amdgcn.workgroup.id.{axis}(' in body:
                    return np.full(self.t, value, dtype=np.int64)
        return super().call(body)


def check(path, variant):
    text = path.read_text()
    rng = np.random.default_rng(2026)
    cases = ((2048, 1024, 0, 0), (2048, 1024, 31, 8), (2048, 1024, 0, 15),
             (129, 127, 3, 0), (129, 127, 4, 1), (127, 129, 31, 0),
             (128, 128, 31, 0), (1, 1, 0, 0), (1, 1024, 31, 0),
             (257, 1, 4, 0), (257, 1, 31, 2), (17, 1025, 0, 0),
             # Regression: unaligned negative causal offset (-2052), including
             # an empty tile, first visible rows, main/tail handoff and Q tail.
             (4100, 2048, 0, 0), (4100, 2048, 31, 16),
             (4100, 2048, 0, 17), (4100, 2048, 31, 32),
             (4096, 4096, 31, 31))
    records = []
    for kind in ('random', 'zero_scores'):
        # Directed zero-score cases detect padding in the denominator,
        # incorrect all-masked rows and stale state across expired SWA tiles.
        selected = cases if kind == 'random' else (cases[0], cases[3], cases[8], cases[13])
        for qlen, kvlen, head, block in selected:
            kv_heads = 8 if variant == 'gqa' else 32
            kv_head = head // (32 // kv_heads)
            q = rng.normal(size=(32, qlen, 128)).astype(np.float16)
            k = rng.normal(size=(kv_heads, kvlen, 128)).astype(np.float16)
            v = rng.normal(size=k.shape).astype(np.float16)
            if kind == 'zero_scores':
                q.fill(0)
                k.fill(0)
                v.fill(1)
            model = ExampleModel(text, q, k, v, head, block, variant=variant)
            output = model.run().reshape(q.shape)
            start, stop = block * 128, min((block + 1) * 128, qlen)
            rows = torch.arange(start, stop)[:, None] + kvlen - qlen
            keys = torch.arange(kvlen)[None, :]
            mask = keys <= rows
            if variant == 'swa':
                mask &= rows - keys < 512
            expected = F.scaled_dot_product_attention(
                torch.from_numpy(q[head, start:stop]).float(),
                torch.from_numpy(k[kv_head]).float(),
                torch.from_numpy(v[kv_head]).float(), attn_mask=mask).numpy()
            actual = output[head, start:stop].astype(np.float32)
            np.testing.assert_allclose(actual, expected, atol=.01, rtol=.01)
            assert np.isfinite(actual).all(), 'non-finite output'
            assert (actual[~mask.any(dim=1).numpy()] == 0).all(), 'empty rows must be exactly zero'
            assert not model.pending, 'DMA pending at return'
            writes = np.zeros(q.shape, dtype=bool)
            writes[head, start:stop] = True
            np.testing.assert_array_equal(model.written.reshape(q.shape), writes)
            assert np.isnan(output[~writes]).all(), 'unrelated output overwritten'
            record = dict(q_len=qlen, kv_len=kvlen, head=head, block=block, kind=kind,
                          max_abs_error=float(np.abs(actual - expected).max()))
            records.append(record)
            print('PASS', variant, record, flush=True)
    return dict(variant=variant, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                hardware_tested=False, cases=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('mha', 'gqa', 'swa'), required=True)
    parser.add_argument('--llvm', type=Path, required=True)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    result = check(args.llvm, args.variant)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + '\n')
