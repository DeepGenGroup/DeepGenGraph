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
from check_dynamic_attention import physical_position
from analyze_attention_codegen import llvm_report


class ExampleModel(GQAModel):
    def __init__(self, *args, options, **kwargs):
        self.options = options
        super().__init__(*args, **kwargs)

    def workgroup_position(self):
        return physical_position(self.runtime_lengths[0], self.head, self.block,
                                 group_size=self.options["workgroup-group-size"],
                                 reverse=self.options["workgroup-reverse"])


def check(path, variant):
    text = path.read_text()
    # Invert the actual dispatch mapping so bounds checks use the logical head.
    build = path.with_name("build.json")
    if build.is_file():
        options = json.loads(build.read_text())["pipeline"]["options"]
    else:
        preset = {"mha": "attention.causal", "noncausal": "attention.noncausal",
                  "gqa": "gqa", "swa": "attention.swa"}[variant]
        config = Path(__file__).resolve().parents[3] / "python/examples" / f"{preset}.pipeline.json"
        options = json.loads(config.read_text())["options"]
    if variant == 'swa':
        loops = llvm_report(text)['repeated_mma_regions']
        assert len(loops) == 1 and loops[0]['mma'] == 256, 'expected one full-KV loop'
        assert loops[0]['global_loads'] == 0, 'checked loads remain in the full-KV loop'
        assert (loops[0]['dma128'], loops[0]['dma64']) == (16, 0), 'expected full-width K/V DMA'
        assert loops[0]['barriers'] <= 9, 'barriers regressed in the full-KV loop'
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
    if variant == 'swa':
        cases += ((1024, 1024, 0, 3), (1024, 1024, 31, 4),
                  (1024, 1025, 0, 4), (1025, 1024, 31, 4),
                  (1024, 1151, 0, 4), (1024, 1152, 31, 4),
                  (2048, 2048, 31, 15), (222, 5555, 0, 0), (222, 5555, 31, 1))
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
            model = ExampleModel(text, q, k, v, head, block, options=options)
            output = model.run().reshape(q.shape)
            start, stop = block * 128, min((block + 1) * 128, qlen)
            rows = torch.arange(start, stop)[:, None] + kvlen - qlen
            keys = torch.arange(kvlen)[None, :]
            mask = keys <= rows
            if variant == 'noncausal':
                mask = torch.ones_like(mask)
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
            if variant == 'swa':
                # Check executed traffic, not a source-pattern assertion:
                # increasing the causal prefix must not reload expired tiles.
                tile_budget = 5 if (kvlen - qlen) % 128 == 0 else 6
                assert max(model.global_reads[1:]) <= tile_budget * 128 * 128, 'SWA scanned expired KV tiles'
                if qlen == kvlen == 4096:
                    assert model.global_reads[0] == 128 * 128, 'Q reloaded in the window loop'
                    assert model.dma_calls > 0, 'full tiles did not execute DMA'
                    assert model.overlapped_mma > 0, 'DMA did not overlap MMA'
            record = dict(q_len=qlen, kv_len=kvlen, head=head, block=block, kind=kind,
                          max_abs_error=float(np.abs(actual - expected).max()),
                          global_read_elements=model.global_reads, dma_calls=model.dma_calls,
                          barriers=model.barriers, overlapped_mma=model.overlapped_mma)
            records.append(record)
            print('PASS', variant, record, flush=True)
    return dict(variant=variant, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                hardware_tested=False, cases=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('mha', 'noncausal', 'gqa', 'swa'), required=True)
    parser.add_argument('--llvm', type=Path, required=True)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    result = check(args.llvm, args.variant)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + '\n')
