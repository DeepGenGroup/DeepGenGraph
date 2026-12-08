#!/usr/bin/env python3
"""Check optimized dynamic GQA LLVM (causal pipeline, x/y query/head axes).

Executes sampled workgroups with delayed DMA, bounds checks and exact output
coverage. This validates lane-model numerics/readiness, not hardware timing.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from check_attention_llvm_numerics import split_args
from check_dynamic_attention import CheckedModel, physical_position
from analyze_attention_codegen import llvm_report


class GQAModel(CheckedModel):
    def call(self, body):
        if '@llvm.vector.reduce.fmaximum.' in body:
            operands = re.search(r'@llvm\.vector\.reduce\.fmaximum\.[\w.]+\((.*)\)', body)[1]
            return np.maximum.reduce(self.typed(operands), axis=1)
        if '@llvm.maximum.' in body:
            operands = re.search(r'@llvm\.maximum\.[\w.]+\((.*)\)', body)[1]
            a, b = [self.typed(x) for x in split_args(operands)]
            return np.maximum(a, b)
        return super().call(body)


def check(path):
    text = path.read_text()
    metrics = llvm_report(text)
    assert metrics['total']['dma128'] + metrics['total']['dma64'] > 0
    assert metrics['lds_bytes'] <= 65536
    loops = metrics['repeated_mma_regions']
    assert len(loops) == 1 and loops[0]['mma'] == 256
    assert loops[0]['global_loads'] == 0 and loops[0]['barriers'] <= 8
    rng = np.random.default_rng(2026)
    cases = [(1, 1, 0, 0), (17, 11, 3, 0), (17, 11, 4, 0),
             (127, 129, 31, 0), (129, 127, 4, 1), (129, 131, 31, 1),
             (257, 257, 3, 1), (257, 257, 4, 2), (257, 1, 31, 2),
             (4100, 4097, 31, 32), (4096, 4096, 4, 3)]
    records = []
    for q_len, kv_len, head, block in cases:
        queries = (q_len + 127) // 128
        assert {physical_position(q_len, h, b) for h in range(32) for b in range(queries)} == {
            (x, y) for x in range(queries) for y in range(32)}
        q = rng.normal(size=(32, q_len, 128)).astype(np.float16)
        k, v = [rng.normal(size=(8, kv_len, 128)).astype(np.float16) for _ in range(2)]
        model = GQAModel(text, q, k, v, head, block)
        result = model.run().reshape(q.shape)
        assert not model.pending, 'DMA pending at return'
        start, end = block * 128, min((block + 1) * 128, q_len)
        key_end = min(end, kv_len)
        scores = q[head, start:end].astype(np.float32) @ k[head // 4, :key_end].astype(np.float32).T
        scores /= np.sqrt(128)
        scores[np.arange(key_end)[None, :] > np.arange(start, end)[:, None]] = -np.inf
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        expected = weights @ v[head // 4, :key_end].astype(np.float32)
        actual = result[head, start:end].astype(np.float32)
        np.testing.assert_allclose(actual, expected, atol=.01, rtol=.01)
        writes = np.zeros(q.shape, dtype=bool)
        writes[head, start:end] = True
        np.testing.assert_array_equal(model.written.reshape(q.shape), writes)
        assert np.isnan(result[~writes]).all(), 'unrelated output overwritten'
        if q_len == kv_len == 4096:
            assert model.global_reads[0] == 128 * 128, 'Q reloaded inside key loop'
            assert model.overlapped_mma > 0, 'prefetch did not overlap MMA'
        record = dict(q_len=q_len, kv_len=kv_len, head=head, kv_head=head // 4, block=block,
                      max_abs_error=float(np.abs(actual - expected).max()),
                      dma_calls=model.dma_calls, q_read_bytes=model.global_reads[0] * 2,
                      barriers=model.barriers, overlapped_mma=model.overlapped_mma)
        records.append(record)
        print('PASS', record, flush=True)
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), hardware_tested=False,
                verification='sampled LLVM lane execution with delayed DMA and head bounds',
                metrics=metrics, cases=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--llvm', type=Path, required=True)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    evidence = check(args.llvm)
    if args.json:
        args.json.write_text(json.dumps(evidence, indent=2) + '\n')
