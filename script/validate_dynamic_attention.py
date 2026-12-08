#!/usr/bin/env python3
"""Validate one existing dynamic causal HSACO across runtime lengths.

Checks every output row, unchanged inputs, and allocation redzones on HIP.
Redzones detect out-of-bounds writes; the LLVM lane test also checks each read
against its allocation and head bounds. No compilation occurs in this script.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from launchKernel_ds import build_attention_args, loaded_hsaco


CASES = [(1, 1), (127, 127), (128, 128), (129, 129), (4096, 4096), (4100, 4100),
         (127, 129), (129, 127), (1, 257), (257, 1),
         (129, 4100), (4100, 129)]
GUARD = 256  # FP16 elements; keep the payload's DMA alignment.
CANARY = 12344.0


def guarded_tensor(length, *, output=False, device='cuda'):
    elements = 32 * length * 128
    allocation = torch.full((elements + 2 * GUARD,), CANARY,
                            dtype=torch.float16, device=device)
    payload = allocation[GUARD:-GUARD].view(1, 32, length, 128)
    if output:
        payload.fill_(float('nan'))
    else:
        payload.normal_()
    return allocation, payload


def check_guards(allocation):
    assert torch.all(allocation[:GUARD] == CANARY).item(), 'prefix redzone modified'
    assert torch.all(allocation[-GUARD:] == CANARY).item(), 'suffix redzone modified'


def reference_chunks(q, k, v, chunk=128):
    """Top-left causal attention, including rectangular Q/KV lengths."""
    keys = torch.arange(k.shape[2], device=q.device)
    k32, v32 = k.float(), v.float()
    for start in range(0, q.shape[2], chunk):
        stop = min(start + chunk, q.shape[2])
        scores = q[:, :, start:stop].float() @ k32.transpose(-1, -2)
        scores *= 128 ** -0.5
        rows = torch.arange(start, stop, device=q.device)
        scores.masked_fill_(keys[None, :] > rows[:, None], float('-inf'))
        yield start, stop, scores.softmax(dim=-1) @ v32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hsaco', required=True, type=Path)
    parser.add_argument('--kernel', default='Attn_p2')
    parser.add_argument('--json', type=Path, help='Write validation evidence as JSON')
    args = parser.parse_args()
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error('This validation requires a HIP-enabled PyTorch build and an AMD GPU')
    artifact = args.hsaco.resolve()
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    print(f'HSACO: {artifact}\nSHA256: {digest}', flush=True)
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    records = []
    for q_len, kv_len in CASES:
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == digest, 'artifact changed'
        pairs = [guarded_tensor(length, output=i == 3)
                 for i, length in enumerate((q_len, kv_len, kv_len, q_len))]
        q, k, v, out = [payload for _, payload in pairs]
        originals = [tensor.clone() for tensor in (q, k, v)]
        grid = ((q_len + 127) // 128, 32, 1)
        with loaded_hsaco(str(artifact), args.kernel, build_attention_args(q, k, v, out),
                          grid, (256, 1, 1)) as launch:
            launch()
            torch.cuda.synchronize()
        for allocation, _ in pairs:
            check_guards(allocation)
        for tensor, original in zip((q, k, v), originals):
            assert torch.equal(tensor, original), 'kernel modified an input'
        assert torch.isfinite(out).all().item(), 'missing output store or non-finite result'
        error = 0.0
        for start, stop, expected in reference_chunks(q, k, v):
            actual = out[:, :, start:stop].float()
            error = max(error, (actual - expected).abs().max().item())
            torch.testing.assert_close(actual, expected, atol=.01, rtol=.01)
        records.append(dict(q_len=q_len, kv_len=kv_len, grid=grid,
                            max_abs_error=error, redzones_intact=True,
                            inputs_unchanged=True, all_outputs_checked=True))
        print(f'PASS qLen={q_len} kvLen={kv_len} max_abs={error:.6g}; '
              'all outputs, inputs and redzones checked', flush=True)
    if args.json:
        args.json.write_text(json.dumps(dict(hsaco=str(artifact), sha256=digest,
                                            cases=records), indent=2) + '\n')


if __name__ == '__main__':
    main()
