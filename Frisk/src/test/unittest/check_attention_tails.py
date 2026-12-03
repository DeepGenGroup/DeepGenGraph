#!/usr/bin/env python3
"""Compile arbitrary static S and execute the exported LLVM with checked memory.

This validates numerical results and exact-sized buffers in a CPU wave model;
it does not simulate GPU timing, asynchronous hazards, or target machine code.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from Frisk.generate_attention_ir import TEMPLATE, generate_ir
from check_attention_llvm_numerics import LLVMWorkgroupModel


class TailModel(LLVMWorkgroupModel):
    def __init__(self, *args, batch=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch = batch

    def call(self, body):
        for axis, coordinate in zip('xyz', (self.block, self.head, self.batch)):
            if f'@llvm.amdgcn.workgroup.id.{axis}(' in body:
                return np.full(self.t, coordinate, dtype=np.int64)
        return super().call(body)


def check(text, s, bm, d, b, h, causal, *, zero_qk=False):
    max_error = 0.0
    rng = np.random.default_rng(42)
    q, k, v = [rng.normal(size=(b, h, s, d)).astype(np.float16) for _ in range(3)]
    if zero_qk:
        # Every valid score is zero. V=1 makes the correct output exactly 1;
        # counting padded keys in the denominator instead gives S/padded_S.
        q.fill(0)
        k.fill(0)
        v.fill(1)
    cases = {(0, 0, 0), (b - 1, h - 1, (s - 1) // bm)}
    for batch, head, block in sorted(cases):
        model = TailModel(text, q, k, v, threads=128, batch=batch, head=head, block=block)
        actual = model.run().reshape(q.shape)
        start, end = block * bm, min((block + 1) * bm, s)
        key_end = end if causal else s
        score = q[batch, head, start:end].astype(np.float32) @ k[batch, head, :key_end].astype(np.float32).T / np.sqrt(d)
        if causal:
            score[np.arange(key_end)[None, :] > np.arange(start, end)[:, None]] = -np.inf
        weights = np.exp(score - score.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        expected = weights @ v[batch, head, :key_end].astype(np.float32)
        np.testing.assert_allclose(actual[batch, head, start:end], expected, atol=.01, rtol=.01)
        max_error = max(max_error, float(np.max(np.abs(actual[batch, head, start:end] - expected))))
        untouched = np.ones(q.shape, dtype=bool)
        untouched[batch, head, start:end] = False
        assert np.isnan(actual[untouched]).all(), 'tail store overwrote another tile/head/batch'
    return max_error


def check_store_mask(tool, directory, block_ir, reference_llvm):
    """Data validity can end before physical capacity, independently per IO."""
    store = next(line for line in block_ir.splitlines()
                 if 'frisk.copy' in line and 'to %arg3 ' in line)
    mask = re.search(r' mask (%[\w]+)', store)[1]
    pattern = rf'({re.escape(mask)} = frisk.mem_mask\([^,]+, [^,]+, )[^,]+(, [^)]+\))'
    source, count = re.subn(pattern, r'\g<1>%store_limit\2', block_ir)
    assert count == 1
    source = source.replace(f'    {mask} =',
                            f'    %store_limit = arith.constant 63 : index\n    {mask} =')
    inp, out, log = [directory / ('store-limit-63' + suffix)
                     for suffix in ('.mlir', '.ll', '.log')]
    inp.write_text(source)
    with log.open('w') as stream:
        result = subprocess.run([str(tool.resolve()), f'--input={inp}',
            '--input-ir=frisk.block_ir', f'--output={out}', '--math=mmac', '--llvm-opt=0',
            '--threads=128', '--block-warps=2,1', '--wmma-layout=3.2',
            '--fuse-mask-add=0', '--uniform-masks=0'], cwd=directory,
            stdout=stream, stderr=subprocess.STDOUT, timeout=180)
    assert result.returncode == 0, log.read_text()[-6000:]
    rng = np.random.default_rng(42)
    q, k, v = [rng.normal(size=(1, 1, 65, 64)).astype(np.float16) for _ in range(3)]
    for block in (0, 1):
        expected = TailModel(reference_llvm, q, k, v, threads=128, block=block).run().reshape(q.shape)
        expected[:, :, 63:, :] = np.nan
        actual = TailModel(out.read_text(), q, k, v, threads=128, block=block).run().reshape(q.shape)
        np.testing.assert_allclose(actual, expected, atol=.001, rtol=.001, equal_nan=True)
    print('PASS per-copy store limit=63 with capacity=65: partial/empty writes and unchanged reads', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mytest', nargs='?', type=Path,
                        default=ROOT / 'Frisk/build/src/FriskExe')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='attention-tails-') as tmp:
        directory = args.output_dir.resolve() if args.output_dir else Path(tmp)
        directory.mkdir(parents=True, exist_ok=True)
        cases = [(s, 64, 32, 64, 1, 1, 'online') for s in (1, 31, 32, 33, 63, 65, 127, 129)]
        cases += [(65, 32, 64, 128, 2, 3, 'online'),
                  (32, 32, 64, 64, 1, 1, 'online'),
                  (33, 64, 32, 64, 2, 3, 'legacy'),
                  (64, 64, 32, 64, 1, 1, 'online')]
        for s, bm, bn, d, b, h, softmax in cases:
            for causal in (True, False):
                name = f's{s}-bm{bm}-bn{bn}-{softmax}-{causal}'
                source, _ = generate_ir(TEMPLATE.read_text(), bm, bn, 32, softmax,
                                        b=b, h=h, s=s, d=d, causal=causal)
                inp, out, log = [directory / (name + suffix) for suffix in ('.mlir', '.ll', '.log')]
                inp.write_text(source)
                # Complete tiles may use DMA behind a workgroup-uniform guard;
                # the tail arm must preserve checked accesses and zero fill.
                tail = bool(s % bm or s % bn)
                env = {**os.environ, 'FRISK_GM_TO_SHM_MODE': 'async' if tail else 'legacy'}
                command = [str(args.mytest.resolve()), f'--input={inp}', f'--output={out}',
                    '--math=mmac', '--llvm-opt=0', '--threads=128', '--block-warps=2,1',
                    '--wmma-layout=3.2', '--fuse-mask-add=0', '--uniform-masks=0']
                with log.open('w') as stream:
                    result = subprocess.run(command, cwd=directory, env=env,
                        stdout=stream, stderr=subprocess.STDOUT, timeout=180)
                diagnostics = log.read_text()
                assert result.returncode == 0, diagnostics[-6000:]
                assert not re.search(r'error:|Assertion .*failed|LLVM ERROR', diagnostics)
                text = out.read_text()
                block = diagnostics.split('---------- after createConvertFriskToBasePass ---------', 1)[1]
                block = block[:block.index('\n}\n') + 3]
                assert block.count('frisk.mem_mask') == (4 if tail else 0), block
                assert 'frisk.checked_global_io' not in block
                assert block.count(' mask %') == (4 if tail else 0), block
                assert block.count(' other %') == (3 if tail else 0), block
                if tail:
                    assert 'frisk.checked_global_io_lowered' in diagnostics
                error = check(text, s, bm, d, b, h, causal)
                print('PASS LLVM tail bounds, numerics and untouched output:', name, f'max_abs_error={error:.6g}', flush=True)
                if s in (1, 33, 65):
                    error = check(text, s, bm, d, b, h, causal, zero_qk=True)
                    print('PASS zero Q/K, V=1: padded keys excluded from softmax:', name,
                          f'max_abs_error={error:.6g}', flush=True)
                if (s, bm, bn, b, h, causal) == (65, 64, 32, 1, 1, False):
                    check_store_mask(args.mytest, directory, block, text)


if __name__ == '__main__':
    main()
