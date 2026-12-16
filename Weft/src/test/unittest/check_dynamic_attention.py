#!/usr/bin/env python3
"""Run one six-argument causal LLVM kernel at different runtime lengths.

Checks numerical output, allocation bounds, head boundaries and masked stores
using the lane interpreter, delaying DMA writes until the explicit wait.
This checks DMA readiness, but does not simulate independent wave timing.
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile
import hashlib
import json
import sys

import numpy as np

from check_attention_llvm_numerics import LLVMWorkgroupModel, report
from check_auto_pipeline_attention import DelayedDMA

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'script'))
from analyze_attention_codegen import llvm_report


def check_abi_contracts():
    tool = ROOT / 'Weft/build/src/test/ThreadTilingTest'
    source = '''module {
      func.func @Attn_p2(
        %q: memref<2x3x?x8xf16, strided<[?, ?, 8, 1]>, 1>,
        %k: memref<2x3x8x?xf16, strided<[?, ?, 1, 8]>, 1>,
        %v: memref<2x3x?x8xf16, strided<[?, ?, 8, 1]>, 1>,
        %o: memref<2x3x?x8xf16, strided<[?, ?, 8, 1]>, 1>,
        %queries: index, %keys: index)
        attributes {thread_num = 64 : i32, weft.seq_len_args = array<i64: 4, 5, 5, 4>} {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %head = arith.constant 2 : index
        %last = arith.subi %queries, %one : index
        %x = memref.load %q[%one, %head, %last, %zero]
          : memref<2x3x?x8xf16, strided<[?, ?, 8, 1]>, 1>
        memref.store %x, %o[%one, %head, %last, %zero]
          : memref<2x3x?x8xf16, strided<[?, ?, 8, 1]>, 1>
        return
      }
    }'''
    cases = [
        ('valid renamed lengths', source, None),
        ('missing binding', source.replace(', weft.seq_len_args = array<i64: 4, 5, 5, 4>', ''),
         'dynamic attention ABI requires Q/K/V/O'),
        ('wrong binding', source.replace('4, 5, 5, 4', '4, 4, 4, 4'),
         'dynamic attention ABI requires Q/K/V/O'),
        ('non-dense layout', source.replace('[?, ?, 8, 1]', '[?, ?, 9, 1]'),
         'zero-offset dense sequence-major strides'),
        ('wrong scalar type', source.replace('%keys: index', '%keys: i32'),
         'dynamic attention ABI requires Q/K/V/O'),
        ('mismatched heads', source.replace('2x3x8x?', '2x4x8x?'),
         'matching static batch, head and channel dimensions'),
    ]
    for name, text, error in cases:
        result = subprocess.run([str(tool), '--test-async-to-llvm', '--verify-each'],
                                input=text, text=True, capture_output=True, timeout=60)
        if error:
            assert result.returncode != 0 and error in result.stderr, (name, result.stderr)
        else:
            assert result.returncode == 0, result.stderr
            signature = next(line for line in result.stdout.splitlines()
                             if 'llvm.func @Attn_p2(' in line)
            assert signature.count('!llvm.ptr<1>') == 4, signature
            assert len(re.findall(r'%arg\d+: i64', signature)) == 2, signature
        print('PASS ABI contract:', name, flush=True)


def check_partial_packet():
    # An aligned logical mask cannot prove a runtime physical extent is a
    # multiple of the vector width. Keep the scalar fallback for capacity=1..3.
    source = '''module {
      func.func @packet(%x: memref<1x?xf16, 1>, %o: memref<1x4xf16, 1>)
          attributes {thread_num = 64 : i32} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %other = arith.constant -7.0 : f16
        %mask = weft.mem_mask(%c0, %c0, %c1, %c4) : tensor<1x4xi1>
        %scratch = memref.alloca() : memref<4xf16>
        weft.masked_io(%x, %mask, %c0, %c0 other %other)
            : (memref<1x?xf16, 1>, tensor<1x4xi1>, index, index, f16) -> () {
          %packet = vector.load %x[%c0, %c0] : memref<1x?xf16, 1>, vector<4xf16>
          vector.store %packet, %scratch[%c0] : memref<4xf16>, vector<4xf16>
        }
        %saved = vector.load %scratch[%c0] : memref<4xf16>, vector<4xf16>
        vector.store %saved, %o[%c0, %c0] : memref<1x4xf16, 1>, vector<4xf16>
        return
      }
    }'''
    tool = ROOT / 'Weft/build/src/test/ThreadTilingTest'
    result = subprocess.run([str(tool), '--finalize-thread-tiling', '--canonicalize',
                             '--cse', '--verify-each'], input=source, text=True,
                            capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert 'memref.dim %arg0' in result.stdout
    assert 'memref.load %arg0' in result.stdout, 'lost partial-packet scalar fallback'
    print('PASS dynamic physical extent: runtime guard and partial-packet fallback', flush=True)


def physical_position(q_len, head, block, *, group_size=4, reverse=True):
    if not group_size:
        return block, head
    queries = (q_len + 127) // 128
    logical = queries - 1 - block if reverse else block
    start = logical // group_size * group_size
    width = min(group_size, queries - start)
    linear = start * 32 + head * width + logical - start
    return linear % queries, linear // queries


class CheckedModel(DelayedDMA):
    def __init__(self, text, q, k, v, head, block, runtime_lengths=None):
        self.runtime_lengths = runtime_lengths or (q.shape[1], k.shape[1])
        super().__init__(text, q, k, v, head=head, block=block,
                         scalar_args=self.runtime_lengths)
        self.buffers = [q, k, v, q]
        self.written = np.zeros(q.size, dtype=bool)
        self.dma_calls = 0
        self.global_reads = [0, 0, 0]
        self.barriers = 0

    def workgroup_position(self):
        return physical_position(self.runtime_lengths[0], self.head, self.block)

    def call(self, body):
        x, y = self.workgroup_position()
        for axis, value in zip('xyz', (x, y, 0)):
            if f'@llvm.amdgcn.workgroup.id.{axis}(' in body:
                return np.full(self.t, value, dtype=np.int64)
        if re.search(r'buffer_load_dwordx[24]\b', body):
            self.dma_calls += 1
        if '@llvm.amdgcn.s.barrier(' in body:
            self.barriers += 1
        return super().call(body)

    def memory(self, ptr, ty, write=None):
        count = int(np.prod(self.shape(ty))) if self.shape(ty) else 1
        if np.any(self.active):
            live = ptr[self.active]
            bases = live // (1 << 32)
            if np.any(bases):
                assert np.all(bases == bases[0])
                number = int(bases[0]) - 1
                assert 0 <= number < 4
                assert 'half' in ty, 'expected FP16 global IO'
                offsets = (live - ((number + 1) << 32)) // 2
                size = np.prod(self.buffers[number].shape[1:])
                # Q/O use query heads; grouped attention shares physical K/V heads.
                groups = self.buffers[0].shape[0] // self.buffers[number].shape[0]
                physical_head = self.head // groups
                assert np.all(offsets >= physical_head * size), 'crossed head start'
                assert np.all(offsets + count <= (physical_head + 1) * size), 'crossed head end'
                if write is not None:
                    assert number == 3, 'wrote an input buffer'
                    indices = offsets[:, None] + np.arange(count)[None, :]
                    self.written[indices] = True
                else:
                    assert number < 3, 'read uninitialized output'
                    self.global_reads[number] += len(live) * count
        return super().memory(ptr, ty, write)


def check(text):
    header = next(line for line in text.splitlines()
                  if line.startswith('define amdgpu_kernel void '))
    assert len(re.findall(r'ptr addrspace\(1\)', header)) == 4, header
    assert len(re.findall(r'\bi64\b', header)) == 2, header
    assert 'buffer_load_dwordx4' in text, 'full-tile asm128 DMA was not restored'
    assert 's_waitcnt vmcnt(0)' in text, 'missing DMA completion wait'
    assert re.search(r'load .*ptr addrspace\(1\)', text), 'missing checked tail path'
    shared = re.findall(r'addrspace\(3\) global \[(\d+) x i8\]', text)
    assert shared and sum(map(int, shared)) <= 65536, 'LDS exceeds 64 KiB'
    loops = llvm_report(text)['repeated_mma_regions']
    assert len(loops) == 1, 'optional tail must not retain an LLVM backedge'
    assert loops[0]['mma'] == 256 and loops[0]['barriers'] <= 8
    assert loops[0]['global_loads'] == 0, 'capacity fallback remains in the complete-tile loop'
    print('PASS dynamic steady loop: one MMA loop, <=8 barriers, no synchronous global loads', flush=True)
    print('LLVM SHA256:', hashlib.sha256(text.encode()).hexdigest(), flush=True)
    rng = np.random.default_rng(2026)
    records = []
    cases = [(1, 1), (127, 127), (128, 128), (129, 129),
             (127, 129), (129, 127), (257, 1), (1, 257), (4096, 4096), (4100, 4100),
             (129, 4100), (4100, 129)]
    for q_len, kv_len in cases:
        q = rng.normal(size=(32, q_len, 128)).astype(np.float16)
        k, v = [rng.normal(size=(32, kv_len, 128)).astype(np.float16)
                for _ in range(2)]
        # First and last heads expose independent qLen/kvLen head strides;
        # first and last query blocks exercise both full and partial tiles.
        queries = (q_len + 127) // 128
        # Check the inverse map is a bijection for every dispatched workgroup,
        # including Q < groupSize and the one-query final group at length 4100.
        dispatch = {physical_position(q_len, head, block)
                    for head in range(32) for block in range(queries)}
        assert dispatch == {(x, y) for y in range(32) for x in range(queries)}
        positions = [(0, 0), (31, queries - 1)]
        if queries > 1:
            positions.extend([(31, 0), (0, queries - 1)])
        if q_len == 4100:
            positions.insert(1, (1, 1))
        for head, block in positions:
            model = CheckedModel(text, q, k, v, head, block)
            result = model.run().reshape(q.shape)
            assert not model.pending, 'DMA remains outstanding at return'
            if q_len >= 128 and block == 0 and kv_len >= 128:
                assert model.dma_calls, 'complete tiles did not execute DMA'
            start, end = block * 128, min((block + 1) * 128, q_len)
            key_end = min(end, kv_len)
            scores = (q[head, start:end].astype(np.float32)
                      @ k[head, :key_end].astype(np.float32).T) / np.sqrt(128)
            scores[np.arange(key_end)[None, :] > np.arange(start, end)[:, None]] = -np.inf
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            expected = weights @ v[head, :key_end].astype(np.float32)
            assert report(f'qLen={q_len} kvLen={kv_len} head={head} block={block}',
                          result[head, start:end], expected)
            writes = np.zeros_like(q, dtype=bool)
            writes[head, start:end] = True
            assert np.array_equal(model.written.reshape(q.shape), writes), 'incorrect output coverage'
            assert np.all(np.isnan(result[~writes])), 'modified an unrelated output row'
            if q_len == kv_len == 4096:
                assert model.global_reads[0] == 128 * 128, 'Q was reloaded in the key loop'
                if block > 0:
                    assert model.overlapped_mma > 0, 'V DMA did not overlap computation'
            records.append(dict(q_len=q_len, kv_len=kv_len, head=head, query_block=block,
                                allclose=True,
                                max_abs_error=float(np.max(np.abs(result[head, start:end] - expected))),
                                q_read_bytes=model.global_reads[0] * 2,
                                dma_calls=model.dma_calls, barriers=model.barriers,
                                overlapped_mma=model.overlapped_mma))
            print(f'  DMA calls={model.dma_calls}, Q bytes={model.global_reads[0] * 2}, '
                  f'barriers={model.barriers}, overlap={model.overlapped_mma}; '
                  'checked allocation/head bounds, exact writes', flush=True)
    directed = check_directed(text)
    check_buffer_capacity(text)
    print('PASS one dynamic causal kernel: ABI, numerics, bounds, delayed DMA and reordered dispatch', flush=True)
    return dict(sha256=hashlib.sha256(text.encode()).hexdigest(), hardware_tested=False,
                verification='LLVM lane interpreter with DMA writes delayed until wait',
                coverage='Selected query tiles/heads; full dispatch bijection for each length',
                lds_bytes=sum(map(int, shared)), atol=.01, rtol=.01,
                checks=['allocation and head read/write bounds', 'exact output write coverage',
                        'DMA readiness', 'runtime workgroup mapping',
                        'DMA descriptor windows across 4GiB (sparse prefix model)',
                        '4096 Q read once and V DMA overlapped with MMA',
                        'zero scores and forced lazy-softmax rebase across main/tail'],
                cases=records, directed_cases=directed)


def check_directed(text):
    records = []
    rng = np.random.default_rng(2028)
    for q_len, kv_len in ((129, 129), (257, 257), (257, 129)):
        for kind in ('zero', 'rebase'):
            q = np.ones((32, q_len, 128), dtype=np.float16)
            k = np.ones((32, kv_len, 128), dtype=np.float16)
            v = rng.normal(size=k.shape).astype(np.float16)
            if kind == 'zero':
                q.fill(0)
                v.fill(1)
            else:
                k[:, :128].fill(-1)
                k[:, 256:].fill(2)
            head, block = 31, (q_len - 1) // 128
            model = CheckedModel(text, q, k, v, head, block)
            actual = model.run().reshape(q.shape)[head, block * 128:]
            scores = q[head, block * 128:].astype(np.float32) @ k[head].astype(np.float32).T / np.sqrt(128)
            scores[np.arange(kv_len)[None, :] > np.arange(block * 128, q_len)[:, None]] = -np.inf
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            expected = weights @ v[head].astype(np.float32)
            assert report(f'{kind} qLen={q_len} kvLen={kv_len}', actual, expected)
            assert not model.pending
            records.append(dict(kind=kind, q_len=q_len, kv_len=kv_len, allclose=True,
                                max_abs_error=float(np.max(np.abs(actual - expected)))))
    return records


def check_buffer_capacity(text):
    # Sparse allocation model: for head=0/block=0, causal attention accesses
    # only the first 128 rows. Back that prefix, and vary only the descriptor
    # lengths around 4 GiB to verify local DMA descriptor windows without
    # allocating several GiB in this CPU test.
    rng = np.random.default_rng(2027)
    q, k, v = [rng.normal(size=(32, 128, 128)).astype(np.float16) for _ in range(3)]
    for length in (524287, 524288):
        model = CheckedModel(text, q, k, v, 0, 0, runtime_lengths=(length, length))
        actual = model.run().reshape(q.shape)[0]
        scores = q[0].astype(np.float32) @ k[0].astype(np.float32).T / np.sqrt(128)
        scores[np.triu_indices(128, 1)] = -np.inf
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        assert report(f'4GiB guard, virtual seqLen={length}', actual,
                      weights @ v[0].astype(np.float32))
        assert model.dma_calls, 'bounded packets should retain DMA above 4GiB'
        assert not model.pending
    print('PASS 4GiB allocation boundary: bounded DMA windows on both sides', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--llvm', type=Path, help='Reuse an already compiled LLVM file')
    parser.add_argument('--json', type=Path, help='Write validation and execution counters')
    args = parser.parse_args()
    check_abi_contracts()
    check_partial_packet()
    if args.llvm:
        result = check(args.llvm.read_text())
        if args.json:
            args.json.write_text(json.dumps(dict(artifact=str(args.llvm), **result), indent=2) + '\n')
        return
    with tempfile.TemporaryDirectory(prefix='dynamic-attention-') as directory:
        output = Path(directory) / 'causal.ll'
        log = Path(directory) / 'compile.log'
        with log.open('w') as stream:
            result = subprocess.run(['bash', str(ROOT / 'generate_kernel_causal_dynshape.sh'),
                                     str(ROOT / 'blockIR_causal_dynshape.mlir'), str(output)],
                                    stdout=stream, stderr=subprocess.STDOUT)
        assert result.returncode == 0, log.read_text()[-8000:]
        result = check(output.read_text())
        if args.json:
            args.json.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
