#!/usr/bin/env python3
"""Prove local DMA descriptors preserve 64-bit bases and bounded lane offsets."""
from pathlib import Path
import subprocess
import sys
import numpy as np

from check_attention_llvm_numerics import LLVMWorkgroupModel
from check_split_dma_export import fixture

ROOT = Path(__file__).resolve().parents[4]
TOOL = ROOT / 'Frisk/build/src/test/LegacyLLVMExportTest'


def export(source):
    result = subprocess.run([str(TOOL), '--dynamic-buffer-asm-dma', '-'],
                            input=source, text=True, capture_output=True, check=True)
    return result.stdout, result.stderr


def source():
    text = fixture(256).replace('ptr addrspace(1) %3) #0',
        'ptr addrspace(1) %3, i64 %qLen, i64 %kvLen) #0')
    text = text.replace('%permuted = xor i32 %tid, 37',
        '%bounded = and i32 %tid, 255\n  %permuted = xor i32 %bounded, 37')
    return text.replace('%src = getelementptr i8, ptr addrspace(1) %0, i32 %source.plus', '''
  %uniform.offset = mul i64 %qLen, 8192
  %tile = getelementptr i8, ptr addrspace(1) %0, i64 %uniform.offset
  %src = getelementptr i8, ptr addrspace(1) %tile, i32 %source.plus''')


class VirtualBase(LLVMWorkgroupModel):
    def __init__(self, text, q, k, v, length):
        self.virtual_offset = length * 8192
        super().__init__(text, q, k, v, scalar_args=(length, 1))

    def memory(self, ptr, ty, write=None):
        if write is None and np.any(self.active):
            start = (1 << 32) + self.virtual_offset
            in_virtual = (ptr >= start) & (ptr < start + self.mem[1 << 32].size * 2)
            if np.any(in_virtual[self.active]):
                assert np.all(in_virtual[self.active])
                ptr = ptr - self.virtual_offset
        return super().memory(ptr, ty, write)


def main():
    original = "\n".join(line for line in source().splitlines() if line.strip()) + "\n"
    output, log = export(original)
    assert 'rebased=1, capacity-guarded=0' in log, log
    assert 'dma.buffer.fits' not in output
    merged = original.replace(
        '%src = getelementptr i8, ptr addrspace(1) %tile, i32 %source.plus',
        '%wide = zext i32 %source.plus to i64\n'
        '  %sum = add i64 %uniform.offset, %wide\n'
        '  %src = getelementptr i8, ptr addrspace(1) %0, i64 %sum')
    scaled = merged.replace('%uniform.offset = mul i64 %qLen, 8192',
        '%uniform.offset = mul i64 %qLen, 4096').replace(
        '%wide = zext i32 %source.plus to i64',
        '%half.offset = lshr i32 %source.plus, 1\n'
        '  %wide = zext i32 %half.offset to i64').replace(
        '%src = getelementptr i8, ptr addrspace(1) %0, i64 %sum',
        '%scaled = shl i64 %sum, 1\n'
        '  %src = getelementptr i8, ptr addrspace(1) %0, i64 %scaled')
    correlated = merged.replace('%sum = add i64 %uniform.offset, %wide',
        '%three = mul i64 %wide, 3\n'
        '  %two = mul i64 %wide, 2\n'
        '  %difference = sub i64 %three, %two\n'
        '  %sum = add i64 %uniform.offset, %difference')
    correlated = correlated.replace(') #0 {', ') #0 !reqd_work_group_size !0 {')
    correlated += '\n!0 = !{i32 256, i32 1, i32 1}\n'
    variants = []
    for text in (original, merged, scaled, correlated):
        converted, log = export(text)
        assert 'rebased=1, capacity-guarded=0' in log, log
        variants.append((text, converted))
    rng = np.random.default_rng(20261204)
    q, k, v = [rng.normal(size=(1, 1024, 8)).astype(np.float16) for _ in range(3)]
    for original_variant, output_variant in variants:
        for length in (1, 524288, 2097152):
            before, after = [VirtualBase(ir, q, k, v, length).run()
                             for ir in (original_variant, output_variant)]
            np.testing.assert_array_equal(before, after)
            for tid in range(256):
                start = (tid ^ 37) * 16 + 8
                np.testing.assert_array_equal(after[tid * 8:(tid + 1) * 8],
                                              q.ravel()[start:start + 8])
    # Unknown and negative suffixes must retain the old capacity fallback;
    # never infer a compact address just because it is used in a full copy.
    for altered in (
        original.replace('%src = getelementptr i8, ptr addrspace(1) %tile, i32 %source.plus',
            '%wide = zext i32 %source.plus to i64\n'
            '  %unknown = mul i64 %wide, %kvLen\n'
            '  %src = getelementptr i8, ptr addrspace(1) %tile, i64 %unknown'),
        original.replace('%source.plus = add i32 %source.offset, 16',
                         '%source.plus = sub i32 %source.offset, 16'),
    ):
        result, log = export(altered)
        assert 'rebased=0, capacity-guarded=1' in log, log
        assert 'dma.buffer.fits' in result and 'load <8 x half>' in result
        if '%unknown = mul' in altered:
            prefix = altered.replace('%uniform.offset = mul i64 %qLen, 8192',
                                     '%uniform.offset = mul i64 %qLen, 0')
            guarded, _ = export(prefix)
            for length in (1, 524288):
                before, after = [LLVMWorkgroupModel(ir, q, k, v,
                    scalar_args=(length, 1)).run() for ir in (prefix, guarded)]
                np.testing.assert_array_equal(before, after)
    print('PASS dynamic DMA: noncontiguous packets, 64-bit bases across 4/16 GiB, conservative fallback')


if __name__ == '__main__':
    main()
