#!/usr/bin/env python3
"""Prove local DMA descriptors preserve 64-bit bases and bounded lane offsets."""
from pathlib import Path
import re
import subprocess
import sys
import numpy as np

from check_attention_llvm_numerics import LLVMWorkgroupModel
from check_split_dma_export import fixture

ROOT = Path(__file__).resolve().parents[4]
TOOL = ROOT / 'Weft/build/src/test/LegacyLLVMExportTest'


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


def check_local_offsets(text):
    definitions = dict(re.findall(r'^\s*(%[\w.]+) = (.*)$', text, re.M))
    offsets = re.findall(r'buffer_load_dwordx[24][^\n]*\(i32 [^,]+, i32 (%[\w.]+),', text)
    assert offsets, text
    for offset in offsets:
        pending, seen = [offset], set()
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            assert name not in ('%qLen', '%kvLen', '%iter'), (offset, name)
            expression = definitions.get(name, '')
            assert 'ptrtoint' not in expression, (offset, expression)
            pending.extend(re.findall(r'%[\w.]+', expression))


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
    # Reassociation of the predicated LDS swizzle can move a negative
    # correction into a separate GEP. Only the complete lane offset fits.
    split = correlated.replace(
        '%difference = sub i64 %three, %two\n'
        '  %sum = add i64 %uniform.offset, %difference\n'
        '  %src = getelementptr i8, ptr addrspace(1) %0, i64 %sum',
        '%sum = add i64 %uniform.offset, %three\n'
        '  %start = getelementptr i8, ptr addrspace(1) %0, i64 %sum\n'
        '  %neg = sub i64 0, %two\n'
        '  %src = getelementptr i8, ptr addrspace(1) %start, i64 %neg')
    assert split != correlated
    # A later copy round can carry its positive displacement in a GEP
    # constant while the lane-dependent term is negative for every thread.
    displaced = split.replace(
        '%neg = sub i64 0, %two',
        '%neg = sub i64 %wide, 8192').replace(
        '%sum = add i64 %uniform.offset, %three',
        '%sum = add i64 %uniform.offset, 8192')
    variants = []
    for text in (original, merged, scaled, correlated, split, displaced):
        converted, log = export(text)
        assert 'rebased=1, capacity-guarded=0' in log, log
        check_local_offsets(converted)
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
    # Sibling packet offsets must share a descriptor, even when an outer
    # uniform GEP or disjoint OR hides the constant. Keep both DMA writes in
    # disjoint LDS slots and verify the second packet across 4/16 GiB bases.
    dma = 'llvm.amdgcn.global.load.async.lds'
    call = f'call void @{dma}(ptr addrspace(1) %src, ptr addrspace(3) %dst, i32 16, i32 0, i32 0)'
    for operation in ('add', 'or disjoint'):
        sibling = original.replace('[4352 x i8]', '[8448 x i8]').replace(
            '%tile = getelementptr i8, ptr addrspace(1) %0, i64 %uniform.offset',
            f'%packet.base = {operation} i64 %uniform.offset, 64\n'
            '  %tile = getelementptr i8, ptr addrspace(1) %0, i64 %packet.base')
        sibling = sibling.replace(call, call + '\n'
            '  %src2 = getelementptr i8, ptr addrspace(1) %src, i64 64\n'
            '  %dst2 = getelementptr i8, ptr addrspace(3) %dst, i64 4096\n'
            f'  call void @{dma}(ptr addrspace(1) %src2, ptr addrspace(3) %dst2, i32 16, i32 0, i32 0)')
        sibling = sibling.replace('%read.offset = add i32 %out.offset, 128',
                                  '%read.offset = add i32 %out.offset, 4224')
        converted, log = export(sibling)
        assert 'rebased=2, capacity-guarded=0' in log, log
        check_local_offsets(converted)
        optimized = subprocess.run(['/data2/xsl/install/bin/opt', '-S',
            '-passes=instcombine,early-cse,verify', '-o', '-'], input=converted,
            capture_output=True, text=True, check=True).stdout
        descriptors = re.findall(r'buffer_load_dwordx4[^\n]*<4 x i32> (%[\w.]+)', optimized)
        assert len(descriptors) == 2 and len(set(descriptors)) == 1, descriptors
        for length in (1, 524288, 2097152):
            before, after = [VirtualBase(ir, q, k, v, length).run()
                             for ir in (sibling, converted)]
            np.testing.assert_array_equal(before, after)
            for tid in range(256):
                start = (tid ^ 37) * 16 + 8 + 64
                np.testing.assert_array_equal(after[tid * 8:(tid + 1) * 8],
                                              q.ravel()[start:start + 8])
    # The descriptor advances with the uniform loop IV, while the per-lane
    # offset must be independent of it even before LLVM reassociation/LICM.
    loop = original.replace('  %tid =', 'entry:\n  %tid =').replace(
        '  br i1 %active, label %copy, label %done',
        '  br label %loop\nloop:\n'
        '  %iter = phi i64 [ 0, %entry ], [ %next, %exit ]\n'
        '  br i1 %active, label %copy, label %done').replace(
        '%tile = getelementptr i8, ptr addrspace(1) %0, i64 %uniform.offset',
        '%step = shl i64 %iter, 8\n'
        '  %tile.offset = add i64 %uniform.offset, %step\n'
        '  %tile = getelementptr i8, ptr addrspace(1) %0, i64 %tile.offset').replace(
        'exit:\n  ret void', 'exit:\n  %next = add i64 %iter, 1\n'
        '  %more = icmp ult i64 %next, 3\n'
        '  br i1 %more, label %loop, label %finish\nfinish:\n  ret void')
    converted, log = export(loop)
    assert 'rebased=1, capacity-guarded=0' in log, log
    check_local_offsets(converted)
    for length in (1, 524288, 2097152):
        before, after = [VirtualBase(ir, q, k, v, length).run() for ir in (loop, converted)]
        np.testing.assert_array_equal(before, after)
        for tid in range(256):
            start = (tid ^ 37) * 16 + 8 + 256
            np.testing.assert_array_equal(after[tid * 8:(tid + 1) * 8],
                                          q.ravel()[start:start + 8])
    # Unknown and negative suffixes must retain the old capacity fallback;
    # never infer a compact address just because it is used in a full copy.
    for altered in (
        split.replace('%two = mul i64 %wide, 2', '%two = mul i64 %wide, 4'),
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
    print('PASS dynamic DMA: shared packet descriptors, noncontiguous packets, '
          'loop/shape-independent local offsets, 64-bit bases across 4/16 GiB, conservative fallback')


if __name__ == '__main__':
    main()
