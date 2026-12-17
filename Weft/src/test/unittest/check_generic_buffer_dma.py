#!/usr/bin/env python3
"""Check generic buffer-DMA address guards without allocating multi-GiB inputs."""
from pathlib import Path
import argparse
import subprocess

import numpy as np
from check_attention_llvm_numerics import LLVMWorkgroupModel
from check_split_dma_export import fixture

ROOT = Path(__file__).resolve().parents[4]
TOOL = ROOT / 'Weft/build/src/test/LegacyLLVMExportTest'


class VirtualInput(LLVMWorkgroupModel):
    def __init__(self, text, q, k, v, displacement):
        super().__init__(text, q, k, v, scalar_args=(displacement,))
        self.virtual_start = (1 << 40) + displacement
        self.values['%0'][:] = 1 << 40

    def memory(self, ptr, ty, write=None):
        if write is None and np.all(ptr[self.active] >= 1 << 39):
            ptr = ptr - self.virtual_start + (1 << 32)
        return super().memory(ptr, ty, write)


def check_dynamic_pitch(tool, llvm_bin, q, k, v):
    # Represent a huge strided allocation by one packet per virtual row.
    source = fixture(256).replace('ptr addrspace(1) %3) #0 {',
        'ptr addrspace(1) %3, i64 %pitch) #0 !reqd_work_group_size !0 {')
    source += '!0 = !{i32 256, i32 1, i32 1}\n'
    source = source.replace('%src = getelementptr i8, ptr addrspace(1) %0, i32 %source.plus',
        '%row = zext i32 %permuted to i64\n'
        '  %offset = mul i64 %row, %pitch\n'
        '  %start = getelementptr i8, ptr addrspace(1) %0, i64 %offset\n'
        '  %src = getelementptr i8, ptr addrspace(1) %start, i64 16')
    converted = subprocess.run([tool, '--unbounded-buffer-asm-dma', '-'],
        input=source, text=True, capture_output=True, check=True).stdout
    assert 'dma.pitch.fits' in converted and 'amdgcn.ballot' not in converted
    optimized = subprocess.run([llvm_bin / 'opt', '-S', '-passes=default<O3>,verify',
        '-o', '-', '-'], input=converted, text=True, capture_output=True, check=True).stdout
    base = 1 << 44
    limit = ((1 << 32) - 1 - 16 - 16) // 255

    class VirtualRows(LLVMWorkgroupModel):
        def memory(self, ptr, ty, write=None):
            if write is None and np.all(ptr[self.active] > base // 2):
                expected = base + (np.arange(self.t) ^ 37) * pitch + 16
                np.testing.assert_array_equal(ptr[self.active], expected[self.active])
                ptr = (1 << 32) + (np.arange(self.t) ^ 37) * 16
            return super().memory(ptr, ty, write)

    for pitch in (32, limit & ~15, (limit & ~15) + 16, 1 << 33, -32):
        for ir in (converted, optimized):
            model = VirtualRows(ir, q, k, v, scalar_args=(pitch,))
            model.values['%0'][:] = base
            result = model.run()
            assert bool(model.dma_count) == (0 <= pitch <= limit)
            expected = q.reshape(-1, 8)[np.arange(256) ^ 37]
            np.testing.assert_array_equal(result[:2048].reshape(256, 8), expected)
    print('PASS dynamic pitch bounds, uniform guard, exact fallback pointers and O3')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-tool', type=Path, default=TOOL)
    parser.add_argument('--llvm-bin', type=Path, default=Path('/data2/xsl/install/bin'))
    args = parser.parse_args()
    rng = np.random.default_rng(21)
    q, k, v = [rng.normal(size=(1, 1024, 8)).astype(np.float16) for _ in range(3)]
    check_dynamic_pitch(args.export_tool, args.llvm_bin, q, k, v)
    for participants in (128, 256):
        source = fixture(participants).replace(
            'ptr addrspace(1) %3) #0', 'ptr addrspace(1) %3, i64 %displacement) #0')
        source = source.replace(
            '%src = getelementptr i8, ptr addrspace(1) %0, i32 %source.plus',
            '%local = zext i32 %source.plus to i64\n'
            '  %offset = add i64 %displacement, %local\n'
            '  %src = getelementptr i8, ptr addrspace(1) %0, i64 %offset')
        # Same addresses, but the subtract of a runtime value cannot be
        # split by the window proof. Exercise both sides of the fallback.
        unproven = source.replace('%offset = add i64 %displacement, %local',
            '%negative = sub i64 0, %displacement\n  %offset = sub i64 %local, %negative')
        converted = subprocess.run([args.export_tool, '--unbounded-buffer-asm-dma', '-'],
            input=unproven, text=True, capture_output=True, check=True).stdout
        assert 'buffer_load_dwordx4' in converted
        assert 'llvm.amdgcn.ballot.i64' in converted
        assert 's_waitcnt vmcnt(0)' in converted
        # The original uniform base plus bounded lane offsets permits DMA
        # even when the displacement crosses 4 GiB.
        rebased = subprocess.run([args.export_tool, '--unbounded-buffer-asm-dma', '-'],
            input=source, text=True, capture_output=True, check=True).stdout
        assert 'buffer_load_dwordx4' in rebased and 'dma.buffer.fits' not in rebased
        # Test the post-cleanup CFG as well as the original export. The boundary
        # cases select different paths in different waves of the same block.
        optimized = subprocess.run([args.llvm_bin / 'opt', '-S',
            '-passes=default<O3>,verify', '-o', '-'], input=converted,
            text=True, capture_output=True, check=True).stdout
        subprocess.run([args.llvm_bin / 'llc', '-mcpu=gfx950', '-filetype=obj',
            '-o', '/dev/null', '-'], input=optimized, text=True,
            capture_output=True, check=True)
        for offset in (0, (1 << 32) - 8192, (1 << 32) - 4096,
                       (1 << 32) - 16, 1 << 32, 1 << 34):
            expected = VirtualInput(source, q, k, v, offset).run()
            model = VirtualInput(rebased, q, k, v, offset)
            np.testing.assert_array_equal(model.run(), expected)
            assert model.dma_count == 1
            for tid in range(participants):
                start = (tid ^ 37) * 16 + 8
                np.testing.assert_array_equal(expected[tid * 8:(tid + 1) * 8],
                                              q.ravel()[start:start + 8])
            for ir in (converted, optimized):
                model = VirtualInput(ir, q, k, v, offset)
                actual = model.run()
                np.testing.assert_array_equal(actual, expected)
                assert bool(model.dma_count) == (offset < (1 << 32) - 16)
            print(f'PASS {participants} lanes, displacement={offset}: exact data and guards')


if __name__ == '__main__':
    main()
