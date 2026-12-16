#!/usr/bin/env python3
"""Exact matrix-read address suffixes, including reuse and post-export replay."""
import ctypes
from pathlib import Path
import re
import sys
import tempfile

from check_integer_comparison_lifetimes import LLVM, body, cpu_module, run
from check_register_lifetimes import normalize_metadata_ids

READ = 'llvm.hcu.ds.read.m32x16.b16.v4i32.p3'
ATTR = '"weft.register_lifetimes"="1"'


def fixture(name, op='or', attrs=ATTR, variable=False, grouped=False,
            reads=8, split=4):
    pointer = '%memory' if variable else '@memory'
    lines = [f'define void @{name}(i32 %tid, ptr %out, ptr addrspace(3) %memory) {attrs} {{',
             'entry:', '%base = and i32 %tid, 120']

    def address(i):
        return [f'%index{i} = {op} i32 %base, {i * 128}',
                f'%wide{i} = zext i32 %index{i} to i64',
                f'%ptr{i} = getelementptr [2 x i8], ptr addrspace(3) {pointer}, i64 %wide{i}']

    if not grouped:
        for i in range(4):
            lines += address(i)
    stores = []
    for i in range(reads):
        if grouped and i < 4:
            lines += address(i)
        if i == split:
            lines.append('call void asm sideeffect "", "~{memory}"()')
        lines.append(f'%r{i} = call <4 x i32> @{READ}(ptr addrspace(3) %ptr{i % 4}, i32 0)')
        target = stores if grouped else lines
        target += [f'%dst{i} = getelementptr i32, ptr %out, i32 {4*i}',
                   f'store <4 x i32> %r{i}, ptr %dst{i}, align 4']
    return '\n'.join(lines + stores + ['ret void', '}']) + '\n'


def cpu(text):
    text = cpu_module(text).replace(READ, 'capture_matrix_address')
    text = re.sub(r'declare <4 x i32> @capture_matrix_address[^\n]+', '', text)
    return text + '''
define <4 x i32> @capture_matrix_address(ptr addrspace(3) %p, i32 %unused) {
 %address = ptrtoint ptr addrspace(3) %p to i64
 %origin = ptrtoint ptr addrspace(3) @memory to i64
 %difference = sub i64 %address, %origin
 %offset = trunc i64 %difference to i32
 %insert = insertelement <4 x i32> poison, i32 %offset, i32 0
 %splat = shufflevector <4 x i32> %insert, <4 x i32> poison, <4 x i32> zeroinitializer
 ret <4 x i32> %splat
}
'''


def main():
    tool = Path(sys.argv[1]).resolve()
    source = ('target triple = "amdgcn-amd-amdhsa"\n'
              '@memory = addrspace(3) global [4096 x i8] zeroinitializer\n'
              f'declare <4 x i32> @{READ}(ptr addrspace(3), i32)\n')
    for op in ('or', 'add', 'xor'):
        source += fixture('matrix_' + op, op)
    source += fixture('replay', attrs=ATTR + ' "weft.register_late_operands"="1"')
    source += fixture('strict', attrs='strictfp ' + ATTR)
    source += fixture('disabled', attrs='noinline optnone ' + ATTR)
    source += fixture('off', attrs='') + fixture('variable', variable=True)
    source += fixture('packets', 'or disjoint', grouped=True)
    source += fixture('burst', 'or disjoint', grouped=True, reads=9, split=None)
    source += fixture('wide', 'or disjoint', grouped=True).replace(
        'and i32 %tid, 120', 'and i32 %tid, -1024')
    result = run([tool, '--late-register-lifetimes', '-'], source)
    assert normalize_metadata_ids(run([tool, '--late-register-lifetimes', '-'], result)) == normalize_metadata_ids(result)
    optimized = run([LLVM/'opt', '-S', '-passes=default<O3>', '-'], result)
    names = ('matrix_or', 'matrix_add', 'matrix_xor', 'replay')
    for text in (result, optimized):
        run([LLVM/'opt', '-passes=verify', '-disable-output', '-'], text)
        for name in names:
            section = body(text, name)
            assert len(re.findall(r'%matrix.local.base\w* = ', section)) == 8
            operands = re.findall(r'@' + re.escape(READ) + r'\(ptr addrspace\(3\) (%[\w.]+),', section)
            assert len(operands) == len(set(operands)) == 8
        for name in ('strict', 'disabled', 'off', 'variable'):
            assert 'matrix.local.base' not in body(text, name)
        assert 'matrix.local.index' in body(text, 'matrix_or')
        # Four consecutive reads share a byte base. The intervening memory
        # clobber starts a fresh group. An unknown sign bit forbids scaling.
        packets = body(text, 'packets')
        assert len(re.findall(r'%matrix.local.base\w* = ', packets)) == 2
        assert 'matrix.local.index' not in packets
        # Even without a clobber, packet nine starts a new group.
        burst = body(text, 'burst')
        groups = re.split(r'%matrix.local.base\w* = ', burst)
        assert [section.count(READ) for section in groups] == [0, 8, 1]
        assert 'matrix.local.index' in body(text, 'wide')
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        libs = []
        for name, text in [('before', source), ('after', result), ('o3', optimized)]:
            ll, obj, so = [path/(name+s) for s in ('.ll', '.o', '.so')]
            ll.write_text(cpu(text))
            run([LLVM/'llc', '-O3', '-filetype=obj', '-relocation-model=pic', ll, '-o', obj])
            run(['cc', '-shared', obj, '-o', so])
            libs.append(ctypes.CDLL(str(so)))
        count = 0
        for name in (*names, 'packets'):
            functions = [getattr(lib, name) for lib in libs]
            for f in functions:
                f.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
                f.restype = None
            for tid in (*range(1024), 2**31, 2**32-1):
                records = []
                for f in functions:
                    data = (ctypes.c_uint32*32)()
                    f(tid, data, None)
                    records.append(list(data))
                expected = [2*((tid & 120) + c) for c in (0,128,256,384)*2 for _ in range(4)]
                assert records[0] == records[1] == records[2] == expected
                count += 1
        # Upstream LLVM cannot lower the HCU matrix intrinsic. An opaque asm
        # consumes exactly its address to test address selection on gfx900.
        probe = ('target triple = "amdgcn-amd-amdhsa"\n'
                 '@memory = addrspace(3) global [4096 x i8] undef\n'
                 f'declare <4 x i32> @{READ}(ptr addrspace(3), i32)\n'
                 + fixture('matrix_probe').replace('define void', 'define amdgpu_kernel void'))
        probe = run([tool, '--late-register-lifetimes', '-'], probe)
        probe = re.sub(r'call <4 x i32> @' + re.escape(READ) +
                       r'\(ptr addrspace\(3\) (%[\w.]+), i32 0\)',
                       r'call <4 x i32> asm sideeffect "", "=v,v"(ptr addrspace(3) \1)', probe)
        probe = run([LLVM/'opt', '-S', '-passes=default<O3>', '-'], probe)
        run([LLVM/'llc', '-O3', '-mcpu=gfx900', '-o', path/'matrix.s', '-'], probe)
        assembly = (path/'matrix.s').read_text()
        assert 's_trap' not in assembly
        assert 'v_lshl_add_u32' not in assembly and 'v_lshl_or_b32' not in assembly
        assert not re.search(r'v_mov_b32_e32 v\d+, 0x(?:100|200|300)\b', assembly)
    print(f'PASS: {count} exact matrix-address cases; reuse, O3, replay, exclusions')


if __name__ == '__main__':
    main()
