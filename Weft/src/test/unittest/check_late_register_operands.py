#!/usr/bin/env python3
"""Late i32 threshold/DMA rematerialization: exact values and O3 survival."""
import ctypes
from pathlib import Path
import random
import re
import sys
import tempfile

from check_integer_comparison_lifetimes import LLVM, body, cpu_module, run
from check_register_lifetimes import normalize_metadata_ids

ATTR = '"weft.register_lifetimes"="1"'
DMA = ('s_mov_b32 $0, $1\\0A\\09buffer_load_dwordx2 $2, $3, 0 offen lds')


def threshold(name, pred='slt', attrs=ATTR, loaded=False):
    constants = ', '.join(f'i32 {i + 64}' for i in range(8))
    base = 'load volatile i32, ptr %out' if loaded else 'and i32 %tid, 48'
    return f'''define void @{name}(i32 %tid, i32 %x, ptr %out) {attrs} {{
entry:
  %limit = and i32 %tid, 1
  %trip = add i32 %limit, 1
  %base = {base}
  %insert = insertelement <8 x i32> poison, i32 %base, i32 0
  %splat = shufflevector <8 x i32> %insert, <8 x i32> poison, <8 x i32> zeroinitializer
  %threshold = or <8 x i32> %splat, <{constants}>
  br label %loop
loop:
  %i = phi i32 [0, %entry], [%next, %loop]
  call void asm sideeffect "", "~{{memory}}"()
  %value = add i32 %x, %i
  %vi = insertelement <8 x i32> poison, i32 %value, i32 0
  %vs = shufflevector <8 x i32> %vi, <8 x i32> poison, <8 x i32> zeroinitializer
  %cmp = icmp {pred} <8 x i32> %vs, %threshold
  %result = zext <8 x i1> %cmp to <8 x i32>
  %offset = mul i32 %i, 8
  %dst = getelementptr i32, ptr %out, i32 %offset
  store volatile <8 x i32> %result, ptr %dst, align 4
  %next = add i32 %i, 1
  %again = icmp ult i32 %next, %trip
  br i1 %again, label %loop, label %exit, !llvm.loop !99
exit:
  ret void
}}
'''


def dma(name='dma', asm=DMA):
    lines = [f'define void @{name}(i32 %tid, i32 %x, ptr %out) {ATTR} {{',
             'entry:', 'store i32 0, ptr @count', '%base = and i32 %tid, -16',
             '%low = and i32 %x, 7', '%joined = or i32 %base, %low',
             '%scaled = shl i32 %joined, 1',
             '%limit = and i32 %tid, 1', '%trip = add i32 %limit, 1']
    for i in range(4):
        lines.append(f'%offset{i} = add i32 %scaled, {i*80}')
    lines += ['br label %loop', 'loop:', '%i = phi i32 [0, %entry], [%next, %loop]']
    for i in range(4):
        lines.append(f'%issue{i} = call i32 asm sideeffect "{asm}", '
                     f'"={{m0}},s,v,s,~{{memory}}"(i32 0, i32 %offset{i}, <4 x i32> zeroinitializer)')
    lines += ['%next = add i32 %i, 1', '%again = icmp ult i32 %next, %trip',
              'br i1 %again, label %loop, label %exit, !llvm.loop !99', 'exit:', 'ret void', '}']
    return '\n'.join(lines) + '\n'


def cpu(text):
    text = cpu_module(text)
    text = re.sub(r'(?:tail )?call i32 asm sideeffect "s_mov_b32[^"\n]+", '
                  r'"=\{m0\},s,v,s,~\{memory\}"\(i32 [^,]+, i32 ([^,]+), '
                  r'<4 x i32> [^\n]+?\)(?: #\d+)?', r'call i32 @capture(i32 \1)', text)
    return text + '''
define i32 @capture(i32 %value) {
 %n = load i32, ptr @count
 %dst = getelementptr [16 x i32], ptr @captured, i32 0, i32 %n
 store i32 %value, ptr %dst
 %next = add i32 %n, 1
 store i32 %next, ptr @count
 ret i32 0
}
'''


def main():
    tool = Path(sys.argv[1]).resolve()
    preds = ('eq', 'ne', 'ult', 'ule', 'ugt', 'uge', 'slt', 'sle', 'sgt', 'sge')
    source = ('target triple = "amdgcn-amd-amdhsa"\n@count = global i32 0\n'
              '@captured = global [16 x i32] zeroinitializer\n')
    source += ''.join(threshold(p, p) for p in preds) + dma()
    source += threshold('strict', attrs='strictfp ' + ATTR)
    source += threshold('disabled', attrs='noinline optnone ' + ATTR)
    source += threshold('off', attrs='') + threshold('load_base', loaded=True)
    source += dma('unknown_asm', DMA + '\\0A\\09s_nop 0')
    source += '!99 = distinct !{!99, !100}\n!100 = !{!"llvm.loop.disable_nonforced"}\n'
    result = run([tool, '--late-register-lifetimes', '-'], source)
    assert normalize_metadata_ids(run([tool, '--late-register-lifetimes', '-'], result)) == normalize_metadata_ids(result)
    optimized = run([LLVM/'opt', '-S', '-passes=default<O3>', '-'], result)
    for text in (result, optimized):
        run([LLVM/'opt', '-passes=verify', '-disable-output', '-'], text)
        for name in (*preds, 'dma'):
            section = body(text, name)
            preheader, loop = section.split('loop:', 1)
            assert 'operand.local.base' not in preheader
            assert 'operand.local.base' in loop
        assert 'dma.local.step' in body(text, 'dma')
        for name in ('strict', 'disabled', 'off', 'load_base', 'unknown_asm'):
            assert 'operand.local.base' not in body(text, name), name
    # Control-flow/instruction placement changes must not alter integer results,
    # including signed edges and wrapping DMA offsets. Identity asms are removed
    # only for the CPU oracle; DMA calls record their exact address operands.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        libs = []
        for name, text in [('before', source), ('after', result), ('o3', optimized)]:
            ll, obj, so = [path/(name+s) for s in ('.ll', '.o', '.so')]
            ll.write_text(cpu(text))
            run([LLVM/'llc', '-O3', '-filetype=obj', '-relocation-model=pic', ll, '-o', obj])
            run(['cc', '-shared', obj, '-o', so])
            libs.append(ctypes.CDLL(str(so)))
        rng = random.Random(20261214)
        values = [0, 1, 63, 64, 79, 127, 128, 2**31-1, 2**31, 2**32-1]
        cases = [(t, x) for t in range(256) for x in values]
        cases += [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(512)]
        count = 0
        for name in (*preds, 'dma'):
            funcs = [getattr(lib, name) for lib in libs]
            for f in funcs:
                f.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
                f.restype = None
            for tid, x in cases:
                records = []
                for lib, f in zip(libs, funcs):
                    data = (ctypes.c_uint32*16)()
                    f(tid, x, data)
                    records.append(bytes((ctypes.c_uint32*8).in_dll(lib, 'captured'))
                                   if name == 'dma' else bytes(data))
                assert records[0] == records[1] == records[2], (name, tid, x)
                count += 1
        run([LLVM/'llc', '-O3', '-mcpu=gfx900', '-o', path/'gpu.s', '-'], optimized)
        assembly = (path/'gpu.s').read_text()
        dma_assembly = assembly.split('\ndma:', 1)[1].split('.Lfunc_end', 1)[0]
        assert 'v_lshl_add_u32' not in dma_assembly
        assert 'v_lshl_or_b32' not in dma_assembly
        assert not re.search(r'v_mov_b32_e32 v\d+, 0x(?:50|a0|f0)\b', dma_assembly)
    print(f'PASS: {count} CPU equivalence cases; O3 placement, unsupported inputs, replay, gfx900 codegen')


if __name__ == '__main__':
    main()
