#!/usr/bin/env python3
"""Shared constant masks: late comparisons, exact FP semantics and O3 survival."""
import ctypes
import random
import re
import sys
import tempfile
from pathlib import Path

from check_integer_comparison_lifetimes import LLVM, body, cpu_module, run
from check_register_lifetimes import normalize_metadata_ids


def fixture(name, predicate="ult", attrs='"weft.register_lifetimes"="1"', extra=""):
    lines = [f'define void @{name}(i64 %a, i64 %b, float %x, ptr %out) {attrs} {{']
    for i in range(8):
        lines += [f'  %a{i} = or i64 %a, {i * 17}',
                  f'  %c{i} = icmp {predicate} i64 %a{i}, %b',
                  f'  %m{i} = select i1 %c{i}, float 0.0, float 0xFFF0000000000000']
    if extra:
        lines.append(extra)
    # Same masks reused by two score rows, with fixed side effects separating
    # their production and consumption. No math or side effect may be reordered.
    for row in range(2):
        lines.append('  call void asm sideeffect "", "~{memory}"()')
        for i in range(8):
            n = row * 8 + i
            lines += [f'  %s{n} = fadd float %x, %m{i}',
                      f'  %p{n} = getelementptr float, ptr %out, i32 {n}',
                      f'  store volatile float %s{n}, ptr %p{n}']
    return '\n'.join(lines + ['  ret void', '}']) + '\n'


def main():
    tool = Path(sys.argv[1]).resolve()
    predicates = ('eq', 'ne', 'ult', 'ule', 'ugt', 'uge', 'slt', 'sle', 'sgt', 'sge')
    source = 'target triple = "amdgcn-amd-amdhsa"\n'
    source += ''.join(fixture(p, p) for p in predicates)
    source += fixture('fresh', attrs='')
    source += fixture('strict', attrs='strictfp')
    source += fixture('disabled', attrs='noinline optnone')
    # A non-add consumer prevents localization of that mask.
    source += fixture('mixed', extra='  store volatile float %m0, ptr %out')
    output = run([tool, '--optimize-register-lifetimes', '-'], source)
    run([LLVM/'opt', '-passes=verify', '-disable-output', '-'], output)
    again = run([tool, '--optimize-register-lifetimes', '-'], output)
    assert normalize_metadata_ids(again) == normalize_metadata_ids(output)
    optimized = run([LLVM/'opt', '-S', '-passes=default<O3>', '-'], output)
    run([LLVM/'opt', '-passes=verify', '-disable-output', '-'], optimized)
    for name in (*predicates, 'fresh'):
        for text in (output, optimized):
            section = body(text, name)
            windows = section.split('call void asm sideeffect "", "~{memory}"()')
            assert len(windows) == 3, (name, section)
            assert '"=v,0,i"' not in windows[0], (name, 'early anchored index')
            assert all(w.count('"=v,0,i"') >= 7 for w in windows[1:]), name
        assert body(output, name).count('fadd float') == 16
    for name in ('strict', 'disabled'):
        assert 'compare.local' not in body(output, name)
    # Preserve explicit schedule mode, even when the input has no old marker.
    scheduled = run([tool, '--scheduled-register-lifetimes', '-'],
                    source.replace('"weft.register_lifetimes"="1"', ''))
    assert 'compare.local' not in scheduled
    assert body(output, 'mixed').count('select i1') >= 1

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        libraries = []
        for name, text in [('before', source), ('after', output), ('o3', optimized)]:
            ll, obj, so = [path/(name+s) for s in ('.ll', '.o', '.so')]
            ll.write_text(cpu_module(text))
            run([LLVM/'llc', '-O3', '-filetype=obj', '-relocation-model=pic', ll, '-o', obj])
            run(['cc', '-shared', obj, '-o', so])
            libraries.append(ctypes.CDLL(str(so)))
        boundaries = (0, 1, 127, 128, 2**32-1, 2**32, 2**32+127,
                      2**63-1, 2**63, 2**64-1)
        pairs = [(a, b) for a in boundaries for b in boundaries]
        rng = random.Random(20261214)
        pairs += [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(100)]
        count = 0
        for name in (*predicates, 'fresh', 'mixed'):
            funcs = [getattr(lib, name) for lib in libraries]
            for func in funcs:
                func.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float,
                                 ctypes.POINTER(ctypes.c_float)]
                func.restype = None
            for a, b in pairs:
                for x in (0.0, -0.0, 1.25, -3.5, float('inf'), -float('inf'), float('nan')):
                    results = []
                    for func in funcs:
                        array = (ctypes.c_float * 16)()
                        func(a, b, x, array)
                        results.append(bytes(array))
                    assert results[0] == results[1] == results[2], (name, a, b, x)
                    count += 1
        gpu = path/'gpu.ll'
        gpu.write_text(optimized)
        run([LLVM/'llc', '-O3', '-mcpu=gfx900', gpu, '-o', path/'gpu.s'])
    print(f'PASS {count} bitwise CPU cases; late per-row mask indices survive O3; '
          'strict/optnone/scheduled fallbacks; idempotence; gfx900 constraint legality')


if __name__ == '__main__':
    main()
