#!/usr/bin/env python3
"""Exact all/any bounds guards, including SLP's mixed signed/unsigned shuffle."""
import ctypes
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[4]
TOOL = ROOT / 'Frisk/build/src/test/LegacyLLVMExportTest'
LLVM = Path('/data2/xsl/install/bin')


def run(command, text):
    result = subprocess.run(list(map(str, command)), input=text, text=True,
                            capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result.stdout


def fixture(name, pred, mask, shuffle=True, poison=False, attrs=''):
    merge = ('%cmp = shufflevector <4 x i1> %lt, <4 x i1> %gt, '
             f'<4 x i32> <i32 0, i32 1, i32 6, i32 {"poison" if poison else 7}>')
    if not shuffle:
        merge = '%cmp = icmp ule <4 x i64> %v3, %limits'
    return f'''define i1 @{name}(i64 %a, i64 %b, i64 %n, i64 %o) {attrs} {{
  %v0 = insertelement <4 x i64> poison, i64 %a, i32 0
  %v1 = insertelement <4 x i64> %v0, i64 %b, i32 1
  %v2 = insertelement <4 x i64> %v1, i64 %n, i32 2
  %v3 = insertelement <4 x i64> %v2, i64 %o, i32 3
  %limits = insertelement <4 x i64> <i64 poison, i64 128, i64 0, i64 -1>, i64 %n, i32 0
  %lt = icmp ult <4 x i64> %v3, %limits
  %gt = icmp sgt <4 x i64> %v3, %limits
  {merge}
  %bits = bitcast <4 x i1> %cmp to i4
  %test = icmp {pred} i4 %bits, {mask}
  ret i1 %test
}}
'''


def main():
    functions, names = [], []
    for shuffle in (False, True):
        for pred in ('eq', 'ne'):
            for mask in (0, -1, 3):
                name = f'guard_{int(shuffle)}_{pred}_{mask & 15}'
                source = fixture(name, pred, mask, shuffle)
                output = run([TOOL, '--scalarize-vector-guards', '-'], source)
                assert ('bitcast <4 x i1>' in output) == (mask == 3)
                assert run([TOOL, '--scalarize-vector-guards', '-'], output) == output
                functions.extend([source.replace('@guard_', '@original_guard_'),
                                  output[output.index('define '):]])
                names.append(name)
    for attrs, poison in [('strictfp', False), ('noinline optnone', False), ('', True)]:
        source = fixture('unchanged', 'eq', -1, poison=poison, attrs=attrs)
        assert 'bitcast <4 x i1>' in run([TOOL, '--scalarize-vector-guards', '-'], source)
    with tempfile.TemporaryDirectory(prefix='bounds-guards-') as tmp:
        tmp = Path(tmp)
        text = '\n'.join(functions)
        run([LLVM / 'opt', '-passes=verify', '-disable-output', '-'], text)
        run([LLVM / 'llc', '-filetype=obj', '-relocation-model=pic', '-o', tmp / 'test.o'], text)
        run(['cc', '-shared', tmp / 'test.o', '-o', tmp / 'test.so'], None)
        library = ctypes.CDLL(str(tmp / 'test.so'))
        rng = random.Random(20261208)
        cases = [(a, b, n, a) for a in (-2**63, -1, 0, 127, 128, 2**32, 2**63-1)
                 for b in (-1, 0, 127, 128) for n in (-1, 0, 1, 129, 4100, 2**40)]
        cases += [tuple(rng.randrange(-2**63, 2**63) for _ in range(4)) for _ in range(1024)]
        for name in names:
            before, after = getattr(library, 'original_' + name), getattr(library, name)
            for fn in (before, after):
                fn.argtypes, fn.restype = [ctypes.c_int64] * 4, ctypes.c_bool
            for values in cases:
                assert before(*values) == after(*values), (name, values)
    print(f'PASS {len(names)} bounds guards, {len(cases)} inputs each; signed/unsigned, '
          'all/any, shuffled, arbitrary masks, poison, strict/optnone, idempotence')


if __name__ == '__main__':
    main()
