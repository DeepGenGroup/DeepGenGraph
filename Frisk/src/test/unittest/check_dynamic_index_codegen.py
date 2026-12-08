#!/usr/bin/env python3
"""Dynamic origins must not hide thread-only layout inverses from enumeration."""
import ctypes
from pathlib import Path
import re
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


def fixture(count):
    # The mixed expression comes from the masked Q/V copy's inverse packing.
    return f'''target triple = "amdgcn-amd-amdhsa"
declare i32 @llvm.amdgcn.workitem.id.x()
define amdgpu_kernel void @index(ptr %out, i64 %origin) {{
  %tid = call i32 @llvm.amdgcn.workitem.id.x(), !range !0
  %t = zext i32 %tid to i64
  %a = add i64 %origin, %t
  %b = lshr i64 %t, 4
  %c = shl i64 %b, 3
  %d = add i64 %a, %c
  %e = lshr i64 %t, 3
  %f = mul i64 %e, -15
  %zero = icmp eq i64 %e, 0
  %g = xor i64 %f, -1
  %h = sdiv i64 %g, 2
  %i = xor i64 %h, -1
  %j = select i1 %zero, i64 0, i64 %i
  %k = add i64 %d, %j
  %result = sub i64 %k, %b
  store i64 %result, ptr %out
  ret void
}}
!0 = !{{i32 0, i32 {count}}}
'''


def host(text, name):
    text = text.replace('target triple = "amdgcn-amd-amdhsa"', '')
    text = text.replace('define amdgpu_kernel void @index(ptr %out, i64 %origin)',
                        f'define void @{name}(ptr %out, i64 %origin, i32 %thread)')
    text = re.sub(r'call i32 @llvm.amdgcn.workitem.id.x\(\)(?:, !range !\d+)?',
                  'add i32 %thread, 0', text)
    text = re.sub(r'(?:tail )?call i32 asm sideeffect "", "=v,0"\(i32 (%[\w.]+)\)[^\n]*',
                  r'add i32 \1, 0', text)
    return text


def main():
    for count in (192, 256):
        source = fixture(count)
        optimized = run([TOOL, '--optimize-register-lifetimes', '-'], source)
        run([LLVM / 'opt', '-passes=verify', '-disable-output', '-'], optimized)
        # Native execution checks every legal thread and wide/negative origins.
        with tempfile.TemporaryDirectory(prefix='dynamic-index-') as tmp:
            tmp = Path(tmp)
            for name, text in [('before', source), ('after', optimized)]:
                run([LLVM / 'llc', '-filetype=obj', '-relocation-model=pic',
                     '-o', tmp / f'{name}.o'], host(text, name))
            run(['cc', '-shared', tmp / 'before.o', tmp / 'after.o',
                 '-o', tmp / 'test.so'], None)
            library = ctypes.CDLL(str(tmp / 'test.so'))
            for fn in (library.before, library.after):
                fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_uint32]
                fn.restype = None
            for origin in (0, 128, 4096, 4100, -128, 2**32, 2**40, -2**63, 2**63 - 64):
                for tid in range(count):
                    before, after = ctypes.c_int64(), ctypes.c_int64()
                    library.before(ctypes.byref(before), origin, tid)
                    library.after(ctypes.byref(after), origin, tid)
                    expected = ctypes.c_int64(origin + ((tid & 240) >> 1) + (tid & 7)).value
                    assert before.value == after.value == expected, (count, origin, tid)
        # Explicit schedule mode must not reassociate across the dynamic origin.
        scheduled = run([TOOL, '--scheduled-register-lifetimes', '-'], source)
        assert 'sdiv' in scheduled
        print(f'PASS {count} threads: dynamic/wide/signed/wrapping origins and scheduled fallback')


if __name__ == '__main__':
    main()
