#!/usr/bin/env python3
"""Check scalar extrema over vector elements without any attention annotations."""
from pathlib import Path
import re
import subprocess
import tempfile


TOOL = Path(__file__).resolve().parents[3] / 'build/src/test/LegacyLLVMExportTest'


def fixture(op, size, *, strict=False, seeded=True):
    seed = '0xFFF0000000000000' if op == 'maxnum' else '0x7FF0000000000000'
    previous = seed if seeded else '0.0'
    vector = f'<{size} x float>'
    lines = [f'declare float @llvm.{op}.f32(float, float)',
             f'define float @reduce({vector} %v) ' + ('strictfp ' if strict else '') + '{']
    for i in range(size):
        lines.append(f'%x{i} = extractelement {vector} %v, i32 {i}')
        lines.append(f'%r{i} = call float @llvm.{op}.f32(float {previous}, float %x{i})')
        previous = f'%r{i}'
    return '\n'.join(lines + [f'ret float {previous}', '}'])


def check(path, op, size, expect, **kwargs):
    path.write_text(fixture(op, size, **kwargs))
    p = subprocess.run([TOOL, '--local-reduction-trees', path], capture_output=True,
                       check=True, text=True, timeout=30)
    assert ('Local reduction trees:' in p.stderr) == expect, p.stderr
    assert p.stdout.count(f'call float @llvm.{op}.f32') == size
    if expect:
        seed = r'(?:-inf|0xFFF0000000000000)' if op == 'maxnum' else r'(?:[+]?inf|0x7FF0000000000000)'
        assert len(re.findall('float ' + seed, p.stdout)) == 1
        assert sorted(map(int, re.findall(r'extractelement .*?, i64 (\d+)', p.stdout))) == list(range(size))
        assert '%r0 =' not in p.stdout
    else:
        assert '%r0 =' in p.stdout


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'input.ll'
        for kind in ('maxnum', 'minnum'):
            for n in (16, 17, 32):
                check(path, kind, n, True)
            check(path, kind, 15, False)
            check(path, kind, 32, False, strict=True)
            check(path, kind, 32, False, seeded=False)
    print('PASS automatic local min/max trees, short rows, strict FP and missing identity')
