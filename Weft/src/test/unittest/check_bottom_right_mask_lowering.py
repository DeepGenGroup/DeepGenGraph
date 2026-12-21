#!/usr/bin/env python3
"""Execute emitted signed dynamic mask predicates, including index wraparound."""
import ctypes
from pathlib import Path
import re
import subprocess
import tempfile

import check_causal_mask_lowering as legacy

NAME = r'%[\w.$-]+'
LLVM = Path('/data2/xsl/install/bin')
SOURCE = legacy.SOURCE.replace(
    '%O: memref<1x32x4096x128xf16, 1>)',
    '%O: memref<1x32x4096x128xf16, 1>, %offset: index)')
SOURCE = SOURCE.replace('arith.addi %arg7, %c1', 'arith.addi %arg7, %offset')
SOURCE = SOURCE.replace('arith.cmpi ule, %23, %arg8', 'arith.cmpi sgt, %arg8, %23')


def pipe(command, source):
    result = subprocess.run(list(map(str, command)), input=source, text=True,
                            capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr[-8000:]
    return result.stdout


def execute_predicate(lowered, padded=False):
    # SSA names can repeat in disjoint scopes later in the function.
    marker = lowered.index('{weft.causal_mask_relative}')
    lowered = lowered[:lowered.index('\n', marker)]
    definitions = dict(re.findall(r'^\s*(' + NAME + r') = (.*)$', lowered, re.M))
    predicate = next(v for v, expr in definitions.items()
                     if 'weft.causal_mask_relative' in expr)
    local, boundary = re.findall(NAME, definitions[predicate])
    if padded:
        assert definitions[boundary].startswith('arith.minsi ')
        boundary = re.findall(NAME, definitions[boundary])[0]
    before = re.findall(NAME, definitions[boundary])[0]
    end, col = re.findall(NAME, definitions[before])
    row, offset = re.findall(NAME, definitions[end])
    key = re.findall(NAME, definitions[local])[0]
    leaves = (row, col, offset, key)
    if padded:
        limit = re.search(r'arith.minui ' + col + r', (' + NAME + ')', lowered)[1]
        leaves += (limit,)
    assert len(set(leaves)) == len(leaves)
    operations = {}

    def visit(value):
        if value in leaves or value in operations:
            return
        expression = definitions[value]
        assert re.match(r'arith\.(constant|index_cast|cmpi|addi|subi|select|minui|minsi)\b', expression), expression
        for dep in re.findall(NAME, expression):
            visit(dep)
        operations[value] = expression.replace(' {weft.causal_mask_relative}', '')

    visit(predicate)
    source = 'module { func.func @predicate(' + ', '.join(v + ': index' for v in leaves) + ') -> i1 {\n'
    source += '\n'.join(f'{v} = {expr}' for v, expr in operations.items())
    source += f'\nreturn {predicate} : i1\n}} }}'
    dialect = pipe([legacy.TOOL, '--test-async-to-llvm'], source)
    ir = pipe([LLVM / 'mlir-translate', '--mlir-to-llvmir'], dialect)
    with tempfile.TemporaryDirectory(prefix='signed-mask-') as tmp:
        obj, so = Path(tmp) / 'mask.o', Path(tmp) / 'mask.so'
        pipe([LLVM / 'llc', '-mtriple=x86_64-unknown-linux-gnu', '-filetype=obj',
              '-relocation-model=pic', '-o', obj], ir)
        subprocess.run(['cc', '-shared', str(obj), '-o', str(so)], check=True)
        fn = ctypes.CDLL(str(so)).predicate
        fn.argtypes, fn.restype = [ctypes.c_uint64] * len(leaves), ctypes.c_bool
        mask = (1 << 64) - 1
        def signed(x):
            x &= mask
            return x if x < 1 << 63 else x - (1 << 64)
        edges = (0, 1, 31, 32, 127, 128, 2048, -2052, -1,
                 (1 << 31) - 1, 1 << 32, (1 << 63) - 1, -(1 << 63))
        origins = (0, 32, 128, 1 << 31, 1 << 32, 1 << 63, (1 << 63) - 32, (1 << 64) - 32)
        count = 0
        for row in edges:
            for col in origins:
                for offset in edges:
                    for key in range(32):
                        expected = signed(col + key) > signed(row + offset)
                        if padded:
                            for n in (0, col, col + 1, col + 17, col + 32, mask):
                                result = fn(row, col, offset, key, n)
                                assert result == (expected or col + key >= (n & mask)), (row, col, offset, key, n)
                                count += 1
                        else:
                            assert fn(row, col, offset, key) == expected, (row, col, offset, key)
                            count += 1
        print(f'PASS {count} emitted signed predicates: negative offsets, word/sign boundaries, wraparound', flush=True)


def main():
    assert SOURCE != legacy.SOURCE and '%offset: index' in SOURCE
    for typed in (False, True):
        for mode in ('off', 'i32', 'finite'):
            output, _ = legacy.run(SOURCE, mode, typed)
            assert ('weft.causal_mask_relative' in output) == (mode != 'off')
            assert ('weft.causal_mask_select' in output) == (mode == 'finite')
            if mode == 'i32':
                execute_predicate(output)
        unaligned = SOURCE.replace('affine.for %loopK = 0', 'affine.for %loopK = 1')
        output, _ = legacy.run(unaligned, 'finite', typed)
        assert 'weft.causal_mask_relative' not in output
        assert 'weft.causal_mask_select' in output
        padded = SOURCE.replace('%25 = arith.select %24,',
            '%pad = arith.cmpi uge, %arg8, %c64 : index\n'
            '%both = arith.ori %24, %pad : i1\n%25 = arith.select %both,')
        output, _ = legacy.run(padded, 'finite', typed)
        assert 'weft.causal_mask_select' in output and 'arith.cmpi uge' not in output
        execute_predicate(output, padded=True)
        print('PASS typed=', typed, 'modes, unaligned fallback and padding', flush=True)

    # Execute constant-folded block guards; overflowing intervals must never
    # bypass a mask even if a naive endpoint comparison would allow it.
    cases = ((128, 0, -97, True), (128, 0, -98, False), (0, 0, -1, False),
             (0, 0, 31, True), (0, 32, 31, False),
             ((1 << 63)-32, 0, 0, False), (0, (1 << 63)-16, 0, False),
             (-(1 << 63), 0, -1, False))
    for row, col, offset, clear in cases:
        source = SOURCE.replace('%maskTIle = weft.mask',
            f'%row = arith.constant {row} : index\n%col = arith.constant {col} : index\n'
            f'%shift = arith.constant {offset} : index\n%maskTIle = weft.mask')
        source = source.replace('starts = [%0, %loopK]', 'starts = [%row, %col]')
        source = source.replace('arith.addi %arg7, %offset', 'arith.addi %arg7, %shift')
        output = pipe([legacy.TOOL, '--weft-block-mask-add-bypass', '--canonicalize', '--verify-each'], source)
        assert ('weft.mask starts' not in output) == clear, (row, col, offset)
    varying = SOURCE.replace('arith.addi %arg7, %offset', 'arith.addi %arg7, %thread_id_x')
    output = pipe([legacy.TOOL, '--weft-block-mask-add-bypass', '--verify-each'], varying)
    assert 'weft.mask_add_bypass' not in output, 'nonuniform offset bypassed'
    padded = SOURCE.replace('%25 = arith.select %24,',
        '%pad = arith.cmpi uge, %arg8, %c64 : index\n'
        '%both = arith.ori %24, %pad : i1\n%25 = arith.select %both,')
    padded = padded.replace('%maskTIle = weft.mask',
        '%row = arith.constant 128 : index\n%col = arith.constant -1 : index\n'
        '%shift = arith.constant 0 : index\n%maskTIle = weft.mask')
    padded = padded.replace('starts = [%0, %loopK]', 'starts = [%row, %col]')
    padded = padded.replace('arith.addi %arg7, %offset', 'arith.addi %arg7, %shift')
    output = pipe([legacy.TOOL, '--weft-block-mask-add-bypass', '--canonicalize', '--verify-each'], padded)
    assert 'weft.mask starts' in output, 'unsigned padding wrap bypassed'
    print('PASS signed whole-tile guards and nonuniform fallback', flush=True)


if __name__ == '__main__':
    main()
