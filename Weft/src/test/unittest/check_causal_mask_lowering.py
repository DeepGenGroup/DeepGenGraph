#!/usr/bin/env python3
"""Range-guarded causal masks: both lowering paths and conservative fallbacks."""
from pathlib import Path
import ctypes
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
TOOL = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parents[1]/'build/test/ThreadTilingTest'
SOURCE = (HERE.parent/'test_weftBase.mlir').read_text()
SOURCE = re.sub(r'%25 = scf.if %24 -> \(f32\) \{.*?\} else \{.*?\n        \}',
                '%25 = arith.select %24, %cst_0, %cst : f32',SOURCE,flags=re.S)


def run(source, mode, typed=False, *, ignore_signed_zeros=False):
    with tempfile.TemporaryDirectory(prefix='causal-mask-') as tmp:
        src, out = Path(tmp)/'in.mlir',Path(tmp)/'out.mlir'
        src.write_text(source)
        options = 'fuse-mask-add=false uniform-masks=false'
        if mode is not None:
            options += f' causal-mask={mode}'
        if ignore_signed_zeros:
            options += ' ignore-mask-signed-zeros=true'
        cmd = [TOOL,src,'--convert-weftbase-to-'+('fragment' if typed else 'thread')+'='+options]
        if typed:
            cmd += ['--convert-fragment-to-thread']
        result=subprocess.run([*cmd,'--verify-each','-o',out],text=True,capture_output=True)
        assert result.returncode==0,result.stderr[-6000:]
        return out.read_text(),result.stderr


def check_relative_semantics(lowered):
    # Execute the actual emitted predicate, with arbitrary aligned origins
    # and local coordinates supplied at its boundary. This also exercises
    # unsigned wrap, which real attention allocations cannot reach.
    name = r'%[\w.$-]+'
    marker = lowered.index('{weft.causal_mask_relative}')
    selected = re.search(r'arith.select (' + name + r'),', lowered[marker:])
    predicate = selected[1]
    prefix = lowered[:marker + selected.end()]
    definitions = dict(re.findall(r'^\s*(' + name + r') = (.*)$', prefix, re.M))
    operations, leaves = {}, set()

    def visit(value):
        if value in operations or value in leaves:
            return
        expression = definitions.get(value, '')
        if not re.match(r'arith\.(constant|index_cast|cmpi|andi|ori)\b', expression):
            leaves.add(value)
            return
        for dependency in re.findall(name, expression):
            visit(dependency)
        operations[value] = expression.replace(' {weft.causal_mask_relative}', '')

    visit(predicate)
    local_cmp = next(expr for expr in operations.values()
                     if expr.startswith('arith.cmpi ult') and expr.endswith(': i32'))
    r, c = [re.findall(name, operations[x])[0] for x in re.findall(name, local_cmp)]
    origin_cmp = next(expr for expr in operations.values()
                      if expr.startswith('arith.cmpi ult') and expr.endswith(': index'))
    row, col = re.findall(name, origin_cmp)
    assert leaves == {row, col, r, c}, leaves
    source = 'module { func.func @predicate(' + ', '.join(
        x + ': index' for x in (row, col, r, c)) + ') -> i1 {\n'
    source += '\n'.join(f'{value} = {expr}' for value, expr in operations.items())
    source += f'\nreturn {predicate} : i1\n}} }}'

    def pipe(command, text):
        return subprocess.run([str(x) for x in command], input=text, text=True,
                              capture_output=True, check=True).stdout

    llvm_bin = Path('/data2/xsl/install/bin')
    dialect = pipe([TOOL, '--test-async-to-llvm'], source)
    llvm = pipe([llvm_bin/'mlir-translate', '--mlir-to-llvmir'], dialect)
    with tempfile.TemporaryDirectory(prefix='relative-mask-execution-') as directory:
        obj, library = Path(directory)/'mask.o', Path(directory)/'mask.so'
        pipe([llvm_bin/'llc', '-mtriple=x86_64-unknown-linux-gnu', '-filetype=obj',
              '-relocation-model=pic', '-o', obj], llvm)
        subprocess.run(['cc', '-shared', str(obj), '-o', str(library)], check=True)
        fn = ctypes.CDLL(str(library)).predicate
        fn.argtypes, fn.restype = [ctypes.c_uint64] * 4, ctypes.c_bool
        mask = (1 << 64) - 1
        origins = (0, 64, 128, 1 << 31, 1 << 32, 1 << 63, (1 << 64) - 64)
        for row in origins:
            for col in origins:
                for r in range(64):
                    for c in range(64):
                        expected = ((row + r + 1) & mask) <= ((col + c) & mask)
                        assert fn(row, col, r, c) == expected, (row, col, r, c)


def main():
    for typed in (False,True):
        for mode, attrs, approx, expect_select in (
            (None, '', False, False),
            ('auto', '', True, False),
            (None, 'weft.finite_scores', False, False),
            (None, 'weft.finite_scores', True, True),
            ('auto', 'weft.finite_scores, llvm.strictfp', True, False),
            ('auto', 'weft.finite_scores = false', True, False),
            ('i32', 'weft.finite_scores', True, False),
        ):
            source = SOURCE.replace('attributes {thread_num', 'attributes {' + attrs + ', thread_num') if attrs else SOURCE
            out, log = run(source, mode, typed, ignore_signed_zeros=approx)
            assert 'weft.causal_mask_i32' in out, log
            assert ('weft.causal_mask_select' in out) == expect_select, log
            if not expect_select:
                assert 'weft.add' in out
        print('PASS automatic mode and per-function FP contract', typed, flush=True)
        for mode in ('off','i32','finite'):
            out,log=run(SOURCE,mode,typed)
            assert ('weft.causal_mask_i32' in out)==(mode!='off'),(typed,mode,log)
            assert ('weft.causal_mask_select' in out)==(mode=='finite'),(typed,mode,log)
            if mode=='i32':
                assert 'weft.add' in out,'exact mode must retain score + mask'
            print('PASS',typed,mode,flush=True)
        lhs=SOURCE.replace('%16 = weft.add %qk, %maskTIle','%16 = weft.add %maskTIle, %qk')
        assert 'weft.causal_mask_select' in run(lhs,'finite',typed)[0]
        shared=SOURCE.replace(
            '%16 = weft.add %qk, %maskTIle : memref<64x32xf32>, memref<64x32xf32> -> memref<64x32xf32>',
            '%16 = weft.add %qk, %maskTIle : memref<64x32xf32>, memref<64x32xf32> -> memref<64x32xf32, 3>')
        shared=shared.replace('%qkme = weft.exp2 %16 : memref<64x32xf32>',
                              '%qkme = weft.exp2 %16 : memref<64x32xf32, 3>')
        assert 'weft.causal_mask_select' in run(shared,'finite',typed)[0]
        print('PASS consumer memory space',typed,flush=True)
        renamed=re.sub(r'%([A-Za-z][\w]*)',r'%renamed_\1',SOURCE)
        assert 'weft.causal_mask_select' in run(renamed,'finite',typed)[0]
        multi=SOURCE.replace('%16 = weft.add',
            '%extra = weft.add %qk, %maskTIle : memref<64x32xf32>, memref<64x32xf32> -> memref<64x32xf32>\n      %16 = weft.add')
        # Keep the second use live, so dead-code elimination cannot restore a
        # sole consumer before the matching check.
        multi=multi.replace('%qkme = weft.exp2 %16',
            '%sum = weft.add %extra, %16 : memref<64x32xf32>, memref<64x32xf32> -> memref<64x32xf32>\n      %qkme = weft.exp2 %sum')
        out,_=run(multi,'finite',typed)
        assert 'weft.causal_mask_i32' in out and 'weft.causal_mask_select' not in out
        barrier=SOURCE.replace('%16 = weft.add','gpu.barrier\n      %16 = weft.add')
        out,_=run(barrier,'finite',typed)
        assert 'weft.causal_mask_i32' in out and 'weft.causal_mask_select' not in out
        cases={
            'signed':SOURCE.replace('cmpi ule','cmpi sle'),
            'negative_diagonal':SOURCE.replace('%c1 = arith.constant 1 : index','%c1 = arith.constant -1 : index'),
            'large_diagonal':SOURCE.replace('%c1 = arith.constant 1 : index','%c1 = arith.constant 2147483647 : index'),
            'missing_range':SOURCE.replace('gpu.block_id  y {range = 64 : index}','gpu.block_id  y'),
            'negative_start':SOURCE.replace('arith.muli %block_id_y, %c64','arith.subi %block_id_y, %c64'),
            'large_start':SOURCE.replace('%c64 = arith.constant 64 : index','%c64 = arith.constant 2147483647 : index'),
            'overflow_start':SOURCE.replace('%c64 = arith.constant 64 : index','%c64 = arith.constant 9223372036854775807 : index'),
        }
        for name,source in cases.items():
            out,log=run(source,'finite',typed)
            assert 'weft.causal_mask_i32' not in out,(typed,name,log)
            assert ('weft.causal_mask_select' in out) == (name not in ('signed', 'negative_diagonal')),(typed,name,log)
            print('PASS fallback',typed,name,flush=True)
        padded = SOURCE.replace('%25 = arith.select %24,',
            '%padding = arith.cmpi uge, %arg8, %c64 : index\n'
            '        %both = arith.ori %24, %padding : i1\n'
            '        %25 = arith.select %both,')
        for mode in ('off', 'i32', 'finite'):
            out, _ = run(padded, mode, typed)
            assert ('weft.causal_mask_select' in out) == (mode == 'finite')
            if mode == 'finite':
                assert 'arith.cmpi uge' in out and 'arith.ori' in out
        print('PASS padded finite mask retains KV predicate', typed, flush=True)
        for name,replacement in [('finite_mask','-1.000000e+00'),('positive_inf','0x7F800000')]:
            source=SOURCE.replace('0xFF800000',replacement)
            assert source!=SOURCE
            out,_=run(source,'finite',typed)
            assert 'weft.causal_mask_i32' in out and 'weft.causal_mask_select' not in out,(typed,name)
        # Reordering is evaluated through the actual generated arithmetic, not
        # an unchecked range attribute attached to the reversed coordinate.
        reverse=SOURCE.replace('%0 = arith.muli %block_id_y, %c64 : index',
            '%last = arith.constant 63 : index\n    %rev = arith.subi %last, %block_id_y : index\n'
            '    %0 = arith.muli %rev, %c64 : index')
        assert 'weft.causal_mask_select' in run(reverse,'finite',typed)[0]
        # Aligned square tiles can compare local coordinates even when the
        # global origin has no bounded launch range (dynamic attention).
        square = SOURCE
        for old, new in (
            ('64x32x', '64x64x'), ('128x32x', '128x64x'), ('32x128x', '64x128x'),
            ('ranges = [128, 32]', 'ranges = [128, 64]'),
            ('ranges = [32, 128]', 'ranges = [64, 128]'),
            ('sizes = [64, 32]', 'sizes = [64, 64]'), ('step 32', 'step 64'),
            ('gpu.block_id  y {range = 64 : index}', 'gpu.block_id  y'),
        ):
            square = square.replace(old, new)
        for mode in ('i32', 'finite'):
            out, _ = run(square, mode, typed)
            assert 'weft.causal_mask_relative' in out
            assert 'arith.constant -64 : index' in out, 'lost unsigned wrap guard'
            if mode == 'i32':
                assert 'weft.add' in out
                check_relative_semantics(out)
        for altered in (
            square.replace('%0 = arith.muli %block_id_y, %c64',
                           '%0 = arith.addi %block_id_y, %c64'),
            square.replace('step 64', 'step 32'),
            square.replace('affine.for %loopK = 0', 'affine.for %loopK = 1'),
            square.replace('cmpi ule', 'cmpi sle'),
        ):
            out, _ = run(altered, 'finite', typed)
            assert 'weft.causal_mask_relative' not in out
        print('PASS relative mask alignment and fallback guards', typed, flush=True)
    print('PASS all causal mask range/semantics guards',flush=True)


if __name__=='__main__':
    main()
