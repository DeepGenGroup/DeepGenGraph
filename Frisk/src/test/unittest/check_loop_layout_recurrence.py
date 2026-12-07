#!/usr/bin/env python3
"""Check loop-result layout conversion and conservative recurrence fallbacks.

Usage: check_loop_layout_recurrence.py [ThreadTilingTest]
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

def run(command, source=None):
    with tempfile.TemporaryDirectory(prefix='loop-pass-') as tmp:
        output = Path(tmp) / 'result.mlir'
        p = subprocess.run(list(map(str, [*command, '-o', output])), input=source, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=240)
        assert p.returncode == 0, p.stderr[-8000:] + p.stdout[-4000:]
        return output.read_text()

def recurrence_fixture(nonsplat=False, extra_use=False):
    initial = ('dense<[' + ','.join('[' + ','.join(str(float(i * 64 + j))
               for j in range(64)) + ']' for i in range(64)) + ']>'
               if nonsplat else 'dense<0.0>')
    extra = ('%again = frisk.add %s, %g : memref<64x64xf32>, memref<64x64xf32> -> memref<64x64xf32>'
             if extra_use else '')
    value = '%again' if extra_use else '%s'
    return f'''func.func @recurrence(%a: memref<64x32xf16, 3>, %b: memref<32x64xf16, 3>, %out: memref<64x64xf32, 1>)
      attributes {{thread_num = 128 : i32}} {{
      %z = arith.constant {initial} : vector<64x64xf32>
      %r = affine.for %k = 0 to 5 iter_args(%acc = %z) -> vector<64x64xf32> {{
        %g_init = frisk.zero : memref<64x64xf32>
        %g = frisk.gemm(%a, %b, %g_init) {{transA = false, transB = false}} : memref<64x32xf16, 3>, memref<32x64xf16, 3>, memref<64x64xf32> -> memref<64x64xf32>
        %s = frisk.add %acc, %g : vector<64x64xf32>, memref<64x64xf32> -> memref<64x64xf32>
        {extra}
        frisk.copy {value} to %acc [affine_map<() -> (2)>] : memref<64x64xf32>, vector<64x64xf32>
        affine.yield %acc : vector<64x64xf32>
      }}
      frisk.copy %r to %out [affine_map<() -> (2)>] : vector<64x64xf32>, memref<64x64xf32, 1>
      return
    }}'''

def reduction_body(ir):
    start = re.search(r'affine.for [^\n]* to 5 [^\n]*\{', ir).end()
    depth = 1
    for i in range(start, len(ir)):
        depth += (ir[i] == '{') - (ir[i] == '}')
        if depth == 0:
            return ir[start:i]
    raise AssertionError('unclosed loop')


def rebased_tail(extra_use=False, divergent=False):
    extra = ('frisk.copy %r to %out [affine_map<() -> (2)>] : '
             'vector<64x64xf32>, memref<64x64xf32, 1>' if extra_use else '')
    condition = ('%tid = gpu.thread_id x\n %c0 = arith.constant 0 : index\n'
                 '%cond = arith.cmpi eq, %tid, %c0 : index' if divergent else
                 '%cond = arith.constant true')
    return f'''func.func @tail(%a: memref<64x32xf16, 3>, %b: memref<32x64xf16, 3>,
        %out: memref<64x64xf32, 1>) attributes {{thread_num = 128 : i32}} {{
      %z = arith.constant dense<0.0> : vector<64x64xf32>
      %alpha = arith.constant dense<0.5> : vector<64x1xf32>
      {condition}
      %r = affine.for %k = 0 to 5 iter_args(%acc = %z) -> vector<64x64xf32> {{
        %seed = frisk.cast %acc : vector<64x64xf32> -> memref<64x64xf32>
        %g = frisk.gemm(%a, %b, %seed) {{transA = false, transB = false}} : memref<64x32xf16, 3>, memref<32x64xf16, 3>, memref<64x64xf32> -> memref<64x64xf32>
        frisk.copy %g to %acc [affine_map<() -> (2)>] : memref<64x64xf32>, vector<64x64xf32>
        affine.yield %acc : vector<64x64xf32>
      }}
      {extra}
      %s = scf.if %cond -> (memref<64x64xf32>) {{
        %scaled = frisk.mul %r, %alpha : vector<64x64xf32>, vector<64x1xf32> -> memref<64x64xf32>
        scf.yield %scaled : memref<64x64xf32>
      }} else {{
        %bypass = frisk.cast %r : vector<64x64xf32> -> memref<64x64xf32>
        scf.yield %bypass : memref<64x64xf32>
      }} {{frisk.block_tile_if, frisk.lazy_rebase}}
      %g = frisk.gemm(%a, %b, %s) {{transA = false, transB = false}} : memref<64x32xf16, 3>, memref<32x64xf16, 3>, memref<64x64xf32> -> memref<64x64xf32>
      frisk.copy %g to %out [affine_map<() -> (2)>] : memref<64x64xf32>, memref<64x64xf32, 1>
      return
    }}'''


def main():
    tool = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent / 'build/test/ThreadTilingTest'
    tiling = [tool, '--convert-friskbase-to-thread', '--finalize-thread-tiling', '--verify-each']
    recurrence = run(tiling, recurrence_fixture())
    assert 'gpu.shuffle' not in reduction_body(recurrence), recurrence
    assert 'gpu.shuffle' in recurrence, recurrence
    for options in [{'nonsplat': True}, {'extra_use': True}]:
        fallback = run(tiling, recurrence_fixture(**options))
        assert 'gpu.shuffle' in reduction_body(fallback), str(options) + fallback
    print('PASS loop-result layout conversion and nonuniform/multi-use fallbacks')
    # A second dynamic loop starts from the first loop's nonconstant result.
    # Keep both loops native; the public boundary belongs after the last loop.
    chained = recurrence_fixture().replace('%out: memref<64x64xf32, 1>)',
        '%out: memref<64x64xf32, 1>, %end: index)')
    first = chained[chained.index('      %r = affine.for'):chained.index('      frisk.copy %r to %out')]
    second = first.replace('%r = affine.for', '%tail = affine.for').replace(
        '0 to 5 iter_args(%acc = %z)', '0 to %end iter_args(%acc = %r)')
    chained = chained.replace('      frisk.copy %r to %out', second + '      frisk.copy %tail to %out')
    native = run(tiling, chained)
    start = re.search(r'affine.for [^\n]* to %[^\n]*\{', native).end()
    depth = 1
    for final_loop_yield in range(start, len(native)):
        depth += (native[final_loop_yield] == '{') - (native[final_loop_yield] == '}')
        if depth == 0:
            break
    assert 'gpu.shuffle' not in native[:final_loop_yield]
    assert 'gpu.shuffle' in native[final_loop_yield:]
    print('PASS dynamic loop-to-loop native accumulator handoff')

    tail = run(tiling, rebased_tail())
    assert 'gpu.shuffle' not in reduction_body(tail)
    # Only the final output boundary remains; no exchange before tail PV.
    first_tail = tail.index('scf.if')
    assert 'gpu.shuffle' not in tail[:first_tail]
    final_mma = tail.rindex('frisk.warp_mma_rr')
    assert 'gpu.shuffle' not in tail[first_tail:final_mma]
    assert 'gpu.shuffle' in tail[final_mma:]
    for options in ({'extra_use': True}, {'divergent': True}):
        fallback = run(tiling, rebased_tail(**options))
        assert 'gpu.shuffle' in fallback[:fallback.index('scf.if')], options
    print('PASS rebased native tail handoff; extra reader and divergent rebase fallbacks')


if __name__ == '__main__':
    main()
