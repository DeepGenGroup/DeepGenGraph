#!/usr/bin/env python3
"""Explicit GEMM seed, verifier and lowering regressions (no fusion passes)."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TOOL = (Path(sys.argv[1]) if len(sys.argv) > 1 else
        Path(__file__).resolve().parent.parent / 'build/test/ThreadTilingTest').resolve()


def run(source, *passes, error=None):
    with tempfile.TemporaryDirectory(prefix='gemm-acc-') as tmp:
        output = Path(tmp) / 'output.mlir'
        p = subprocess.run([str(TOOL), '--verify-each', '-o', str(output), *passes],
                           input=source, text=True, capture_output=True, timeout=120)
        if error:
            assert p.returncode and error in p.stderr, p.stderr
            return ''
        assert p.returncode == 0, p.stderr[-8000:]
        return output.read_text()



def fixture(loop=False):
    a, b, c = 'memref<32x64xf16, 3>', 'memref<64x32xf16, 3>', 'memref<32x32xf32>'
    body = f'''%g = weft.gemm(%a, %b, %seed) {{transA = false, transB = false}} : {a}, {b}, {c} -> {c}'''
    if loop:
        body = f'''%zero = weft.zero : {c}
        %initial = weft.add %acc, %zero : {c}, {c} -> {c}
        %g = affine.for %i = 0 to 3 iter_args(%seed = %initial) -> {c} {{
          {body}
          affine.yield %g : {c}
        }}'''
    else:
        body = body.replace('%seed', '%acc')
    return f'''func.func @gemm(%a: {a}, %b: {b}, %acc: {c}, %out: memref<32x32xf32, 1>)
      attributes {{thread_num = 64 : i32}} {{
      {body}
      weft.copy %g to %out [affine_map<() -> (2)>] : {c}, memref<32x32xf32, 1>
      return
    }}'''


def main():
    source = fixture()
    normalized = run(source)
    assert re.search(r'weft.gemm\(%arg0, %arg1, %arg2\)', normalized)
    assert run(normalized) == normalized
    # Type/shape diagnostics must be verifier failures, never null casts/asserts.
    bad = source.replace('%acc: memref<32x32xf32>', '%acc: memref<32x32xf16>').replace(
        ', memref<32x32xf32> ->', ', memref<32x32xf16> ->')
    run(bad, error='accumulator type must match result type')
    run(source.replace('32x64xf16', '32x48xf16'), error='A columns must equal B rows')
    run(source.replace('32x64xf16', '64xf16'), error='rank-two shaped values')
    run(source.replace('32x64xf16', '64x32xf16').replace('transA = false', 'transA = true'))
    run(source.replace('64x32xf16', '32x64xf16').replace('transB = false', 'transB = true'))
    run(source.replace('memref<32x64xf16, 3>', 'f16'), error='rank-two shaped values')
    run(source.replace('(%a, %b, %acc)', '(%a, %b)'), error="expected ','")
    print('PASS three-operand round trip, accumulator type, rank, dimensions and transpose verifier')

    for loop in (False, True):
        for layout in ('shared', 'shuffle', 'b-permute', 'inner-inst-b-permute'):
            for typed in (False, True):
                flag = '--convert-weftbase-to-fragment' if typed else '--convert-weftbase-to-thread'
                ir = run(fixture(loop), flag + '=matrix-loads=false wmma-layout=' + layout)
                # K's init must be a slice of acc, not a freshly synthesized zero.
                k_seeds = re.findall(r'affine.for [^\n]*iter_args\(%\w+ = (%\w+)\)', ir)
                assert k_seeds, ir
                if typed:
                    extracts = set(re.findall(r'(%\w+) = weft.extract_frag ', ir))
                    assert any(seed in extracts for seed in k_seeds), ir
                    assert 'weft.gemm_frag' in ir
                else:
                    extracts = set(re.findall(r'(%\w+) = vector.insert ', ir.split('weft.warp_mma_rr')[0]))
                    assert any(seed in extracts for seed in k_seeds), ir
                    assert 'weft.warp_mma_rr' in ir
                if not loop:
                    assert 'weft.elementwise_frag "add"' not in ir and 'arith.addf' not in ir
                passes = ['--convert-fragment-to-thread'] if typed else []
                final = run(ir, *passes, '--finalize-thread-tiling', '--lower-weft-fragments', '--canonicalize', '--cse')
                assert 'weft.warp_mma_rr' in final
                assert 'weft.gemm(' not in final and 'weft.to_threadTile' not in final
                if not loop:
                    assert 'arith.addf' not in final
    print('PASS nonzero and loop-carried seeds: typed/vector lowering, four layouts, no accumulator fusion passes')

    # Shared weft.zero across a b-permute producer GEMM (QK) and a terminal
    # contiguous-C GEMM (PV) must not create shared scratch or layout converts.
    shared_zero = '''func.func @shared_zero(%q: memref<64x64xf16, 3>,
                                           %k: memref<64x64xf16, 3>,
                                           %v: memref<64x64xf16, 3>,
                                           %out: memref<64x64xf32, 1>)
      attributes {thread_num = 256 : i32, weft.block_warps = array<i64: 4, 1>} {
      %zero = weft.zero : memref<64x64xf32>
      %qk = weft.gemm(%q, %k, %zero) {transA = false, transB = false}
          : memref<64x64xf16, 3>, memref<64x64xf16, 3>, memref<64x64xf32> -> memref<64x64xf32>
      %p = weft.cast %qk : memref<64x64xf32> -> memref<64x64xf16>
      %pv = weft.gemm(%p, %v, %zero) {transA = false, transB = false}
          : memref<64x64xf16>, memref<64x64xf16, 3>, memref<64x64xf32> -> memref<64x64xf32>
      weft.copy %pv to %out [affine_map<() -> (2)>] : memref<64x64xf32>, memref<64x64xf32, 1>
      return
    }'''
    for layout in ('b-permute', 'inner-inst-b-permute'):
        for typed in (False, True):
            flag = '--convert-weftbase-to-fragment' if typed else '--convert-weftbase-to-thread'
            ir = run(shared_zero, flag + '=matrix-loads=false wmma-layout=' + layout)
            passes = ['--convert-fragment-to-thread'] if typed else []
            final = run(ir, *passes, '--finalize-thread-tiling', '--canonicalize', '--cse')
            assert 'memref.alloc' not in final, f'{layout} typed={typed}:\n{final}'
            assert 'weft.to_threadTile' not in final and 'weft.from_threadTile' not in final

    # Mismatched ToThreadTile(FromThreadTile(constant splat)) must fold directly
    # to a target-shaped constant without allocating shared scratch.
    splat_bridge = '''#map0 = affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0 floordiv 64 * 16 + d0 mod 16, d0 floordiv 16 mod 4 * 4 + d6 + d4 * 16)>
#map1 = affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0 floordiv 64 * 16 + d0 mod 16, d0 floordiv 16 mod 4 + d4 * 16 + d6 * 4)>
func.func @splat_bridge() -> vector<1x16xf32> attributes {thread_num = 256 : i32} {
  %c = arith.constant dense<0.0> : vector<1x16xf32>
  %blk = weft.from_threadTile %c {
    block_layout = array<i64: 4, 1>, block_layout_order = array<i64: 0, 1>,
    block_repeat = array<i64: 1, 4>, ignore_dim = -1 : i64,
    thread_widths = array<i64: 1, 4>, thread_creg_order = array<i64: 0, 1>,
    tile_layout = #map0, tiled = true, warp_inst_unroll = array<i64: 1, 1>,
    warp_layout = array<i64: 16, 4>, warp_layout_order = array<i64: 1, 0>,
    warp_repeat = array<i64: 1, 1>, warp_repeat_order = array<i64: 0, 1>
  } : vector<1x16xf32> -> memref<64x64xf32>
  %out = weft.to_threadTile %blk {
    block_layout = array<i64: 4, 1>, block_layout_order = array<i64: 0, 1>,
    block_repeat = array<i64: 1, 4>, ignore_dim = -1 : i64,
    thread_widths = array<i64: 1, 1>, thread_creg_order = array<i64: 0, 1>,
    tile_layout = #map1, tiled = true, warp_inst_unroll = array<i64: 1, 1>,
    warp_layout = array<i64: 16, 4>, warp_layout_order = array<i64: 1, 0>,
    warp_repeat = array<i64: 1, 4>, warp_repeat_order = array<i64: 0, 1>
  } : memref<64x64xf32> -> vector<1x16xf32>
  return %out : vector<1x16xf32>
}'''
    final_splat = run(splat_bridge, '--finalize-thread-tiling', '--canonicalize')
    assert 'memref.alloc' not in final_splat and 'weft.to_threadTile' not in final_splat, final_splat
    print('PASS shared weft.zero and mismatched constant splat bridge elide shared scratch')


if __name__ == '__main__':
    main()
