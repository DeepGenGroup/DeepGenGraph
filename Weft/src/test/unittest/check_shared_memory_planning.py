#!/usr/bin/env python3
"""Generic planning boundary and CPU semantics of composed physical layouts."""
from pathlib import Path
import subprocess
import tempfile
import re
import check_shared_packing as packing
from check_gemm_matrix_loads import fixture as matrix_fixture

TOOL = packing.TOOL


def run(source, args, out=None, ok=True):
    command = [str(TOOL), *args, '--verify-each']
    if out is not None:
        command += ['-o', str(out)]
    p = subprocess.run(command, input=source, text=True, capture_output=True, timeout=180)
    assert (p.returncode == 0) == ok, p.stderr[-10000:]
    return p


def async_gemm(rows=32, cols=64, reduction=32):
    source = packing.gemm(rows, cols, reduction, 64)
    src = f'memref<{reduction}x{cols}xf16, 1>'
    dst = f'memref<{reduction}x{cols}xf16, 3>'
    source = source.replace(
        f'weft.copy %global to %b [affine_map<() -> (2)>] : {src}, {dst}',
        f'%task = weft.async_copy_gm_to_shm %global to %b {{alignment = 16 : i64}} : {src}, {dst} -> !weft.async_task\n'
        '  weft.wait_buffer_ready %task : !weft.async_task')
    return source


def main():
    with tempfile.TemporaryDirectory(prefix='shared-memory-planning-') as path:
        work = Path(path)
        source = async_gemm()
        analysis_file = work / 'analysis.mlir'
        analyzed = run(source, ['--convert-weftbase-to-thread=shared-memory-planning=analyze matrix-loads=false'], analysis_file)
        assert 'Shared group 0' in analyzed.stderr and ' selected' in analyzed.stderr
        assert 'bytes=16 threads=64 rounds=4 exportable=1' in analyzed.stderr
        # The nominal tile is dense but the parent pitch is dynamic. With
        # only an 8B pitch guarantee the default exporter must retry at 4B.
        dynamic = source.replace('%global: memref<32x64xf16, 1>',
            '%root: memref<?x?xf16, strided<[?,1]>, 1>').replace(
            '  %task =', '''  %global = weft.buffer_view %root[0,0], ranges = [32,64]
    : memref<?x?xf16, strided<[?,1]>, 1> -> memref<32x64xf16, 1>
  %task =''')
        analyze = ['--convert-weftbase-to-thread=shared-memory-planning=analyze matrix-loads=false']
        assert ' selected' not in run(dynamic, analyze).stderr
        guarded = dynamic.replace('alignment = 16 : i64}',
            'alignment = 16 : i64, weft.dynamic_stride_alignment = 8 : i64}')
        report = run(guarded, analyze).stderr
        assert 'bytes=8 threads=64 rounds=8 exportable=0' in report
        assert re.search(r' selected\n +copy access=0 bytes=4 .*exportable=1', report)
        assert 'weft.shared_plan' not in analysis_file.read_text()
        assert 'weft.shared_pack' not in analysis_file.read_text()
        renamed = source.replace('@matmul', '@unrelated_kernel').replace('%global', '%input_tensor').replace('%b', '%scratch')
        other = run(renamed, ['--convert-weftbase-to-thread=shared-memory-planning=analyze matrix-loads=false'], work/'renamed.mlir')
        assert other.stderr == analyzed.stderr, 'planning must not depend on names or roles'
        print('PASS computation boundary, read-only planning, generic names, exporter capabilities')

        for matrix in ('false', 'true'):
            result = work/f'auto-{matrix}.mlir'
            run(source, [f'--convert-weftbase-to-thread=shared-memory-planning=auto matrix-loads={matrix}',
                         '--finalize-thread-tiling', '--pack-shared-memory'], result)
            text = result.read_text()
            assert 'weft.packed_width' in text and 'weft.source_map' in text
            assert 'weft.dma_bytes = 8' not in text
            run(text, ['--weft-lower-async-copy'], work/f'lowered-{matrix}.mlir')
        print('PASS ordinary GEMM and matrix readers consume published plans through DMA lowering')

        # Automatic matrix reads preserve row order. Explicit packet layouts
        # remain valid even when XOR is disabled.
        for threads in (64, 128):
            for rows, cols, expected in ((128, 32, 1), (32, 64, 1), (32, 64, 2)):
                matrix_source = matrix_fixture(k=rows, n=cols, threads=threads, owned=True)
                matrix_source = matrix_source.replace('@gemm', '@packet_reader')
                if expected == 2:
                    matrix_source = matrix_source.replace('alignment = 16}',
                        'alignment = 16, weft.shared_pack_axis = 1 : i64, '
                        'weft.shared_pack = 8 : i64, weft.shared_packet_rows = 2 : i64}')
                for xor_option in ('', ' swizzle-v=off swizzle-v-arg=1'):
                    options = 'dma-pack-mode=useKPack' + xor_option
                    analysis = run(matrix_source, [
                        '--convert-weftbase-to-thread=shared-memory-planning=analyze ' + options],
                        work/'matrix-analysis.mlir')
                    selected = next(line for line in analysis.stderr.splitlines() if ' selected' in line)
                    assert f'rows={expected} ' in selected and 'banks=unknown' in selected, selected
                    assert 'packet-cost=' in analysis.stderr
                    result = work/'matrix-packets.mlir'
                    run(matrix_source, ['--convert-weftbase-to-thread=' + options,
                        '--finalize-thread-tiling', '--pack-shared-memory'], result)
                    text = result.read_text()
                    assert f'weft.packed_packet_rows = {expected}' in text
                    assert 'weft.dma_bytes = 16' in text and 'weft.source_map' in text
                    if xor_option:
                        assert not re.search(r'weft\.(?:shared_swizzle|packed_swizzle)', text)
        print('PASS matrix packet cost, row-major candidate, explicit XOR off and 16B DMA')

        # Existing scalar execution oracle verifies actual stores and reloads.
        # Test dependent XORs too: their inverse must reverse operation order.
        for bits in ('8, 6, 9, 3', '8, 6, 6, 3'):
            scalar = packing.fixture(32, 64, 4, 1).replace(
                'weft.shared_pack = 4 : i64',
                f'weft.shared_pack = 4 : i64, weft.shared_plan, weft.shared_swizzles = array<i64: {bits}>')
            packed_file = work/'packed.mlir'
            run(scalar, ['--pack-shared-memory'], packed_file)
            packing.cpu(packed_file.read_text(), work, 'composed-' + bits.replace(', ', '-'))
        print('PASS CPU numerical semantics for independent and dependent composed XOR layouts')

        scalar_kernel = """func.func @scalar_kernel() -> f32 attributes {thread_num = 64 : i32} {
          %data = memref.alloc() alignment = 16 : memref<2x64xf32, 3>
          %tid = gpu.thread_id x
          %zero = arith.constant 0.0 : f32
          affine.for %row = 0 to 2 {
            affine.store %zero, %data[%row, %tid] : memref<2x64xf32, 3>
          }
          %loaded = affine.load %data[0, %tid] : memref<2x64xf32, 3>
          return %loaded : f32
        }"""
        scalar_analysis = run(scalar_kernel, ['--convert-weftbase-to-thread=shared-memory-planning=analyze'], work/'scalar-analysis.mlir')
        assert 'complete=1' in scalar_analysis.stderr and ' selected' in scalar_analysis.stderr
        run(scalar_kernel, ['--convert-weftbase-to-thread=shared-memory-planning=auto', '--pack-shared-memory'], work/'scalar-auto.mlir')
        assert 'memref<128xf32, 3>' in (work/'scalar-auto.mlir').read_text()
        print('PASS explicit scalar read/write kernels need no GEMM layout anchor')

        forced = source.replace('alignment = 16 : i64}', 'alignment = 16 : i64, weft.dma_bytes = 8 : i64}')
        failure = run(forced, ['--convert-weftbase-to-thread=shared-memory-planning=auto matrix-loads=false'], ok=False)
        assert 'no exportable candidate' in failure.stderr
        print('PASS unsupported explicit DMA export fails instead of silently narrowing')

        # The same generic binding works after renaming the kernel and buffer.
        # It carries both inverse placement and thread/round ownership to IR.
        reordered = source.replace('%a: memref<32x32xf16, 3>, %global: memref<32x64xf16, 1>',
                                   '%global: memref<32x64xf16, 1>, %a: memref<32x32xf16, 3>')
        for fixture, argument in ((source, 1), (renamed, 1), (reordered, 0)):
            planned = work/'planned8.mlir'
            run(fixture, [f'--convert-weftbase-to-thread=matrix-loads=false dma-export-widths=4,8,16 shared-copy-constraints={argument}:8:9:3',
                          '--finalize-thread-tiling', '--pack-shared-memory'], planned)
            text = planned.read_text()
            assert 'weft.dma_bytes = 8' in text and 'weft.dma_destination_map' in text
            assert 'weft.dma_source_map' in text and 'weft.source_map' in text
            lowered = work/'emitted8.mlir'
            run(text, ['--weft-lower-async-copy'], lowered)
            assert 'llvm.call @__weft_async_load_lds' in lowered.read_text()
            assert 'llvm.mlir.constant(8 : i32)' in lowered.read_text()
            invalid = text.replace('weft.dma_total_elements = 2048', 'weft.dma_total_elements = 1024')
            failure = run(invalid, ['--weft-lower-async-copy'], ok=False)
            assert 'plan invalidated' in failure.stderr
        print('PASS planned 8B DMA emits operations and rejects stale plans without fallback')

        # A synchronous copy with a dynamic outer pitch still has a known
        # unit-stride axis and must remain eligible for shared-memory planning.
        sync_dynamic = packing.gemm(32, 64, 32, 64).replace(
            '%global: memref<32x64xf16, 1>',
            '%root: memref<?x64xf16, strided<[?, 1]>, 1>').replace(
            '  weft.copy %global to %b', '''  %global = weft.buffer_view %root[0, 0], ranges = [32, 64]
    : memref<?x64xf16, strided<[?, 1]>, 1> -> memref<32x64xf16, 1>
  weft.copy %global to %b''')
        sync_report = run(sync_dynamic, analyze).stderr
        assert 'complete=1' in sync_report and ' selected' in sync_report, sync_report

        # A kernel_signature with a statically 16B-aligned dynamic outer stride
        # enables static dynamic_stride_alignment, async DMA, shared planning,
        # and collective GEMM matrix reads without loop versioning.
        sig_dynamic = sync_dynamic.replace(
            '%root: memref<?x64xf16, strided<[?, 1]>, 1>',
            '%root: memref<?x64xf16, strided<[?, 1]>, 1> {weft.base_alignment = 16 : i64}, %heads: index').replace(
            'attributes {thread_num = 64 : i32}',
            'attributes {thread_num = 64 : i32, weft.kernel_signature = ['
            '{name = "a", shape = [32, 32], strides = [32, 1]}, '
            '{name = "root", shape = [32, 64], strides = [{op = "*", operands = [{op = "*", operands = [3, {argument = 2 : i64}]}, 64]}, 1]}, '
            '{name = "heads"}]}')
        promoted = work/'sig-promoted.mlir'
        run(sig_dynamic, ['--weft-specialize-block-io', '--weft-promote-gm-to-shm-async',
                          '--weft-promote-gemm-matrix-loads=wmma-layout=b-permute'], promoted)
        promoted_text = promoted.read_text()
        assert 'weft.async_copy_gm_to_shm' in promoted_text, promoted_text
        assert 'weft.dynamic_stride_alignment = 16 : i64' in promoted_text, promoted_text
        assert 'weft.guard_source_alignment' not in promoted_text, promoted_text
        assert 'weft.read_matrix_from_shm' in promoted_text, promoted_text
        sig_report = run(promoted_text, ['--convert-weftbase-to-fragment=shared-memory-planning=analyze wmma-layout=b-permute']).stderr
        assert 'bytes=16 threads=64 rounds=4 exportable=1' in sig_report and ' selected' in sig_report, sig_report
        print('PASS sync dynamic-stride planning and static kernel_signature stride-alignment proof')

        # BufferViewOp preserves trailing strides on non-identity views and
        # rejects mismatched non-identity strides while accepting legacy views.
        bad_view = """func.func @bad_view(%src: memref<?x?x64x72xf16, strided<[?, 64, 1, ?]>, 1>, %b: index, %h: index) {
          %c0 = arith.constant 0 : index
          %v = weft.buffer_view %src[%b, %h, %c0, %c0], ranges = [64, 64]
              : memref<?x?x64x72xf16, strided<[?, 64, 1, ?]>, 1> -> memref<64x64xf16, strided<[64, 1], offset: ?>, 1>
          return
        }"""
        bad_res = run(bad_view, [], ok=False)
        assert 'must match source trailing stride' in bad_res.stderr, bad_res.stderr

        # materializeAsyncView preserves trailing strides (e.g. [72, 1]) on
        # rank-reduced size-1 slices instead of dropping the trailing size-1 dim.
        size1_async = """func.func @size1_async(
            %src: memref<?x?x1x72xf32, 1> {weft.base_alignment = 16 : i64},
            %b: index, %h: index) attributes {thread_num = 64 : i32} {
          %c0 = arith.constant 0 : index
          %v = weft.buffer_view %src[%b, %h, %c0, %c0], ranges = [1, 64]
              : memref<?x?x1x72xf32, 1> -> memref<1x64xf32, strided<[72, 1], offset: ?>, 1>
          %dst = memref.alloc() alignment = 16 : memref<1x64xf32, 3>
          %t = weft.async_copy_gm_to_shm %v to %dst {alignment = 16 : i64}
              : memref<1x64xf32, strided<[72, 1], offset: ?>, 1>, memref<1x64xf32, 3> -> !weft.async_task
          weft.wait_buffer_ready %t : !weft.async_task
          return
        }"""
        mat_out = work / 'size1-async.mlir'
        run(size1_async, ['--finalize-thread-tiling'], mat_out)
        mat_text = mat_out.read_text()
        assert 'strided<[72, 1], offset: ?>' in mat_text, mat_text
        assert 'strided<[?, 1], offset: ?>' not in mat_text, mat_text

        # Column-major global store inside a loop on DCU stages through
        # transposed padded LDS (64x72) and emits 16B coalesced 1D vector.store.
        col_store = """#map3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
func.func @col_major_store(
    %a: memref<64x16xf16, 3>,
    %b: memref<16x64xf16, 3>,
    %out: memref<?x?x64x72xf16, strided<[?, 64, 1, ?]>, 1> {weft.base_alignment = 16 : i64},
    %batch: index, %heads: index)
    attributes {thread_num = 256 : i32,
                weft.kernel_signature = [
                  {name = "a", shape = [64, 16], strides = [16, 1]},
                  {name = "b", shape = [16, 64], strides = [64, 1]},
                  {name = "out", shape = [{argument = 3 : i64}, {argument = 4 : i64}, 64, 72],
                   strides = [{op = "*", operands = [{op = "*", operands = [216, {argument = 4 : i64}]}, 64]},
                              64, 1,
                              {op = "*", operands = [{op = "*", operands = [3, {argument = 4 : i64}]}, 64]}]},
                  {name = "batch"}, {name = "heads"}]} {
  %c0 = arith.constant 0 : index
  %h = gpu.block_id y
  %zero = weft.zero : memref<64x64xf32>
  affine.for %bi = 0 to 2 {
    %acc = weft.gemm(%a, %b, %zero) {transA = false, transB = false}
        : memref<64x16xf16, 3>, memref<16x64xf16, 3>, memref<64x64xf32> -> memref<64x64xf32>
    %cast = weft.cast %acc : memref<64x64xf32> -> memref<64x64xf16, 3>
    weft.copy %cast to %out at (%bi, %h, %c0, %c0) [#map3]
        : memref<64x64xf16, 3>, memref<?x?x64x72xf16, strided<[?, 64, 1, ?]>, 1>
  }
  return
}"""
        staged_file = work / 'col-major-staged.mlir'
        run(col_store, ['--convert-weftbase-to-thread', '--finalize-thread-tiling'], staged_file)
        staged_text = staged_file.read_text()
        assert 'memref<64x72xf16, 3>' in staged_text, staged_text
        assert 'memref.subview' in staged_text, staged_text
        assert 'memref<8xf16, strided<[1], offset: ?>, 1>' in staged_text, staged_text
        assert 'vector.store' in staged_text and 'weft.alignment = 16 : i64' in staged_text, staged_text
        print('PASS strided BufferViewOp, materializeAsyncView trailing strides, and DCU column-major staged global store')

        # BypassSharedLoads: large (>=4KB) f32 row-major global loads with exact
        # reuse_factor == 1 feeding pure elementwise consumers bypass LDS for
        # both unmasked async_copy and masked sync copy, while replicated
        # (reuse_factor > 1) tiles stay in LDS.
        bypass_ir = """#map = affine_map<() -> (2)>
func.func @bypass_loads(
    %a: memref<64x16xf16, 3>,
    %b: memref<16x64xf16, 3>,
    %rb: memref<?x72x72xf32, 1> {weft.base_alignment = 16 : i64},
    %am: memref<?x72x72xf32, 1> {weft.base_alignment = 16 : i64},
    %out: memref<64x64xf32, 1> {weft.base_alignment = 16 : i64},
    %lim: index)
    attributes {thread_num = 256 : i32, weft.block_warps = array<i64: 4, 1>} {
  %c0 = arith.constant 0 : index
  %c72 = arith.constant 72 : index
  %cst = arith.constant 0.0 : f32
  %scale = arith.constant 1.44269502 : f32
  %h = gpu.block_id y
  %zero = weft.zero : memref<64x64xf32>
  %dot = weft.gemm(%a, %b, %zero) {transA = false, transB = false}
      : memref<64x16xf16, 3>, memref<16x64xf16, 3>, memref<64x64xf32> -> memref<64x64xf32>
  %rb_shm = weft.alloc_buffer {scope = "shared", alignment = 16} -> memref<64x64xf32, 3>
  %rb_view = weft.buffer_view %rb[%h, %c0, %c0], ranges = [64, 64]
      : memref<?x72x72xf32, 1> -> memref<64x64xf32, strided<[72, 1], offset: ?>, 1>
  %tok = weft.async_copy_gm_to_shm %rb_view to %rb_shm {alignment = 16 : i64}
      : memref<64x64xf32, strided<[72, 1], offset: ?>, 1>, memref<64x64xf32, 3> -> !weft.async_task
  weft.wait_buffer_ready %tok : !weft.async_task
  %mask = weft.mem_mask(%c0, %c0, %c72, %lim) : tensor<64x64xi1>
  %am_shm = weft.alloc_buffer {scope = "shared", alignment = 16} -> memref<64x64xf32, 3>
  %am_view = weft.buffer_view %am[%h, %c0, %c0], ranges = [64, 64]
      : memref<?x72x72xf32, 1> -> memref<64x64xf32, strided<[72, 1], offset: ?>, 1>
  weft.copy %am_view to %am_shm [#map] mask %mask : tensor<64x64xi1> other %cst
      : memref<64x64xf32, strided<[72, 1], offset: ?>, 1>, memref<64x64xf32, 3>
  %rb_s = weft.mul %rb_shm, %scale : memref<64x64xf32, 3>, f32 -> memref<64x64xf32>
  %sum0 = weft.add %dot, %rb_s : memref<64x64xf32>, memref<64x64xf32> -> memref<64x64xf32>
  %am_s = weft.mul %am_shm, %scale : memref<64x64xf32, 3>, f32 -> memref<64x64xf32>
  %sum1 = weft.add %sum0, %am_s : memref<64x64xf32>, memref<64x64xf32> -> memref<64x64xf32>
  weft.copy %sum1 to %out [#map] : memref<64x64xf32>, memref<64x64xf32, 1>
  return
}"""
        bypass_file = work / 'bypass-loads.mlir'
        bypass_proc = run(bypass_ir, [
            '--convert-weftbase-to-fragment',
            '--convert-fragment-to-thread',
            '--finalize-thread-tiling',
        ], bypass_file)
        assert 'BypassSharedLoads: bypass_loads: bypassed 2 loads (32768 bytes)' in bypass_proc.stderr, bypass_proc.stderr
        bypass_text = bypass_file.read_text()
        assert 'memref.alloc() alignment = 16 : memref<64x64xf32, 3>' not in bypass_text, bypass_text
        assert 'memref.alloca()' not in bypass_text, bypass_text
        assert 'weft.async_copy_gm_to_shm' not in bypass_text, bypass_text
        assert 'scf.if' in bypass_text and 'memref.load %arg3' in bypass_text, bypass_text
        assert 'memref.load %arg2' in bypass_text, bypass_text

        # Replicated 16x64xf32 tile across 4 warps (reuse_factor == 4 > 1) must NOT bypass.
        replicated_ir = """#map = affine_map<() -> (2)>
func.func @replicated_no_bypass(
    %a: memref<16x16xf16, 3>,
    %b: memref<16x64xf16, 3>,
    %rb: memref<?x72x72xf32, 1> {weft.base_alignment = 16 : i64},
    %out: memref<16x64xf32, 1> {weft.base_alignment = 16 : i64})
    attributes {thread_num = 256 : i32, weft.block_warps = array<i64: 4, 1>} {
  %c0 = arith.constant 0 : index
  %scale = arith.constant 1.44269502 : f32
  %h = gpu.block_id y
  %zero = weft.zero : memref<16x64xf32>
  %dot = weft.gemm(%a, %b, %zero) {transA = false, transB = false}
      : memref<16x16xf16, 3>, memref<16x64xf16, 3>, memref<16x64xf32> -> memref<16x64xf32>
  %rb_shm = weft.alloc_buffer {scope = "shared", alignment = 16} -> memref<16x64xf32, 3>
  %rb_view = weft.buffer_view %rb[%h, %c0, %c0], ranges = [16, 64]
      : memref<?x72x72xf32, 1> -> memref<16x64xf32, strided<[72, 1], offset: ?>, 1>
  %tok = weft.async_copy_gm_to_shm %rb_view to %rb_shm {alignment = 16 : i64}
      : memref<16x64xf32, strided<[72, 1], offset: ?>, 1>, memref<16x64xf32, 3> -> !weft.async_task
  weft.wait_buffer_ready %tok : !weft.async_task
  %rb_s = weft.mul %rb_shm, %scale : memref<16x64xf32, 3>, f32 -> memref<16x64xf32>
  %sum0 = weft.add %dot, %rb_s : memref<16x64xf32>, memref<16x64xf32> -> memref<16x64xf32>
  weft.copy %sum0 to %out [#map] : memref<16x64xf32>, memref<16x64xf32, 1>
  return
}"""
        rep_file = work / 'replicated-no-bypass.mlir'
        rep_proc = run(replicated_ir, [
            '--convert-weftbase-to-fragment',
            '--convert-fragment-to-thread',
            '--finalize-thread-tiling',
        ], rep_file)
        assert 'BypassSharedLoads' not in rep_proc.stderr, rep_proc.stderr
        assert 'memref<16x64xf32, 3>' in rep_file.read_text()

        # Statically incomplete 64x16xf32 tail tile (starts=(0,64), limits=(72,72)):
        # SpecializeBlockIO must not emit an always-false full_tile_io scf.if, so
        # BypassSharedLoads can still bypass the masked 4KB global load.
        static_partial_ir = """#map = affine_map<() -> (2)>
func.func @static_partial_bypass(
    %a: memref<64x16xf16, 3>,
    %b: memref<16x16xf16, 3>,
    %rb: memref<?x72x72xf32, 1> {weft.base_alignment = 16 : i64},
    %out: memref<64x16xf32, 1> {weft.base_alignment = 16 : i64})
    attributes {thread_num = 256 : i32, weft.block_warps = array<i64: 4, 1>} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c72 = arith.constant 72 : index
  %neg_inf = arith.constant 0xFF800000 : f32
  %scale = arith.constant 1.44269502 : f32
  %h = gpu.block_id y
  %zero = weft.zero : memref<64x16xf32>
  %dot = weft.gemm(%a, %b, %zero) {transA = false, transB = false}
      : memref<64x16xf16, 3>, memref<16x16xf16, 3>, memref<64x16xf32> -> memref<64x16xf32>
  %mask = weft.mem_mask(%c0, %c64, %c72, %c72) : tensor<64x16xi1>
  %rb_shm = weft.alloc_buffer {scope = "shared", alignment = 16} -> memref<64x16xf32, 3>
  %rb_view = weft.buffer_view %rb[%h, %c0, %c64], ranges = [64, 16]
      : memref<?x72x72xf32, 1> -> memref<64x16xf32, strided<[72, 1], offset: ?>, 1>
  weft.copy %rb_view to %rb_shm [#map] mask %mask : tensor<64x16xi1> other %neg_inf
      : memref<64x16xf32, strided<[72, 1], offset: ?>, 1>, memref<64x16xf32, 3>
  %rb_s = weft.mul %rb_shm, %scale : memref<64x16xf32, 3>, f32 -> memref<64x16xf32>
  %sum = weft.add %dot, %rb_s : memref<64x16xf32>, memref<64x16xf32> -> memref<64x16xf32>
  weft.copy %sum to %out [#map] : memref<64x16xf32>, memref<64x16xf32, 1>
  return
}"""
        sp_file = work / 'static-partial-bypass.mlir'
        sp_proc = run(static_partial_ir, [
            '--weft-specialize-block-io',
            '--weft-promote-gm-to-shm-async',
            '--convert-weftbase-to-fragment',
            '--convert-fragment-to-thread',
            '--finalize-thread-tiling',
        ], sp_file)
        assert 'tail-branches=0' in sp_proc.stderr, sp_proc.stderr
        assert 'BypassSharedLoads: static_partial_bypass: bypassed 1 loads (4096 bytes)' in sp_proc.stderr, sp_proc.stderr
        sp_text = sp_file.read_text()
        assert 'memref.alloc() alignment = 16 : memref<64x16xf32, 3>' not in sp_text, sp_text
        assert 'memref.load %arg2' in sp_text, sp_text
        print('PASS BypassSharedLoads: unmasked/masked/static-partial reuse_factor=1 bypass and reuse_factor>1 guard')


if __name__ == '__main__':
    main()
