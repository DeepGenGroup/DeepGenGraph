#!/usr/bin/env python3
"""DMA requires both an all-valid logical mask and an in-bounds physical tile."""
from check_mem_mask import ROOT, TRANSLATE, TailModel, fixture, run
import subprocess
import numpy as np


def check(source, expected):
    promoted = run(source, '--weft-promote-gm-to-shm-async')
    count = promoted.count('weft.async_copy_gm_to_shm')
    assert count == expected, promoted
    assert promoted.count('weft.wait_buffer_ready') == expected, promoted
    return promoted


def loop_fixture(end=32, limit=32, capacity=32, step=8):
    return f'''module {{
      func.func @copy(%src: memref<1x{capacity}xf16, 1>) {{
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %limit = arith.constant {limit} : index
        %other = arith.constant -7.0 : f16
        affine.for %iv = 0 to {end} step {step} {{
          %mask = weft.mem_mask(%zero, %iv, %one, %limit) : tensor<1x8xi1>
          %tile = weft.alloc_buffer {{scope = "shared", alignment = 16}} -> memref<1x8xf16, 3>
          %view = weft.buffer_view %src[0, %iv], ranges = [1, 8]
            : memref<1x{capacity}xf16, 1> -> memref<1x8xf16, 1>
          weft.copy %view to %tile [affine_map<() -> (2)>]
            mask %mask : tensor<1x8xi1> other %other
            : memref<1x8xf16, 1>, memref<1x8xf16, 3>
        }}
        return
      }}
    }}'''


def dynamic_loop_fixture(end='(s0 * 8 + 8)', lower='0', **kwargs):
    source = loop_fixture(**kwargs)
    source = source.replace('        affine.for %iv = 0 to 32',
        '        %block = gpu.block_id x {range = 4 : index}\n'
        f'        affine.for %iv = {lower} to '
        f'affine_map<()[s0] -> {end}>()[%block]')
    return source


def runtime_loop_fixture():
    return '''module {
      func.func @copy(%q: memref<1x1x?x8xf16, 1>,
          %k: memref<1x1x8x?xf16, 1>, %v: memref<1x1x?x8xf16, 1>,
          %o: memref<1x1x?x8xf16, 1>, %qLen: index, %kvLen: index)
          attributes {thread_num = 64 : i32,
                      weft.seq_len_args = array<i64: 4, 5, 5, 4>} {
        %zero = arith.constant 0 : index
        %eight = arith.constant 8 : index
        %other = arith.constant -7.0 : f16
        %end = affine.min affine_map<()[s0, s1] -> (s0, s1)>()[%qLen, %kvLen]
        %positive = arith.maxsi %end, %zero : index
        %full = affine.apply affine_map<()[s0] -> ((s0 floordiv 8) * 8)>()[%positive]
        affine.for %iv = 0 to %full step 8 {
          %mask = weft.mem_mask(%iv, %zero, %kvLen, %eight) : tensor<8x8xi1>
          %tile = weft.alloc_buffer {scope = "shared", alignment = 16} -> memref<8x8xf16, 3>
          %view = weft.buffer_view %v[0, 0, %iv, 0], ranges = [8, 8]
            : memref<1x1x?x8xf16, 1> -> memref<8x8xf16, 1>
          weft.copy %view to %tile [affine_map<() -> (2)>]
            mask %mask : tensor<8x8xi1> other %other
            : memref<8x8xf16, 1>, memref<8x8xf16, 3>
        }
        return
      }
    }'''


def main():
    # The nonzero fallback is irrelevant only if every lane is proven valid.
    full = fixture(limit=8).replace('memref<1x5xf16, 1>', 'memref<1x8xf16, 1>')
    assert 'weft.guard_source_alignment' in check(full, 1)
    # A static offset limits the candidate width even when the parent
    # allocation can use 16B. A dynamic pointer still needs a runtime guard.
    for shift, width in ((0, 16), (4, 8), (2, 4), (1, 2)):
        view = fixture(shift=shift, limit=16).replace('1x5xf16', '1x16xf16')
        result = check(view, int(width >= 4))
        if width >= 4:
            issue = next(line for line in result.splitlines() if 'weft.async_copy_gm_to_shm' in line)
            assert 'weft.guard_source_alignment' in issue
            # The async op omits its default 4-byte alignment when printed.
            assert ('alignment = ' not in issue if width == 4 else f'alignment = {width} : i64' in issue)
    # The contract belongs to a specific argument, before all view offsets.
    def declare(source, name, width):
        original = f'%{name}: memref<1x16xf16, 1>'
        assert original in source
        return source.replace(original, original + f' {{weft.base_alignment = {width} : i64}}', 1)

    view = fixture(limit=16).replace('1x5xf16', '1x16xf16')
    assert 'weft.guard_source_alignment' in check(declare(view, 'q', 16), 1)
    assert 'weft.guard_source_alignment' in check(declare(view, 'k', 8), 1)
    assert 'weft.guard_source_alignment' not in check(declare(view, 'k', 16), 1)
    shifted = fixture(shift=1, limit=16).replace('1x5xf16', '1x16xf16')
    check(declare(shifted, 'k', 16), 0)
    check(full.replace('alignment = 16', 'alignment = 2'), 0)
    proven = full.replace('other %other', 'other %other {alignment = 8 : i64}')
    assert 'weft.guard_source_alignment' not in check(proven, 1)
    check(fixture(limit=8), 0)  # True logical mask but physical capacity is 5.
    check(full.replace('constant 8 : index', 'constant 7 : index'), 0)
    check(full.replace('constant 0 : index\n        %base_limit',
                       'constant -1 : index\n        %base_limit'), 0)
    # Hardware block IDs are nonnegative u32 even without a static grid range:
    # limit = 8 + block_id still covers this fixed, physically bounded tile.
    check(full.replace('range = 2 : index', ''), 1)
    check(loop_fixture(), 1)
    check(loop_fixture(end=31), 1)  # Last IV is 24, not 30.
    check(loop_fixture(end=33, limit=33, capacity=33), 0)
    check(loop_fixture(limit=31), 0)
    check(loop_fixture(capacity=31), 0)
    check(loop_fixture(step=7), 0)
    # Causal loops have a bounded symbolic upper limit, even after workgroup
    # reordering. The fixed lower bound preserves the step's IV residue.
    dynamic_loop = dynamic_loop_fixture()
    check(dynamic_loop, 1)
    check(dynamic_loop_fixture(end='(s0 * 8 + 7)'), 1)
    check(dynamic_loop_fixture(end='(s0 * 8 + 9)', limit=33, capacity=33), 0)
    check(dynamic_loop_fixture(limit=31), 0)
    check(dynamic_loop_fixture(capacity=31), 0)
    check(dynamic_loop.replace('range = 4 : index', ''), 0)
    check(dynamic_loop_fixture(end='(s0 * 8 + 9223372036854775807)'), 0)
    # Multiple bound results mean min for upper and max for lower bounds.
    check(dynamic_loop_fixture(end='(s0 * 8 + 9, 32)').replace(' to affine_map',
                                                              ' to min affine_map'), 1)
    check(dynamic_loop_fixture(lower='max affine_map<()[s0] -> (0, -s0)>()[%block]'), 1)
    # Different lower bounds have different residues: block=3 executes IV=27,
    # whose eight-element tile crosses 32. Do not round as if every IV starts at 0.
    check(dynamic_loop_fixture(end='(32)', lower='%block'), 0)
    check(dynamic_loop_fixture(lower='affine_map<()[s0] -> (-s0)>()[%block]'), 0)
    # Runtime lengths require a relational proof; no fixed sequence length or
    # marker is enough to remove a mask. Negative cases protect head bounds.
    runtime = runtime_loop_fixture()
    check(runtime, 1)
    # K's logical sequence axis has stride 8. Its unit-stride axis is D.
    # The full loop can check this layout once and reuse the resulting proof.
    k_type = 'memref<1x1x8x?xf16, strided<[?, ?, 1, 8]>, 1>'
    transposed = runtime.replace('memref<1x1x8x?xf16, 1>', k_type).replace(
        '%v[0, 0, %iv, 0]', '%k[0, 0, 0, %iv]').replace(
        ': memref<1x1x?x8xf16, 1> ->', f': {k_type} ->').replace(
        '(%iv, %zero, %kvLen, %eight)', '(%zero, %iv, %eight, %kvLen)').replace(
        '        }\n        return', '        } {weft.pipeline_hint = 2 : i64}\n        return')
    special = run(transposed, '--weft-specialize-block-io', '--weft-promote-gm-to-shm-async')
    assert 'weft.full_tile_pipeline' in special
    fast = next(line for line in special.splitlines() if 'weft.dynamic_stride_alignment' in line)
    assert 'alignment = 16 : i64,' in fast and 'weft.guard_source_alignment' not in fast
    assert 'memref.extract_aligned_pointer_as_index' in special
    for n in (8, 16):
        declared = transposed.replace(f'%k: {k_type}', f'%k: {k_type} {{weft.base_alignment = {n} : i64}}')
        branch = run(declared, '--weft-specialize-block-io')
        assert ('memref.extract_aligned_pointer_as_index' in branch) == (n < 16)
        assert 'memref.extract_strided_metadata' in branch and 'weft.full_tile_pipeline' in branch
    # GQA's DSL computes KV heads with signed floor division. Prove the
    # nonnegative head range before dropping masks or enabling full-tile DMA.
    grouped = runtime.replace('1x1x?x8', '1x8x?x8').replace(
        '%other = arith.constant',
        '%head = gpu.block_id y {range = 32 : index}\n'
        '        %group = arith.constant 4 : index\n'
        '        %kvHead = arith.floordivsi %head, %group : index\n'
        '        %other = arith.constant').replace('%v[0, 0, %iv, 0]', '%v[0, %kvHead, %iv, 0]')
    for division in ('floordivsi', 'divsi', 'divui'):
        source = grouped.replace('floordivsi', division)
        check(source, 1)
        check(source.replace('range = 32', 'range = 33'), 0)
        check(source.replace('gpu.block_id y {range = 32 : index}', 'arith.constant -1 : index'), 0)
        check(source.replace('%group = arith.constant 4', '%group = arith.constant 0'), 0)
        check(source.replace('%group = arith.constant 4', '%group = arith.constant -4'), 0)
    check(runtime.replace('%iv = 0 to', '%iv = 1 to'), 0)
    check(runtime.replace('%iv = 0 to %full', '%iv = 0 to %end'), 0)
    check(runtime.replace('step 8', 'step 7'), 0)
    check(runtime.replace('%v[0, 0, %iv, 0]', '%v[0, 0, %iv + 1, 0]'), 0)
    check(runtime.replace('-> (s0, s1)>', '-> (s0)>'), 0)
    check(runtime.replace('4, 5, 5, 4', '4, 5, 4, 4'), 0)
    check(runtime.replace(',\n                      weft.seq_len_args = array<i64: 4, 5, 5, 4>', ''), 0)
    specialized_loop = run(dynamic_loop, '--weft-specialize-block-io')
    assert ' mask %' not in specialized_loop and 'weft.full_tile_io' not in specialized_loop
    # Large expression arithmetic must not wrap into a bogus proof.
    overflow = full.replace('%limit = arith.addi %base_limit, %block : index',
        '%huge = arith.constant 9223372036854775807 : index\n'
        '        %limit = arith.addi %huge, %block : index')
    check(overflow, 0)

    # The repository's historical BlockIR fixtures use the old dialect name.
    causal = (ROOT / 'blockIR_causal.mlir').read_text().replace('frisk.', 'weft.')
    check(causal, 3)
    causal_tiled = run(causal,
        '--weft-tile-attention=qk-tile=32 vo-tile=32 allow-reassociation=true',
        '--weft-reorder-workgroups=group-size=4 reverse=true query-axis=x head-axis=y',
        '--weft-specialize-block-io',
        '--weft-promote-gm-to-shm-async')
    assert causal_tiled.count('weft.async_copy_gm_to_shm') == 6, causal_tiled
    assert ' mask %' not in causal_tiled and 'weft.full_tile_io' not in causal_tiled
    assert 'weft.mask starts' in causal_tiled  # Preserve the causal score mask.

    source = (ROOT / 'blockIR_noncausal.mlir').read_text().replace('frisk.', 'weft.')
    promoted = check(source, 3)
    assert 'mask %' in promoted  # Output stores retain their own predicate.
    tiled = run(source,
        '--weft-tile-attention=qk-tile=32 vo-tile=32 allow-reassociation=true',
        '--weft-reorder-workgroups=group-size=32 query-axis=x head-axis=y',
        '--weft-promote-gm-to-shm-async')
    assert tiled.count('weft.async_copy_gm_to_shm') == 6, tiled
    specialized = run(source, '--weft-specialize-block-io')
    assert 'weft.mem_mask' not in specialized and ' mask %' not in specialized
    assert 'weft.mask starts' not in specialized and 'scf.if' not in specialized
    bypass_pass = '--weft-specialize-block-io=bypass-zero-score-add=true'
    bypassed = run(source, bypass_pass)
    assert bypassed.count('weft.add ') == specialized.count('weft.add ') - 1
    # An all-zero mask permits signed-zero changes only when requested.
    assert run(source, '--weft-specialize-block-io=bypass-zero-score-add=false') == specialized
    protected = source.replace('attributes {', 'attributes {strictfp,', 1)
    assert run(protected, bypass_pass).count('weft.add ') == specialized.count('weft.add ')
    # Nonzero score biases and real key tails must retain their addition.
    nonzero = source.replace('%score_zero = arith.constant 0.0 : f32',
                             '%score_zero = arith.constant 2.0 : f32')
    assert nonzero != source
    assert run(nonzero, bypass_pass).count('weft.add ') == specialized.count('weft.add ')
    partial = source.replace('%mem_seq_len = arith.constant 4096 : index',
                             '%mem_seq_len = arith.constant 4095 : index')
    assert partial != source
    assert 'weft.mask starts' in run(partial, bypass_pass)
    assert run(partial, bypass_pass).count('weft.add ') == specialized.count('weft.add ')
    # Repeated application must not nest tail branches or change predicates.
    dynamic = fixture(limit=7).replace('memref<1x5xf16, 1>', 'memref<1x8xf16, 1>')
    split = run(dynamic, '--weft-specialize-block-io')
    assert split.count('weft.full_tile_io') == 1, split
    assert split.count('weft.tail_copy') == 1, split
    again = run(split, '--weft-specialize-block-io')
    assert again.count('weft.full_tile_io') == 1
    promoted = run(split, '--weft-promote-gm-to-shm-async')
    assert promoted.count('weft.async_copy_gm_to_shm') == 1
    assert promoted.count('weft.tail_copy') == 1
    # Execute both arms, preserving the nonzero fill and independent raw load.
    lowered = run(split, '--convert-weftbase-to-thread',
        '--finalize-thread-tiling', '--canonicalize', '--cse',
        '--lower-weft-fragments', '--thread-ir-legalize', '--test-async-to-llvm')
    proc = subprocess.run([str(TRANSLATE), '--mlir-to-llvmir'], input=lowered,
                          text=True, capture_output=True, check=True)
    zeros = np.zeros((1, 16), dtype=np.float16)
    for block in (0, 1):
        model = TailModel(proc.stdout, zeros,
            (np.arange(8, dtype=np.float16) + 10)[None, :], zeros, threads=64, block=block)
        expected = np.full(16, np.nan, dtype=np.float16)
        expected[:8] = np.arange(8) + 10
        if block == 0:
            expected[7] = -7
        expected[8] = 14
        np.testing.assert_array_equal(model.run(), expected)
    # Chunked loop IV: for b in [chunk * ceil(batch/chunks), min(first + size, batch))
    # satisfies 0 <= b < batch on every iteration and removes the tile mask.
    chunked = '''#map = affine_map<() -> (2)>
#map1 = affine_map<(d0) -> (d0)>
#map2 = affine_map<(d0, d1, d2) -> (d0 + d1, d2)>
module {
  func.func @chunked(%x: memref<?x1x8x8xf16, 1> {weft.base_alignment = 16 : i64},
                     %batch: index, %chunks: index)
      attributes {thread_num = 64 : i32,
                  weft.kernel_signature = [{name = "x", shape = [{argument = 1 : i64}, 1, 8, 8], strides = [64, 64, 8, 1]}],
                  weftgraph.dim_args = {batch = 1 : i64, chunks = 2 : i64},
                  weftgraph.grid = ["1", "1", "chunks"]} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %other = arith.constant 0.0 : f16
    %chunk = gpu.block_id z
    %sum = arith.addi %batch, %chunks : index
    %num = arith.subi %sum, %c1 : index
    %size = arith.divui %num, %chunks : index
    %first = arith.muli %chunk, %size : index
    affine.for %b = #map1(%first) to min #map2(%first, %size, %batch) {
      %mask = weft.mem_mask(%c0, %c0, %c8, %c8) : tensor<8x8xi1>
      %buf = weft.alloc_buffer {scope = "shared", alignment = 16} -> memref<8x8xf16, 3>
      %view = weft.buffer_view %x[%b, %c0, %c0, %c0], ranges = [8, 8]
          : memref<?x1x8x8xf16, 1> -> memref<8x8xf16, 1>
      weft.copy %view to %buf [#map] mask %mask : tensor<8x8xi1> other %other
          : memref<8x8xf16, 1>, memref<8x8xf16, 3>
    }
    return
  }
}'''
    chunked_out = run(chunked, '--weft-specialize-block-io', '--weft-promote-gm-to-shm-async')
    assert 'weft.async_copy_gm_to_shm' in chunked_out and 'weft.mem_mask' not in chunked_out, chunked_out
    # Without clamping upper bound by batch, the mask must be preserved.
    unclamped = chunked.replace('to min #map2(%first, %size, %batch)', 'to #map1(%first)')
    unclamped_out = run(unclamped, '--weft-specialize-block-io', '--weft-promote-gm-to-shm-async')
    assert 'weft.async_copy_gm_to_shm' not in unclamped_out, unclamped_out
    print('PASS masked DMA: complete tiles, dynamic/partial/physical bounds, '
          'symbolic loop bounds/steps, overflow, transposed K, tiled/reordered causal attention, '
          'early load/store elimination, tail branch idempotence and LLVM numerics')
    print('PASS zero score-add bypass: explicit approximate mode, strict FP protection, '
          'nonzero biases and partial key masks')


if __name__ == '__main__':
    main()
