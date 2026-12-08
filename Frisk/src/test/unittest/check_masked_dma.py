#!/usr/bin/env python3
"""DMA requires both an all-valid logical mask and an in-bounds physical tile."""
from check_mem_mask import ROOT, TRANSLATE, TailModel, fixture, run
import subprocess
import numpy as np


def check(source, expected):
    promoted = run(source, '--frisk-promote-gm-to-shm-async=assume-alignment=16')
    count = promoted.count('frisk.async_copy_gm_to_shm')
    assert count == expected, promoted
    assert promoted.count('frisk.wait_buffer_ready') == expected, promoted
    return promoted


def loop_fixture(end=32, limit=32, capacity=32, step=8):
    return f'''module {{
      func.func @copy(%src: memref<1x{capacity}xf16, 1>) {{
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %limit = arith.constant {limit} : index
        %other = arith.constant -7.0 : f16
        affine.for %iv = 0 to {end} step {step} {{
          %mask = frisk.mem_mask(%zero, %iv, %one, %limit) : tensor<1x8xi1>
          %tile = frisk.alloc_buffer {{scope = "shared", alignment = 16}} -> memref<1x8xf16, 3>
          %view = frisk.buffer_view %src[0, %iv], ranges = [1, 8]
            : memref<1x{capacity}xf16, 1> -> memref<1x8xf16, 1>
          frisk.copy %view to %tile [affine_map<() -> (2)>]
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
                      frisk.seq_len_args = array<i64: 4, 5, 5, 4>} {
        %zero = arith.constant 0 : index
        %eight = arith.constant 8 : index
        %other = arith.constant -7.0 : f16
        %end = affine.min affine_map<()[s0, s1] -> (s0, s1)>()[%qLen, %kvLen]
        %positive = arith.maxsi %end, %zero : index
        %full = affine.apply affine_map<()[s0] -> ((s0 floordiv 8) * 8)>()[%positive]
        affine.for %iv = 0 to %full step 8 {
          %mask = frisk.mem_mask(%iv, %zero, %kvLen, %eight) : tensor<8x8xi1>
          %tile = frisk.alloc_buffer {scope = "shared", alignment = 16} -> memref<8x8xf16, 3>
          %view = frisk.buffer_view %v[0, 0, %iv, 0], ranges = [8, 8]
            : memref<1x1x?x8xf16, 1> -> memref<8x8xf16, 1>
          frisk.copy %view to %tile [affine_map<() -> (2)>]
            mask %mask : tensor<8x8xi1> other %other
            : memref<8x8xf16, 1>, memref<8x8xf16, 3>
        }
        return
      }
    }'''


def main():
    # The nonzero fallback is irrelevant only if every lane is proven valid.
    full = fixture(limit=8).replace('memref<1x5xf16, 1>', 'memref<1x8xf16, 1>')
    check(full, 1)
    assert 'frisk.async_copy_gm_to_shm' not in run(full, '--frisk-promote-gm-to-shm-async')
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
    check(runtime.replace(',\n                      frisk.seq_len_args = array<i64: 4, 5, 5, 4>', ''), 0)
    specialized_loop = run(dynamic_loop, '--frisk-specialize-block-io')
    assert ' mask %' not in specialized_loop and 'frisk.full_tile_io' not in specialized_loop
    # Large expression arithmetic must not wrap into a bogus proof.
    overflow = full.replace('%limit = arith.addi %base_limit, %block : index',
        '%huge = arith.constant 9223372036854775807 : index\n'
        '        %limit = arith.addi %huge, %block : index')
    check(overflow, 0)

    causal = (ROOT / 'blockIR_causal.mlir').read_text()
    check(causal, 3)
    causal_tiled = run(causal,
        '--frisk-tile-attention=qk-tile=32 vo-tile=32 allow-reassociation=true',
        '--frisk-reorder-workgroups=group-size=4 reverse=true query-axis=x head-axis=y',
        '--frisk-specialize-block-io',
        '--frisk-promote-gm-to-shm-async=assume-alignment=16')
    assert causal_tiled.count('frisk.async_copy_gm_to_shm') == 6, causal_tiled
    assert ' mask %' not in causal_tiled and 'frisk.full_tile_io' not in causal_tiled
    assert 'frisk.mask starts' in causal_tiled  # Preserve the causal score mask.

    source = (ROOT / 'blockIR_noncausal.mlir').read_text()
    promoted = check(source, 3)
    assert 'mask %' in promoted  # Output stores retain their own predicate.
    tiled = run(source,
        '--frisk-tile-attention=qk-tile=32 vo-tile=32 allow-reassociation=true',
        '--frisk-reorder-workgroups=group-size=32 query-axis=x head-axis=y',
        '--frisk-promote-gm-to-shm-async=assume-alignment=16')
    assert tiled.count('frisk.async_copy_gm_to_shm') == 6, tiled
    specialized = run(source, '--frisk-specialize-block-io')
    assert 'frisk.mem_mask' not in specialized and ' mask %' not in specialized
    assert 'frisk.mask starts' not in specialized and 'scf.if' not in specialized
    bypass_pass = '--frisk-specialize-block-io=bypass-zero-score-add=true'
    bypassed = run(source, bypass_pass)
    assert bypassed.count('frisk.add ') == specialized.count('frisk.add ') - 1
    # An all-zero mask permits signed-zero changes only when requested.
    assert run(source, '--frisk-specialize-block-io=bypass-zero-score-add=false') == specialized
    protected = source.replace('attributes {', 'attributes {strictfp,', 1)
    assert run(protected, bypass_pass).count('frisk.add ') == specialized.count('frisk.add ')
    # Nonzero score biases and real key tails must retain their addition.
    nonzero = source.replace('%score_zero = arith.constant 0.0 : f32',
                             '%score_zero = arith.constant 2.0 : f32')
    assert nonzero != source
    assert run(nonzero, bypass_pass).count('frisk.add ') == specialized.count('frisk.add ')
    partial = source.replace('%mem_seq_len = arith.constant 4096 : index',
                             '%mem_seq_len = arith.constant 4095 : index')
    assert partial != source
    assert 'frisk.mask starts' in run(partial, bypass_pass)
    assert run(partial, bypass_pass).count('frisk.add ') == specialized.count('frisk.add ')
    # Repeated application must not nest tail branches or change predicates.
    dynamic = fixture(limit=7).replace('memref<1x5xf16, 1>', 'memref<1x8xf16, 1>')
    split = run(dynamic, '--frisk-specialize-block-io')
    assert split.count('frisk.full_tile_io') == 1, split
    assert split.count('frisk.tail_copy') == 1, split
    again = run(split, '--frisk-specialize-block-io')
    assert again.count('frisk.full_tile_io') == 1
    promoted = run(split, '--frisk-promote-gm-to-shm-async=assume-alignment=16')
    assert promoted.count('frisk.async_copy_gm_to_shm') == 1
    assert promoted.count('frisk.tail_copy') == 1
    # Execute both arms, preserving the nonzero fill and independent raw load.
    lowered = run(split, '--convert-friskbase-to-thread',
        '--finalize-thread-tiling', '--canonicalize', '--cse',
        '--lower-frisk-fragments', '--thread-ir-legalize', '--test-async-to-llvm')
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
    print('PASS masked DMA: complete tiles, dynamic/partial/physical bounds, '
          'symbolic loop bounds/steps, overflow, transposed K, tiled/reordered causal attention, '
          'early load/store elimination, tail branch idempotence and LLVM numerics')
    print('PASS zero score-add bypass: explicit approximate mode, strict FP protection, '
          'nonzero biases and partial key masks')


if __name__ == '__main__':
    main()
