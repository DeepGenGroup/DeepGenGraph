#!/usr/bin/env python3
"""Tail peeling, SSA handoff and guarded invariant input motion regressions."""
from pathlib import Path
import subprocess
import sys
import argparse
import os
import tempfile

ROOT = Path(__file__).resolve().parents[4]
TOOL = ROOT / 'Weft/build/src/test/ThreadTilingTest'
PEEL = '--weft-peel-masked-loop-tails'
HOIST = '--weft-hoist-invariant-block-inputs'


def run(source, *passes):
    result = subprocess.run([str(TOOL), '--verify-each', *passes], input=source,
                            text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr[-12000:]
    return result.stdout, result.stderr


def fixture(end=17):
    return f'''module {{
      func.func @recurrence(%src: memref<1x{end}xf16, 1>) -> vector<1xf32> {{
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %end = arith.constant {end} : index
        %zero = arith.constant 0.0 : f16
        %init = arith.constant dense<0.0> : vector<1xf32>
        %result = affine.for %iv = 0 to {end} step 8 iter_args(%state = %init) -> vector<1xf32> {{
          %mask = weft.mem_mask(%c0, %iv, %c1, %end) : tensor<1x8xi1>
          %tile = weft.alloc_buffer {{scope = "shared", alignment = 16}} -> memref<1x8xf16, 3>
          %view = weft.buffer_view %src[0, %iv], ranges = [1, 8]
            : memref<1x{end}xf16, 1> -> memref<1x8xf16, 1>
          weft.copy %view to %tile [affine_map<() -> (2)>] mask %mask : tensor<1x8xi1> other %zero
            : memref<1x8xf16, 1>, memref<1x8xf16, 3>
          %i = arith.index_cast %iv : index to i32
          %f = arith.sitofp %i : i32 to f32
          %v = vector.broadcast %f : f32 to vector<1xf32>
          %next = arith.addf %state, %v : vector<1xf32>
          weft.copy %next to %state [affine_map<() -> (1)>] : vector<1xf32>, vector<1xf32>
          affine.yield %state : vector<1xf32>
        }}
        return %result : vector<1xf32>
      }}
    }}'''


def causal_fixture(upper='(s0 * 8 + 8)', blocks=3):
    source = fixture()
    return source.replace('        %result = affine.for %iv = 0 to 17',
        f'        %block = gpu.block_id x {{range = {blocks} : index}}\n'
        '        %result = affine.for %iv = 0 to '
        f'affine_map<()[s0] -> {upper}>()[%block]')


def check_dynamic_grid():
    # The dispatch extent must bind the physical dimension exactly.
    source = '''module {
  func.func @cache(%src: memref<?x1x8xf16, 1>, %batch: index, %other: index)
      attributes {thread_num = 64 : i32,
        weft.kernel_signature = [{shape = [{argument = 1 : i64}, 1, 8]}],
        weftgraph.grid = ["1", "1", "batch"],
        weftgraph.dim_args = {batch = 1 : i64, other = 2 : i64}} {
    %b = gpu.block_id z
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %zero = arith.constant 0.0 : f16
    %mask = weft.mem_mask(%c0, %c0, %c1, %c8) : tensor<1x8xi1>
    %tile = weft.alloc_buffer {scope = "shared", alignment = 16} -> memref<1x8xf16, 3>
    %view = weft.buffer_view %src[%b, 0, 0], ranges = [1, 8]
      : memref<?x1x8xf16, 1> -> memref<1x8xf16, 1>
    weft.copy %view to %tile [affine_map<() -> (2)>] mask %mask : tensor<1x8xi1> other %zero
      : memref<1x8xf16, 1>, memref<1x8xf16, 3>
    return
  }
}'''
    specialize = '--weft-specialize-block-io'
    assert 'masks-removed=1' in run(source, specialize)[1]
    for changed in (source.replace('"batch"', '"other"'),
                    source.replace('"batch"', '"ceildiv(batch, 2)"'),
                    source.replace('block_id z', 'block_id y'),
                    source.replace('%src[%b,', '%src[%b + 1,')):
        result, log = run(changed, specialize)
        assert 'masks-removed=0' in log and ' mask %' in result, log


def main():
    global TOOL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tool', nargs='?', type=Path, default=TOOL)
    parser.add_argument('--integration', action='store_true')
    parser.add_argument('--llvm', type=Path, help='Validate an existing kernel with the integration options')
    parser.add_argument('--sequence', type=int, default=260)
    args = parser.parse_args()
    TOOL = args.tool.resolve()
    if args.llvm:
        numerics(args.llvm.read_text(), args.sequence)
        return
    check_dynamic_grid()
    peeled, log = run(fixture(), PEEL)
    assert '1 iterations peeled' in log
    assert 'to 16 step 8' in peeled and peeled.count('affine.for') == 1
    assert peeled.count('weft.mem_mask') == 2
    # Keep the main-loop writeback for native MMA layout sinking; only the
    # epilogue replaces a mutating carrier copy with an explicit SSA snapshot.
    assert peeled.count('vector<1xf32>, vector<1xf32>') == 1
    assert run(peeled, PEEL)[0] == peeled
    for end in (0, 1, 8, 16):
        assert '0 iterations peeled' in run(fixture(end), PEEL)[1]
    # Existing schedules and a mismatching logical bound retain the loop.
    scheduled = fixture().replace('affine.yield %state : vector<1xf32>\n        }',
        'affine.yield %state : vector<1xf32>\n        } {pipeline.stage = array<i64: 0>}')
    assert '0 iterations peeled' in run(scheduled, PEEL)[1]
    assert '0 iterations peeled' in run(fixture().replace('constant 17 : index', 'constant 16 : index'), PEEL)[1]

    dynamic, log = run(causal_fixture(), PEEL)
    assert '1 iterations peeled' in log
    assert 'to min ' in dynamic and 's0 * 8 + 8, 16' in dynamic
    assert dynamic.count('affine.for') == 2 and ' = 16 to ' in dynamic
    assert dynamic.count('weft.mem_mask') == 2
    assert dynamic.count('vector<1xf32>, vector<1xf32>') == 2
    assert run(dynamic, PEEL)[0] == dynamic
    full, _ = run(dynamic, '--weft-specialize-block-io')
    # The repeated full-tile read is unmasked. The final one still needs its
    # exact bounds; blocks that never reach the tail forward the loop result.
    main_loop = full.split('affine.for', 1)[1].split('weft.peeled_tail', 1)[0]
    assert ' mask %' not in main_loop and 'weft.full_tile_io' not in main_loop
    assert ' mask %' in full.split('weft.peeled_tail', 1)[1]
    # Zero-trip blocks must not acquire a speculative tail. Unknown, divergent,
    # overflowing or multi-iteration remainders are deliberately not peeled.
    assert '1 iterations peeled' in run(causal_fixture('(s0 * 8)', 4), PEEL)[1]
    assert '0 iterations peeled' in run(causal_fixture(blocks=4), PEEL)[1]
    assert '0 iterations peeled' in run(causal_fixture().replace('range = 3 : index', ''), PEEL)[1]
    assert '0 iterations peeled' in run(causal_fixture().replace('gpu.block_id', 'gpu.thread_id'), PEEL)[1]
    assert '0 iterations peeled' in run(causal_fixture('(s0 * 8 + 9223372036854775807)'), PEEL)[1]
    capped = causal_fixture('(s0 * 8 + 8, 16)').replace(' to affine_map', ' to min affine_map')
    assert '0 iterations peeled' in run(capped, PEEL)[1]
    capped = causal_fixture('(s0 * 8 + 8, 20)').replace(' to affine_map', ' to min affine_map')
    assert '1 iterations peeled' in run(capped, PEEL)[1]
    nonzero_lower = causal_fixture().replace('%iv = 0 to ', '%iv = 8 to ')
    assert '1 iterations peeled' in run(nonzero_lower, PEEL)[1]
    varying_lower = causal_fixture().replace('%iv = 0 to ', '%iv = %block to ')
    assert '0 iterations peeled' in run(varying_lower, PEEL)[1]

    # SWA needs a max lower bound that is nonnegative, uniform and aligned.
    # Clamp the peeled end to that original lower bound (not merely to zero),
    # otherwise an empty window with lower > upper acquires a spurious tail.
    window = fixture().replace(
        '%src: memref<1x17xf16, 1>) -> vector<1xf32> {',
        '%src: memref<1x17xf16, 1>, %start: index, %length: index) -> vector<1xf32> '
        'attributes {thread_num = 64 : i32, weft.seq_len_args = array<i64: 4, 5, 5, 4>} {')
    window = window.replace('%end = arith.constant 17 : index',
                            '%end = arith.addi %length, %c0 : index')
    lower = 'max affine_map<()[s0] -> (0, (s0 floordiv 8) * 8)>()[%start]'
    window = window.replace('%iv = 0 to 17',
                            f'%iv = {lower} to affine_map<()[s0] -> (s0)>()[%length]')
    peeled_window, log = run(window, PEEL)
    assert '1 iterations peeled' in log, log
    assert 'affine.max' in peeled_window and 'arith.maxsi' in peeled_window
    assert peeled_window.count('affine.for') == 2
    assert run(peeled_window, PEEL)[0] == peeled_window
    for unsafe in ('(0, (s0 floordiv 8) * 8 + 1)',
                   '(-8, (s0 floordiv 8) * 8)'):
        assert '0 iterations peeled' in run(window.replace(
            '(0, (s0 floordiv 8) * 8)', unsafe), PEEL)[1]
    divergent = window.replace('%end = arith.addi',
        '%tid = gpu.thread_id x\n        %end = arith.addi').replace('>()[%start]', '>()[%tid]')
    assert '0 iterations peeled' in run(divergent, PEEL)[1]

    # Generic runtime bounds need neither attention ABI metadata nor a static
    # trip count. A user pipeline request stays on the full loop only.
    generic = window.replace(', weft.seq_len_args = array<i64: 4, 5, 5, 4>', '')
    generic = generic.replace(f'%iv = {lower} to ', '%iv = 0 to ')
    generic = generic.replace('affine.yield %state : vector<1xf32>\n        }',
        'affine.yield %state : vector<1xf32>\n        } {weft.pipeline_hint = 2 : i64}')
    full_tail, log = run(generic, PEEL)
    assert '1 iterations peeled' in log and full_tail.count('affine.for') == 2
    assert full_tail.count('weft.pipeline_hint') == 1
    assert 'floordiv 8' in full_tail and 'arith.maxsi' in full_tail
    assert run(full_tail, PEEL)[0] == full_tail
    bound = generic.replace('memref<1x17xf16, 1>', 'memref<1x?xf16, 1>')
    bound = bound.replace('%end = arith.addi %length, %c0 : index', '').replace('%end', '%length')
    bound = bound.replace('thread_num = 64 : i32}',
        'thread_num = 64 : i32, weft.kernel_signature = [{shape = [1, {argument = 2 : i64}]}]}')
    specialized, log = run(bound, PEEL, '--weft-specialize-block-io')
    assert 'pipeline-loops-versioned=1' in log, log
    assert 'weft.block_tile_if' in specialized and 'weft.dynamic_stride_alignment' in specialized
    assert ' mask %' in specialized, 'the fallback and tail must stay masked'
    # Result-free loops use builder-supplied terminators; versioning must not
    # leave duplicate yields or append the moved loop after a terminator.
    empty = bound.replace(' -> vector<1xf32> attributes', ' attributes')
    empty = empty.replace('%result = affine.for', 'affine.for')
    empty = empty.replace(' iter_args(%state = %init) -> vector<1xf32>', '')
    empty = empty.replace('          %next = arith.addf %state, %v : vector<1xf32>\n', '')
    empty = empty.replace('          weft.copy %next to %state [affine_map<() -> (1)>] : vector<1xf32>, vector<1xf32>\n', '')
    empty = empty.replace('affine.yield %state : vector<1xf32>', 'affine.yield')
    empty = empty.replace('return %result : vector<1xf32>', 'return')
    assert 'pipeline-loops-versioned=1' in run(empty, PEEL, '--weft-specialize-block-io')[1]

    # Use a committed input and preserve physical strides for non-divisible S.
    source = (ROOT / 'blockIR_noncausal.mlir').read_text().replace('frisk.', 'weft.')
    source = source.replace('16777216', '1064960').replace('524288', '33280')
    source = source.replace('4096', '260')
    # The query dimension is x in this fixture; head extent stays 32.
    import re
    source = re.sub(r'(gpu.block_id x \{range = )32', r'\g<1>3', source)
    options = ['--weft-tile-attention=qk-tile=32 vo-tile=32 allow-reassociation=true', PEEL,
               '--weft-specialize-block-io=bypass-zero-score-add=true',
               '--weft-promote-gm-to-shm-async=assume-alignment=16', '--weft-prepare-pipeline']
    prepared, _ = run(source, *options)
    hoisted, log = run(prepared, HOIST)
    assert '4 guarded tiles retained' in log, log
    assert run(hoisted, HOIST)[0] == hoisted
    assert hoisted.index('weft.full_tile_io') < hoisted.index('affine.for')
    # Moving across a write through an aliasing global argument is forbidden.
    mutated = prepared.replace('      affine.yield ',
        '      func.call @opaque() : () -> ()\n      affine.yield ', 1)
    mutated = mutated.replace('module {', 'module {\n  func.func private @opaque()')
    assert '0 guarded tiles retained' in run(mutated, HOIST)[1]
    print('PASS tail peeling: exact SSA handoff, idempotence, full/empty/short loops, schedule guards; '
          'Q retention: masked fallback, four slices, idempotence, unknown effects')
    if args.integration:
        integration(source)


def integration(source):
    options = ['--input-ir=weft.block_ir', '--pipeline=0', '--reorder=1', '--pack-shared=1',
               '--wmma-layout=3.3', '--math=approx', '--threads=256', '--block-warps=4,1',
               '--register-lifetimes=1', '--uniform-masks=1', '--prefetch-packets=1', '--fuse-mask-add=0',
               '--dma-pack=useKPack', '--dma-export=asm128', '--qk-tile=32', '--vo-tile=32',
               '--retain-fragment-words=32', '--pv-interleave=4', '--v-double-buffer=1',
               '--k-dma=64-swizzle', '--k-dma-arg=1', '--k-lds-prefetch=8', '--k-tail-prefetch=4',
               '--cross-bn-k0=1', '--lazy-softmax-base=8', '--softmax-fragments=pv',
               '--mask-add-bypass=approx', '--defer-lane-sum=approx', '--local-reduce=approx',
               '--swizzle-q=off', '--swizzle-k=8:6', '--swizzle-v=off', '--softmax-cvt-pack=rtz',
               '--workgroup-group-size=32', '--workgroup-query-axis=x', '--workgroup-head-axis=y',
               '--coalesce-waits=0', '--llvm-opt=3']
    with tempfile.TemporaryDirectory(prefix='tail-loop-numerics-') as tmp:
        work = Path(tmp)
        inp, out, log = [work / ('kernel' + suffix) for suffix in ('.mlir', '.ll', '.log')]
        inp.write_text(source)
        with log.open('w') as stream:
            result = subprocess.run([str(ROOT / 'Weft/build/bin/weftc'), f'--input={inp}',
                f'--output={out}', *options], stdout=stream, stderr=subprocess.STDOUT, timeout=300,
                env={**os.environ, 'WEFT_GM_TO_SHM_MODE': 'async', 'WEFT_GM_TO_SHM_ALIGNMENT': '16'})
        diagnostic = log.read_text()
        assert result.returncode == 0, diagnostic[-12000:]
        for marker in ['Masked loop tails: 1 iterations peeled', 'Invariant block inputs: 4 guarded tiles retained',
                       'V double buffer: 4 slices', 'Cross BN K0 plan: buffer=', '32 fragments, mode=pv',
                       'Rebased loop-result layouts: 4 native accumulator handoffs',
                       '2 states, 4 loop shuffles deferred']:
            assert marker in diagnostic, marker
        subprocess.run(['/data2/xsl/install/bin/opt', '-passes=verify', '-disable-output', str(out)], check=True)
        text = out.read_text()
        numerics(text)


def numerics(text, sequence=260):
    import numpy as np
    from check_auto_pipeline_attention import DelayedDMA
    from check_attention_llvm_numerics import LLVMWorkgroupModel

    class AllPacketsDelayed(DelayedDMA):
        def call(self, body):
            # Invert the compiler's grouped query/head remap for the requested
            # logical tile. The older model defaults to x=head, y=query.
            queries = (sequence + 127) // 128
            group = self.block // 32
            width = min(32, queries - group * 32)
            linear = group * 32 * 32 + self.head * width + self.block % 32
            if 'workgroup.id.x()' in body:
                return np.full(self.t, linear % queries, dtype=np.int64)
            if 'workgroup.id.y()' in body:
                return np.full(self.t, linear // queries, dtype=np.int64)
            if 'buffer_load_dwordx2' in body:
                self.issuing = True
                try:
                    return LLVMWorkgroupModel.call(self, body)
                finally:
                    self.issuing = False
            return super().call(body)

    rng = np.random.default_rng(42)
    for case in ('random', 'zero', 'rebase'):
        q, k, v = [rng.normal(size=(1, 32, sequence, 128)).astype(np.float16) for _ in range(3)]
        if case == 'zero':
            q.fill(0); k.fill(0); v.fill(1)
        elif case == 'rebase':
            q.fill(1); k[:, :, :128].fill(-1); k[:, :, 128:sequence//128*128].fill(1); k[:, :, sequence//128*128:].fill(2)
        for head, block in [(0, 0), (31, (sequence - 1) // 128)]:
            model = AllPacketsDelayed(text, q, k, v, threads=256, head=head, block=block)
            if case == 'random' and head == 0:
                check_steady_loop(model.blocks)
            actual = model.run().reshape(q.shape)
            assert not model.pending and model.overlapped_mma > 0
            start, end = block * 128, min((block + 1) * 128, sequence)
            scores = q[0, head, start:end].astype(np.float32) @ k[0, head].astype(np.float32).T / np.sqrt(128)
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            expected = weights @ v[0, head].astype(np.float32) / weights.sum(axis=1, keepdims=True)
            np.testing.assert_allclose(actual[0, head, start:end], expected, atol=.01, rtol=.01)
            untouched = np.ones(q.shape, dtype=bool)
            untouched[0, head, start:end] = False
            assert np.isnan(actual[untouched]).all()
            print(f'PASS {case} head={head} block={block}: max_abs='
                  f'{np.max(np.abs(actual[0, head, start:end] - expected)):.6g}, '
                  f'overlapped_mma={model.overlapped_mma}', flush=True)


def check_steady_loop(blocks):
    """The largest cyclic CFG component is the repeated full K/V tile body."""
    import re
    graph = {name: re.findall(r'label %([\w.]+)', '\n'.join(lines))
             for name, lines in blocks.items()}
    reachable = {}
    for start in graph:
        seen, pending = set(), list(graph[start])
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(graph[node])
        reachable[start] = seen
    components = {frozenset(n for n in reachable[k] if k in reachable[n]) for k in graph}
    loop = max(components, key=len)
    body = '\n'.join('\n'.join(blocks[k]) for k in loop)
    # Only running-max shuffles remain; O layout conversion and lane sums
    # belong after the loop. Both MMAs and the DMA schedule must survive.
    assert body.count('@llvm.amdgcn.ds.bpermute') == 4
    assert body.count('v_mmac_f32') == 256
    assert body.count('call void @llvm.amdgcn.s.barrier') == 8
    print('PASS steady loop: 4 shuffles, 256 MMA, 8 barriers', flush=True)
    outside = '\n'.join('\n'.join(lines) for k, lines in blocks.items() if k not in loop)
    # Four loop-exit sum shuffles, four tail max + four tail sum shuffles,
    # and 64 final-output exchanges. No native/public/native O round-trip.
    assert outside.count('@llvm.amdgcn.ds.bpermute') == 76
    print('PASS tail/output: 76 shuffles; 128 redundant O exchanges removed', flush=True)
    lines = outside.splitlines()
    mmas = [i for i, line in enumerate(lines) if 'v_mmac_f32' in line]
    assert len(mmas) == 256  # 128 QK + 128 PV in the peeled tile.
    # Two alpha exponents plus one four-element weight packet precede PV.
    # Counting the pass marker alone would miss eager row-sum dependencies
    # that force all 64 weight exponents ahead of the first PV instruction.
    assert sum('@llvm.amdgcn.exp2.f32' in line
               for line in lines[mmas[127]:mmas[128]]) == 6
    print('PASS tail softmax: first PV follows 4 weight exponents, not 64', flush=True)


if __name__ == '__main__':
    main()
