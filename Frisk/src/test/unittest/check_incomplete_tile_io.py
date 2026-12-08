#!/usr/bin/env python3
"""Reject full-tile IO only when SSA bounds prove a partial dynamic tile."""
from check_graph_attention_performance import BUILD, run, SPECIALIZE

TOOL = BUILD / 'test/ThreadTilingTest'


def fixture(axis=1):
    shape = '1x8' if axis else '8x1'
    origins = '%c0, %iv' if axis else '%iv, %c0'
    limits = '%c1, %length' if axis else '%length, %c1'
    offsets = '0, %iv' if axis else '%iv, 0'
    source_shape = '1x4096' if axis else '4096x1'
    return f'''module {{
      func.func @partial(%src: memref<{source_shape}xf16, 1>, %length: index,
                         %other_length: index) attributes {{thread_num = 256 : i32}} {{
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %zero = arith.constant 0.0 : f16
        %bound = affine.min affine_map<(d0) -> (d0)>(%length)
        %end = arith.maxsi %bound, %c0 : index
        %low = affine.apply affine_map<(d0) -> ((d0 floordiv 8) * 8)>(%end)
        affine.for %iv = affine_map<(d0) -> (d0)>(%low)
                     to affine_map<(d0) -> (d0)>(%end) step 8 {{
          %mask = frisk.mem_mask({origins}, {limits}) : tensor<{shape}xi1>
          %tile = frisk.alloc_buffer {{scope = "shared", alignment = 16}} -> memref<{shape}xf16, 3>
          %view = frisk.buffer_view %src[{offsets}], ranges = [{shape.replace('x', ', ')}]
            : memref<{source_shape}xf16, 1> -> memref<{shape}xf16, 1>
          frisk.copy %view to %tile [affine_map<() -> (2)>] mask %mask : tensor<{shape}xi1> other %zero
            : memref<{shape}xf16, 1>, memref<{shape}xf16, 3>
        }}
        return
      }}
    }}'''


def check(source, count):
    result, log = run(TOOL, source, SPECIALIZE)
    assert f'Incomplete tile IO: {count} full-copy alternatives proven unreachable' in log, log
    assert ' mask %' in result, 'logical mask must survive'
    assert 'other %' in result, 'padding value must survive'
    if count:
        assert 'frisk.incomplete_tile_io' in result
        assert 'frisk.tail_copy' in result
        assert run(TOOL, result, SPECIALIZE)[0] == result
        lowered, lower_log = run(TOOL, result, '--convert-friskbase-to-fragment', '--canonicalize')
        assert 'Incomplete tile IO: 1 planned alternatives folded' in lower_log, lower_log
        final = lowered[lowered.rindex('module {'):]
        assert 'frisk.incomplete_tile_io' not in final
        assert 'frisk.full_tile_io' not in final
    return result


def main():
    for axis in (0, 1):
        check(fixture(axis), 1)
    source = fixture()
    # Identity affine.min is emitted by dynamic tail peeling, but a causal
    # minimum may end the loop before an otherwise full physical KV tile.
    direct = source.replace('%length: index', '%unused_length: index').replace(
        '%bound = affine.min affine_map<(d0) -> (d0)>(%length)',
        '%length = gpu.block_id x {range = 4096 : index}').replace(
        'arith.maxsi %bound, %c0', 'arith.maxsi %length, %c0')
    check(direct, 1)
    causal = source.replace('affine_map<(d0) -> (d0)>(%length)',
        'affine_map<(d0, d1) -> (d0, d1)>(%length, %other_length)')
    check(causal, 0)
    negatives = [
        source.replace('%c1, %length)', '%c1, %other_length)'),
        source.replace('(d0 floordiv 8) * 8', '(d0 floordiv 16) * 16'),
        source.replace('(d0 floordiv 8) * 8', '(d0 floordiv 8) * 8 - 8'),
        source.replace('>(%low)', '>(%c0)'),
        source.replace('>(%end) step 8', '>(%other_length) step 8'),
        source.replace('%bound, %c0 : index', '%bound, %c1 : index'),
        source.replace('step 8', 'step 16'),
    ]
    for bad in negatives:
        assert bad != source
        check(bad, 0)
    # A forged marker cannot substitute for proof of the bounds.
    forged = negatives[3].replace('        }\n        return',
                                  '        } {frisk.peeled_tail}\n        return')
    assert forged != negatives[3]
    check(forged, 0)
    print('PASS row/column partial tiles, identity min, idempotence; reject causal '
          'min, unrelated bounds, wrong rounding/step/clamp and forged markers')


if __name__ == '__main__':
    main()
