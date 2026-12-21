#!/usr/bin/env python3
"""Check masked, contiguous 16-byte packets through shared planning and lowering."""
import subprocess

import numpy as np

from check_attention_llvm_numerics import LLVMWorkgroupModel
from check_mem_mask import TRANSLATE, run

PASSES = ('--weft-specialize-block-io', '--weft-promote-gm-to-shm-async',
          '--convert-weftbase-to-thread=pack-shared-operands=true',
          '--finalize-thread-tiling', '--pack-shared-memory')
SOURCE = '''func.func @prefix(%root: memref<128x?xf16, strided<[1,128]>, 1>
    {weft.base_alignment = 16 : i64}, %len: index) attributes {thread_num = 256 : i32} {
  %s = arith.constant 128 : index
  %d = arith.constant 32 : index
  %D = arith.constant 128 : index
  %zero = arith.constant 0.0 : f16
  %mask = weft.mem_mask(%d, %s, %D, %len) : tensor<32x128xi1>
  %dst = weft.alloc_buffer {scope = "shared", alignment = 16} -> memref<32x128xf16, 3>
  %src = weft.buffer_view %root[%d, %s], ranges = [32, 128]
    : memref<128x?xf16, strided<[1,128]>, 1> -> memref<32x128xf16, 1>
  weft.copy %src to %dst [affine_map<() -> (2)>] mask %mask : tensor<32x128xi1>
    other %zero : memref<32x128xf16, 1>, memref<32x128xf16, 3>
  return
}'''

MASK = '''func.func @mask() {
  %start = arith.constant 96 : index
  %keyStart = arith.constant 128 : index
  %limit = arith.constant 150 : index
  %offset = arith.constant 22 : index
  %zero = arith.constant 0.0 : f32
  %neg = arith.constant 0xFF800000 : f32
  %mask = weft.mask starts = [%start, %keyStart], sizes = [32, 32], type = f32 {
  ^bb0(%row: index, %key: index):
    %end = arith.addi %row, %offset : index
    %causal = arith.cmpi sgt, %key, %end : index
    %padding = arith.cmpi uge, %key, %limit : index
    %both = arith.ori %causal, %padding : i1
    %out = arith.select %both, %neg, %zero : f32
    weft.mask_yield %out : f32
  } : (index, index) -> memref<32x32xf32>
  return
}'''


def check_lds():
    # Observe the entire LDS buffer directly. Attention outputs alone cannot
    # detect a missing zero store if the score mask hides the unused keys.
    source = SOURCE.replace('128x?xf16', '128x256xf16')
    mlir = run(source, *PASSES, '--weft-lower-async-copy', '--canonicalize', '--cse',
               '--lower-weft-fragments', '--thread-ir-legalize', '--test-async-to-llvm')
    ir = subprocess.check_output([TRANSLATE, '--mlir-to-llvmir'], input=mlir, text=True)
    ir = subprocess.check_output([TRANSLATE.with_name('opt'), '-S', '-passes=default<O2>'],
                                 input=ir, text=True)
    data = (np.arange(256 * 128) % 1001 + 1).astype(np.float16).reshape(256, 128)
    for limit in (-1, 0, 127, 128, 129, 130, 181, 232, 255, 256, 288):
        model = LLVMWorkgroupModel(ir, data, data, data, buffers=[data], output_buffer=0,
                                   scalar_args=(limit,))
        model.run()
        expected = data[128:, 32:64].copy()
        expected[max(0, limit - 128):] = 0
        np.testing.assert_array_equal(model.mem[0].reshape(expected.shape), expected)
    print('PASS all LDS packets for empty, partial and full transposed copies')


def main():
    check_lds()
    for source in (SOURCE, SOURCE.replace('%root[%d, %s]', '%root[32, %s]')):
        planned = run(source, *PASSES)
        assert planned.count('weft.partial_shape') == 1, planned
        assert 'memref<32x?xf16' in planned and 'arith.minsi' in planned
        lowered = run(planned, '--weft-lower-async-copy')
        assert lowered.count('rocdl.global.load.async.lds') == 4, lowered
        stores = [line for line in lowered.splitlines() if 'vector.store' in line]
        assert len(stores) == 2 and all('vector<8xf16>' in line for line in stores)
        assert lowered.count('rocdl.wait.asyncmark 0') == lowered.count('gpu.barrier') == 2
        assert lowered.rindex('vector.store') < lowered.rindex('rocdl.wait.asyncmark 0')
        malformed = planned.replace('weft.partial_shape = array<i64: 32, 128>',
                                    'weft.partial_shape = array<i64: 16, 128>')
        assert malformed != planned
        run(malformed, error='complete contiguous packet axis')
    for source in (SOURCE.replace('0.0 : f16', '1.0 : f16'),
                   SOURCE.replace('0.0 : f16', '-0.0 : f16'),
                   SOURCE.replace('%d, %s, %D', '%d, %d, %D'),
                   SOURCE.replace('constant 32 :', 'constant 112 :'),
                   SOURCE.replace('constant 32 :', 'constant 128 :'),
                   SOURCE.replace('128x?xf16', '48x?xf16'),
                   SOURCE.replace('{weft.base_alignment = 16 : i64}', '')):
        assert 'weft.partial_shape' not in run(source, *PASSES), source
    print('PASS transposed K, clipped subview, packet fill, logical and physical bounds, alignment')

    # The logical D axis has a symbolic number of complete 32-wide tiles.
    # Use a fixed physical slice so only the mask proof varies here.
    loop = SOURCE.replace('%len: index', '%len: index, %tiles: index')
    loop = loop.replace('%d = arith.constant 32', '%bd = arith.constant 32')
    loop = loop.replace('%D = arith.constant 128 : index',
                        '%D = arith.muli %tiles, %bd : index\n  affine.for %d = 0 to %D step 32 {')
    loop = loop.replace('%root[%d, %s]', '%root[0, %s]').replace('  return', '  }\n  return')
    assert 'weft.partial_shape' in run(loop, *PASSES)
    for invalid in (loop.replace(' = 0 to %D', ' = 1 to %D'),
                    loop.replace('constant 32 :', 'constant 31 :')):
        assert 'weft.partial_shape' not in run(invalid, *PASSES)
    print('PASS divisible symbolic limit, misaligned start and indivisible limit')

    # The final key block is partial. For valid queries end <= 149 makes
    # padding redundant. One extra row or a negative key invalidates the proof.
    for source in (MASK, MASK.replace('%causal, %padding', '%padding, %causal'),
                   MASK.replace('constant 128 :', 'constant 0 :')):
        simplified = run(source, PASSES[0])
        assert 'arith.cmpi sgt' in simplified and 'arith.cmpi uge' not in simplified
        assert 'arith.ori' not in simplified
    for source in (MASK.replace('constant 96 :', 'constant 97 :'),
                   MASK.replace('constant 128 :', 'constant -1 :'),
                   MASK.replace('constant 96 :', 'constant 9223372036854775800 :')):
        assert 'arith.ori' in run(source, PASSES[0])
    print('PASS score padding implication, signed/unsigned guards and overflow')


if __name__ == '__main__':
    main()
