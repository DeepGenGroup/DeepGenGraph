#!/usr/bin/env python3
"""Per-IO validity masks: verifier, copy lowering, dynamic limits and numerics."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from check_attention_tails import TailModel

ROOT = Path(__file__).resolve().parents[4]
TOOL = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'Weft/build/src/test/ThreadTilingTest'
TRANSLATE = Path('/data2/xsl/install/bin/mlir-translate')


def run(source, *passes, error=None):
    with tempfile.TemporaryDirectory(prefix='mem-mask-') as tmp:
        output = Path(tmp) / 'out.mlir'
        proc = subprocess.run([str(TOOL), '--verify-each', *passes, '-o', str(output)],
                              input=source, text=True, capture_output=True, timeout=120)
        if error:
            assert proc.returncode != 0 and error in proc.stderr, proc.stderr
            return proc.stderr
        assert proc.returncode == 0, proc.stderr
        return output.read_text()


def fixture(shift=0, limit=3):
    return f'''module {{
      func.func @Attn_p2(%q: memref<1x16xf16, 1>, %k: memref<1x5xf16, 1>,
          %v: memref<1x16xf16, 1>, %o: memref<1x16xf16, 1>)
          attributes {{thread_num = 64 : i32}} {{
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %c8 = arith.constant 8 : index
        %shift = arith.constant {shift} : index
        %base_limit = arith.constant {limit} : index
        %block = gpu.block_id x {{range = 2 : index}}
        %limit = arith.addi %base_limit, %block : index
        %other = arith.constant -7.0 : f16
        %mask = weft.mem_mask(%c0, %shift, %c1, %limit) : tensor<1x8xi1>
        %tile = weft.alloc_buffer {{scope = "shared", alignment = 16}} -> memref<1x8xf16, 3>
        %view = weft.buffer_view %k[0, %shift], ranges = [1, 8]
          : memref<1x5xf16, 1> -> memref<1x8xf16, 1>
        weft.copy %view to %tile [affine_map<() -> (2)>]
          mask %mask : tensor<1x8xi1> other %other
          : memref<1x8xf16, 1>, memref<1x8xf16, 3>
        %tid = gpu.thread_id x {{range = 64 : index}}
        %leader = arith.cmpi eq, %tid, %c0 : index
        scf.if %leader {{
          %packet = vector.load %tile[%c0, %c0] : memref<1x8xf16, 3>, vector<8xf16>
          vector.store %packet, %o[%c0, %c0] : memref<1x16xf16, 1>, vector<8xf16>
          // Same allocation, different access: the mask must not affect this read.
          %raw = memref.load %k[%c0, %c4] : memref<1x5xf16, 1>
          memref.store %raw, %o[%c0, %c8] : memref<1x16xf16, 1>
        }}
        return
      }}
    }}'''


def main():
    check_aligned_packets()
    source = fixture()
    preserved = run(source, '--canonicalize', '--cse')
    assert preserved.count('weft.mem_mask') == 1
    assert 'mask %' in preserved and 'other %' in preserved
    unused = 'module { func.func @unused(%i: index) { %m = weft.mem_mask(%i, %i, %i, %i) : tensor<2x3xi1> return } }'
    assert 'weft.mem_mask' not in run(unused, '--canonicalize')
    run(source.replace('tensor<1x8xi1>', 'tensor<8xi1>'), error='positive static rank-two')
    run(source.replace('tensor<1x8xi1>', 'tensor<1x7xi1>'), error='mask shape must match')
    run(source.replace(' other %other', ''), error='masked reads require')
    promoted = run(source, '--weft-promote-gm-to-shm-async')
    assert 'weft.copy' in promoted and 'weft.async_copy_gm_to_shm' not in promoted
    lowered = run(promoted, '--convert-weftbase-to-thread', '--finalize-thread-tiling',
                  '--canonicalize', '--cse')
    assert 'weft.mem_mask' not in lowered and 'weft.masked_io' not in lowered
    assert 'arith.cmpi' in lowered and 'scf.if' in lowered
    again = run(lowered, '--finalize-thread-tiling', '--canonicalize', '--cse')
    # A second pass may simplify redundant fallback guards, but must not
    # instrument already lowered IO a second time.
    assert again.count('scf.if') <= lowered.count('scf.if')
    sample = run((ROOT / 'blockIR_noncausal.mlir').read_text().replace('frisk.', 'weft.'),
                 '--canonicalize', '--cse')
    assert sample.count('weft.mem_mask') == 3 and sample.count(' mask %') == 4
    print('PASS SSA mask verification, pure-mask DCE, copy consumers, lowering and sample', flush=True)

    for shift, limit in [(-1, 3), (0, 3), (1, 3), (0, -1), (0, 0), (1, 7)]:
        lowered = run(fixture(shift, limit), '--convert-weftbase-to-thread',
                      '--finalize-thread-tiling', '--canonicalize', '--cse',
                      '--lower-weft-fragments', '--thread-ir-legalize', '--test-async-to-llvm')
        proc = subprocess.run([str(TRANSLATE), '--mlir-to-llvmir'], input=lowered,
                              text=True, capture_output=True, timeout=30)
        assert proc.returncode == 0, proc.stderr
        zeros = np.zeros((1, 16), dtype=np.float16)
        for block in (0, 1):
            model = TailModel(proc.stdout, zeros,
                (np.arange(5, dtype=np.float16) + 10)[None, :], zeros, threads=64, block=block)
            expected = np.full(16, np.nan, dtype=np.float16)
            expected[:8] = -7
            for lane in range(8):
                index = shift + lane
                if 0 <= index < min(limit + block, 5):
                    expected[lane] = index + 10
            expected[8] = 14  # Unmasked access to the same buffer remains independent.
            np.testing.assert_array_equal(model.run(), expected)
        print(f'PASS masked read LLVM numerics: shift={shift}, dynamic limit={limit}+block, other=-7', flush=True)


def check_aligned_packets():
    # A mask may invalidate a whole aligned packet inside a larger allocation.
    # Preserve its nonzero `other`, and keep a scalar path for a partial limit.
    for extra in (0, 1):
        source = f'''module {{
          func.func @Attn_p2(%q: memref<1x64xf16, 1>, %k: memref<1x16xf16, 1>,
              %v: memref<1x64xf16, 1>, %o: memref<1x64xf16, 1>)
              attributes {{thread_num = 64 : i32}} {{
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %c4 = arith.constant 4 : index
            %c8 = arith.constant 8 : index
            %extra = arith.constant {extra} : index
            %other = arith.constant -7.0 : f16
            %block = gpu.block_id x {{range = 3 : index}}
            %aligned = arith.muli %block, %c8 : index
            %limit = arith.addi %aligned, %extra : index
            %mask = weft.mem_mask(%c0, %c0, %c1, %limit) : tensor<1x16xi1>
            %tid = gpu.thread_id x
            %active = arith.cmpi ult, %tid, %c4 : index
            %offset = arith.muli %tid, %c4 : index
            %scratch = memref.alloca() : memref<4xf16>
            scf.if %active {{
              weft.masked_io(%k, %mask, %c0, %c0 other %other)
                  : (memref<1x16xf16, 1>, tensor<1x16xi1>, index, index, f16) -> () {{
                %packet = vector.load %k[%c0, %offset] : memref<1x16xf16, 1>, vector<4xf16>
                vector.store %packet, %scratch[%c0] : memref<4xf16>, vector<4xf16>
              }}
              %saved = vector.load %scratch[%c0] : memref<4xf16>, vector<4xf16>
              vector.store %saved, %o[%c0, %offset] : memref<1x64xf16, 1>, vector<4xf16>
            }}
            return
          }}
        }}'''
        lowered = run(source, '--finalize-thread-tiling', '--canonicalize', '--cse',
                      '--finalize-thread-tiling', '--canonicalize', '--test-async-to-llvm')
        proc = subprocess.run([str(TRANSLATE), '--mlir-to-llvmir'], input=lowered,
                              text=True, capture_output=True, timeout=30)
        assert proc.returncode == 0, proc.stderr
        text = '@shm_0 = addrspace(3) global [128 x i8] undef\n' + proc.stdout
        assert ('load half' in text) == bool(extra), 'wrong partial-packet fallback'
        zeros = np.zeros((1, 64), dtype=np.float16)
        for block in (0, 1, 2):
            model = TailModel(text, zeros, (np.arange(16, dtype=np.float16) + 10)[None, :],
                              zeros, threads=64, block=block)
            expected = np.full(64, np.nan, dtype=np.float16)
            expected[:16] = -7
            valid = min(16, block * 8 + extra)
            expected[:valid] = np.arange(valid) + 10
            np.testing.assert_array_equal(model.run(), expected)
        print(f'PASS packet mask: limit=8*block+{extra}, other=-7', flush=True)


if __name__ == '__main__':
    main()
