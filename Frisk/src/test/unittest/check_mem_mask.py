#!/usr/bin/env python3
"""Per-IO validity masks: verifier, copy lowering, dynamic limits and numerics."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from check_attention_tails import TailModel

ROOT = Path(__file__).resolve().parents[4]
TOOL = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'Frisk/build/src/test/ThreadTilingTest'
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
        %mask = frisk.mem_mask(%c0, %shift, %c1, %limit) : tensor<1x8xi1>
        %tile = frisk.alloc_buffer {{scope = "shared", alignment = 16}} -> memref<1x8xf16, 3>
        %view = frisk.buffer_view %k[0, %shift], ranges = [1, 8]
          : memref<1x5xf16, 1> -> memref<1x8xf16, 1>
        frisk.copy %view to %tile [affine_map<() -> (2)>]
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
    source = fixture()
    preserved = run(source, '--canonicalize', '--cse')
    assert preserved.count('frisk.mem_mask') == 1
    assert 'mask %' in preserved and 'other %' in preserved
    unused = 'module { func.func @unused(%i: index) { %m = frisk.mem_mask(%i, %i, %i, %i) : tensor<2x3xi1> return } }'
    assert 'frisk.mem_mask' not in run(unused, '--canonicalize')
    run(source.replace('tensor<1x8xi1>', 'tensor<8xi1>'), error='positive static rank-two')
    run(source.replace('tensor<1x8xi1>', 'tensor<1x7xi1>'), error='mask shape must match')
    run(source.replace(' other %other', ''), error='masked reads require')
    promoted = run(source, '--frisk-promote-gm-to-shm-async')
    assert 'frisk.copy' in promoted and 'frisk.async_copy_gm_to_shm' not in promoted
    lowered = run(promoted, '--convert-friskbase-to-thread', '--finalize-thread-tiling',
                  '--canonicalize', '--cse')
    assert 'frisk.mem_mask' not in lowered and 'frisk.masked_io' not in lowered
    assert 'arith.cmpi' in lowered and 'scf.if' in lowered
    again = run(lowered, '--finalize-thread-tiling', '--canonicalize', '--cse')
    # A second pass may simplify redundant fallback guards, but must not
    # instrument already lowered IO a second time.
    assert again.count('scf.if') <= lowered.count('scf.if')
    sample = run((ROOT / 'blockIR_noncausal.mlir').read_text(), '--canonicalize', '--cse')
    assert sample.count('frisk.mem_mask') == 3 and sample.count(' mask %') == 4
    print('PASS SSA mask verification, pure-mask DCE, copy consumers, lowering and sample', flush=True)

    for shift, limit in [(-1, 3), (0, 3), (1, 3), (0, -1), (0, 0), (1, 7)]:
        lowered = run(fixture(shift, limit), '--convert-friskbase-to-thread',
                      '--finalize-thread-tiling', '--canonicalize', '--cse',
                      '--lower-frisk-fragments', '--thread-ir-legalize', '--test-async-to-llvm')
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


if __name__ == '__main__':
    main()
