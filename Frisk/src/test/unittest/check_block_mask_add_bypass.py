#!/usr/bin/env python3
"""Block mask bypass legality, layout bridges, serialization and fallbacks."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from check_early_mask_add_bypass import RAW_SOURCE, SOURCE, CONSUMER, uniform_branches

TOOL = Path(sys.argv[1]).resolve()
PASS = '--frisk-block-mask-add-bypass'


def main():
    with tempfile.TemporaryDirectory(prefix='block-mask-bypass-') as tmp:
        tmp = Path(tmp)

        def run(source, *passes, ok=True):
            inp, out = tmp / 'input.mlir', tmp / 'output.mlir'
            inp.write_text(source)
            p = subprocess.run([str(TOOL), str(inp), '--verify-each', *passes,
                                '-o', str(out)], capture_output=True, text=True, timeout=120)
            assert (p.returncode == 0) == ok, p.stderr[-10000:]
            return (out.read_text() if ok else ''), p.stderr

        shared = RAW_SOURCE.replace(
            '%16 = frisk.add %qk, %maskTIle : memref<64x32xf32>, memref<64x32xf32> -> memref<64x32xf32>',
            '%16 = frisk.add %qk, %maskTIle : memref<64x32xf32>, memref<64x32xf32> -> memref<64x32xf32, 3>')
        shared = shared.replace('%qkme = frisk.exp2 %16 : memref<64x32xf32>',
                                '%qkme = frisk.exp2 %16 : memref<64x32xf32, 3>')
        local_constants = RAW_SOURCE.replace('scf.yield %cst_0 : f32',
            '%masked_const = arith.constant 0xFF800000 : f32\n          scf.yield %masked_const : f32')
        local_constants = local_constants.replace('scf.yield %cst : f32',
            '%clear_const = arith.constant 0.0 : f32\n          scf.yield %clear_const : f32')
        for name, source in [('select', SOURCE), ('scalar-if', RAW_SOURCE),
                             ('local-constants', local_constants),
                             ('lhs', SOURCE.replace(CONSUMER, '%16 = frisk.add %maskTIle, %qk')),
                             ('shared', shared)]:
            block, log = run(source, PASS)
            assert 'MaskAddBypassBlock: Attn_p2: 1 groups, 2048 additions' in log
            branches = list(uniform_branches(block))
            assert len(branches) == 1
            clear, masked, attrs = branches[0]
            assert 'frisk.add' not in clear and 'frisk.gemm' not in clear
            assert 'frisk.mask' in masked and 'frisk.add' in masked
            assert 'frisk.mask_clear_tile_excluded' in masked
            assert 'frisk.block_tile_if' in attrs
            assert run(block, PASS)[0] == run(block)[0], 'not idempotent'
            for typed in (True, False):
                options = 'uniform-masks=true fuse-mask-add=true'
                if name in ('scalar-if', 'local-constants'):
                    options += ' causal-mask=i32'
                converted, _ = run(block, '--convert-friskbase-to-' +
                    ('fragment' if typed else 'thread') + '=' + options)
                outer = [line for line in converted.splitlines() if 'scf.if' in line and '->' in line]
                assert any('vector<' in line for line in outer), outer
                assert not any('memref<' in line for line in outer), outer
                if typed:
                    assert 'uniform = false' in converted
                    converted, _ = run(converted,
                        '--frisk-fragment-scheduling=heuristic-scheduling=false simplify-loop-control=false',
                        '--convert-fragment-to-thread')
                lowered, _ = run(converted, '--finalize-thread-tiling', '--lower-frisk-fragments',
                    '--ir-deep-optimize', '--canonicalize', '--cse', '--frisk-bypass-mask-adds')
                branches = list(uniform_branches(lowered))
                assert len(branches) == 1, len(branches)
                assert 'arith.addf' not in branches[0][0]
                assert 'arith.addf' in branches[0][1]
                assert 'frisk.to_thread_tile' not in lowered and 'frisk.from_thread_tile' not in lowered
            print('PASS block and thread bridges:', name, flush=True)

        rejected = [
            ('negative-zero', SOURCE.replace('0.000000e+00 : f32', '-0.000000e+00 : f32')),
            ('nonzero', SOURCE.replace('0.000000e+00 : f32', '1.000000e+00 : f32')),
            ('signed', SOURCE.replace('cmpi ule', 'cmpi sle')),
            ('negative-diagonal', SOURCE.replace('%c1 = arith.constant 1 : index',
                                                 '%c1 = arith.constant -1 : index')),
            ('barrier', SOURCE.replace(CONSUMER, 'gpu.barrier\n      ' + CONSUMER)),
            ('nonuniform', SOURCE.replace('starts = [%0, %loopK]', 'starts = [%thread_id_x, %loopK]')),
            ('multi-use', SOURCE.replace(CONSUMER,
                '%extra = frisk.add %qk, %maskTIle : memref<64x32xf32>, memref<64x32xf32> -> memref<64x32xf32>\n' + CONSUMER)),
            ('physical-score', SOURCE.replace('%maskTIle = frisk.mask',
                '%stored = frisk.alloc_buffer {scope = "local", alignment = 16} -> memref<64x32xf32>\n'
                'frisk.copy %qk to %stored [affine_map<() -> (2)>] : memref<64x32xf32>, memref<64x32xf32>\n'
                '%maskTIle = frisk.mask').replace(CONSUMER, '%16 = frisk.add %stored, %maskTIle')),
        ]
        for attr in ('strictfp', 'llvm.strictfp', 'optnone', 'llvm.optnone',
                     'optimize_none', 'llvm.optimize_none',
                     'passthrough = ["strictfp"]',
                     'passthrough = [["denormal-fp-math", "preserve-sign"]]'):
            rejected.append((attr, SOURCE.replace('attributes {thread_num',
                                                   'attributes {' + attr + ', thread_num')))
        for name, source in rejected:
            assert run(source, PASS)[0] == run(source)[0], name
            print('PASS rejection:', name, flush=True)
        assert run(SOURCE, PASS + '=mode=off')[0] == run(SOURCE)[0]
        # A rectangular causal mask may bypass addition only when both the
        # triangle and the runtime KV padding predicate are clear.
        # Keep the fixture independent of generated/user-edited root artifacts.
        dynamic = SOURCE.replace('%O: memref<1x32x4096x128xf16, 1>)',
            '%O: memref<1x32x4096x128xf16, 1>, %kvLen: index)')
        dynamic = dynamic.replace('%25 = arith.select %24,',
            '%padding = arith.cmpi uge, %arg8, %kvLen : index\n'
            '%both = arith.ori %24, %padding : i1\n%25 = arith.select %both,')
        padded, log = run(dynamic, PASS)
        assert '1 groups, 2048 additions' in log
        assert 'arith.cmpi ult' in padded and 'arith.cmpi uge' in padded
        assert len(list(uniform_branches(padded))) == 1
        varying = dynamic.replace('uge, %arg8, %kvLen', 'uge, %arg8, %thread_id_x')
        assert varying != dynamic
        assert run(varying, PASS)[0] == run(varying)[0]
        print('PASS dynamic KV padding guard and nonuniform rejection', flush=True)
        for mode in ('legal', 'invalid'):
            _, log = run(SOURCE, PASS + '=mode=' + mode, ok=False)
            assert 'mask-add-bypass must be off or approx' in log

        # Informational workgroup-uniform attributes cannot authorize a
        # lane-varying branch in serialized block IR.
        block, _ = run(SOURCE, PASS)
        forged, count = re.subn(r'(%\w+ = scf.if) %\w+ -> \(memref<64x32xf32>\)',
            r'%lane = arith.cmpi eq, %thread_id_x, %c1 : index\n      \1 %lane -> (memref<64x32xf32>)', block)
        assert count == 1
        run(forged, '--convert-friskbase-to-fragment', ok=False)

        for row, col, clear in [(64, 32, True), (64, 33, True), (64, 34, False),
                                (64, 128, False), (0, 0, False), (-1, 0, False),
                                (0, -1, False), (-64, 0, False)]:
            source = SOURCE.replace('%maskTIle = frisk.mask',
                f'%row = arith.constant {row} : index\n%col = arith.constant {col} : index\n'
                '%maskTIle = frisk.mask').replace('starts = [%0, %loopK]', 'starts = [%row, %col]')
            result, _ = run(source, PASS, '--canonicalize')
            assert ('frisk.mask starts' not in result) == clear, (row, col)
        print('PASS tile boundaries and unsigned wraparound', flush=True)


if __name__ == '__main__':
    main()
