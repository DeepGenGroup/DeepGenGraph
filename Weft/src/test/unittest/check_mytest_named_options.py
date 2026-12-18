#!/usr/bin/env python3
"""Check named/legacy CLI validation without running the lowering pipeline.

Usage: check_mytest_named_options.py /path/to/MyTest
A deliberately missing input distinguishes successful option parsing from errors.
Full IR equivalence should additionally be checked on an attention fixture.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    binary = str(Path(sys.argv[1]).resolve())
    env = dict(os.environ, WEFT_GM_TO_SHM_MODE='async')
    with tempfile.TemporaryDirectory(prefix='mytest-cli-') as directory:
        missing = str(Path(directory) / 'missing.mlir')

        def check(args, expected, code=1):
            result = subprocess.run([binary, *args], cwd=directory, env=env,
                                    capture_output=True, text=True, timeout=30)
            assert result.returncode == code, (args, result.returncode, result.stderr)
            assert expected in result.stderr, (args, result.stderr)

        parsed = 'Failed to parse input MLIR file: ' + missing
        check(['--help'], '--block-warps=VALUE', code=0)
        check(['--help'], '--pipeline-optimize=true|false|1|0 (default true)', code=0)
        # Legacy tuning overrides stay available without being required by presets.
        check([missing, '--workgroup-query-axis=x', '--workgroup-head-axis=y'], parsed)
        check([missing, '--pv-interleave=4', '--local-reduce-tree=3', '--lazy-softmax-base=8'], parsed)
        check([missing, '--pv-interleave=0', '--local-reduce-tree=0', '--lazy-softmax-base=off'], parsed)
        for key in ('uniform-masks', 'defer-lane-max'):
            for value in ('0', '1'):
                check([missing, f'--{key}={value}'], parsed)
            check([missing, f'--{key}=2'], 'must be 0 or 1')
        for option in ('pv-interleave=3', 'local-reduce-tree=2', 'lazy-softmax-base=16'):
            check([missing, '--' + option], 'use --' + option.split('=')[0] + '=')
        groups = ['global-prefetch', 'fragment-retention', 'lds-prefetch',
                  'address-hoist', 'acc-init-mov64', 'pv-pack-interleave',
                  'causal-mask', 'relative-mask-immediates']
        check([missing, *(f'--ablate={group}' for group in groups)], parsed)
        for mode in ('auto', 'off', 'i32', 'finite'):
            check([missing, f'--causal-mask={mode}'], parsed)
        for value in ('0', '1'):
            check([missing, f'--relative-mask-immediates={value}'], parsed)
        check([missing, '--causal-mask=invalid'], 'use --causal-mask=')
        check([missing, '--relative-mask-immediates=2'], 'must be 0 or 1')
        check([missing, '--ablate=lds-prefetch', '--ablate=lds-prefetch'], 'duplicate option')
        check([missing, '--ablate=unknown'], 'unknown ablation group')
        for value in ('true', 'false', '1', '0'):
            check([missing, f'--pipeline-optimize={value}'], parsed)
        for name in ('simplify-bounded-affine', 'elide-backedge-barrier',
                     'v-double-buffer', 'cross-bn-k0', 'selective-address-hoist',
                     'qk-init-mov64', 'interleave-pv-packs'):
            for value in ('0', '1'):
                flag = f'--{name}={value}'
                check([missing, flag], f'unknown option: {flag}')
        check([], 'usage:')
        check(['--threads=256'], 'expected input.mlir or --input=PATH')
        check([missing], parsed)
        check([f'--input={missing}'], parsed)
        check([missing, 'out.ll', '--threads=256'], parsed)
        check([missing, '0', 'out.ll', '--threads=256', '--block-warps=4,1'], parsed)
        pairs = [
            ('input', missing), ('pipeline', '0'), ('output', 'out.ll'),
            ('reorder', '1'), ('pack-shared', '1'), ('wmma-layout', '3.3'),
            ('math', 'approx'), ('threads', '256'), ('block-warps', '4,1'),
            ('register-lifetimes', '1'), ('uniform-masks', '0'),
            ('prefetch-packets', '1'), ('fuse-mask-add', '0'),
            ('lds-reuse-words', '0'), ('dma-pack', 'useKPack'),
            ('dma-export', 'asm128'), ('qk-tile', '128'), ('vo-tile', '128')]
        check([value for _, value in pairs], parsed)
        named = [f'--{name}={value}' for name, value in pairs]
        check(named + ['--llvm-opt=0'], parsed)
        for mode in ('both', 'early', 'late', 'none'):
            check(named + [f'--llvm-cleanup={mode}'], parsed)
        check(list(reversed(named)), parsed)
        check([f'--input={missing}', '--wmma-layout=b-permute'], parsed)
        # Sparse options preserve defaults, including the implicit 128 threads.
        check([f'--input={missing}', '--block-warps=2,1'], parsed)
        check([f'--input={missing}', '--block-warps=4,1'], 'block-warps must be')
        for args, expected in [
            (['--threads'], 'use --threads=VALUE'),
            (['--threads='], 'use --threads=VALUE'),
            (['--threads=256', '--threads=128'], 'duplicate option --threads'),
            (['--pipeline=2'], 'pipeline must be 0 or 1'),
            (['--pipeline-optimize=2'], 'use --pipeline-optimize='),
            (['--pipeline-optimize'], 'use --pipeline-optimize='),
            (['--threads=65'], 'threads must be a multiple of 64'),
            (['--qk-tile=-1'], 'QK/VO tile must be nonnegative'),
            (['--vo-tile=abc'], 'QK/VO tile must be nonnegative'),
            (['--prefetch-packets=2'], 'prefetch-packets must be 0 or 1'),
            (['--math=strict', '--local-reduce=approx'], 'requires math=approx'),
            (['--llvm-cleanup=invalid'], 'use --llvm-cleanup=both|early|late|none'),
            (['--typo=1'], 'unknown option: --typo=1'),
            (['--input=another.mlir'], '--input also supplied positionally'),
            (['0', '--pipeline=0'], '--pipeline also supplied positionally'),
            (['out.ll', '--output=another.ll'], '--output also supplied positionally'),
        ]:
            check([missing, *args], expected)
    print('PASS: named options, legacy positions, shorthand, defaults and diagnostics')


if __name__ == '__main__':
    main()
