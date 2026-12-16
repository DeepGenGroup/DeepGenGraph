#!/usr/bin/env python3
"""Execute lowered dispatch arithmetic on the host, including short groups."""
import argparse
import ctypes
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tool', type=Path, default=ROOT / 'Weft/build/src/test/ThreadTilingTest')
    parser.add_argument('--llvm-bin', type=Path, default=Path('/data2/xsl/install/bin'))
    args = parser.parse_args()

    def run(command, source):
        return subprocess.run([str(x) for x in command], input=source,
                              text=True, capture_output=True, check=True).stdout

    checked = 0
    with tempfile.TemporaryDirectory(prefix='dynamic-workgroups-') as directory:
        directory = Path(directory)
        for group in (1, 2, 3, 4, 8, 16):
            for reverse in (False, True):
                for q_axis, h_axis in (('x', 'y'), ('y', 'x')):
                    flatten = group == 16
                    if flatten and q_axis != 'x':
                        continue
                    batches = 8 if flatten else 1
                    heads = 32 * batches
                    source = f'''module {{
                      func.func @mapping(%ql: index, %kl: index) -> index
                        attributes {{weft.seq_len_args = array<i64: 0, 1, 1, 0>,
                                    weft.query_tile = 128 : i64}} {{
                        %q = gpu.block_id {q_axis}
                        %h = gpu.block_id {h_axis} {{range = 32 : index}}
                        %z = gpu.block_id z {{range = {batches} : index}}
                        %stride = arith.constant 32 : index
                        %base = arith.muli %z, %stride : index
                        %bh = arith.addi %base, %h : index
                        %c = arith.constant {heads} : index
                        %v = arith.muli %q, %c : index
                        %encoded = arith.addi %v, %bh : index
                        return %encoded : index
                      }}
                    }}'''
                    option = (f'--weft-reorder-workgroups=group-size={group} '
                              f'reverse={str(reverse).lower()} query-axis={q_axis} head-axis={h_axis} '
                              f'flatten-batch={str(flatten).lower()}')
                    lowered = run([args.tool, option, '--verify-each'], source)
                    assert run([args.tool, option, '--verify-each'], lowered) == lowered
                    # These are attention-export metadata, not needed by the
                    # standalone scalar helper's two-index ABI.
                    lowered = re.sub(r'weft.seq_len_args = array<i64: [^>]+>,?\s*', '', lowered)
                    lowered = re.sub(r'weft.query_tile = 128 : i64,?\s*', '', lowered)
                    llvm_dialect = run([args.tool, '--test-async-to-llvm'], lowered)
                    llvm = run([args.llvm_bin / 'mlir-translate', '--mlir-to-llvmir'], llvm_dialect)
                    if group <= 4:
                        assert not re.search(r'\b(?:udiv|urem) i64 %[^,]+, %', llvm), llvm
                    # Substitute only the physical GPU IDs; execute every
                    # generated arithmetic instruction unchanged on the CPU.
                    llvm = llvm.replace('define i64 @mapping(i64 %0, i64 %1)',
                                        'define i64 @mapping(i64 %0, i64 %1, i32 %px, i32 %py, i32 %pz)')
                    for axis in 'xyz':
                        llvm = llvm.replace(f'call i32 @llvm.amdgcn.workgroup.id.{axis}()',
                                            f'add i32 %p{axis}, 0')
                    name = f'{group}-{reverse}-{q_axis}'
                    obj, library = directory / (name + '.o'), directory / (name + '.so')
                    run([args.llvm_bin / 'llc', '-mtriple=x86_64-unknown-linux-gnu',
                         '-filetype=obj', '-relocation-model=pic', '-o', obj], llvm)
                    subprocess.run(['cc', '-shared', str(obj), '-o', str(library)], check=True)
                    fn = ctypes.CDLL(str(library)).mapping
                    fn.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
                    fn.restype = ctypes.c_uint64
                    for length in (1, 127, 128, 129, 255, 256, 257, 384, 385, 2048, 2049, 4096, 4100):
                        queries = (length + 127) // 128
                        seen = set()
                        for physical_q in range(queries):
                            for physical_h in range(heads):
                                x, y = ((physical_q, physical_h) if q_axis == 'x'
                                        else (physical_h, physical_q))
                                linear = x + y * (queries if q_axis == 'x' else 32)
                                start = linear // (group * heads) * group
                                width = min(group, queries - start)
                                within = linear % (group * heads)
                                q, h = start + within % width, within // width
                                if reverse:
                                    q = queries - 1 - q
                                z, y = divmod(y, 32) if flatten else (0, y)
                                actual = fn(length, length, x, y, z)
                                assert actual == q * heads + h, (group, reverse, length, x, y, actual, q, h)
                                seen.add(actual)
                                checked += 1
                        assert seen == set(range(queries * heads))
    print(f'PASS {checked} compiled workgroup mappings: groups 1/2/3/4/8 and B8 group16, both axis orders, reverse, tails and idempotence')


if __name__ == '__main__':
    main()
