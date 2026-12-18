#!/usr/bin/env python3
"""Execute lowered dispatch arithmetic on the host, including short groups."""
import argparse
import ctypes
from itertools import product
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[4]


def check_dsl_axes(tool, run):
    option = '--weft-reorder-workgroups=group-size=4 reverse=true'

    def reorder(source, extra=''):
        return run([tool, option + extra, '--verify-each'], source)

    for q, h in (('x', 'y'), ('y', 'x')):
        grid = ['"ceildiv(rows, 128)"', '"32"', '"32"']
        if q == 'y':
            grid[0], grid[1] = grid[1], grid[0]
        # Batch and head have equal extents, so matching sizes alone is ambiguous.
        source = f'''module {{
          func.func @kernel(%input: memref<32x32x?x64xf16> {{weft.shared_role = "q"}},
                            %length: index) attributes {{
            weftgraph.grid = [{", ".join(grid)}],
            weftgraph.dim_args = {{rows = 1 : i64}},
            weft.seq_len_args = array<i64: 1, 1, 1, 1>,
            weft.query_tile = 128 : i64
          }} {{
            %q = gpu.block_id {q}
            %h = gpu.block_id {h} {{range = 32 : index}}
            %b = gpu.block_id z {{range = 32 : index}}
            %tile = arith.constant 128 : index
            %row = arith.muli %q, %tile : index
            %zero = arith.constant 0 : index
            %v = weft.buffer_view %input[%b, %h, %row, %zero], ranges = [128, 64]
              : memref<32x32x?x64xf16> -> memref<128x64xf16>
            return
          }}
        }}'''
        explicit = f' query-axis={q} head-axis={h}'
        inferred = reorder(source)
        assert 'weft.workgroup_order' in inferred
        assert inferred == reorder(source, explicit) == reorder(inferred)
        assert inferred == reorder(source, f' head-axis={h}')
        assert inferred == reorder(source, ' query-axis=auto head-axis=auto')
        head_z = source.replace('%input[%b, %h,', '%input[%h, %b,')
        assert reorder(head_z) == reorder(head_z, f' query-axis={q} head-axis=z')
        if q == 'x':
            flatten = ' flatten-batch=true'
            assert reorder(source, flatten) == reorder(source, explicit + flatten)
        else:
            legacy = re.sub(r'weftgraph.grid = .*\n', '', source)
            assert reorder(legacy) == reorder(legacy, explicit)

        static = (source.replace('32x32x?x', '32x32x4096x')
                  .replace('ceildiv(rows, 128)', '32')
                  .replace(f'gpu.block_id {q}', f'gpu.block_id {q} {{range = 32 : index}}'))
        assert reorder(static) == reorder(static, explicit)
        # No evidence, incompatible grid, or conflicting Q views must leave
        # the physical IDs untouched. Explicit settings remain usable.
        unknown = source.replace('weft.shared_role = "q"', 'weft.shared_role = "k"')
        assert 'weft.workgroup_order' in reorder(unknown, explicit)
        conflict = source.replace('return', '''%w = weft.buffer_view %input[%h, %b, %row, %zero], ranges = [128, 64]
              : memref<32x32x?x64xf16> -> memref<128x64xf16>
            return''')
        wrong_extent = source.replace('range = 32', 'range = 16')
        wrong_tile = source.replace('ceildiv(rows, 128)', 'ceildiv(rows, 64)')
        wrong_binding = source.replace('rows = 1 : i64', 'rows = 0 : i64')
        for unsupported in (unknown, conflict, wrong_extent, wrong_tile, wrong_binding):
            assert 'weft.workgroup_order' not in reorder(unsupported)
        invalid = subprocess.run([tool, option + ' query-axis=x head-axis=x'],
                                 input=source, text=True, capture_output=True)
        assert invalid.returncode and 'requires distinct' in invalid.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tool', type=Path, default=ROOT / 'Weft/build/src/test/ThreadTilingTest')
    parser.add_argument('--llvm-bin', type=Path, default=Path('/data2/xsl/install/bin'))
    args = parser.parse_args()

    def run(command, source):
        return subprocess.run([str(x) for x in command], input=source,
                              text=True, capture_output=True, check=True).stdout

    check_dsl_axes(args.tool, run)
    checked = 0
    with tempfile.TemporaryDirectory(prefix='dynamic-workgroups-') as directory:
        directory = Path(directory)
        for group in (1, 2, 3, 4, 8, 16):
            for reverse in (False, True):
                flatten = group == 16
                cases = [('x', 'y', 8), ('x', 'y', None)] if flatten else [
                    ('x', 'y', 1), ('y', 'x', 1)]
                for q_axis, h_axis, static_batch in cases:
                    z_range = f' {{range = {static_batch} : index}}' if static_batch else ''
                    grid = '''weftgraph.grid = ["ceildiv(rows, 128)", "32", "batch"],
                              weftgraph.dim_args = {rows = 0 : i64, batch = 1 : i64},''' if not static_batch else ''
                    source = f'''module {{
                      func.func @mapping(%ql: index, %batch: index) -> index
                        attributes {{weft.seq_len_args = array<i64: 0, 1, 1, 0>,
                                    {grid}
                                    weft.query_tile = 128 : i64}} {{
                        %q = gpu.block_id {q_axis}
                        %h = gpu.block_id {h_axis} {{range = 32 : index}}
                        %z = gpu.block_id z{z_range}
                        %stride = arith.constant 32 : index
                        %base = arith.muli %z, %stride : index
                        %bh = arith.addi %base, %h : index
                        %c = arith.muli %batch, %stride : index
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
                    name = f'{group}-{reverse}-{q_axis}-{static_batch}'
                    obj, library = directory / (name + '.o'), directory / (name + '.so')
                    run([args.llvm_bin / 'llc', '-mtriple=x86_64-unknown-linux-gnu',
                         '-filetype=obj', '-relocation-model=pic', '-o', obj], llvm)
                    subprocess.run(['cc', '-shared', str(obj), '-o', str(library)], check=True)
                    fn = ctypes.CDLL(str(library)).mapping
                    fn.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
                    fn.restype = ctypes.c_uint64
                    lengths = (1, 127, 128, 129, 255, 256, 257, 384, 385, 2048, 2049, 4096, 4100)
                    for length, batches in product(lengths, (static_batch,) if static_batch else (1, 3, 8)):
                        heads = 32 * batches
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
                                actual = fn(length, batches, x, y, z)
                                assert actual == q * heads + h, (group, reverse, length, x, y, actual, q, h)
                                seen.add(actual)
                                checked += 1
                        assert seen == set(range(queries * heads))
    print(f'PASS {checked} compiled workgroup mappings: groups 1/2/3/4/8 and static/dynamic batch group16, both axis orders, reverse, tails and idempotence')


if __name__ == '__main__':
    main()
