#!/usr/bin/env python3
"""Shared-K consumer grouping: accumulator DAG, read pressure and boundaries.

Usage: check_fragment_k_reuse.py /path/to/ThreadTilingTest
"""
from pathlib import Path
import re
import sys

import check_fragment_lds_prefetch as prefetch


def fixture(boundary='', space=3, dependent=False):
    original = prefetch.fixture(space=space)
    prefix = original.split('%i0 =', 1)[0]
    outputs = ', '.join(['vector<1x4xf32>'] * 16)
    prefix = prefix.replace('-> vector<1x4xf32> attributes', f'-> ({outputs}) attributes')
    prefix = prefix.replace('%av: vector<1x4xf16>,',
                            '%av: vector<1x4xf16>, %av1: vector<1x4xf16>,')
    prefix += '%a1 = weft.pack_frag %av1 : vector<1x4xf16> -> !a\n'
    template = next(line for line in original.splitlines() if '%b0 = weft.load_frag' in line)
    lines = [prefix]
    for i in range(8):
        lines.append(f'%i{i} = arith.constant {i} : index')
    for row in range(2):
        if row and boundary:
            lines.append(boundary)
        for col in range(8):
            for depth in range(2):
                packet = f'%b{col}_{depth}'
                if row == 0:
                    lines.append(template.replace('%b0', packet).replace(
                        '%zero, %i0', f'%i{depth}, %i{col}'))
                acc = f'%m{row}_{col}_0' if depth else (
                    '%m0_7_1' if dependent and row else '%seed')
                lines.append(f'%m{row}_{col}_{depth} = weft.gemm_frag '
                             f'{"%a1" if row else "%a"}, {packet}, acc = {acc} '
                             f'{{inst_name = "{prefetch.INST}", inst_constraints = "=v,v,v,0"}} '
                             ': !a, !b, !c -> !c')
    for row in range(2):
        for col in range(8):
            lines.append(f'%v{row}_{col} = weft.unpack_frag %m{row}_{col}_1 '
                         ': !c -> vector<1x4xf32>')
    values = ', '.join(f'%v{r}_{c}' for r in range(2) for c in range(8))
    lines.extend([f'return {values} : {outputs}', '} }'])
    return '\n'.join(lines).replace('16x128xf16', '32x128xf16').replace(
        'block_repeat = array<i64: 1, 8>', 'block_repeat = array<i64: 2, 8>').replace(
        'tile_type = vector<4x8xf16>', 'tile_type = vector<8x8xf16>')


def inspect(text):
    """Resolve output expressions independently of operation/SSA name order."""
    values, reads, mmas, events = {}, {}, [], []
    def value(name):
        return values.get(name, ('arg', name))
    for line in text.splitlines():
        m = re.match(r'\s*(%\w+) = arith.constant (\d+) : index', line)
        if m:
            values[m[1]] = int(m[2])
        m = re.match(r'\s*(%\w+) = weft\.(?:unpack|pack)_frag (%\w+)', line)
        if m:
            values[m[1]] = value(m[2])
        m = re.match(r'\s*(%\w+) = weft.load_frag (%\w+)\[(%\w+), (%\w+)\]', line)
        if m:
            reads[m[1]] = (value(m[3]), value(m[4]))
            values[m[1]] = ('read', m[2], reads[m[1]])
            events.append(('read', m[1]))
        m = re.match(r'\s*(%\w+) = weft.gemm_frag (%\w+), (%\w+), acc = (%\w+)', line)
        if m:
            values[m[1]] = ('mma', value(m[2]), value(m[3]), value(m[4]))
            mmas.append((value(m[2]), reads[m[3]]))
            events.append(('mma', m[3]))
        m = re.match(r'\s*return ([^:]+) :', line)
        if m:
            outputs = tuple(value(v.strip()) for v in m[1].split(','))
    remaining = {name: sum(e == ('mma', name) for e in events) for name in reads}
    live = peak = 0
    for kind, name in events:
        if kind == 'read':
            live += 2  # four f16 values per lane
            peak = max(peak, live)
        else:
            remaining[name] -= 1
            if not remaining[name]:
                live -= 2
    assert live == 0
    return outputs, mmas, peak


def main():
    prefetch.TOOL = Path(sys.argv[1]).resolve()
    run, opt = prefetch.run, prefetch.PASS
    source = run(fixture())
    before = inspect(source)
    assert before[2] == 32
    peaks = {}
    for distance in (1, 2, 4, 8):
        result = run(source, opt + f'distance={distance}')
        after = inspect(result)
        assert before[0] == after[0], 'accumulator expression changed'
        assert after[2] < before[2]
        assert len(after[1]) == 32
        for first, second in zip(after[1][::2], after[1][1::2]):
            assert first[1] == second[1] and first[0] != second[0]
        assert run(result, opt + f'distance={distance}') == result
        peaks[distance] = after[2]
    assert run(source, opt + 'distance=0') == source

    # The plan must also shorten already-hoisted reads, and must respect an
    # existing fragment anchor rather than rewriting an owned schedule.
    lines = fixture().splitlines()
    loads = [line for line in lines if 'weft.load_frag' in line]
    lines = [line for line in lines if 'weft.load_frag' not in line]
    at = next(i for i, line in enumerate(lines) if 'weft.gemm_frag' in line)
    lines[at:at] = loads
    hoisted = run('\n'.join(lines))
    grouped = inspect(run(hoisted, opt + 'distance=8'))
    assert grouped[0] == inspect(hoisted)[0] and grouped[2] < 32
    anchored = run(fixture().replace('inst_name =', 'weft.lds_prefetch_anchor, inst_name =', 1))
    assert inspect(anchored)[:2] == inspect(run(anchored, opt + 'distance=8'))[:2]

    # A B value whose consumers straddle an effect/collective boundary cannot
    # be grouped. Do not move a consumer or its load across a memory epoch.
    for boundary in ('gpu.barrier', 'func.call @opaque() : () -> ()',
                     'weft.wait_buffer_ready %task : !weft.async_task',
                     'memref.store %half, %sm[%zero, %zero] : memref<32x128xf16, 3>'):
        blocked = fixture(boundary).replace('%a = weft.pack_frag',
            '%half = vector.extract %av[0, 0] : f16 from vector<1x4xf16>\n%a = weft.pack_frag')
        blocked = run(blocked)
        after = inspect(run(blocked, opt + 'distance=8 reduction-distance=4'))
        assert inspect(blocked)[:2] == after[:2]
    for attr in ('strictfp', 'llvm.strictfp', 'optnone', 'llvm.optnone',
                 'passthrough = ["strictfp"]', 'llvm.passthrough = [["optnone"]]',
                 'pipeline.scheduled', 'cpsat.preserve_schedule'):
        blocked = run(fixture().replace('thread_num = 64 : i32}',
                                        f'thread_num = 64 : i32, {attr}}}'))
        assert inspect(blocked)[:2] == inspect(run(blocked, opt + 'distance=8'))[:2]
    for blocked in (fixture(space=1), fixture(dependent=True)):
        blocked = run(blocked)
        result = run(blocked, opt + 'distance=8')
        assert inspect(blocked)[0] == inspect(result)[0]
        assert inspect(blocked)[1] == inspect(result)[1]

    # Late generic reordering and fragment-plan finalization must preserve the
    # consumer order. CSE merges lowering's duplicate vector assembly wrappers.
    lowered = run(source, opt + 'distance=8').replace(
        'module {', 'module { llvm.func @llvm_context()')
    lowered = run(lowered, '--convert-fragment-to-thread', '--finalize-thread-tiling',
                  '--thread-ir-legalize', '--ir-deep-optimize=reorder-after-unroll=true',
                  '--cse', prefetch.FINALIZE)
    operands = re.findall(r'", "=v,v,v,0" (%\w+), (%\w+), (%\w+) :', lowered)
    assert len(operands) == 32
    assert all(operands[i][1] == operands[i+1][1] for i in range(0, 32, 2))
    print(f'PASS: shared-K grouping, unchanged accumulator DAG, boundaries, replay; '
          f'B words/lane 32 -> {peaks}')


if __name__ == '__main__':
    main()
