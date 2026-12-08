#!/usr/bin/env python3
"""Thread paired LDS/softmax schedules: SSA DAG, boundaries, replay and lowering."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / 'build/src/test/ThreadTilingTest'
LLVM = Path('/data2/xsl/install/bin')
MAIN = '--frisk-thread-prefetch-paired-lds=distance='
TAIL = '--frisk-thread-prefetch-paired-lds-tail=distance='
SOFT = '--frisk-thread-schedule-softmax-fragments=mode='


def run(source, *passes, ok=True):
    p = subprocess.run([str(TOOL), '--verify-each', *passes], input=source,
                       text=True, capture_output=True, timeout=120)
    assert (p.returncode == 0) == ok, p.stderr
    return p.stdout if ok else p.stderr


def mma(name, a, b, c, tag):
    return (f'%{name} = llvm.inline_asm has_side_effects convergent {{test.id = "{tag}"}} '
            f'"v_mmac_f32_16x16x16_f16 $0, $1, $2, $3", "=v,v,v,0" {a}, {b}, {c} : '
            '(vector<4xf16>, vector<4xf16>, vector<4xf32>) -> vector<4xf32>')


def paired(count=8, spacing=128, tail=False, boundary='', align=8, views=False):
    lines = ['module {', 'func.func private @unknown()',
             'func.func @kernel(%sm: memref<65536xf16, 3>, %a: vector<4xf16>, '
             '%seed: vector<4xf32>, %other: index) -> (vector<4xf32>, f32) {',
             '%i = arith.constant 0 : index', '%zero = arith.constant 0.0 : f32']
    for i in range(count):
        lines += [f'%b{i} = frisk.lds_load %sm[%i] {{alignment = {align} : i64, '
                  f'byte_offset = {i*spacing} : i64}} : memref<65536xf16, 3> -> vector<4xf16>']
        b = f'%b{i}'
        if views:
            lines += [f'%v{i}_{j} = vector.extract %b{i}[{j}] : f16 from vector<4xf16>' for j in range(4)]
            lines += [f'%p{i} = vector.from_elements ' + ', '.join(f'%v{i}_{j}' for j in range(4)) + ' : vector<4xf16>']
            b = f'%p{i}'
        lines += [mma(f'm{i}', '%a', b, '%seed' if i == 0 else f'%m{i-1}', str(i))]
        if tail:
            lines += [f'%x{i} = vector.extract %m{i}[0] : f32 from vector<4xf32>',
                      f'%r{i} = arith.maxnumf %x{i}, ' + ('%zero' if i == 0 else f'%r{i-1}') + ' : f32']
        if boundary: lines += [boundary]
    lines += [f'return %m{count-1}, ' + (f'%r{count-1}' if tail else '%zero') + ' : vector<4xf32>, f32', '}', '}']
    return '\n'.join(lines)


def softmax(count=4, boundary='', wrapped_sum=False, score='sub'):
    lines = ['module {', 'func.func private @unknown()',
             'func.func @kernel(%s: vector<4xf32>, %max: vector<4xf32>, '
             '%b: vector<4xf16>, %seed: vector<4xf32>) -> (vector<4xf32>, f32) {',
             '%zero = arith.constant 0.0 : f32']
    if score == 'select':
        lines += ['%mask = arith.cmpf olt, %s, %max : vector<4xf32>']
    for i in range(count):
        exponent = f'%s{i}'
        if score in ('sub', 'add'):
            lines += [f'%s{i} = arith.{score}f %s, %max : vector<4xf32>']
        elif score == 'select':
            lines += [f'%s{i} = arith.select %mask, %s, %max : vector<4xi1>, vector<4xf32>']
        else:
            assert score == 'direct'
            exponent = '%s'
        lines += [f'%e{i} = math.exp2 {exponent} : vector<4xf32>',
                  f'%x{i} = vector.extract %e{i}[0] : f32 from vector<4xf32>',
                  f'%p{i} = arith.truncf %e{i} : vector<4xf32> to vector<4xf16>']
    for i in range(count):
        lines += [f'%r{i} = arith.addf ' + ('%zero' if i == 0 else f'%r{i-1}') + f', %x{i} : f32']
    result = f'%r{count-1}'
    if wrapped_sum:
        # Production lane-local recurrence: wrappers precede PV in the input.
        # They must travel with the sum DAG, or all exp2s get forced early.
        lines += [f'%sum = vector.broadcast {result} : f32 to vector<1xf32>',
                  '%base = vector.broadcast %zero : f32 to vector<1xf32>',
                  '%updated = arith.addf %sum, %base : vector<1xf32>',
                  '%view = vector.shape_cast %updated : vector<1xf32> to vector<1x1xf32>',
                  '%scalar = vector.extract %view[0, 0] : f32 from vector<1x1xf32>']
        result = '%scalar'
    if boundary: lines += [boundary]
    for i in range(count):
        lines += [mma(f'm{i}', f'%p{i}', '%b', '%seed' if i == 0 else f'%m{i-1}', str(i))]
    lines += [f'return %m{count-1}, {result} : vector<4xf32>, f32', '}', '}']
    return '\n'.join(lines)


def graph(text):
    """Fingerprints include FP flags, operand order, load addresses and MMA order."""
    values, mmas, returns = {}, [], []
    def resolve(m):
        name = m[0]
        assert name in values or name.startswith('%arg'), name
        return values.get(name, name)
    for line in text.splitlines():
        match = re.match(r'\s*(%\w+) = (.*)', line)
        if match:
            name, body = match.groups()
            body = re.sub(r',? frisk\.(?:k_(?:lds|tail)_pair|lds_pair) = \d+ : i64', '', body)
            body = re.sub(r'%\w+', resolve, body)
            values[name] = hashlib.sha256(body.encode()).hexdigest()
            if 'v_mmac_' in body: mmas.append(values[name])
        elif re.match(r'\s*return ', line):
            returns.append(re.sub(r'%\w+', resolve, line.strip()))
    return mmas, returns


def checked_tail(boundary='', shuffle_width=64, capture=False):
    source = softmax(wrapped_sum=True, boundary='''
      %i = arith.constant 0 : index
      %condition = arith.cmpi eq, %i, %i : index
      %loaded = scf.if %condition -> (vector<4xf16>) {
        %v = vector.load %sm[%i] : memref<64xf16, 3>, vector<4xf16>
        scf.yield %v : vector<4xf16>
      } else {
        scf.yield %b : vector<4xf16>
      }
      vector.store %loaded, %sm[%i] : memref<64xf16, 3>, vector<4xf16>
      ''' + boundary).replace('%b: vector<4xf16>',
                             '%sm: memref<64xf16, 3>, %b: vector<4xf16>')
    source = source.replace('%sum = vector.broadcast %r3', f'''
      %offset = arith.constant 16 : i32
      %width = arith.constant {shuffle_width} : i32
      %shuffled, %valid = gpu.shuffle xor %r3, %offset, %width : f32
      %row = arith.addf %r3, %shuffled : f32
      %sum = vector.broadcast %row''')
    if capture:
        source = source.replace('scf.yield %v :',
            '%nested = arith.addf %r3, %r3 : f32\n        scf.yield %v :')
    return source


def export(source):
    low = run(source, '--test-async-to-llvm')
    p = subprocess.run([str(LLVM/'mlir-translate'), '--mlir-to-llvmir'], input=low,
                       capture_output=True, text=True, check=True)
    optimized = subprocess.run([str(LLVM/'opt'), '-S', '-passes=default<O3>,verify', '-o', '-'],
                               input=p.stdout, text=True, capture_output=True, check=True).stdout
    expected = []
    for line in source.splitlines():
        if 'frisk.sched_barrier' in line:
            mask = re.search(r'mask = (\d+) : i32', line)
            expected.append(int(mask[1]) if mask else 0)
    for ir in (p.stdout, optimized):
        assert [int(mask) for mask in re.findall(
            r'call void @llvm.amdgcn.sched.barrier\(i32 (\d+)\)', ir)] == expected
    return p.stdout


def main():
    global TOOL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tool', type=Path, default=TOOL)
    TOOL = parser.parse_args().tool
    cases = 0
    for tail, option in [(False, MAIN), (True, TAIL)]:
        for count in (4, 8, 12):
            for spacing in (128, 4096):
                for distance in (1, 2, 4, 8):
                    source = run(paired(count, spacing, tail))
                    result = run(source, option + str(distance))
                    assert graph(result) == graph(source)
                    expected_mask = 1028 if tail else 1030
                    masks = re.findall(r'frisk.sched_barrier[^\n]*mask = (\d+) : i32', result)
                    assert masks and set(masks) == {str(expected_mask)}, masks
                    pairs = defaultdict(list)
                    lines = result.splitlines()
                    for n, line in enumerate(lines):
                        if tag := re.search(r'frisk\.(?:k_(?:lds|tail)_pair|lds_pair) = (\d+)', line):
                            pairs[tag[1]].append(n)
                    assert len(pairs) == count//2, result
                    for positions in pairs.values():
                        assert len(positions) == 2
                        assert not any('frisk.sched_barrier' in line for line in lines[min(positions):max(positions)])
                        names = [re.search(r'(%\w+) =', lines[p])[1] for p in positions]
                        use = min(n for n, line in enumerate(lines) if 'v_mmac_' in line and
                                  any(re.search(re.escape(name)+r'[, ]', line) for name in names))
                        assert sum('v_mmac_' in line for line in lines[max(positions)+1:use]) <= distance
                    assert run(result, option + str(distance)) == result
                    cases += 1
        source = paired(tail=tail)
        assert run(source, option+'0') == run(source)
        for invalid in ('9', '-1', 'bad'):
            run(source, option+invalid, ok=False)
        for boundary in ('gpu.barrier', 'func.call @unknown() : () -> ()',
                         'vector.store %a, %sm[%i] : memref<65536xf16, 3>, vector<4xf16>'):
            source = paired(tail=tail, boundary=boundary)
            assert 'frisk.lds_pair' not in run(source, option+'4')
        for source in (paired(tail=tail, align=4), paired(tail=tail, spacing=0),
                       paired(tail=tail, spacing=3)):
            assert 'frisk.lds_pair' not in run(source, option+'4')
        protected = paired(tail=tail).replace('-> (vector<4xf32>, f32) {',
                                             '-> (vector<4xf32>, f32) attributes {strictfp} {')
        assert run(protected, option+'4') == run(protected)
        result = run(paired(tail=tail), option+'4')
        run(result, option+'2', ok=False)
        assert 'frisk.lds_pair' in run(paired(tail=tail, views=True), option+'4')
        ll = export(result)
        assert '"frisk.lds_prefetch.' in ll and 'call void @llvm.amdgcn.sched.barrier' in ll
    # Tail must not revisit main pairs and must require a local reduction.
    source = run(paired(), MAIN+'4')
    assert run(source, TAIL+'4') == source
    assert 'frisk.lds_pair' not in run(paired(), TAIL+'4')

    for mode in ('fragment', 'pv'):
        for count in (2, 4, 8):
            source = run(softmax(count))
            result = run(source, SOFT+mode)
            assert graph(result) == graph(source)
            assert result.count('frisk.sched_barrier') == count
            assert result.count('mask = 4 : i32') == count
            assert run(result, SOFT+mode) == result
            if mode == 'pv':
                events = re.findall(r'math.exp2|v_mmac_f32', result)
                assert events == ['math.exp2', 'v_mmac_f32'] * count, events
            cases += 1
        ll = export(result)
        assert '"frisk.softmax_fragments"' in ll
        for boundary in ('func.call @unknown() : () -> ()',):
            source = softmax(boundary=boundary)
            assert run(source, SOFT+mode) == run(source)
        for attribute in ('strictfp', 'optnone'):
            source = softmax().replace('-> (vector<4xf32>, f32) {',
                                      f'-> (vector<4xf32>, f32) attributes {{{attribute}}} {{')
            assert run(source, SOFT+mode) == run(source)
        # Known synchronization may stay fixed while pure math is scheduled.
        assert 'frisk.softmax_fragments' in run(softmax(boundary='gpu.barrier'), SOFT+mode)
    run(softmax(), SOFT+'bad', ok=False)
    assert run(softmax(), SOFT+'off') == run(softmax())
    run(run(softmax(), SOFT+'pv'), SOFT+'fragment', ok=False)
    for count in (2, 4, 16):
        source = run(softmax(count, wrapped_sum=True))
        result = run(source, SOFT+'pv')
        assert graph(result) == graph(source)
        assert re.findall(r'math.exp2|v_mmac_f32', result) == ['math.exp2', 'v_mmac_f32'] * count
        assert run(result, SOFT+'pv') == result
        export(result)
        cases += 1
    for score in ('add', 'select', 'direct'):
        for mode in ('fragment', 'pv'):
            source = run(softmax(wrapped_sum=True, score=score))
            result = run(source, SOFT+mode)
            assert graph(result) == graph(source), score
            assert result.count('frisk.sched_barrier') == 4
            if mode == 'pv':
                assert re.findall(r'math.exp2|v_mmac_f32', result) == ['math.exp2', 'v_mmac_f32'] * 4
            assert run(result, SOFT+mode) == result
            export(result)
            # The new score forms cannot bypass unknown-effect boundaries.
            blocked = softmax(score=score, boundary='func.call @unknown() : () -> ()')
            assert run(blocked, SOFT+mode) == run(blocked)
            cases += 1
    shared = softmax(score='add').replace('%e1 = math.exp2 %s1 : vector<4xf32>', '').replace('%e1', '%e0')
    source = run(shared)
    result = run(source, SOFT+'pv')
    assert graph(result) == graph(source)
    assert result.count('math.exp2') == 3
    assert run(result, SOFT+'pv') == result
    export(result)

    # A peeled tail has checked loads between softmax and PV, and a final
    # full-wave row sum. Preserve its entire FP DAG while streaming exp/PV.
    source = run(checked_tail())
    result = run(source, SOFT+'pv')
    assert re.findall(r'math.exp2|v_mmac_f32', result) == ['math.exp2', 'v_mmac_f32'] * 4
    assert result.index('vector.store') < result.index('math.exp2')
    assert result.index('gpu.shuffle') > result.rindex('math.exp2')
    assert result.count('gpu.shuffle') == source.count('gpu.shuffle') == 1
    assert result.count('scf.if') == source.count('scf.if') == 1
    assert run(result, SOFT+'pv') == result
    export(result)
    # Dynamic full-tile IO has a workgroup-uniform outer branch containing
    # checked loads, shared stores and a readiness barrier. Keep the branch
    # intact while sinking register softmax packets across its reconvergence.
    def dynamic_io(capture=False):
        return checked_tail(capture=capture).replace('%loaded = scf.if',
            'scf.if %condition {\n      %loaded = scf.if').replace(
            'vector.store %loaded, %sm[%i] : memref<64xf16, 3>, vector<4xf16>',
            'vector.store %loaded, %sm[%i] : memref<64xf16, 3>, vector<4xf16>\n'
            'gpu.barrier\n      } {frisk.full_tile_io}')
    source = run(dynamic_io())
    result = run(source, SOFT+'pv')
    assert re.findall(r'math.exp2|v_mmac_f32', result) == ['math.exp2', 'v_mmac_f32'] * 4
    assert result.index('gpu.barrier') < result.index('math.exp2')
    assert result.count('scf.if') == source.count('scf.if') == 2
    assert result.count('gpu.shuffle') == source.count('gpu.shuffle') == 1
    assert run(result, SOFT+'pv') == result
    export(result)
    for blocked in (dynamic_io(capture=True),
                    dynamic_io().replace('{frisk.full_tile_io}', ''),
                    dynamic_io().replace('gpu.barrier', 'func.call @unknown() : () -> ()'),
                    dynamic_io().replace('%condition = arith.cmpi eq, %i, %i : index',
                        '%tid = gpu.thread_id x\n%condition = arith.cmpi eq, %tid, %i : index')):
        assert run(blocked, SOFT+'pv') == run(blocked)
    # Unknown nested effects, captured moving values and hard guards must
    # not be bypassed; unrecognized collectives keep their original position.
    for source in (checked_tail(capture=True),
                   checked_tail(boundary='frisk.sched_barrier'),
                   checked_tail().replace('%v = vector.load',
                       'func.call @unknown() : () -> ()\n        %v = vector.load')):
        assert run(source, SOFT+'pv') == run(source)
    result = run(checked_tail(shuffle_width=32), SOFT+'pv')
    assert result.index('gpu.shuffle') < result.index('v_mmac_f32')

    # Compose the real MMA scheduler with softmax scheduling. Its generated
    # guards protect the fixed MMA/memory order, not an unfinished exp2 schedule.
    # Previously those guards made the entire softmax pass silently do nothing.
    for guards in (-1, 1, 2):
        source = softmax(wrapped_sum=True, boundary='gpu.barrier\n'
            '%i = arith.constant 0 : index\n'
            '%b = frisk.lds_load %sm[%i] {alignment = 8 : i64, byte_offset = 16 : i64} '
            ': memref<64xf16, 3> -> vector<4xf16>').replace(
            '%b: vector<4xf16>', '%sm: memref<64xf16, 3>').replace(
            '%p2, %b, %m1', '%p2, %b, %seed')
        interleaved = run(source,
            f'--frisk-thread-interleave-mma-chains=width=2 guard-group={guards}')
        assert re.findall(r'test.id = "(\d+)"', interleaved) == ['0', '2', '1', '3']
        assert 'frisk.memory_mma_guard' in interleaved
        assert interleaved.count('mask = 1030 : i32') == interleaved.count('frisk.sched_barrier')
        result = run(interleaved, SOFT+'pv')
        assert graph(result) == graph(interleaved)
        assert re.findall(r'math.exp2|v_mmac_f32', result) == ['math.exp2', 'v_mmac_f32'] * 4
        assert result.count('frisk.memory_mma_guard') == interleaved.count('frisk.memory_mma_guard')
        assert result.count('mask = 1030 : i32') == interleaved.count('frisk.memory_mma_guard')
        assert result.count('mask = 4 : i32') == 4
        assert result.index('gpu.barrier') < result.index('math.exp2')
        assert result.index('frisk.lds_load') < result.index('math.exp2')
        assert run(result, SOFT+'pv') == result
        export(result)
        # Removing the producer's explicit permission restores hard boundaries.
        opaque = interleaved.replace('frisk.memory_mma_guard, ', '')
        assert run(opaque, SOFT+'pv') == run(opaque)
        cases += 1

    for boundary in ('frisk.sched_barrier',
                     'frisk.sched_barrier {frisk.mma_interleave}',
                     'frisk.sched_barrier {frisk.memory_mma_guard, mask = 8 : i32}',
                     'frisk.sched_barrier {frisk.memory_mma_guard, mask = 256 : i32}',
                     'frisk.sched_barrier {frisk.memory_mma_guard, mask = 4095 : i32}',
                     'frisk.sched_barrier {frisk.memory_mma_guard = false}'):
        source = softmax(boundary=boundary)
        assert run(source, SOFT+'pv') == run(source)
    # Software refinement is explicitly scoped and still protects fixed ops;
    # it supports both old full guards and purpose-specific nonzero masks.
    for mask in (0, 4, 1026, 1028, 1030):
        source = run(softmax(boundary=
            f'frisk.sched_barrier {{frisk.memory_mma_guard, mask = {mask} : i32}}'))
        result = run(source, SOFT+'pv')
        assert graph(result) == graph(source)
        assert re.findall(r'math.exp2|v_mmac_f32', result) == ['math.exp2', 'v_mmac_f32'] * 4
        assert result.count('frisk.memory_mma_guard') == 1
        export(result)
        cases += 1
    # Refinement still cannot cross unknown effects, even with scoped guards.
    source = softmax(boundary='frisk.sched_barrier {frisk.memory_mma_guard}\n'
                             'func.call @unknown() : () -> ()')
    assert run(source, SOFT+'pv') == run(source)
    legacy = ROOT / 'build/src/test/LegacyLLVMExportTest'
    for option in ('--k-lds-prefetch=8', '--k-tail-prefetch=4', '--softmax-fragments=pv',
                   '--k-lds-prefetch=0', '--k-tail-prefetch=0', '--softmax-fragments=off'):
        p = subprocess.run([str(legacy), option], capture_output=True, text=True)
        assert p.returncode != 0 and 'moved to ThreadIR' in p.stderr, p.stderr
        assert not p.stdout
    print(f'PASS {cases} schedule/DAG cases; boundaries, distances, protected functions, replay, conflicts and LLVM/O3 verification')


if __name__ == '__main__':
    main()
