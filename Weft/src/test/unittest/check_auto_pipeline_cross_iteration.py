#!/usr/bin/env python3
"""Early marked unrolling, mixed Q/K/V streams and cross-iteration contracts."""
import re
import subprocess
from check_auto_pipeline_v_stream import fixture as v_fixture, TOOL


def fixture():
    text = v_fixture().replace('%other: memref<128x32xf16, 1>',
                              '%other: memref<128x128xf16, 1>, %q: memref<32x128xf16, 1>')
    inner = '''
%qk = affine.for %kk = 0 to 128 step 32 iter_args(%c = %acc) -> (memref<32x32xf32>) {
  %qs = weft.buffer_view %q[0, %kk], ranges = [32, 32] : memref<32x128xf16, 1> -> memref<32x32xf16, 1>
  %qb = weft.alloc_buffer {scope = "shared", alignment = 16} -> memref<32x32xf16, 3>
  %qt = weft.async_copy_gm_to_shm %qs to %qb {alignment = 16 : i64} : memref<32x32xf16, 1>, memref<32x32xf16, 3> -> !weft.async_task
  weft.wait_buffer_ready %qt : !weft.async_task
  %ks = weft.buffer_view %other[(%bn * 32), %kk], ranges = [32, 32] : memref<128x128xf16, 1> -> memref<32x32xf16, 1>
  %kb = weft.alloc_buffer {scope = "shared", alignment = 16} -> memref<32x32xf16, 3>
  %kt = weft.async_copy_gm_to_shm %ks to %kb {alignment = 16 : i64} : memref<32x32xf16, 1>, memref<32x32xf16, 3> -> !weft.async_task
  weft.wait_buffer_ready %kt : !weft.async_task
  %r = weft.gemm(%qb, %kb, %c) {transA = false, transB = false} : memref<32x32xf16, 3>, memref<32x32xf16, 3>, memref<32x32xf32> -> memref<32x32xf32>
  affine.yield %r : memref<32x32xf32>
} {weft.loopUnrollFull = true}
'''
    return text.replace('affine.for %bn = 0 to 4 {', 'affine.for %bn = 0 to 4 {\n' + inner)


def run(text, options='double-buffer=true cross-iteration=true'):
    p = subprocess.run([str(TOOL), '-', '--allow-unregistered-dialect',
                        *(['--weft-prepare-pipeline'] if 'true' in options else []),
                        '--weft-multiversion-buffer=' + options,
                        '--weft-auto-pipeline=' + options, '--verify-each'],
                       input=text, text=True, capture_output=True)
    assert p.returncode == 0, p.stderr
    return p.stdout


def main():
    count = 0

    def check(source, cross, loops=1, v=4, options='double-buffer=true cross-iteration=true'):
        nonlocal count
        out = run(source, options)
        assert out.count('affine.for') == loops, out
        assert out.count('weft.cross_iteration_plan') == cross, out
        assert out.count('weft.cross_iteration_issue') == cross, out
        assert out.count('weft.cross_iteration_anchor') == cross, out
        assert out.count('weft.shared_pipeline_plan') == v, out
        assert run(out, options) == out, 'non-idempotent early planning'
        if cross:
            issues = [line for line in out.splitlines() if 'weft.cross_iteration_issue' in line]
            anchors = [line for line in out.splitlines() if 'weft.cross_iteration_anchor' in line]
            assert all('weft.async_copy_gm_to_shm' in line for line in issues + anchors)
            assert 'weft.shared_pipeline_plan' not in issues[0], 'selected V instead of K0'
            if v:
                assert 'weft.shared_pipeline_plan = array<i64: 3, 4, 2>' in anchors[0], 'wrong tail readiness'
        count += 1
        return out

    base = fixture()
    out = check(base, 1)
    # IO specialization wraps the outer loop, but a proven uniform guard must
    # not hide either logical contract. A lane-dependent guard is still unsafe.
    def guarded(condition):
        return base.replace('affine.for %bn =', condition + '\nscf.if %guard {\naffine.for %bn =', 1).replace(
            '}\nreturn', '}\n}\nreturn')
    check(guarded('%bid = gpu.block_id x\n%guard = arith.cmpi eq, %bid, %zero : index'), 1)
    check(guarded('%guard = arith.cmpi eq, %tid, %zero : index'), 0, v=0)
    assert out.count('weft.async_copy_gm_to_shm') == 12
    assert out.count('weft.gemm') == 8
    # SSA carries the QK accumulator through all four expanded GEMMs.
    qk = re.findall(r'(%\w+) = weft.gemm\([^,]+, [^,]+, (%\w+)\)', out)[:4]
    assert len(qk) == 4 and all(qk[i][1] == qk[i-1][0] for i in range(1, 4)), out
    check(base, 0, options='double-buffer=true cross-iteration=false')
    check(base, 1, v=0, options='double-buffer=false cross-iteration=true')
    check(base, 0, loops=2, v=0, options='double-buffer=false cross-iteration=false')
    check(base.replace('weft.loopUnrollFull = true', 'weft.loopUnrollFull = false'), 0, loops=2)
    check(base.replace('0 to 128 step 32', '0 to 128 step 1'), 0, loops=2)
    check(base.replace('weft.loopUnrollFull = true', 'weft.loopUnrollFull = true, weft.pipeline_hint = 1 : i64'), 0, loops=2)
    check(base.replace('weft.loopUnrollFull = true', 'weft.loopUnrollFull = true, pipeline.scheduled'), 0, loops=2)
    check(base.replace('affine.for %bn = 0 to 4', 'affine.for %bn = 0 to 0'), 1)
    check(base.replace('affine.for %bn = 0 to 4', 'affine.for %bn = 0 to %tid'), 0, v=0)
    check(base.replace('%other[(%bn * 32), %kk]', '%other[0, %kk]'), 0)
    check(base.replace('%src0 =', '"test.unknown"() : () -> ()\n%src0 ='), 0)
    # Early lazy rebasing must not disable the K0 contract. Its branch stays
    # in this iteration; only read-only tile arithmetic may be crossed.
    conditional = '''
%first = arith.cmpi eq, %bn, %zero : index
%peak = arith.constant dense<0.0> : vector<32x1xf32>
%take = weft.softmax_rebase_required %peak, %first {threshold = 8.0 : f32} : vector<32x1xf32>
%rescaled = scf.if %take -> (memref<32x32xf32>) {
  %factor = scf.if %first -> (memref<32x32xf32>) {
    scf.yield %acc : memref<32x32xf32>
  } else {
    %sum = weft.add %acc, %acc : memref<32x32xf32>, memref<32x32xf32> -> memref<32x32xf32>
    scf.yield %sum : memref<32x32xf32>
  }
  scf.yield %factor : memref<32x32xf32>
} else { scf.yield %acc : memref<32x32xf32> }
'''
    def with_conditional(body):
        return base.replace('%src0 =', body + '\n%src0 =')
    check(with_conditional(conditional), 1)
    mask = """
%masked = scf.if %first -> (memref<32x32xf32>) {
  %m = weft.mask starts = [%zero, %bn], sizes = [32, 32], type = f32 {
  ^bb0(%row: index, %col: index):
    %limit = arith.constant 127 : index
    %pad = arith.cmpi uge, %col, %limit : index
    %neg = arith.constant 0xFF800000 : f32
    %clear = arith.constant 0.0 : f32
    %value = arith.select %pad, %neg, %clear : f32
    weft.mask_yield %value : f32
  } : (index, index) -> memref<32x32xf32>
  scf.yield %m : memref<32x32xf32>
} else { scf.yield %acc : memref<32x32xf32> }
"""
    check(with_conditional(conditional + mask), 1)
    check(with_conditional(conditional + mask.replace('%limit =', 'gpu.barrier\n    %limit =')), 0)

    for effect in ('gpu.barrier', '"test.unknown"() : () -> ()',
                   'weft.copy %acc to %acc [affine_map<() -> (2)>] : memref<32x32xf32>, memref<32x32xf32>'):
        check(with_conditional(conditional.replace('%sum =', effect + '\n%sum =')), 0)
    check(base.replace('%src0 =', '%z = arith.constant 0.0 : f16\nmemref.store %z, %other[%zero, %zero] : memref<128x128xf16, 1>\n%src0 ='), 0)
    check(base.replace('%pv3 = weft.gemm(%a, %buf3, %acc)', '%pv3 = weft.gemm(%buf3, %a, %acc)'), 0, v=3)
    legacy = base.replace('%qk = affine.for', '%init = weft.cast %acc : memref<32x32xf32> -> vector<32x32xf32>\n%qk = affine.for')
    legacy = legacy.replace('iter_args(%c = %acc) -> (memref<32x32xf32>)',
                            'iter_args(%cv = %init) -> (vector<32x32xf32>)')
    legacy = legacy.replace('%r = weft.gemm', '%c = weft.cast %cv : vector<32x32xf32> -> memref<32x32xf32>\n%r = weft.gemm')
    legacy = legacy.replace('affine.yield %r : memref<32x32xf32>',
                            'weft.copy %r to %cv [affine_map<() -> (2)>] : memref<32x32xf32>, vector<32x32xf32>\naffine.yield %cv : vector<32x32xf32>')
    out = check(legacy, 1)
    assert 'weft.copy' not in out and 'affine.yield' not in out
    check(legacy.replace('affine_map<() -> (2)>', 'affine_map<() -> (0)>'), 0, loops=2)
    print(f'PASS {count} early cross-iteration cases: unrolling, recurrence, mixed streams, ownership and rejection')


if __name__ == '__main__':
    main()
