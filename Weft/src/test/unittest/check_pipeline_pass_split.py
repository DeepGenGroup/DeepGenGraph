#!/usr/bin/env python3
"""Independent, serialized storage/schedule composition and invalid contracts."""
import re
from check_auto_pipeline import TOOL, PASS, fixture, run
from check_auto_pipeline_cross_iteration import fixture as attention_fixture

STORAGE = '--weft-multiversion-buffer'
PREPARE = '--weft-prepare-pipeline'
PROMOTE = '--weft-promote-gm-to-shm-async'


def main():
    # Copy promotion is independent of hints, storage versions and scheduling.
    for hint in (None, '2 : i64'):
        source = fixture(hint=hint, asynchronous=False)
        promoted, _ = run([TOOL, PROMOTE, '--verify-each'], source)
        assert promoted.count('weft.async_copy_gm_to_shm') == 2
        assert promoted.count('weft.wait_buffer_ready') == 2
        assert 'weft.copy ' not in promoted
        assert 'pipeline.buffer_versioned' not in promoted and 'pipeline.scheduled' not in promoted
        assert run([TOOL, PROMOTE], promoted)[0] == promoted
        stored, _ = run([TOOL, STORAGE, '--verify-each'], source)
        unchanged, err = run([TOOL, PASS, '--verify-each'], stored)
        assert unchanged == stored and 'weft.async_copy_gm_to_shm' not in unchanged
        if hint:
            assert 'prefetch requires explicit async copies' in err
        scheduled, err = run([TOOL, STORAGE, PASS, '--verify-each'], promoted)
        assert ('pipeline.scheduled' in scheduled) == bool(hint)
        assert 'skipped' not in err, err
    # Only the second LDS allocation has insufficient alignment. A hint
    # cannot bypass that constraint, even alongside a valid async copy.
    mixed = fixture(asynchronous=False).replace('f32', 'f16')
    mixed = mixed.replace('%b = weft.alloc_buffer {scope = "shared", alignment = 16',
                          '%b = weft.alloc_buffer {scope = "shared", alignment = 2')
    promoted, _ = run([TOOL, PROMOTE], mixed)
    assert promoted.count('weft.async_copy_gm_to_shm') == 1
    assert promoted.count('weft.copy ') == 1
    stored, _ = run([TOOL, STORAGE], promoted)
    unchanged, err = run([TOOL, PASS, '--verify-each'], stored)
    assert unchanged == stored and 'prefetch requires explicit async copies' in err
    print('PASS independent promotion: with/without hints, serial async, sync storage, mixed alignment rejection')

    source = fixture()
    original = run([TOOL], source)[0]
    unchanged, err = run([TOOL, PASS], source)
    assert unchanged == original and 'before scheduling' in err
    stored, _ = run([TOOL, STORAGE + '=slots=4', '--verify-each'], source)
    assert 'pipeline.buffer_versioned' in stored and 'pipeline.scheduled' not in stored
    assert stored.count('weft.alloc_buffer') == 8
    assert stored.count('weft.async_copy_gm_to_shm') == 2
    assert run([TOOL, STORAGE], stored)[0] == stored
    scheduled, err = run([TOOL, PASS + '=prefetch-distance=2', '--verify-each'], stored)
    assert 'skipped' not in err, err
    assert 'pipeline.scheduled' in scheduled and 'pipeline.buffer_versioned' not in scheduled
    assert scheduled.count('weft.alloc_buffer') == stored.count('weft.alloc_buffer')
    assert 'pipeline.prefetch_distance = 2 : i64' in scheduled
    assert run([TOOL, PASS], scheduled)[0] == scheduled
    assert run([TOOL, STORAGE + '=slots=4', PASS + '=prefetch-distance=2'], source)[0] == scheduled
    failed, err = run([TOOL, PASS + '=prefetch-distance=4'], stored)
    assert failed == stored and 'slots must exceed' in err
    for broken in (
        stored.replace('pipeline_slot = 3 : i64', 'pipeline_slot = 2 : i64', 1),
        stored.replace('pipeline.buffer_family = 0 : i64', 'pipeline.buffer_family = 99 : i64', 1),
        stored.replace('arith.cmpi eq,', 'arith.cmpi ne,', 1),
    ):
        out, err = run([TOOL, PASS, '--verify-each'], broken)
        assert 'skipped' in err and 'pipeline.scheduled' not in out
        assert out == run([TOOL], broken)[0]
    print('PASS separate loop passes: serialized composition, fixed capacity, selectors, rejection and idempotence')

    base = attention_fixture()
    normalized = run([TOOL, PREPARE], base)[0]
    assert normalized.count('affine.for') == 1
    assert 'weft.shared_buffer_plan' not in normalized and 'weft.shared_pipeline_plan' not in normalized
    assert run([TOOL, PREPARE], normalized)[0] == normalized
    opts = '=double-buffer=true cross-iteration=true'
    # Scheduling alone neither unrolls nor manufactures storage contracts.
    assert run([TOOL, PASS + opts], base)[0] == run([TOOL], base)[0]
    stored = run([TOOL, STORAGE + opts], normalized)[0]
    assert stored.count('weft.shared_buffer_plan') == 4
    assert stored.count('weft.cross_iteration_buffer') == 1
    assert 'weft.shared_pipeline_plan' not in stored and 'weft.cross_iteration_plan' not in stored
    assert run([TOOL, STORAGE + opts], stored)[0] == stored
    owned = stored.replace('}\n    return', '} {pipeline.scheduled}\n    return', 1)
    assert run([TOOL, PASS + opts], owned)[0] == run([TOOL], owned)[0]
    scheduled = run([TOOL, PASS + opts], stored)[0]
    assert scheduled.count('weft.shared_pipeline_plan') == 4
    assert scheduled.count('weft.cross_iteration_plan') == 1
    for attr in ('weft.shared_buffer_plan', 'weft.cross_iteration_buffer'):
        pattern = re.escape(attr) + r' = array<i64: [^>]+>'
        assert re.findall(pattern, scheduled) == re.findall(pattern, stored)
    assert scheduled.count('weft.alloc_buffer') == stored.count('weft.alloc_buffer')
    assert run([TOOL, PREPARE, STORAGE + opts, PASS + opts], base)[0] == scheduled
    print('PASS separate prepare/V/K0 passes: independent storage contracts and temporal schedules')


if __name__ == '__main__':
    main()
