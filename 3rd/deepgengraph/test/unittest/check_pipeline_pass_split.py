#!/usr/bin/env python3
"""Independent, serialized storage/schedule composition and invalid contracts."""
import re
from check_auto_pipeline import TOOL, PASS, fixture, run
from check_auto_pipeline_cross_iteration import fixture as attention_fixture

STORAGE = '--frisk-multiversion-buffer'
PREPARE = '--frisk-prepare-pipeline'


def main():
    source = fixture()
    original = run([TOOL], source)[0]
    unchanged, err = run([TOOL, PASS], source)
    assert unchanged == original and 'before scheduling' in err
    stored, _ = run([TOOL, STORAGE + '=slots=4', '--verify-each'], source)
    assert 'pipeline.buffer_versioned' in stored and 'pipeline.scheduled' not in stored
    assert stored.count('frisk.alloc_buffer') == 8
    assert stored.count('frisk.async_copy_gm_to_shm') == 2
    assert run([TOOL, STORAGE], stored)[0] == stored
    scheduled, err = run([TOOL, PASS + '=prefetch-distance=2', '--verify-each'], stored)
    assert 'skipped' not in err, err
    assert 'pipeline.scheduled' in scheduled and 'pipeline.buffer_versioned' not in scheduled
    assert scheduled.count('frisk.alloc_buffer') == stored.count('frisk.alloc_buffer')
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
    assert 'frisk.shared_buffer_plan' not in normalized and 'frisk.shared_pipeline_plan' not in normalized
    assert run([TOOL, PREPARE], normalized)[0] == normalized
    opts = '=double-buffer=true cross-iteration=true'
    # Scheduling alone neither unrolls nor manufactures storage contracts.
    assert run([TOOL, PASS + opts], base)[0] == run([TOOL], base)[0]
    stored = run([TOOL, STORAGE + opts], normalized)[0]
    assert stored.count('frisk.shared_buffer_plan') == 4
    assert stored.count('frisk.cross_iteration_buffer') == 1
    assert 'frisk.shared_pipeline_plan' not in stored and 'frisk.cross_iteration_plan' not in stored
    assert run([TOOL, STORAGE + opts], stored)[0] == stored
    owned = stored.replace('}\n    return', '} {pipeline.scheduled}\n    return', 1)
    assert run([TOOL, PASS + opts], owned)[0] == run([TOOL], owned)[0]
    scheduled = run([TOOL, PASS + opts], stored)[0]
    assert scheduled.count('frisk.shared_pipeline_plan') == 4
    assert scheduled.count('frisk.cross_iteration_plan') == 1
    for attr in ('frisk.shared_buffer_plan', 'frisk.cross_iteration_buffer'):
        pattern = re.escape(attr) + r' = array<i64: [^>]+>'
        assert re.findall(pattern, scheduled) == re.findall(pattern, stored)
    assert scheduled.count('frisk.alloc_buffer') == stored.count('frisk.alloc_buffer')
    assert run([TOOL, PREPARE, STORAGE + opts, PASS + opts], base)[0] == scheduled
    print('PASS separate prepare/V/K0 passes: independent storage contracts and temporal schedules')


if __name__ == '__main__':
    main()
