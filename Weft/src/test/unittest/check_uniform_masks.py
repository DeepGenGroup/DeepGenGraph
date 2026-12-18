#!/usr/bin/env python3
"""Automatic full-tile masks, strict adds and conservative fallbacks."""
import subprocess

from check_early_mask_add_bypass import SOURCE, TOOL, uniform_branches


def lower(source, typed, *, enabled=None, fused=False):
    options = f'fuse-mask-add={str(fused).lower()}'
    if enabled is not None:
        options += ' uniform-masks=' + str(enabled).lower()
    stage = 'fragment' if typed else 'thread'
    command = [TOOL, '--verify-each', f'--convert-weftbase-to-{stage}={options}']
    if typed:
        command.append('--convert-fragment-to-thread')
    result = subprocess.run(command, input=source, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-4000:]
    return result.stdout


varying_offset = SOURCE.replace('arith.addi %arg7, %c1', 'arith.addi %arg7, %thread_id_x')
varying_offset = varying_offset.replace('arith.cmpi ule, %23, %arg8', 'arith.cmpi sgt, %arg8, %23')
for typed in (False, True):
    automatic = lower(SOURCE, typed)
    assert automatic == lower(SOURCE, typed, enabled=True)
    assert 'weft.uniform_mask' in automatic and 'vector.broadcast' in automatic
    assert automatic.count('arith.cmpi uge') >= 3  # wrapping spans must fall back
    assert 'weft.uniform_mask' not in lower(SOURCE, typed, enabled=False)
    clear, masked, _ = next(uniform_branches(lower(SOURCE, typed, fused=True)))
    assert 'arith.addf' in clear and 'arith.addf' in masked
    assert 'fastmath' not in clear and 'weft.mask_add_bypass' not in clear
    for name, text in [
        ('varying origin', SOURCE.replace('starts = [%0, %loopK]', 'starts = [%thread_id_x, %loopK]')),
        ('varying offset', varying_offset),
        ('signed', SOURCE.replace('cmpi ule', 'cmpi sle')),
        ('negative diagonal', SOURCE.replace('%c1 = arith.constant 1 : index',
                                             '%c1 = arith.constant -1 : index'))]:
        assert text != SOURCE, name
        assert 'weft.uniform_mask' not in lower(text, typed), name
    print('PASS automatic 64x32 mask, strict additions, overrides and fallbacks, typed=', typed)
