#!/usr/bin/env python3
"""Independent storage/schedule choices, delayed DMA and shared rejection rules.

The CPU runtime checks values and exact completion tasks, not GPU wave timing.
"""
import re
import tempfile
from pathlib import Path

from check_auto_pipeline import TOOL, PASS, execute_cpu, fixture, main_ir, run
from check_auto_pipeline_shm_reuse import physical_allocations, source as reuse_fixture

VERSION = "--weft-multiversion-buffer"


def check_serial(out, slots):
    probe = out.split("func.func @reference", 1)[0]
    assert "pipeline.buffer_versioned" in probe
    assert "pipeline.scheduled" not in probe
    assert "pipeline.num_stages" not in probe
    assert f"pipeline.slots = {slots} : i64" in probe
    assert "pipeline.prefetch_distance = 0 : i64" in probe
    assert probe.count("weft.alloc_buffer") == 2 * slots
    assert probe.count("weft.async_copy_gm_to_shm") == 2
    assert probe.count("weft.wait_buffer_ready") == 2
    assert probe.count("weft.sync_threads_in_block") == 1
    loop = next(line for line in probe.splitlines() if "affine.for" in line)
    assert "step 3" in loop and "-> (f32, f32)" in loop
    assert "!weft.async_task" not in loop, "versioning added task carriers"
    before = probe.split(loop, 1)[0]
    assert "weft.async_copy" not in before and "scf.if" not in before
    assert "weft.async_task_completed" not in probe, "versioning created a FIFO"
    events = re.findall(r"weft\.(?:async_copy_gm_to_shm|wait_buffer_ready)", probe)
    assert events == ["weft.async_copy_gm_to_shm", "weft.wait_buffer_ready"] * 2
    # Every original wait still refers to its original issue, in place.
    for task in re.findall(r"(%\w+) = weft.async_copy_gm_to_shm", probe):
        assert f"weft.wait_buffer_ready {task} : !weft.async_task" in probe
    assert run([TOOL, VERSION, "--verify-each"], out)[0] == out
    assert run([TOOL, PASS + "=prefetch-distance=0", "--verify-each"], out)[0] == out


def main():
    with tempfile.TemporaryDirectory(prefix="multiversion-buffer-") as directory:
        work = Path(directory)
        # User-authored DSL spelling reaches the same storage/schedule planner.
        # Execute the delayed-task model to check ring rotation and recurrences,
        # not just the presence of an attribute in printed IR.
        for hint, stages in (("2 : i64", 2), ("3 : i64", 3), (None, 2)):
            attribute = "weft.pipeline_hint" + (" = " + hint if hint else "")
            source = fixture().replace("weft.pipeline_hint = 2 : i64", attribute)
            source += fixture(None, "reference") + main_ir()
            out, err = run([TOOL, VERSION, PASS, "--verify-each"], source)
            assert "skipped" not in err, err
            assert f"pipeline.num_stages = {stages} : i64" in out
            assert f"pipeline.slots = {stages} : i64" in out
            assert "weft.pipeline_hint" not in out
            execute_cpu(out, work, f"pipeline-hint-{stages}-{hint is None}")
        disabled = fixture().replace("weft.pipeline_hint = 2 : i64", "weft.pipeline_hint = 1 : i64")
        out, _ = run([TOOL, VERSION, PASS], disabled)
        assert "pipeline.buffer_versioned" not in out and "pipeline.scheduled" not in out
        for hint in ('0 : i64', '-1 : i64', 'true', '"two"'):
            source = fixture().replace("weft.pipeline_hint = 2 : i64", "weft.pipeline_hint = " + hint)
            assert "weft.pipeline_hint" in run([TOOL, VERSION], source, ok=False)[1]
        print("PASS pipeline_hint: 2/3 stages, unit marker, delayed DMA, disabled and invalid hints")

        def with_budget(source, value):
            return source.replace("-> (f32, f32) {", "-> (f32, f32) attributes "
                                  "{weft.shm_max_budget = " + value + "} {", 1)

        # Two 4-byte buffers, each aligned to 16 bytes, with two slots each:
        # the post-versioning total is 64 bytes, not the original 32 bytes.
        for budget in (0, 31, 32, 63, 64, 65):
            source = with_budget(fixture(), f"{budget} : i64")
            out, err = run([TOOL, VERSION, PASS, "--verify-each"], source)
            assert ("pipeline.scheduled" in out) == (budget >= 64), err
            if budget < 64:
                assert "pipeline.buffer_versioned" not in out
                assert out.count("weft.alloc_buffer") == 2
                assert "post-pipeline total shared storage exceeds" in err
                assert run([TOOL, VERSION], source)[0] == run([TOOL], source)[0]
                executable, _ = run([TOOL, VERSION, PASS],
                                    source + fixture(None, "reference") + main_ir())
                execute_cpu(executable, work,
                            f"budget-{budget}-serial")
        # Account for unrelated storage and actual slot overrides, not hint alone.
        extra = fixture().replace("  %c0 =", '  %other = weft.alloc_buffer '
                                  '{scope = "shared", alignment = 16} -> memref<8xf32, 3>\n  %c0 =', 1)
        for source, option, threshold in ((extra, VERSION, 96),
                                          (extra.replace('weft.alloc_buffer {scope = "shared", alignment = 16} -> memref<8xf32, 3>',
                                                         'memref.alloc() alignment = 16 : memref<8xf32, 3>'), VERSION, 96),
                                          (fixture(), VERSION + "=slots=3", 96)):
            for budget in (threshold - 1, threshold):
                out, _ = run([TOOL, option, PASS], with_budget(source, f"{budget} : i64"))
                assert ("pipeline.scheduled" in out) == (budget == threshold)
        unknown = fixture().replace("  %c0 =", "  %unknown = memref.alloc(%ub) : memref<?xf32, 3>\n  %c0 =", 1)
        out, err = run([TOOL, VERSION, PASS], with_budget(unknown, "9223372036854775807 : i64"))
        assert "cannot bound shared storage" in err
        assert "pipeline.buffer_versioned" not in out and "pipeline.scheduled" not in out
        # Two loops share a function budget. The first accepted plan costs 64
        # plus the other loop's original 32; accepting both would cost 128.
        second_loop = "  %r2:2 =" + fixture().split("  %r:2 =", 1)[1].split("  return", 1)[0]
        source = fixture().replace("  return %r#0, %r#1", second_loop + "  return %r#0, %r#1")
        for budget, scheduled in ((95, 0), (96, 1), (127, 1), (128, 2)):
            out, _ = run([TOOL, VERSION, PASS], with_budget(source, f"{budget} : i64"))
            assert out.count("pipeline.scheduled") == scheduled
        for invalid in ('-1 : i64', 'true', '"64"', '18446744073709551615 : ui64'):
            _, err = run([TOOL, VERSION], with_budget(fixture(), invalid), ok=False)
            assert "weft.shm_max_budget must be" in err
        print("PASS post-pipeline total budget: boundary, serial execution, other buffers, slots, cumulative loops, invalid values")

        for slots in (1, 2, 3, 4):
            source = fixture().replace("weft.pipeline_hint = 2 : i64",
                                       f"weft.buffer_slots = {slots} : i64")
            source += fixture(None, "reference") + main_ir()
            out, err = run([TOOL, VERSION, "--verify-each"], source)
            assert "skipped" not in err, err
            check_serial(out, slots)
            # Scheduling at zero distance preserves the storage pass result.
            assert run([TOOL, VERSION, PASS, "--verify-each"], source)[0] == out
            execute_cpu(out, work, f"versions{slots}")
        print("PASS version-only: 1/2/3/4 slots, unchanged issue/wait order and carriers, delayed DMA, bounds and ring wraps")

        for slots, distance in ((3, 1), (4, 1), (4, 2), (5, 3)):
            source = fixture() + fixture(None, "reference") + main_ir()
            option = f"{PASS}=prefetch-distance={distance}"
            out, err = run([TOOL, f"{VERSION}=slots={slots}", option, "--verify-each"], source)
            assert "skipped" not in err, err
            assert f"pipeline.slots = {slots} : i64" in out
            assert f"pipeline.num_stages = {distance + 1} : i64" in out
            assert f"pipeline.prefetch_distance = {distance} : i64" in out
            assert out.count("weft.alloc_buffer") == 2 * slots + 2
            assert run([TOOL, option], out)[0] == out
            execute_cpu(out, work, f"slots{slots}-distance{distance}")
        print("PASS slots independent of stages: delayed task FIFO, guards, exit drains and repeated ring reuse")

        source = fixture() + fixture(None, "reference") + main_ir()
        a, _ = run([TOOL, VERSION + "=slots=3"], source)
        b, _ = run([TOOL, VERSION + "=slots=3", PASS + "=prefetch-distance=0"], source)
        assert a == b
        check_serial(a, 3)
        # A recurrence-derived address is legal when no copy moves iterations.
        # Keep it in bounds and compare the same recurrence to the serial input.
        address = "    %offset = affine.apply affine_map<(d0, d1) -> (d0 - d1 + 16)>(%i, %lb)"
        recurrence = ("    %index32 = arith.fptosi %sum : f32 to i32\n"
                      "    %limit = arith.constant 31 : i32\n"
                      "    %one = arith.constant 1 : i32\n"
                      "    %bounded = arith.remui %index32, %limit : i32\n"
                      "    %next_index = arith.addi %bounded, %one : i32\n"
                      "    %offset = arith.index_cast %next_index : i32 to index")
        source = (fixture() + fixture(None, "reference")).replace(address, recurrence) + main_ir()
        out, err = run([TOOL, VERSION], source)
        assert "skipped" not in err, err
        execute_cpu(out, work, "recurrence-address")
        _, err = run([TOOL, VERSION, PASS], source)
        assert "prefetch address depends on a loop-carried" in err
        sync, _ = run([TOOL, VERSION], fixture(asynchronous=False))
        assert sync.count("weft.copy ") == 2 and "weft.async_copy" not in sync
        assert "pipeline.buffer_versioned" in sync
        print("PASS shared entry points, recurrence addresses without retiming, synchronous copy aliases")

        # Reuse must reason about the actual selected buffers and task waits,
        # including readers before the loop; the versioned marker is no proof.
        versioned, _ = run([TOOL, VERSION + "=slots=3"], reuse_fixture(2))
        physical = physical_allocations(versioned)
        reused, _ = run([TOOL, "--test-shm-reuse", "--verify-each"], physical)
        assert run([TOOL, "--test-shm-reuse"], reused)[0] == reused
        combined = reused.rsplit("}", 1)[0] + fixture(None, "reference") + main_ir() + "}\n"
        execute_cpu(combined.replace("gpu.barrier", ""), work, "versioned-storage-reuse")
        print("PASS version-only physical storage reuse: prefix reader, selected aliases and delayed DMA")

        annotated = fixture().replace("weft.pipeline_hint = 2 : i64",
                                      "weft.pipeline_hint = 2 : i64, weft.buffer_slots = 4 : i64")
        out, _ = run([TOOL, VERSION, PASS], annotated)
        assert "pipeline.slots = 4 : i64" in out and "pipeline.num_stages = 2 : i64" in out
        out, _ = run([TOOL, VERSION + "=slots=3", PASS], annotated)
        assert "pipeline.slots = 3 : i64" in out

        bad = {
            "missing-wait": fixture().replace("    weft.wait_buffer_ready %task_a : !weft.async_task\n", ""),
            "escape": fixture().replace("    %x = memref.load", "    %alias = memref.cast %a : memref<1xf32, 3> to memref<?xf32, 3>\n    %x = memref.load"),
            "early-reader": fixture().replace("    weft.wait_buffer_ready %task_a : !weft.async_task", "    %early = memref.load %a[%c0] : memref<1xf32, 3>\n    weft.wait_buffer_ready %task_a : !weft.async_task"),
            "nonuniform": fixture().replace("  %r:2 = affine.for %i = %lb", "  %tid = gpu.thread_id x\n  %r:2 = affine.for %i = %tid"),
        }
        for source in bad.values():
            original = run([TOOL], source)[0]
            for option in (VERSION, PASS):
                out, err = run([TOOL, option, "--verify-each"], source)
                assert "skipped" in err and out == original
        for slots, distance in ((1, 1), (2, 2), (3, 4), (65, 0)):
            source = fixture()
            out, err = run([TOOL, f"{VERSION}=slots={slots}", f"{PASS}=prefetch-distance={distance}"], source)
            assert "skipped" in err and out == run([TOOL, f"{VERSION}=slots={slots}"], source)[0]
        for value in ('0 : i64', '-1 : i64', '"two"', '2.0 : f32'):
            source = fixture().replace("weft.pipeline_hint = 2 : i64", "weft.buffer_slots = " + value)
            run([TOOL, VERSION], source, ok=False)
        for option in (VERSION + "=slots=-1", PASS + "=prefetch-distance=-2"):
            run([TOOL, option], fixture(), ok=False)
        print("PASS shared alias/readiness/uniformity rejection, insufficient storage and invalid options")


if __name__ == "__main__":
    main()
