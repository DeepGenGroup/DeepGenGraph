#!/usr/bin/env python3
"""Automatic prefetch: CPU recurrence/slot checks and conservative rejection.

CPU execution replaces async transfers by immediate copies. It checks values,
slot rotation and boundary guards; it does not simulate GPU completion timing.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent.parent / "build/test/ThreadTilingTest"
LLVM = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/data2/xsl/install/bin")
PASS = "--weft-auto-pipeline"


def run(args, source=None, ok=True):
    p = subprocess.run(list(map(str, args)), input=source, text=True,
                       capture_output=True, timeout=180)
    assert (p.returncode == 0) == ok, p.stderr[-8000:]
    return p.stdout, p.stderr


def fixture(hint="2 : i64", name="probe", asynchronous=True):
    src = "memref<64xf32, 1>"
    view = "memref<1xf32, strided<[1], offset: ?>, 1>"
    dst = "memref<1xf32, 3>"
    loads = ""
    for suffix in ("a", "b"):
        loads += f"""    %{suffix} = weft.alloc_buffer {{scope = "shared", alignment = 16}} -> {dst}
    %v{suffix} = memref.subview %src{suffix}[%offset] [1] [1] : {src} to {view}
"""
        if asynchronous:
            loads += f"""    %task_{suffix} = weft.async_copy_gm_to_shm %v{suffix} to %{suffix} : {view}, {dst} -> !weft.async_task
    weft.wait_buffer_ready %task_{suffix} : !weft.async_task
"""
        else:
            loads += f"""    %h{suffix} = weft.copy %v{suffix} to %{suffix} [affine_map<() -> (1)>] : {view}, {dst} -> {dst}
"""
    return f"""func.func @{name}(%srca: {src}, %srcb: {src}, %lb: index, %ub: index) -> (f32, f32) {{
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %three = arith.constant 3.0 : f32
  %r:2 = affine.for %i = %lb to %ub step 3 iter_args(%acc = %zero, %sum = %zero) -> (f32, f32) {{
    %offset = affine.apply affine_map<(d0, d1) -> (d0 - d1 + 16)>(%i, %lb)
{loads}
    %x = memref.load %{'a' if asynchronous else 'ha'}[%c0] : {dst}
    %y = memref.load %{'b' if asynchronous else 'hb'}[%c0] : {dst}
    %p = arith.mulf %acc, %three : f32
    %q = arith.addf %x, %y : f32
    %next = arith.addf %p, %q : f32
    %sum_next = arith.addf %sum, %y : f32
    affine.yield %next, %sum_next : f32, f32
  }}{'' if hint is None else ' {weft.pipeline_hint' + ('' if hint == 'unit' else ' = ' + hint) + '}'}
  return %r#0, %r#1 : f32, f32
}}
"""


def cpu_ir(text):
    # Delay each one-element fixture transfer until its own task is waited on.
    # Unique runtime task IDs make an off-by-one queue or same-buffer rebinding
    # observable in the recurrences, even on machines without a GPU.
    text = re.sub(r", [13]>", ">", text)
    text = re.sub(r'weft\.alloc_buffer \{[^}]*\} -> (memref<[^\n]+>)',
                  r'memref.alloc() : \1', text)

    def issue(m):
        token, src, dst, srcty, dstty = m.groups()
        name = "%dma_" + token[1:]
        return f"""{name}_z = arith.constant 0 : index
    {name}_value = memref.load {src}[{name}_z] : {srcty}
    {name}_ptr = memref.extract_aligned_pointer_as_index {dst} : {dstty} -> index
    {name}_addr = arith.index_cast {name}_ptr : index to i64
    {token} = func.call @task_issue({name}_value, {name}_addr) : (f32, i64) -> i64"""

    text = re.sub(
        r"(%[\w#]+) = weft\.async_copy_gm_to_shm (%[\w#]+) to (%[\w#]+)(?: \{[^}]*\})? : (memref<.*>), (memref<.*>) -> !weft.async_task",
        issue, text)
    text = re.sub(r"weft\.async_task_completed : !weft.async_task",
                  "arith.constant 0 : i64", text)
    text = re.sub(r"weft\.wait_buffer_ready (%[\w#]+) : !weft.async_task",
                  r"func.call @task_wait(\1) : (i64) -> ()", text)
    text = re.sub(r"^.*weft\.sync_threads_in_block.*\n", "", text, flags=re.M)
    text = text.replace("!weft.async_task", "i64")
    return text.replace('module {', 'module {\n'
        'func.func private @task_issue(f32, i64) -> i64\n'
        'func.func private @task_wait(i64)\n', 1)


TASK_RUNTIME = r"""
@task_next = internal global i64 1
@task_values = internal global [4096 x float] zeroinitializer
@task_addresses = internal global [4096 x i64] zeroinitializer
define i64 @task_issue(float %v, i64 %address) {
  %id = load i64, ptr @task_next
  %next = add i64 %id, 1
  store i64 %next, ptr @task_next
  %vp = getelementptr [4096 x float], ptr @task_values, i64 0, i64 %id
  %ap = getelementptr [4096 x i64], ptr @task_addresses, i64 0, i64 %id
  store float %v, ptr %vp
  store i64 %address, ptr %ap
  ret i64 %id
}
define void @task_wait(i64 %id) {
  %empty = icmp eq i64 %id, 0
  br i1 %empty, label %done, label %complete
complete:
  %vp = getelementptr [4096 x float], ptr @task_values, i64 0, i64 %id
  %ap = getelementptr [4096 x i64], ptr @task_addresses, i64 0, i64 %id
  %v = load float, ptr %vp
  %address = load i64, ptr %ap
  %dst = inttoptr i64 %address to ptr
  store float %v, ptr %dst
  br label %done
done:
  ret void
}
"""


def main_ir():
    src = "memref<64xf32, 1>"
    s = f"""func.func @main() -> i32 {{
  %a = memref.alloc() : {src}
  %b = memref.alloc() : {src}
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %two = arith.constant 2.0 : f32
  affine.for %i = 0 to 64 {{
    %x = arith.index_cast %i : index to i32
    %f = arith.sitofp %x : i32 to f32
    %g = arith.mulf %f, %two : f32
    affine.store %f, %a[%i] : {src}
    affine.store %g, %b[%i] : {src}
  }}
"""
    previous = "%c0"
    # Zero, negative trip count, one tile, partial step, multiple ring wraps.
    for n, (lb, ub) in enumerate([(0, 0), (4, 1), (-3, -2), (-3, 5),
                                  (-3, 16), (2, 3), (2, 17),
                                  ((1 << 63) - 7, (1 << 63) - 1),
                                  (-(1 << 63), -(1 << 63) + 6)]):
        s += f"""  %lb{n} = arith.constant {lb} : index
  %ub{n} = arith.constant {ub} : index
  %p{n}:2 = func.call @probe(%a, %b, %lb{n}, %ub{n}) : ({src}, {src}, index, index) -> (f32, f32)
  %r{n}:2 = func.call @reference(%a, %b, %lb{n}, %ub{n}) : ({src}, {src}, index, index) -> (f32, f32)
  %ok{n}a = arith.cmpf oeq, %p{n}#0, %r{n}#0 : f32
  %ok{n}b = arith.cmpf oeq, %p{n}#1, %r{n}#1 : f32
  %ok{n} = arith.andi %ok{n}a, %ok{n}b : i1
  %bad{n} = arith.select %ok{n}, %c0, %c1 : i32
  %total{n} = arith.addi {previous}, %bad{n} : i32
"""
        previous = f"%total{n}"
    return s + f"  return {previous} : i32\n}}\n"


def execute_cpu(text, work, name):
    src, low, ll = [work / (name + ext) for ext in (".mlir", ".low.mlir", ".ll")]
    src.write_text(cpu_ir(text))
    run([LLVM / "mlir-opt", src, "--expand-strided-metadata", "--lower-affine", "--convert-scf-to-cf",
         "--finalize-memref-to-llvm", "--convert-arith-to-llvm",
         "--convert-func-to-llvm", "--convert-cf-to-llvm",
         "--reconcile-unrealized-casts", "-o", low])
    run([LLVM / "mlir-translate", "--mlir-to-llvmir", low, "-o", ll])
    runtime = work / "task-runtime.ll"
    runtime.write_text(TASK_RUNTIME)
    linked = work / (name + ".linked.ll")
    run([LLVM / "llvm-link", ll, runtime, "-S", "-o", linked])
    run([LLVM / "lli", linked])


def main():
    with tempfile.TemporaryDirectory(prefix="auto-pipeline-") as directory:
        work = Path(directory)
        for hint, stages in [("unit", 2), ("2 : i64", 2), ("3 : i64", 3), ("4 : i64", 4)]:
            source = fixture(hint) + fixture(None, "reference") + main_ir()
            out, err = run([TOOL, "--weft-multiversion-buffer", PASS, "--verify-each"], source)
            assert "skipped" not in err, err
            assert out.count("pipeline.scheduled") == 1
            assert f"pipeline.num_stages = {stages} : i64" in out
            # N slots per input plus two untouched reference allocations.
            assert out.count("weft.alloc_buffer") == 2 * stages + 2
            assert run([TOOL, "--weft-multiversion-buffer", PASS], out)[0] == out, "not idempotent"
            execute_cpu(out, work, f"stages{stages}-{hint == 'unit'}")
            print(f"PASS stages={stages}: guards, negative/nonzero/extreme bounds, step=3, short loops, ring wraps, two recurrences")

        # Promotion resolves synchronous result aliases before scheduling;
        # scheduling must not create async transfers on its own.
        source = fixture(asynchronous=False) + fixture(None, "reference") + main_ir()
        out, err = run([TOOL, "--weft-promote-gm-to-shm-async",
                        "--weft-multiversion-buffer", PASS, "--verify-each"], source)
        assert "pipeline.scheduled" in out and "skipped" not in err
        assert "weft.copy " not in out
        execute_cpu(out, work, "promoted-copy-aliases")
        multi, _ = run([TOOL, "--weft-multiversion-buffer", PASS], fixture() + fixture("3 : i64", "other"))
        assert multi.count("pipeline.scheduled") == 2
        no_carriers = fixture().replace(" -> (f32, f32)", "", 1)
        no_carriers = no_carriers.replace("%r:2 = affine.for", "affine.for")
        no_carriers = no_carriers.replace(
            " iter_args(%acc = %zero, %sum = %zero) -> (f32, f32)", "")
        no_carriers = re.sub(r"%acc\b|%sum\b", "%zero", no_carriers)
        no_carriers = no_carriers.replace("affine.yield %next, %sum_next : f32, f32",
                                          "affine.yield")
        no_carriers = no_carriers.replace("return %r#0, %r#1 : f32, f32", "return")
        out, _ = run([TOOL, "--weft-multiversion-buffer", PASS, "--verify-each"], no_carriers)
        assert "pipeline.scheduled" in out
        print("PASS synchronous result aliases, multiple hinted loops, no iter_args, idempotence")

        mask = """    %mask = weft.mask starts = [%i, %c0], sizes = [1, 1], type = f32 {
    ^bb0(%row: index, %col: index):
      %future = arith.cmpi ult, %row, %col : index
      %value = scf.if %future -> (f32) {
        scf.yield %zero : f32
      } else {
        scf.yield %three : f32
      }
      weft.mask_yield %value : f32
    } : (index, index) -> memref<1x1xf32>
"""
        masked = fixture().replace("    %p = arith.mulf", mask + "    %p = arith.mulf")
        out, err = run([TOOL, "--weft-multiversion-buffer", PASS, "--verify-each"], masked)
        assert "pipeline.scheduled" in out and "skipped" not in err, err
        assert out.count("weft.mask starts") == 1, "mask must stay in the consumer loop"
        effectful_mask = masked.replace(
            "        scf.yield %zero : f32",
            "        memref.store %zero, %srca[%c0] : memref<64xf32, 1>\n"
            "        scf.yield %zero : f32")
        out, err = run([TOOL, "--weft-multiversion-buffer", PASS, "--verify-each"], effectful_mask)
        assert "automatic pipeline skipped" in err, err
        assert out == run([TOOL], effectful_mask)[0]
        print("PASS pure causal mask accepted, nested effectful mask rejected unchanged")

        plain = fixture(None)
        assert run([TOOL], plain)[0] == run([TOOL, "--weft-multiversion-buffer", PASS], plain)[0]
        disabled = fixture("1 : i64")
        assert run([TOOL], disabled)[0] == run([TOOL, "--weft-multiversion-buffer", PASS], disabled)[0]
        for hint in ["0 : i64", "-2 : i64", '"two"', "2.0 : f32"]:
            _, err = run([TOOL, "--weft-multiversion-buffer", PASS], fixture(hint), ok=False)
            assert "weft.pipeline_hint" in err

        bad = {
            "global-write": fixture().replace(
                "    %p = arith.mulf",
                "    memref.store %x, %srca[%offset] : memref<64xf32, 1>\n    %p = arith.mulf"),
            "escaping-alias": fixture().replace(
                "    %x = memref.load",
                "    %alias = memref.cast %a : memref<1xf32, 3> to memref<?xf32, 3>\n    %x = memref.load"),
            "missing-wait": fixture().replace(
                "    weft.wait_buffer_ready %task_a : !weft.async_task\n", ""),
            "early-consumer": fixture().replace(
                "    weft.wait_buffer_ready %task_a : !weft.async_task",
                "    %early = memref.load %a[%c0] : memref<1xf32, 3>\n    weft.wait_buffer_ready %task_a : !weft.async_task"),
            "opaque-call": "func.func private @opaque()\n" + fixture().replace(
                "    %p = arith.mulf", "    func.call @opaque() : () -> ()\n    %p = arith.mulf"),
            "recurrence-address": fixture().replace(
                "    %offset = affine.apply affine_map<(d0, d1) -> (d0 - d1 + 16)>(%i, %lb)",
                "    %int = arith.fptosi %acc : f32 to i64\n    %offset = arith.index_cast %int : i64 to index"),
            "divergent-bounds": fixture().replace(
                "  %r:2 = affine.for %i = %lb",
                "  %tid = gpu.thread_id x\n  %r:2 = affine.for %i = %tid"),
            "too-many-stages": fixture("65 : i64"),
            "explicit-schedule": fixture().replace(
                "{weft.pipeline_hint = 2 : i64}",
                "{weft.pipeline_hint = 2 : i64, pipeline.stage = array<i64: 0>}"),
        }
        for name, source in bad.items():
            out, err = run([TOOL, "--weft-multiversion-buffer", PASS, "--verify-each"], source)
            assert "automatic pipeline skipped" in err, (name, err)
            expected = run([TOOL, "--weft-multiversion-buffer"], source)[0]
            assert out == expected, name
            print("PASS unchanged rejection:", name)
        print("PASS unmarked/disabled no-op and invalid attribute diagnostics")


if __name__ == "__main__":
    main()
