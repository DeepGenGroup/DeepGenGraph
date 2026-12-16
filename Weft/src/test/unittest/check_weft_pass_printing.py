#!/usr/bin/env python3
"""Exercise weftc's MLIR instrumentation and shared-memory budget retries."""
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile


SOURCE = """module {
  func.func @budget(%i: index, %out: memref<16xf32, 1>) attributes {
      thread_num = 64 : i32, weft.shm_max_budget = 64 : i64} {
    %a = memref.alloc() : memref<16xf32, 3>
    %c = arith.constant 1.0 : f32
    memref.store %c, %a[%i] : memref<16xf32, 3>
    gpu.barrier
    %v = memref.load %a[%i] : memref<16xf32, 3>
    memref.store %v, %out[%i] : memref<16xf32, 1>
    return
  }
}
"""


def main():
    tool = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "input.mlir"
        output = Path(directory) / "kernel.ll"
        source.write_text(SOURCE)

        def compile_ir(*flags, check=True):
            return subprocess.run(
                [tool, "--input_ir=weft.block_ir", source, output, *flags],
                env={**os.environ, "WEFT_GM_TO_SHM_MODE": "legacy"},
                capture_output=True, text=True, check=check, timeout=60)

        quiet = compile_ir()
        assert "module {" not in quiet.stderr + quiet.stdout
        expected = output.read_bytes()
        trace = compile_ir("--dump-weft-passes=1")
        assert output.read_bytes() == expected
        assert "IR Dump" not in trace.stdout
        assert "IR Dump Before" not in trace.stderr
        names = re.findall(r"IR Dump After .*?: ([\w-]+)", trace.stderr)
        assert names[:3] == ["weft-op-fuse", "weft-tile-attention", "weft-op-fuse"]
        assert "convert-fragment-to-thread" in names
        assert "weft-lower-sched-barrier" in names
        assert not {"cse", "canonicalize", "lower-affine"}.intersection(names)
        assert len(re.findall(r"^module ", trace.stderr, re.M)) == len(names)

        llvm_only = compile_ir("--dump-weft-passes=0", "--dump-llvm-passes=1")
        assert "IR Dump" not in llvm_only.stderr
        assert "after llvm translateToLLVM" in llvm_only.stdout
        assert output.read_bytes() == expected

        source.write_text(SOURCE.replace("budget = 64", "budget = 1"))
        rejected = compile_ir("--dump-weft-passes=1", check=False)
        assert rejected.returncode == 1, rejected.stderr[-2000:]
        assert rejected.stderr.count("Shared budget rollback:") == 2
        assert rejected.stderr.count(": lower-weft-fragments") == 3
        assert "even after rollback to serial storage" in rejected.stderr
        assert ": thread-ir-legalize" not in rejected.stderr

        graph = Path(__file__).resolve().parents[1] / "test_input.mlir"
        block = Path(directory) / "block.mlir"
        command = [tool, graph, "--emit=block-ir", f"--output={block}"]
        quiet = subprocess.run(command, check=True, capture_output=True, text=True)
        assert "weft.kernel @" not in quiet.stdout + quiet.stderr
        expected = block.read_bytes()
        trace = subprocess.run([*command, "--dump-weft-passes=1"], check=True,
                               capture_output=True, text=True)
        assert ": dg-convert-to-weft " in trace.stderr
        assert ": convert-weft-to-base " in trace.stderr
        assert ": weft-tile-attention" not in trace.stderr
        assert block.read_bytes() == expected


if __name__ == "__main__":
    main()
