#!/usr/bin/env python3
"""Rebuild the measured causal/noncausal baselines with FriskExe, preserving originals."""
import argparse
from datetime import datetime
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
FRISK = ROOT / "Frisk"
MEASUREMENTS = {
    "causal": {"hsaco_median_ms": 1.0721519589424133,
               "pytorch_sdpa_median_ms": 1.1107909679412842,
               "speedup": 1.0360387430872997},
    "noncausal": {"hsaco_median_ms": 1.4748850464820862,
                  "pytorch_sdpa_median_ms": 1.5546455383300781,
                  "speedup": 1.054079124361751},
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text, baseline, output):
    # Only source/debug paths change when the same input moves directories.
    for directory in (baseline, output, ROOT / "generated_ir" / baseline.name):
        text = text.replace(str(directory), "<CASE>")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("causal", "noncausal", "both"), default="both")
    parser.add_argument("--tag", default=datetime.now().strftime("%Y%m%d"))
    parser.add_argument("--llvm-bin", type=Path, default=Path("/data2/xsl/install/bin"))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("--tag must contain only letters, digits, underscores or hyphens")
    compiler = FRISK / "build/src/FriskExe"
    modes = ("causal", "noncausal") if args.mode == "both" else (args.mode,)
    for mode in modes:
        baseline = FRISK / f"generated_ir/multiversion_buffer_split_{mode}_20261201"
        output = FRISK / f"generated_ir/friskexe_{mode}_{args.tag}"
        # Require a new destination so previous results and records stay intact.
        output.mkdir(parents=True, exist_ok=False)
        for name in ("test_input.mlir", "command.sh", "kernel.launch.json"):
            shutil.copy2(baseline / name, output / name)
        with (output / "lowering.log").open("w") as log:
            subprocess.run(["bash", str(output / "command.sh")], cwd=output,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        kernel = output / "kernel.ll"
        text = kernel.read_text()
        if not text.strip():
            raise RuntimeError(f"empty LLVM output: {kernel}")
        subprocess.run([str(args.llvm_bin / "llvm-as"), str(kernel), "-o", "/dev/null"], check=True)
        subprocess.run([str(args.llvm_bin / "opt"), "-passes=verify", "-disable-output", str(kernel)], check=True)
        old = normalize((baseline / "kernel.ll").read_text(), baseline, output)
        new = normalize(text, baseline, output)
        equal = old == new
        (output / "baseline.diff").write_text("".join(difflib.unified_diff(
            old.splitlines(keepends=True), new.splitlines(keepends=True),
            fromfile="baseline (normalized paths)", tofile="FriskExe (normalized paths)")))
        record = {
            "generated_at": datetime.now().astimezone().isoformat(),
            "compiler": str(compiler), "compiler_sha256": sha(compiler),
            "baseline": str(baseline / "kernel.ll"),
            "baseline_sha256": sha(baseline / "kernel.ll"),
            "causal": mode == "causal", "input_unchanged": sha(output / "test_input.mlir") == sha(baseline / "test_input.mlir"),
            "command": "bash command.sh > lowering.log 2>&1",
            "verification": {"llvm_as": True, "llvm_verify": True,
                             "equal_after_source_path_normalization": equal,
                             "static_lds_bytes": sum(map(int, re.findall(r"addrspace\(3\) global \[(\d+) x i8\]", text)))},
            "gpu_tested": False,
            "user_reported_baseline_timings": MEASUREMENTS[mode],
            "sha256": {name: sha(output / name) for name in
                       ("test_input.mlir", "command.sh", "kernel.ll", "kernel.launch.json")},
        }
        (output / "generation.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"{kernel}: LLVM verified; equal after path normalization = {equal}", flush=True)


if __name__ == "__main__":
    main()
