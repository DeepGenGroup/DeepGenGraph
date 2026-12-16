"""Measure FP16 causal MHA, GQA and SWA with identical Weft and FlashAttention inputs."""

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys

import torch
import torch.nn.functional as F

from build_inputs import BATCH, BM, DIM, KV_HEADS, LENGTHS, QUERY_HEADS, RUN, WINDOW
from launchKernel import benchmark_attention, loaded_hsaco
from TuneAttention import atomic_json


WARMUP = 20
REPEAT = 100
SEED = 0


def attention_mask(query_indices, key_indices, window):
    distance = query_indices[:, None] - key_indices[None, :]
    causal = distance >= 0
    return causal if window is None else causal & (distance < window)


def fp32_reference(q, k, v, window):
    group = q.size(1) // k.size(1)
    k32 = k.float().repeat_interleave(group, dim=1).transpose(-2, -1)
    v32 = v.float().repeat_interleave(group, dim=1)
    output = torch.empty_like(q, dtype=torch.float32)
    keys = torch.arange(k.size(-2), device=q.device)
    for start in range(0, q.size(-2), 128):
        end = min(start + 128, q.size(-2))
        queries = torch.arange(start, end, device=q.device)
        visible = attention_mask(queries, keys, window)
        scores = q[..., start:end, :].float() @ k32
        scores.mul_(q.size(-1) ** -0.5).masked_fill_(~visible, float("-inf"))
        output[..., start:end, :] = scores.softmax(dim=-1) @ v32
    return output


def validate(name, output, reference):
    if output.shape != reference.shape or output.dtype != torch.float16:
        raise ValueError(f"{name}: expected FP16 {tuple(reference.shape)}, got {output.dtype} {tuple(output.shape)}")
    torch.testing.assert_close(output.float(), reference, atol=0.01, rtol=0.01, msg=lambda msg: f"{name}: {msg}")
    return (output.float() - reference).abs().max().item()


def summarize(samples):
    deciles = statistics.quantiles(samples, n=10, method="inclusive")
    return {"median_ms": statistics.median(samples), "p10_ms": deciles[0],
            "p90_ms": deciles[-1], "samples_ms": samples}


def benchmark_sdpa(q, k, v, window, launch, reference):
    options = {"dropout_p": 0.0, "is_causal": window is None}
    if q.size(1) != k.size(1):
        options["enable_gqa"] = True
    if window is not None:
        indices = torch.arange(q.size(-2), device=q.device)
        options["attn_mask"] = attention_mask(indices, indices, window)

    def call_sdpa():
        return F.scaled_dot_product_attention(q, k, v, **options)

    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            output = call_sdpa()
            torch.cuda.synchronize()
        error = validate("SDPA", output, reference)
        _, samples, _ = benchmark_attention(call_sdpa, launch, WARMUP, REPEAT)
    except (RuntimeError, TypeError, ValueError, AssertionError) as exc:
        return {"status": "unavailable", "error": str(exc)}
    operators = [event.key for event in profile.key_averages()
                 if ("scaled_dot_product" in event.key and event.key != "aten::scaled_dot_product_attention")
                 or event.key == "aten::_flash_attention_forward"]
    return {"status": "passed", "operators": operators, "max_abs_error": error, **summarize(samples)}


def run_case(mode, sequence, kernel, flash_fwd, *, measure, with_sdpa):
    heads = KV_HEADS[mode]
    window = WINDOW if mode == "swa" else None
    seed = torch.Generator(device="cuda").manual_seed(SEED)
    q = torch.randn((BATCH, QUERY_HEADS, sequence, DIM), generator=seed, device="cuda", dtype=torch.float16)
    k, v = [torch.randn((BATCH, heads, sequence, DIM), generator=seed, device="cuda", dtype=torch.float16)
            for _ in range(2)]
    out = torch.full_like(q, float("nan"))
    reference = fp32_reference(q, k, v, window)

    def flash_forward():
        left, right = (-1, -1) if window is None else (window - 1, 0)
        # Match the installed flash_attn_func's dense BHSD forward call.
        return flash_fwd(q, k, v, None, None, 0.0, DIM ** -0.5, True, left, right,
                         0.0, False, None, True, None, 0.0)[0]

    row = {"variant": mode, "batch": BATCH, "sequence": sequence, "head_dim": DIM,
           "query_heads": QUERY_HEADS, "kv_heads": heads,
           "window": window, "kernel": kernel}
    row["flash_max_abs_error"] = validate(f"{mode}/S={sequence} FlashAttention", flash_forward(), reference)
    if kernel is None:
        return row
    with loaded_hsaco(kernel["hsaco"], kernel["symbol"], [q, k, v, out],
                      tuple(kernel["grid"]), tuple(kernel["block"])) as launch:
        launch()
        try:
            row["weft_max_abs_error"] = validate(f"{mode}/S={sequence} Weft", out, reference)
        except AssertionError:
            bad = ~torch.isclose(out.float(), reference, atol=0.01, rtol=0.01)
            by_tile = bad.reshape(BATCH, QUERY_HEADS, -1, BM, DIM).sum(dim=(0, 1, 3, 4))
            value_errors = (out[0, :, None, 0, :].float() - v[0, None, :, 0, :].float()).abs().amax(dim=-1)
            print(f"{mode}/S={sequence} invalid elements by Q tile: {by_tile.tolist()}", flush=True)
            print(f"  invalid elements by Q head: {bad.sum(dim=(0, 2, 3)).tolist()}", flush=True)
            closest_error, closest_head = value_errors.min(dim=1)
            print(f"  first-token closest value head: {closest_head.tolist()}", flush=True)
            print(f"  first-token closest max abs error: {closest_error.tolist()}", flush=True)
            q.zero_()
            k.zero_()
            out.fill_(float("nan"))
            uniform_reference = fp32_reference(q, k, v, window)
            launch()
            uniform_bad = ~torch.isclose(out.float(), uniform_reference, atol=0.01, rtol=0.01)
            print(f"  invalid elements with uniform logits: {uniform_bad.sum().item()}", flush=True)
            raise
        if measure:
            flash_out, flash_times, weft_times = benchmark_attention(flash_forward, launch, WARMUP, REPEAT)
            final_weft_error = validate(f"{mode}/S={sequence} Weft after timing", out, reference)
            final_flash_error = validate(f"{mode}/S={sequence} FlashAttention after timing", flash_out, reference)
            row["weft_max_abs_error"] = max(row["weft_max_abs_error"], final_weft_error)
            row["flash_max_abs_error"] = max(row["flash_max_abs_error"], final_flash_error)
            row["flash"], row["weft"] = summarize(flash_times), summarize(weft_times)
            row["speedup"] = row["flash"]["median_ms"] / row["weft"]["median_ms"]
            if with_sdpa:
                row["sdpa"] = benchmark_sdpa(q, k, v, window, launch, reference)
    return row


def shape_summary(row):
    shape = (f"B={row['batch']}, H={row['query_heads']}, H_kv={row['kv_heads']}, "
             f"S={row['sequence']}, D={row['head_dim']}, dtype=fp16, causal=True")
    return shape if row["window"] is None else f"{shape}, window={row['window']}"


def write_csv(path, results):
    fields = ["variant", "batch", "sequence", "query_heads", "kv_heads", "head_dim", "window",
              "weft_median_ms", "flash_median_ms", "speedup", "weft_p10_ms", "weft_p90_ms",
              "flash_p10_ms", "flash_p90_ms", "weft_max_abs_error", "flash_max_abs_error",
              "sdpa_median_ms", "sdpa_backend", "sdpa_status"]
    with path.open("w") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in results:
            csv_row = {key: row[key] for key in fields if key in row}
            for backend in ("weft", "flash"):
                for metric in ("median_ms", "p10_ms", "p90_ms"):
                    csv_row[f"{backend}_{metric}"] = row[backend][metric]
            if "sdpa" in row:
                sdpa = row["sdpa"]
                csv_row.update(sdpa_status=sdpa["status"], sdpa_median_ms=sdpa.get("median_ms"),
                               sdpa_backend=", ".join(sdpa.get("operators", [])))
            writer.writerow(csv_row)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kernels", type=Path, default=RUN / "kernels.json")
    smoke = parser.add_mutually_exclusive_group()
    smoke.add_argument("--smoke-only", action="store_true")
    smoke.add_argument("--flash-smoke", action="store_true")
    parser.add_argument("--with-sdpa", action="store_true")
    parser.add_argument("--variant", nargs="+", choices=KV_HEADS, default=tuple(KV_HEADS))
    parser.add_argument("--sequence", nargs="+", type=int, choices=LENGTHS, default=LENGTHS)
    args = parser.parse_args()
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "")
    if "BW1000" not in props.name or (arch and arch.split(":")[0] != "gfx936"):
        raise RuntimeError(f"Expected BW1000 gfx936, found {props.name} {arch}")
    torch.backends.cuda.matmul.allow_tf32 = False
    extension_path = Path(os.environ["FA_SO_PATH"])
    sys.path.insert(0, str(extension_path.parent))
    import flash_attn_2_cuda
    if not extension_path.samefile(flash_attn_2_cuda.__file__):
        raise ValueError(f"FlashAttention extension mismatch: {flash_attn_2_cuda.__file__}")

    kernels = {} if args.flash_smoke else json.loads(args.kernels.read_text())
    report = {"gpu": props.name, "arch": arch, "torch": torch.__version__, "hip": torch.version.hip,
              "flash_attention": str(extension_path), "dtype": "float16", "warmup": WARMUP, "repeat": REPEAT,
              "seed": SEED, "batch": BATCH, "head_dim": DIM, "state": "smoke", "smoke": [], "results": [],
              "failures": []}
    print(f"{props.name} {arch}, torch {torch.__version__}, {extension_path}", flush=True)
    verified_modes = []
    smoke_sequence = min(args.sequence)
    for mode in args.variant:
        case = f"{mode}-s{smoke_sequence}"
        kernel = None if args.flash_smoke else kernels[case]
        try:
            row = run_case(mode, smoke_sequence, kernel, flash_attn_2_cuda.fwd, measure=False, with_sdpa=False)
        except AssertionError as exc:
            report["failures"].append({"case": case, "stage": "smoke", "error": str(exc)})
            print(str(exc), flush=True)
            atomic_json(args.output, report)
            continue
        report["smoke"].append(row)
        verified_modes.append(mode)
        atomic_json(args.output, report)
        weft_error = f", Weft={row['weft_max_abs_error']:.6g}" if kernel is not None else ""
        print(f"PASS {case}: max abs FlashAttention={row['flash_max_abs_error']:.6g}{weft_error}, "
              f"{shape_summary(row)}", flush=True)
    if args.flash_smoke or args.smoke_only:
        report["state"] = ("smoke-failed" if report["failures"] else
                           "flash-smoke-passed" if args.flash_smoke else "smoke-passed")
        atomic_json(args.output, report)
        if report["failures"]:
            raise SystemExit(1)
        return

    report["state"] = "timing"
    for mode in verified_modes:
        for sequence in args.sequence:
            case = f"{mode}-s{sequence}"
            try:
                row = run_case(mode, sequence, kernels[case], flash_attn_2_cuda.fwd,
                               measure=True, with_sdpa=args.with_sdpa)
            except AssertionError as exc:
                report["failures"].append({"case": case, "stage": "timing", "error": str(exc)})
                print(str(exc), flush=True)
                atomic_json(args.output, report)
                continue
            report["results"].append(row)
            atomic_json(args.output, report)
            print(f"PASS {case}: Weft={row['weft']['median_ms']:.6f} ms, "
                  f"FlashAttention={row['flash']['median_ms']:.6f} ms, {row['speedup']:.3f}x, "
                  f"{shape_summary(row)}", flush=True)
    write_csv(args.output.with_suffix(".csv"), report["results"])
    report["state"] = "partial" if report["failures"] else "completed"
    atomic_json(args.output, report)
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()