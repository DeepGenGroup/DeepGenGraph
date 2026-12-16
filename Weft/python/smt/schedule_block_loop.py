#!/usr/bin/env python3
"""Schedule the tileD attention loop with OR-Tools and draw two iterations.

Run from any directory:
  python /path/to/Weft/python/smt/schedule_block_loop.py --time-limit 60
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

try:
    from .block_graph import extract
    from .block_modulo import Options, solve
except ImportError:
    from block_graph import extract
    from block_modulo import Options, solve

HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE.parent / "examples/mha_attention_causal_dynshape_tileD.py"


def plot_schedule(result, directory):
    """Static, exportable SVG and PNG; rectangle widths are exact op latencies."""
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "weft-smt-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.ticker import MaxNLocator

    plt.rcParams["svg.fonttype"] = "none"
    ops, ii = result["operations"], result["II"]
    ordered = sorted(ops, key=lambda o: (o["kind"] != "io", o["start"], o["id"]))
    finish = result["makespan_two_iterations"]
    fig = plt.figure(figsize=(max(30, finish * 0.48), len(ops) * 0.30 + 4.2))
    grid = fig.add_gridspec(3, 1, height_ratios=(len(ops) * 0.30, 1.25, 1.25), hspace=0.18)
    ax = fig.add_subplot(grid[0])
    reg_ax, shm_ax = fig.add_subplot(grid[1], sharex=ax), fig.add_subplot(grid[2], sharex=ax)
    colors = ("#287FAD", "#D47C36")
    bars = []
    for row, op in enumerate(ordered):
        for iteration in range(2):
            start = op["start"] + iteration * ii
            rect = Rectangle((start, row - 0.38), op["duration"], 0.76,
                             facecolor=colors[iteration], edgecolor="#243444", linewidth=0.45)
            ax.add_patch(rect)
            label = op["labels"][iteration]
            text = ax.text(start + op["duration"] / 2, row, label,
                           ha="center", va="center", color="white", fontsize=8)
            text.set_clip_path(rect)
            bars.append((rect, text))
    ax.set_ylim(len(ops) - 0.4, -1)
    ax.set_yticks(range(len(ops)), [o["kind"].upper() + "  " + o["name"] +
                  (f"[{o['unroll']}]" if o["unroll"] is not None else "") for o in ordered], fontsize=8)
    ax.set_xlim(-0.5, finish + 0.5)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelbottom=False)
    ax.legend(handles=[Patch(facecolor=colors[i], label=f"Iteration {i}") for i in range(2)],
              loc="upper right", ncol=2)
    ax.set_title(f"Logical BlockIR schedule | OR-Tools CP-SAT {result['status']} | II={ii} | "
                 f"VGPR={result['register_peak']}/{result['options']['vgpr_budget']} | "
                 f"SHM={result['shm_peak_bytes']}/{result['options']['shm_budget']} bytes\n"
                 "s(op, i) = s(op, 0) + i * II; bar width = latency; single issue slot per tick"
                 if result['options']['issue_mode'] == 'single' else
                 f"Logical BlockIR | {result['status']} | II={ii} | issue mode={result['options']['issue_mode']}",
                 loc="left", fontsize=13, pad=16)
    for resource, axis, budget, ylabel in (
        ("register", reg_ax, result["options"]["vgpr_budget"], "f32 VGPR / thread"),
        ("shm", shm_ax, result["options"]["shm_budget"], "SHM bytes / block"),
    ):
        profile = result["profiles"][resource]["points"]
        points = [(k * ii + p["time"], p["value"]) for k in range(finish // ii + 1)
                  for p in profile if k * ii + p["time"] <= finish]
        points.append((finish, points[-1][1]))
        xs, ys = zip(*points)
        axis.step(xs, ys, where="post", color="#277E68", linewidth=1.3)
        axis.fill_between(xs, ys, step="post", alpha=0.10, color="#277E68")
        axis.axhline(budget, color="#B84343", linestyle="--", linewidth=1)
        axis.set_ylim(0, budget * 1.12)
        axis.set_ylabel(ylabel, fontsize=9)
        axis.grid(axis="x", alpha=0.18)
        axis.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    reg_ax.set_title("Steady-state pressure (includes live values from iterations outside the two shown)",
                     loc="left", fontsize=9)
    reg_ax.tick_params(axis="x", labelbottom=False)
    shm_ax.set_xlabel("Time (abstract units; IO=5, GEMM=2, ALU/reduction=1)", fontsize=10)
    shm_ax.xaxis.set_major_locator(MaxNLocator(40, integer=True))
    for axis in (ax, reg_ax, shm_ax):
        for boundary in range(ii, finish + 1, ii):
            axis.axvline(boundary, color="#334455", linestyle=":", alpha=0.5)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.035)
    # Fit the complete label inside each exact-width bar. SVG remains zoomable.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for rect, text in bars:
        available = rect.get_window_extent(renderer).width * 0.92
        width = text.get_window_extent(renderer).width
        text.set_fontsize(min(8, 8 * available / max(width, 1)))
    directory = Path(directory)
    for extension in ("svg", "png"):
        fig.savefig(directory / f"schedule.{extension}", dpi=130, facecolor="white")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--kernel", default="Attn_p2")
    parser.add_argument("--loop-line", type=int, default=82)
    parser.add_argument("--output-dir", type=Path, default=HERE / "output/tileD")
    parser.add_argument("--vgpr-budget", type=int, default=196)
    parser.add_argument("--shm-budget", type=int, default=16384)
    parser.add_argument("--register-reserve", type=int, default=0)
    parser.add_argument("--weights", nargs=3, type=int, default=(5, 5, 1), metavar=("VGPR", "SHM", "II"))
    parser.add_argument("--objective-units", choices=("normalized", "raw"), default="normalized")
    parser.add_argument("--issue-mode", choices=("single", "per-kind", "serial"), default="single",
                        help="single: one issue/tick globally; per-kind: one per class; serial: no execution overlap")
    parser.add_argument("--max-stages", type=int, default=2)
    parser.add_argument("--ii-min", type=int, default=1)
    parser.add_argument("--ii-max", type=int)
    parser.add_argument("--time-limit", type=float, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--materialize-mask", action="store_true",
                        help="count the full bias tile instead of a lazy mask descriptor")
    parser.add_argument("--export-model", action="store_true", help="save CP-SAT model.pbtxt")
    parser.add_argument("--log-search", action="store_true")
    args = parser.parse_args(argv)
    options = Options(**{name: getattr(args, name) for name in Options.__dataclass_fields__})
    try:
        options.validate()
        graph, graph_text = extract(args.source, kernel_name=args.kernel, loop_line=args.loop_line,
                                    materialize_mask=args.materialize_mask)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    # Do not leave a stale successful plot next to an infeasible new schedule.
    for name in ("schedule.svg", "schedule.png", "model.pbtxt"):
        (directory / name).unlink(missing_ok=True)
    (directory / "graph.mlir").write_text(graph_text)
    (directory / "problem.json").write_text(json.dumps(graph.to_dict(), indent=2) + "\n")
    print(f"Extracted {len(graph.ops)} operations from {args.source.name}:{args.loop_line}; "
          f"solving with OR-Tools CP-SAT ({args.time_limit:g}s limit)...", flush=True)
    result = solve(graph, options, model_path=directory / "model.pbtxt" if args.export_model else None)
    (directory / "schedule.json").write_text(json.dumps(result, indent=2) + "\n")
    if not result.get("verified"):
        print(f"{result['status']}: no verified schedule; see {directory / 'schedule.json'}", flush=True)
        return 2
    print(f"{result['status']}: II={result['II']}, VGPR={result['register_peak']}/{options.vgpr_budget}, "
          f"SHM={result['shm_peak_bytes']}/{options.shm_budget} bytes, objective={result['objective']:.8g}, "
          f"lower bound={result['objective_bound']:.8g}", flush=True)
    plot_schedule(result, directory)
    print(f"Two-iteration plots: {directory / 'schedule.svg'} and schedule.png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
