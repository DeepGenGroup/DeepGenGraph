#!/usr/bin/env python3
"""从仓库的 causal/noncausal 模板生成静态 BHSD BlockIR 和启动配置。

  python3 generate_block_ir.py --shape 2,8,4100,64 --mode both
  python3 generate_block_ir.py --b 1 --h 32 --s 4100 --d 128 --mode noncausal -o input.mlir

固定 BM=128、BN=128、BK=32；D 必须是 BK 的正整数倍。
Q/K/V/O 的物理布局均为连续 BHSD，K 在 IR 中以 BHDS strided view 表达。
gridDims/blockDims 均按 (x,y,z) 排列；每个 MLIR 配套一个 .launch.json。
BK 是后续 QK/VO lowering 的分块提示，BlockIR 内仍保留完整 D。
本脚本只生成输入，不编译或启动 GPU kernel。
"""

import argparse
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
BM, BN, BK = 128, 128, 32
THREADS = 256

# These SSA roles belong to the two supplied templates. A square 128x128
# type alone cannot distinguish Q/O (BM x D), K (D x BN), and scores (BM x BN).
# Keep score/softmax types intact and specialize only the full-D values.
FULL_D_VALUES = {
    "causal": {"2", "cst_3", "6", "7", "8", "9", "11", "13",
               "30", "31", "32", "33", "34", "35"},
    "noncausal": {"1", "cst_1", "5", "6", "7", "8", "10", "12",
                  "27", "28", "29", "30", "31", "32"},
}
KEY_VALUES = {"causal": {"10", "12"}, "noncausal": {"9", "11"}}
GEMMS = {"causal": ("15", "33"), "noncausal": ("14", "30")}


def replace_checked(source, old, new, count=1):
    found = source.count(old)
    if found != count:
        raise ValueError(f"模板结构已变化：{old!r} 预期 {count} 处，实际 {found} 处")
    return source.replace(old, new)


def specialize_tiles(source, mode, d):
    """Change full-D operand/result annotations without changing score tiles."""
    full_d = FULL_D_VALUES[mode]
    keys = KEY_VALUES[mode]
    qk, pv = GEMMS[mode]
    seen = set()
    lines = []
    for line in source.splitlines(keepends=True):
        definition = re.match(r"\s*%([\w]+)(?::\d+)? = ", line)
        name = definition[1] if definition else None
        copy = re.match(r"\s*frisk.copy %([\w]+) ", line)
        shapes = None
        if name in (qk, pv):
            shapes = ([(BM, d), (d, BN), (BM, BN), (BM, BN)] if name == qk
                      else [(BM, BN), (BN, d), (BM, d), (BM, d)])
        elif name in full_d or (copy and copy[1] in full_d) or "affine.yield" in line:
            shapes = [(BM, d)] * line.count("128x128x")
        elif name in keys or (copy and copy[1] in keys):
            shapes = [(d, BN)] * line.count("128x128x")
        elif name in ("q_mem_mask", "v_mem_mask"):
            shapes = [(BM, d)]
        elif name == "k_mem_mask":
            shapes = [(d, BN)]
        if shapes is not None:
            if not shapes or len(shapes) != line.count("128x128x"):
                raise ValueError(f"模板 tile 类型不符合预期：{line.strip()}")
            dimensions = iter(shapes)
            line = re.sub(r"128x128x", lambda _: "%dx%dx" % next(dimensions), line)
            if name:
                seen.add(name)
        lines.append(line)
    required = full_d | keys | {qk, pv, "q_mem_mask", "k_mem_mask", "v_mem_mask"}
    if seen != required:
        raise ValueError(f"模板 SSA 结构已变化：{sorted(required ^ seen)}")
    return "".join(lines)


def generate_ir(b, h, s, d, mode):
    """Return (BlockIR text, launch configuration) without writing files."""
    for name, value in zip("BHSD", (b, h, s, d)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} 必须为正整数")
    if d % BK:
        raise ValueError(f"固定 BK={BK}，D={d} 必须为 {BK} 的倍数")
    if mode not in FULL_D_VALUES:
        raise ValueError("mode 必须为 causal 或 noncausal")
    template = ROOT / f"blockIR_{mode}.mlir"
    source = template.read_text()
    grid = [(s + BM - 1) // BM, h, b]
    normal = f"memref<{b}x{h}x{s}x{d}xf16, strided<[{h*s*d}, {s*d}, {d}, 1]>, 1>"
    key = f"memref<{b}x{h}x{d}x{s}xf16, strided<[{h*s*d}, {s*d}, 1, {d}]>, 1>"
    # Rewrite local tiles before global types, so even S=D=128 is unambiguous.
    source = specialize_tiles(source, mode, d)
    source = replace_checked(source,
        "memref<1x32x4096x128xf16, strided<[16777216, 524288, 128, 1]>, 1>", normal, 6)
    source = replace_checked(source,
        "memref<1x32x128x4096xf16, strided<[16777216, 524288, 1, 128]>, 1>", key, 2)
    for axis, old, new in zip("xyz", (32, 32, 1), grid):
        source = replace_checked(source, f"gpu.block_id {axis} {{range = {old} : index}}",
                                 f"gpu.block_id {axis} {{range = {new} : index}}")
    source = replace_checked(source, "%mem_seq_len = arith.constant 4096 : index",
                             f"%mem_seq_len = arith.constant {s} : index")
    source = replace_checked(source, "%mem_zero = arith.constant 0.0 : f16",
                             f"%mem_dim = arith.constant {d} : index\n"
                             "    %mem_zero = arith.constant 0.0 : f16")
    c128 = "%c128" if mode == "causal" else "%mem_c128"
    for old, new in ((f"%mem_seq_len, {c128})", "%mem_seq_len, %mem_dim)"),
                     (f"{c128}, %mem_seq_len)", "%mem_dim, %mem_seq_len)")):
        source = replace_checked(source, old, new, 2 if old.startswith("%mem_seq_len") else 1)

    # Use explicit batch/head coordinates. The B=1 templates' flattened
    # modulo expressions discard the batch coordinate when extended to B>1.
    views = {
        "arg0": ("0, (%block_id_z * 32 + %block_id_y + (%block_id_x * 16384) floordiv 524288) mod 32, (%block_id_x * 128) mod 4096, 0",
                 f"%block_id_z, %block_id_y, %block_id_x * {BM}, 0", (BM, d)),
        "arg1": ("0, (%block_id_z * 32 + %block_id_y + %arg4 floordiv 524288) mod 32, (%arg4 floordiv 4096) mod 128, %arg4 mod 4096",
                 "%block_id_z, %block_id_y, 0, %arg4", (d, BN)),
        "arg2": ("0, (%block_id_z * 32 + %block_id_y + (%arg4 * 128) floordiv 524288) mod 32, %arg4 mod 4096, 0",
                 "%block_id_z, %block_id_y, %arg4, 0", (BN, d)),
    }
    for arg, (old, new, (rows, cols)) in views.items():
        source = replace_checked(source, f"frisk.buffer_view %{arg}[{old}], ranges = [128, 128]",
                                 f"frisk.buffer_view %{arg}[{new}], ranges = [{rows}, {cols}]")
    source = replace_checked(source,
        "(0, (d2 * 32 + d1 + (d0 * 16384) floordiv 524288) mod 32, (d0 * 128) mod 4096, 0)",
        f"(d2, d1, d0 * {BM}, 0)")
    if mode == "noncausal":
        source = replace_checked(source, "affine.for %arg4 = 0 to 4096 step 128",
                                 f"affine.for %arg4 = 0 to {s} step {BN}")
        source = replace_checked(source, "attributes {frisk.block_warps",
                                 f"attributes {{frisk.attention_tiles = array<i64: {BK}, {BK}>, frisk.block_warps")
    # exp2-based softmax: exp(qk/sqrt(D)) = exp2(qk*log2(e)/sqrt(D)).
    # Preserve the original literal exactly for the original D.
    scale = "0.127531052" if d == 128 else f"{math.log2(math.e) / math.sqrt(d):.9e}"
    source = replace_checked(source, "%cst = arith.constant 0.127531052 : f32",
                             f"%cst = arith.constant {scale} : f32")
    config = dict(shape=[b, h, s, d], mode=mode, causal=mode == "causal",
                  BM=BM, BN=BN, BK=BK, gridDims=grid, blockDims=[THREADS, 1, 1],
                  kernel="Attn_p2", dtype="f16", bufferLayout="BHSD",
                  argumentOrder=["Q", "K", "V", "O"], template=str(template))
    header = (f"// BHSD = [{b}, {h}, {s}, {d}], mode = {mode}, BM/BN/BK = {BM}/{BN}/{BK}\n"
              f"// gridDims (x,y,z) = {grid}, blockDims (x,y,z) = [256, 1, 1]\n")
    return header + source, config


def parse_shape(value):
    try:
        shape = tuple(int(x) for x in value.lower().replace("x", ",").split(","))
    except ValueError:
        shape = ()
    if len(shape) != 4 or any(x <= 0 for x in shape):
        raise argparse.ArgumentTypeError("shape 格式为 B,H,S,D 或 BxHxSxD，均为正整数")
    return shape


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shape", "--bhsd", type=parse_shape)
    for dim in "bhsd":
        parser.add_argument(f"--{dim}", type=int)
    parser.add_argument("--mode", choices=("causal", "noncausal", "both"), default="both")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", "-o", type=Path, help="单个模式的 MLIR 路径")
    destination.add_argument("--output-dir", type=Path, default=Path.cwd(), help="默认当前目录")
    args = parser.parse_args(argv)
    if args.shape and any(getattr(args, dim) is not None for dim in "bhsd"):
        parser.error("--shape 不能与 --b/--h/--s/--d 混用")
    shape = args.shape or tuple(getattr(args, dim) if getattr(args, dim) is not None else default
                                for dim, default in zip("bhsd", (1, 32, 4096, 128)))
    modes = ("causal", "noncausal") if args.mode == "both" else (args.mode,)
    if args.output and len(modes) != 1:
        parser.error("--output 需要 --mode causal 或 --mode noncausal")
    try:
        outputs = []
        for mode in modes:
            ir, config = generate_ir(*shape, mode)
            path = (args.output or args.output_dir / f"blockIR_{mode}_{'x'.join(map(str, shape))}.mlir").resolve()
            launch_path = path.with_suffix(".launch.json")
            if path.suffix != ".mlir":
                raise ValueError("输出文件扩展名必须为 .mlir")
            if path in {(ROOT / f"blockIR_{m}.mlir").resolve() for m in FULL_D_VALUES}:
                raise ValueError("输出文件不能覆盖源模板")
            config["input"] = str(path)
            outputs.append((path, launch_path, ir, config))
        for path, launch_path, ir, config in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(ir)
            launch_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
            print(f"MLIR: {path}\nLaunch: {launch_path}\n"
                  f"gridDims={tuple(config['gridDims'])}, blockDims={tuple(config['blockDims'])}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
