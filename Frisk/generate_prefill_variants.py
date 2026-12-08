#!/usr/bin/env python3
"""Generate the measured FP16 causal GQA and SWA prefill inputs."""

import argparse
from pathlib import Path
import re

from generate_attention_ir import TEMPLATE, generate_ir, replace_once


LENGTHS = (1024, 2048, 4096)
VARIANTS = ("gqa", "swa")
QUERY_HEADS, KV_HEADS, DIM = 32, 8, 128
BN, BK, WINDOW = 128, 32, 512


def replace_literal(text, old, new):
    return replace_once(text, re.escape(old), new)


def grouped_query(text, sequence):
    # Keep the standalone kernel and declare its BHSD argument permutations.
    text = text.split("  func.func @Attn(", 1)[0] + text[text.index("  deepgengraph.kernel @Attn_p2("):]
    permutes = ("arg_permutes = [array<i64: 0, 2, 1, 3>, array<i64: 0, 2, 3, 1>, "
                "array<i64: 0, 2, 1, 3>, array<i64: 0, 2, 1, 3>], ")
    text = replace_literal(text, "attributes {frisk.arg_layouts", f"attributes {{{permutes}frisk.arg_layouts")
    full = f"tensor<1x{sequence}x{QUERY_HEADS}x{DIM}xf16>"
    kv = f"tensor<1x{sequence}x{KV_HEADS}x{DIM}xf16>"
    for arg in ("K", "V"):
        text = replace_literal(text, f"%{arg}: {full}", f"%{arg}: {kv}")
        text = replace_literal(text, f"%arg{arg}: !deepgengraph_triton.ptr<{full}>",
                               f"%arg{arg}: !deepgengraph_triton.ptr<{kv}>")
        text = replace_once(text, rf"(?m)^[ \t]*%p{arg} = [^\n]+",
                            lambda match: match[0].replace(full, kv))
        old_stride = QUERY_HEADS * DIM
        new_stride = KV_HEADS * DIM
        old_pair = f"1, {old_stride}" if arg == "K" else f"{old_stride}, 1"
        new_pair = f"1, {new_stride}" if arg == "K" else f"{new_stride}, 1"
        text = replace_once(text, rf"(block_ptr_of base = %arg{arg},[^\n]+)",
                            lambda match: match[0].replace(full, kv).replace(
                                f"stride = [{old_pair}]", f"stride = [{new_pair}]"))
    full_ptr, kv_ptr = (f"!deepgengraph_triton.ptr<{value}>" for value in (full, kv))
    text = replace_literal(text, "} : (" + ", ".join([full_ptr] * 4) + ") -> ()",
                           "} : (" + ", ".join([full_ptr, kv_ptr, kv_ptr, full_ptr]) + ") -> ()")
    text = replace_literal(text, "arg_dims = [2, 2, 2], res_dims = [2]",
                           "arg_dims = [2, -1, -1], res_dims = [2]")

    sd = sequence * DIM
    q_layout = f"strided<[{QUERY_HEADS * sd}, {sd}, {DIM}, 1]>"
    k_layout = f"strided<[{QUERY_HEADS * sd}, {sd}, 1, {DIM}]>"
    grouped_k = f"strided<[{KV_HEADS * sd}, {sd}, 1, {DIM}]>"
    grouped_v = f"strided<[{KV_HEADS * sd}, {sd}, {DIM}, 1]>"
    text = replace_literal(text,
                           f"frisk.arg_layouts = [{q_layout}, {k_layout}, {q_layout}, {q_layout}]",
                           f"frisk.arg_layouts = [{q_layout}, {grouped_k}, {grouped_v}, {q_layout}]")
    text = replace_literal(text, "%qStart = arith.muli %bx, %cBM : index",
                           f"%headsPerGroup = arith.constant {QUERY_HEADS // KV_HEADS} : index\n"
                           f"      %cKVHSD = arith.constant {KV_HEADS * sd} : index\n"
                           "      %kvBatchBase = arith.muli %bz, %cKVHSD : index\n"
                           "      %kvHead = arith.divui %by, %headsPerGroup : index\n"
                           "      %kvHeadOffset = arith.muli %kvHead, %cSD : index\n"
                           "      %kvHeadBase = arith.addi %kvBatchBase, %kvHeadOffset : index\n"
                           "      %qStart = arith.muli %bx, %cBM : index")
    for offset in ("n", "vRowOffset"):
        text = replace_literal(text, f"arith.addi %headBase, %{offset} : index",
                               f"arith.addi %kvHeadBase, %{offset} : index")
    return text


def sliding_window(text, sequence):
    # With BM == BN, start at max(0, query tile - WINDOW / BN).
    tiles = sequence // BN
    prefix = " + ".join(f"((d0 + {tiles - boundary}) floordiv {tiles})"
                        for boundary in range(1, WINDOW // BN + 1))
    mask = f"tensor<{sequence}x{sequence}xf32>"
    text = replace_once(text, r"(?m)^    %0 = deepgengraph.trilu[^\n]+",
                        lambda match: match[0] +
                        f"\n    %expired = deepgengraph.trilu diagonal = {-WINDOW}, is_upper = false, "
                        f"shape = [{sequence}, {sequence}], val = 0xFF800000 : f32\n"
                        f"    %band = deepgengraph.add %0, %expired : ({mask}, {mask}) -> {mask}")
    text = replace_literal(text, "%6 = deepgengraph.add %5, %0", "%6 = deepgengraph.add %5, %band")
    text = replace_literal(text, "%keyEnd = arith.addi %qStart, %cBM : index",
                           f"%window = arith.constant {WINDOW} : index\n"
                           f"      %firstTile = affine.apply affine_map<(d0) -> ((d0 - ({prefix})) * {BN})>(%bx)\n"
                           "      %keyEnd = arith.addi %qStart, %cBM : index")
    text = replace_literal(text, "scf.for %n = %c0 to %keyEnd", "scf.for %n = %firstTile to %keyEnd")

    # For these sequence lengths a negative q-k wraps beyond WINDOW in u32.
    text = replace_literal(
        text,
        "%nextRow = arith.addi %qi, %c1 : index\n"
        "          %future = arith.cmpi ule, %nextRow, %ki : index\n"
        "          %maskValue = scf.if %future -> (f32) {",
        "%query32 = arith.index_cast %qi : index to i32\n"
        "          %key32 = arith.index_cast %ki : index to i32\n"
        f"          %window32 = arith.constant {WINDOW} : i32\n"
        "          %distance = arith.subi %query32, %key32 : i32\n"
        "          %invalid = arith.cmpi uge, %distance, %window32 : i32\n"
        "          %maskValue = scf.if %invalid -> (f32) {",
    )
    # A row may be entirely masked in the first key tile. Its running maximum
    # starts at a finite value so the numerator and denominator stay zero.
    return replace_literal(text, "%maxInitValue = arith.constant dense<0xFF800000>",
                           "%maxInitValue = arith.constant dense<0xFF7FFFFF>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--sequence", nargs="+", type=int, choices=LENGTHS, default=LENGTHS)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    template = TEMPLATE.read_text()
    for variant in args.variant:
        for sequence in args.sequence:
            bm = 64 if variant == "gqa" and sequence == 1024 else 128
            text, _ = generate_ir(template, bm, BN, BK, b=1, h=QUERY_HEADS, s=sequence, d=DIM)
            if variant == "gqa":
                text = grouped_query(text, sequence)
            else:
                text = sliding_window(text, sequence)
            output = args.output_dir / f"{variant}-s{sequence}.mlir"
            output.write_text(text)
            print(output.resolve())


if __name__ == "__main__":
    main()
