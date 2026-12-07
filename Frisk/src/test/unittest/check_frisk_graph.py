#!/usr/bin/env python3
"""Exercise registered FriskGraph operations, diagnostics and memory effects.

Build: cmake --build Frisk/build --target FriskGraphOpt -j2
Run:   python3 Frisk/src/test/unittest/check_frisk_graph.py
No Graph-to-BlockIR lowering or GPU execution is claimed by these tests.
"""
import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[4]


def run(tool, source, *args, error=None):
    result = subprocess.run(
        [str(tool), *args], input=source, text=True,
        capture_output=True, timeout=30,
    )
    if error is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0 and error in result.stderr, (
            error, result.returncode, result.stderr
        )
    return result.stdout


def function(args, body):
    return f"module {{ func.func @test({args}) {{\n{body}\nreturn\n}} }}"


def binary(lhs="tensor<4x8xf32>", rhs="tensor<4x1xf32>",
           result="tensor<4x8xf32>", op="add"):
    return function(f"%a: {lhs}, %b: {rhs}",
                    f"%r = friskgraph.{op} %a, %b : ({lhs}, {rhs}) -> {result}")


def gemm(a="tensor<4x8xf16>", b="tensor<8x16xf16>",
         acc="tensor<4x16xf32>", out="tensor<4x16xf32>", attrs=""):
    return function(f"%a: {a}, %b: {b}, %c: {acc}",
                    f"%r = friskgraph.gemm %a, %b, %c {attrs} : ({a}, {b}, {acc}) -> {out}")


def softmax(scores="tensor<4x8xf32>", row="tensor<4x1xf32>",
            acc="tensor<4x16xf32>", attrs="", weights=None, scaled=None):
    weights, scaled = weights or scores, scaled or acc
    return function(f"%s: {scores}, %l: {row}, %m: {row}, %a: {acc}", f"""
      %r:4 = friskgraph.online_softmax %s, %l, %m, %a {attrs}
        : ({scores}, {row}, {row}, {acc}) -> ({weights}, {row}, {row}, {scaled})
    """)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool", type=Path,
                        default=ROOT / "Frisk/build/src/test/FriskGraphOpt")
    args = parser.parse_args()
    tool = args.tool
    fixture = (ROOT / "Frisk/src/test/frisk_graph_causal_dynshape.mlir").read_text()
    printed = run(tool, fixture)
    assert run(tool, printed) == printed, "custom assembly round-trip changed"
    generic = run(tool, fixture, "--mlir-print-op-generic")
    assert run(tool, generic) == printed, "generic assembly round-trip changed"
    # Exercise op properties/operand segments through bytecode as well.
    encoded = subprocess.run([str(tool), "--emit-bytecode"], input=fixture.encode(),
                             capture_output=True, timeout=30)
    assert encoded.returncode == 0, encoded.stderr
    decoded = subprocess.run([str(tool)], input=encoded.stdout,
                             capture_output=True, timeout=30)
    assert decoded.returncode == 0 and decoded.stdout.decode() == printed, decoded.stderr
    run(tool, fixture, "--canonicalize", "--cse", "--verify-each")
    print("PASS complete dynamic attention: text/generic/bytecode round-trips and optimization")

    valid = [
        *[binary(op=op) for op in ("add", "sub", "mul", "div", "max")],
        binary(rhs="f32"), binary(lhs="f32", rhs="tensor<4x8xf32>"),
        binary(lhs="tensor<4x1xf32>", rhs="tensor<1x8xf32>"),
        gemm(), gemm(a="tensor<8x4xf16>", b="tensor<16x8xf16>",
                     attrs="{transA = true, transB = true}"),
        gemm(a="tensor<4x8xbf16>", b="tensor<8x16xbf16>"),
        softmax(),
        function("%x: tensor<4x8xf32>", """
          %a = friskgraph.reduce %x {axis = 0 : i64, kind = "add"} : (tensor<4x8xf32>) -> tensor<1x8xf32>
          %b = friskgraph.reduce %x {axis = 1 : i64, kind = "max"} : (tensor<4x8xf32>) -> tensor<4x1xf32>
          %e = friskgraph.exp2 %x : tensor<4x8xf32>
        """),
        function("%a: tensor<4x8xf16>, %b: tensor<8x16xf16>", """
          %r = friskgraph.matmul %a, %b : (tensor<4x8xf16>, tensor<8x16xf16>) -> tensor<4x16xf32>
        """),
    ]
    failures = [
        (binary(rhs="tensor<3x1xf32>"), "incompatible broadcast dimensions"),
        (binary(result="tensor<4x1xf32>"), "exact broadcast shape"),
        (binary(rhs="f16"), "matching element types"),
        (binary(lhs="f32", rhs="f32", result="tensor<1x1xf32>"), "at least one tile"),
        (binary(lhs="tensor<?x8xf32>"), "positive static unencoded 2D tile"),
        (binary(lhs="tensor<0x8xf32>"), "positive static unencoded 2D tile"),
        (binary(lhs="vector<4x8xf32>"), "positive static unencoded 2D tile"),
        (binary(lhs="memref<4x8xf32, 3>"), "positive static unencoded 2D tile"),
        (binary(lhs="tensor<4x8xf32, \"placement\">"), "positive static unencoded 2D tile"),
        (gemm(b="tensor<7x16xf16>"), "mismatched contracting dimensions"),
        (gemm(out="tensor<4x16xf16>"), "accumulator and result types"),
        (gemm(acc="tensor<5x16xf32>", out="tensor<5x16xf32>"), "matrix product"),
        (gemm(b="tensor<8x16xf32>"), "matching lhs/rhs"),
        (gemm(a="tensor<4x8xf32>", b="tensor<8x16xf32>",
              acc="tensor<4x16xf16>", out="tensor<4x16xf16>"), "accumulation type"),
        (gemm(a="tensor<4x8xbf16>", b="tensor<8x16xbf16>",
              acc="tensor<4x16xf16>", out="tensor<4x16xf16>"), "accumulation type"),
        (softmax(row="tensor<4x2xf32>"), "sum/max states"),
        (softmax(row="tensor<4xf32>"), "positive static unencoded 2D tile"),
        (softmax(acc="tensor<5x16xf32>"), "accumulators"),
        (softmax(weights="tensor<4x9xf32>"), "weights type"),
        (softmax(scaled="tensor<4x17xf32>"), "accumulators"),
        (softmax(attrs="{axis = 0 : i64}"), "axis must be 1"),
        (softmax(attrs='{exp_mode = "e"}'), "exp_mode"),
        (softmax(scores="tensor<4x8xf16>"), "positive static unencoded 2D tile"),
        (function("%s: f16", "%r = friskgraph.full %s : (f16) -> tensor<4x8xf32>"),
         "scalar and tile element types"),
        (function("%s: f32", "%r = friskgraph.cast %s : (f32) -> tensor<4x8xf32>"),
         "scalar versus tile"),
        (function("%s: tensor<4x8xf32>", "%r = friskgraph.cast %s : (tensor<4x8xf32>) -> tensor<8x4xf16>"),
         "preserve the tile shape"),
    ]
    for attrs, result, error in [
        ('axis = 2 : i64, kind = "max"', "tensor<4x1xf32>", "axis must be"),
        ('axis = 1 : i64, kind = "sum"', "tensor<4x1xf32>", "kind must be"),
        ('axis = 1 : i64, kind = "max"', "tensor<4x2xf32>", "retain the reduced dimension"),
        ('axis = 1 : i64, kind = "max"', "tensor<4x1xf16>", "element types"),
    ]:
        failures.append((function("%x: tensor<4x8xf32>",
                         f"%r = friskgraph.reduce %x {{{attrs}}} : (tensor<4x8xf32>) -> {result}"), error))

    io = function("%b: memref<1x?x8xf16, 1>, %z: index, %n: index, %zero: f16", """
      %mask = friskgraph.mem_mask(%z, %z, %n, %n) : tensor<4x8xi1>
      %x = friskgraph.load %b[%z, %z, %z] mask %mask : tensor<4x8xi1> other %zero : f16
        : memref<1x?x8xf16, 1> -> tensor<4x8xf16>
      friskgraph.store %x, %b[%z, %z, %z] mask %mask : tensor<4x8xi1>
        : tensor<4x8xf16>, memref<1x?x8xf16, 1>
    """)
    valid.extend([io, io.replace(", 1>", ", 3>")])
    failures.extend([
        (io.replace("[%z, %z, %z]", "[%z, %z]", 1), "one start index"),
        (io.replace(" other %zero : f16", ""), "masked load requires other"),
        (io.replace(" mask %mask : tensor<4x8xi1>", "", 1), "unmasked load forbids other"),
        (io.replace("tensor<4x8xi1>", "tensor<4x7xi1>"), "mask shape"),
        (io.replace("%zero: f16", "%zero: f32").replace("other %zero : f16", "other %zero : f32"), "other must have"),
        (io.replace(", 1>", ">"), "buffer in memory space"),
        (io.replace("memref<1x?x8xf16, 1>", "memref<1x?x8xf32, 1>"), "buffer and tile element types"),
        (io.replace("friskgraph.store %x, %b[%z, %z, %z]", "friskgraph.store %x, %b[%z, %z]"), "one start index"),
        (function("%b: memref<4x8xf16, 1>, %z: index, %zero: f16, %mask: tensor<4x8xi1>", """
          %x = friskgraph.load %b[%z, %z] mask %mask : tensor<4x8xi1> other %zero : f16
            : memref<4x8xf16, 1> -> tensor<4x8xf16>
        """), "produced directly by friskgraph.mem_mask"),
    ])

    shared = function("%z: index, %v: tensor<4x8xf32>", """
      %b = friskgraph.alloc_shm {alignment = 32 : i64} : memref<4x8xf32, 3>
      friskgraph.store %v, %b[%z, %z] : tensor<4x8xf32>, memref<4x8xf32, 3>
      %x = friskgraph.load %b[%z, %z] : memref<4x8xf32, 3> -> tensor<4x8xf32>
    """)
    valid.append(shared)
    for alignment in ("0", "3", "-16", "-9223372036854775808"):
        failures.append((shared.replace("32 : i64", f"{alignment} : i64"), "positive power of two"))
    failures.extend([
        (shared.replace("memref<4x8xf32, 3>", "memref<?x8xf32, 3>"), "static identity-layout"),
        (shared.replace("memref<4x8xf32, 3>", "memref<4x8xf32, 1>"), "static identity-layout"),
        (shared.replace("memref<4x8xf32, 3>", "memref<0x8xf32, 3>"), "allocation extents"),
    ])

    mask = function("%z: index, %f: f32, %b: memref<4x8xf32, 3>", """
      %r = friskgraph.mask(%z, %z) {
      ^bb0(%i: index, %j: index):
        friskgraph.mask_yield %f : f32
      } : tensor<4x8xf32>
    """)
    valid.append(mask)
    failures.extend([
        (mask.replace("%j: index", "%j: i32"), "two index arguments"),
        (mask.replace("%f: f32", "%f: f16").replace("%f : f32", "%f : f16"), "result element type"),
        (mask.replace("friskgraph.mask_yield", "%read = memref.load %b[%i, %j] : memref<4x8xf32, 3>\nfriskgraph.mask_yield"),
         "expected no memory effects"),
    ])
    for source in valid:
        run(tool, source)
    for source, error in failures:
        run(tool, source, error=error)
    print(f"PASS {len(valid)} positive and {len(failures)} negative verifier cases")

    # An intervening possibly aliasing store must prevent load CSE. Returned
    # tiles keep both snapshots alive; unused stores also must not be deleted.
    effects = """module {
      func.func @snapshots(%b: memref<4x8xf32, 1>, %v: tensor<4x8xf32>, %z: index)
          -> (tensor<4x8xf32>, tensor<4x8xf32>) {
        %before = friskgraph.load %b[%z, %z] : memref<4x8xf32, 1> -> tensor<4x8xf32>
        friskgraph.store %v, %b[%z, %z] : tensor<4x8xf32>, memref<4x8xf32, 1>
        %after = friskgraph.load %b[%z, %z] : memref<4x8xf32, 1> -> tensor<4x8xf32>
        return %before, %after : tensor<4x8xf32>, tensor<4x8xf32>
      }
    }"""
    optimized = run(tool, effects, "--canonicalize", "--cse", "--verify-each")
    assert optimized.count("friskgraph.load") == 2, optimized
    assert optimized.count("friskgraph.store") == 1, optimized
    allocations = """module {
      func.func @allocations(%x: tensor<4x8xf32>, %y: tensor<4x8xf32>, %z: index)
          -> (tensor<4x8xf32>, tensor<4x8xf32>) {
        %a = friskgraph.alloc_shm : memref<4x8xf32, 3>
        %b = friskgraph.alloc_shm : memref<4x8xf32, 3>
        friskgraph.store %x, %a[%z, %z] : tensor<4x8xf32>, memref<4x8xf32, 3>
        friskgraph.store %y, %b[%z, %z] : tensor<4x8xf32>, memref<4x8xf32, 3>
        %first = friskgraph.load %a[%z, %z] : memref<4x8xf32, 3> -> tensor<4x8xf32>
        %second = friskgraph.load %b[%z, %z] : memref<4x8xf32, 3> -> tensor<4x8xf32>
        return %first, %second : tensor<4x8xf32>, tensor<4x8xf32>
      }
    }"""
    optimized = run(tool, allocations, "--cse")
    assert optimized.count("friskgraph.alloc_shm") == 2, optimized
    print("PASS read/write/allocation effects survive CSE correctly")


if __name__ == "__main__":
    main()
