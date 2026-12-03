// Audit type-level support with the REGISTERED dialects (not kernel execution).
// Run from the repository root:
//   Frisk/build/src/test/ThreadTilingTest Frisk/src/test/test_dynamic_shape_ops.mlir --split-input-file --verify-diagnostics -o /dev/null
// The negative cases document current limitations; revise them when fixed.

func.func @dynamic_shape_positive(%q: tensor<?x64xf16>, %k: tensor<?x64xf16>) -> tensor<?x1xf32> {
  %kt = deepgengraph.permute %k, dims = [1, 0] : (tensor<?x64xf16>) -> tensor<64x?xf16>
  %score = deepgengraph.precise_dot_op %q, %kt, acc = f32 : (tensor<?x64xf16>, tensor<64x?xf16>) -> tensor<?x?xf32>
  %ex = deepgengraph.exp2 %score : (tensor<?x?xf32>) -> tensor<?x?xf32>
  %sum = deepgengraph.reduce(%ex), dim = 1, op = ADD, keep_dim = true : (tensor<?x?xf32>) -> tensor<?x1xf32>
  return %sum : tensor<?x1xf32>
}

func.func @dynamic_pointer(%a: tensor<?x64xf16>) -> tensor<?x64xf16> {
  %p = deepgengraph_triton.ptr_of %a : (tensor<?x64xf16>) -> !deepgengraph_triton.ptr<tensor<?x64xf16>>
  %r = deepgengraph_triton.tensor_from %p : (!deepgengraph_triton.ptr<tensor<?x64xf16>>) -> tensor<?x64xf16>
  return %r : tensor<?x64xf16>
}

func.func @equal_dynamic_shapes(%a: tensor<?x64xf32>, %b: tensor<?x64xf32>) -> tensor<?x64xf32> {
  // Caller must still ensure runtime shapes are equal; '?' is not a symbol
  // proving that independent tensor dimensions have the same runtime value.
  %r = deepgengraph.add %a, %b : (tensor<?x64xf32>, tensor<?x64xf32>) -> tensor<?x64xf32>
  return %r : tensor<?x64xf32>
}

// -----

func.func @dynamic_broadcast_bug(%a: tensor<?x64xf32>, %b: tensor<1x64xf32>) -> tensor<?x64xf32> {
  // std::max(dynamic-sentinel, 1) incorrectly produces 1 for the first axis.
  // expected-error @+1 {{result shape should be}}
  %r = deepgengraph.add %a, %b : (tensor<?x64xf32>, tensor<1x64xf32>) -> tensor<?x64xf32>
  return %r : tensor<?x64xf32>
}

// -----

func.func @mixed_dynamic_static_contracting_dim(%a: tensor<32x?xf16>, %b: tensor<64x32xf16>) -> tensor<32x32xf32> {
  // The inference compares dimensions literally; it does not accept a runtime
  // assertion that the unknown contracting dimension equals 64.
  // expected-error @+2 {{doesn't match}}
  // expected-error @+1 {{failed to infer returned types}}
  %r = deepgengraph.precise_dot_op %a, %b, acc = f32 : (tensor<32x?xf16>, tensor<64x32xf16>) -> tensor<32x32xf32>
  return %r : tensor<32x32xf32>
}
