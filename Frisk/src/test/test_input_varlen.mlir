// Runtime per-sequence lengths, fixed padded BHSD storage.
// This is a registered-dialect INPUT / lowering regression, NOT a working GPU
// kernel on the current Frisk pipeline. No --allow-unregistered-dialect needed.
// Verify from repository root:
//   Frisk/build/src/test/ThreadTilingTest Frisk/src/test/test_input_varlen.mlir -o /dev/null
// Current lowering blocker: SCFForToAffineFor/GetExprOfValue cannot translate
// the runtime upper bound produced by index_cast(tensor.extract(block_load)).
// Scalar metadata extraction and runtime mask captures also need lowering work.
// Reproduce the blocker (current assertion-enabled FriskExe aborts):
//   Frisk/build/src/FriskExe --input=Frisk/src/test/test_input_varlen.mlir --output=/tmp/varlen.ll --math=mmac --llvm-opt=0 --threads=128 --block-warps=2,1 --wmma-layout=3.2 --fuse-mask-add=0 --uniform-masks=0
//
// Q/K/V/O: [B=2,H=1,capacity=256,D=64], contiguous BHSD, BM=BN=32.
// QLens/KVLens: [2,1] i32 (rank two to use the existing block_load interface).
// Each batch item must satisfy 0 <= q_len <= kv_len <= 256.
// Q represents the LAST q_len positions of K/V: past_len = kv_len - q_len.
// Causal visibility: key_position <= past_len + local_query_position.
// Examples, each vector listed in batch order:
//   prefill/tails: QLens=[33,127], KVLens=[33,127]
//   chunk/decode:  QLens=[17,1],   KVLens=[129,255]
//   empty item:    QLens=[0,31],   KVLens=[0,65]
//   tile edges:   QLens=[32,33],  KVLens=[64,65]
// Launch (x,y,z)=(8,1,2). Entire inactive query blocks are skipped.
// All capacity storage must be allocated; initialize padding Q/K/V to zero.
// Full tile loads stay within capacity (256 is divisible by BM and BN).
// Only O[b,0,:q_len,:] is meaningful: the last active block ALSO writes padded
// query rows up to ceildiv(q_len,32)*32. Padding is not promised unchanged.
// There is no masked IO here. Scores exclude invalid keys before softmax;
// zero-filled keys alone would not suffice. Dummy query rows retain key 0,
// avoiding all-masked first rows. q_len=0 skips the loop and normalization.
// Finite inputs/scores required. K/V cache must already include the current Q.
// This is padded varLen, not packed cu_seqlens, and does not require tensor<?>.

!storage = tensor<2x1x256x64xf16>
!lengths = tensor<2x1xi32>
!global = !deepgengraph_triton.ptr<tensor<2x1x256x64xf16>>
!metadata = !deepgengraph_triton.ptr<tensor<2x1xi32>>
!tileptr = !deepgengraph_triton<block_ptr{tensor<32x64xf16>}>
!ktileptr = !deepgengraph_triton<block_ptr{tensor<64x32xf16>}>
!lenptr = !deepgengraph_triton<block_ptr{tensor<1x1xi32>}>

module {
  deepgengraph.kernel @Attn_p2(
      %Q: !storage, %K: !storage, %V: !storage,
      %QLens: !lengths, %KVLens: !lengths) -> !storage {
    %pQ = deepgengraph_triton.ptr_of %Q : (!storage) -> !global
    %pK = deepgengraph_triton.ptr_of %K : (!storage) -> !global
    %pV = deepgengraph_triton.ptr_of %V : (!storage) -> !global
    %pQL = deepgengraph_triton.ptr_of %QLens : (!lengths) -> !metadata
    %pKL = deepgengraph_triton.ptr_of %KVLens : (!lengths) -> !metadata
    %pO = deepgengraph_triton.empty_ptr type = !storage : !global
    // Device region entry coordinates are [z,y,x].
    deepgengraph_triton.device_kernel args = [%pQ, %pK, %pV, %pQL, %pKL, %pO], grid = [2, 1, 8] {
    ^bb0(%bz: index, %by: index, %bx: index,
         %q: !global, %k: !global, %v: !global,
         %ql: !metadata, %kl: !metadata, %o: !global):
      %c0 = arith.constant 0 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %c16384 = arith.constant 16384 : index
      %zero = arith.constant 0.0 : f32
      %negInf = arith.constant 0xFF800000 : f32
      // log2(e)/sqrt(64); scale Q in f16, accumulate QK and PV in f32.
      %scale32 = arith.constant dense<0.18033688> : tensor<1xf32>
      %scale = deepgengraph.convert %scale32, type = f16 : (tensor<1xf32>) -> tensor<1xf16>
      %qlp = deepgengraph_triton.block_ptr_of base = %ql, base_offset = %bz, shape = [2, 1], stride = [1, 1], offset = [0, 0], block_shape = [1, 1], order = [1, 0] : (!metadata, index) -> !lenptr
      %klp = deepgengraph_triton.block_ptr_of base = %kl, base_offset = %bz, shape = [2, 1], stride = [1, 1], offset = [0, 0], block_shape = [1, 1], order = [1, 0] : (!metadata, index) -> !lenptr
      %qlt = deepgengraph_triton.block_load %qlp : (!lenptr) -> tensor<1x1xi32>
      %klt = deepgengraph_triton.block_load %klp : (!lenptr) -> tensor<1x1xi32>
      %qli = tensor.extract %qlt[%c0, %c0] : tensor<1x1xi32>
      %kli = tensor.extract %klt[%c0, %c0] : tensor<1x1xi32>
      %qLen = arith.index_cast %qli : i32 to index
      %kvLen = arith.index_cast %kli : i32 to index
      %qStart = arith.muli %bx, %c32 : index
      %active = arith.cmpi ult, %qStart, %qLen : index
      scf.if %active {
        %past = arith.subi %kvLen, %qLen : index
        %batchBase = arith.muli %bz, %c16384 : index
        %qOffset = arith.muli %qStart, %c64 : index
        %qBase = arith.addi %batchBase, %qOffset : index
        %qp = deepgengraph_triton.block_ptr_of base = %q, base_offset = %qBase, shape = [256, 64], stride = [64, 1], offset = [0, 0], block_shape = [32, 64], order = [1, 0] : (!global, index) -> !tileptr
        %op = deepgengraph_triton.block_ptr_of base = %o, base_offset = %qBase, shape = [256, 64], stride = [64, 1], offset = [0, 0], block_shape = [32, 64], order = [1, 0] : (!global, index) -> !tileptr
        %qt = deepgengraph_triton.block_load %qp : (!tileptr) -> tensor<32x64xf16>
        %qs = deepgengraph.mul %qt, %scale : (tensor<32x64xf16>, tensor<1xf16>) -> tensor<32x64xf16>
        %kp = deepgengraph_triton.block_ptr_of base = %k, base_offset = %batchBase, shape = [64, 256], stride = [1, 64], offset = [0, 0], block_shape = [64, 32], order = [0, 1] : (!global, index) -> !ktileptr
        %vp = deepgengraph_triton.block_ptr_of base = %v, base_offset = %batchBase, shape = [256, 64], stride = [64, 1], offset = [0, 0], block_shape = [32, 64], order = [1, 0] : (!global, index) -> !tileptr
        %accZero = deepgengraph.zero shape = [32, 64], type = f32 : () -> tensor<32x64xf32>
        %rowZero = deepgengraph.zero shape = [32, 1], type = f32 : () -> tensor<32x1xf32>
        %maxInit = arith.constant dense<0xFF800000> : tensor<1xf32>
        %rowNegInf = deepgengraph.add %rowZero, %maxInit : (tensor<32x1xf32>, tensor<1xf32>) -> tensor<32x1xf32>
        // Runtime trip count, with fixed-size tiles. Visiting all valid K/V
        // keeps the example simple; the causal mask determines visibility.
        %loop:5 = scf.for %n = %c0 to %kvLen step %c32
            iter_args(%pk = %kp, %pv = %vp, %acc = %accZero,
                      %sum = %rowZero, %max = %rowNegInf)
            -> (!ktileptr, !tileptr, tensor<32x64xf32>, tensor<32x1xf32>, tensor<32x1xf32>) {
          %kt = deepgengraph_triton.block_load %pk : (!ktileptr) -> tensor<64x32xf16>
          %vt = deepgengraph_triton.block_load %pv : (!tileptr) -> tensor<32x64xf16>
          %score = deepgengraph.precise_dot_op %qs, %kt, acc = f32 : (tensor<32x64xf16>, tensor<64x32xf16>) -> tensor<32x32xf32>
          %mask = deepgengraph.mask starts = [%qStart, %n], sizes = [32, 32], type = f32 {
          ^bb0(%qi: index, %ki: index):
            %absoluteQ = arith.addi %past, %qi : index
            %future = arith.cmpi ugt, %ki, %absoluteQ : index
            %padding = arith.cmpi uge, %ki, %kvLen : index
            %excluded = arith.ori %future, %padding : i1
            %value = arith.select %excluded, %negInf, %zero : f32
            deepgengraph.mask_yield %value : f32
          } : (index, index) -> tensor<32x32xf32>
          %masked = deepgengraph.add %score, %mask : (tensor<32x32xf32>, tensor<32x32xf32>) -> tensor<32x32xf32>
          %nextMax = deepgengraph.reduce(%masked, init = %max), dim = 1, op = MAX, keep_dim = true : (tensor<32x32xf32>, tensor<32x1xf32>) -> tensor<32x1xf32>
          %delta = deepgengraph.sub %max, %nextMax : (tensor<32x1xf32>, tensor<32x1xf32>) -> tensor<32x1xf32>
          %alpha = deepgengraph.exp2 %delta : (tensor<32x1xf32>) -> tensor<32x1xf32>
          %shifted = deepgengraph.sub %masked, %nextMax : (tensor<32x32xf32>, tensor<32x1xf32>) -> tensor<32x32xf32>
          %weights = deepgengraph.exp2 %shifted : (tensor<32x32xf32>) -> tensor<32x32xf32>
          %scaledSum = deepgengraph.mul %sum, %alpha : (tensor<32x1xf32>, tensor<32x1xf32>) -> tensor<32x1xf32>
          %nextSum = deepgengraph.reduce(%weights, init = %scaledSum), dim = 1, op = ADD, keep_dim = true : (tensor<32x32xf32>, tensor<32x1xf32>) -> tensor<32x1xf32>
          %p = deepgengraph.convert %weights, type = f16 : (tensor<32x32xf32>) -> tensor<32x32xf16>
          %product = deepgengraph.precise_dot_op %p, %vt, acc = f32 : (tensor<32x32xf16>, tensor<32x64xf16>) -> tensor<32x64xf32>
          %scaledAcc = deepgengraph.mul %acc, %alpha : (tensor<32x64xf32>, tensor<32x1xf32>) -> tensor<32x64xf32>
          %nextAcc = deepgengraph.add %scaledAcc, %product : (tensor<32x64xf32>, tensor<32x64xf32>) -> tensor<32x64xf32>
          %nextK = deepgengraph_triton.block_advance %pk, offsets = [0, 32] : (!ktileptr) -> !ktileptr
          %nextV = deepgengraph_triton.block_advance %pv, offsets = [32, 0] : (!tileptr) -> !tileptr
          scf.yield %nextK, %nextV, %nextAcc, %nextSum, %nextMax : !ktileptr, !tileptr, tensor<32x64xf32>, tensor<32x1xf32>, tensor<32x1xf32>
        }
        %normalized = deepgengraph.div %loop#2, %loop#3 : (tensor<32x64xf32>, tensor<32x1xf32>) -> tensor<32x64xf32>
        %result = deepgengraph.convert %normalized, type = f16 : (tensor<32x64xf32>) -> tensor<32x64xf16>
        deepgengraph_triton.block_store %op, %result : (!tileptr, tensor<32x64xf16>) -> ()
      }
      deepgengraph_triton.device_yield
    } : (!global, !global, !global, !metadata, !metadata, !global) -> ()
    %result = deepgengraph_triton.tensor_from %pO : (!global) -> !storage
    deepgengraph.return %result : !storage
  }
}
