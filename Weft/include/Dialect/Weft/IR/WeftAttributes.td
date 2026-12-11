#ifndef WEFT_ATTRIBUTES_TD
#define WEFT_ATTRIBUTES_TD

include "Dialect/Weft/IR/WeftDialect.td"
include "Dialect/Weft/IR/WeftEnums.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"

def MemorySpaceAttr : EnumAttr<Weft_Dialect, MemorySpaceEnum, "memory_space"> {
    let cppNamespace = "::mlir::weft";
}

def DeviceKindAttr : EnumAttr<Weft_Dialect, DeviceKindEnum, "device"> {
    let cppNamespace = "::mlir::weft";
}

def GemmWarpPolicyAttr : EnumAttr<Weft_Dialect, GemmWarpPolicyEnum, "gemm_warp_policy"> {
    let cppNamespace = "::mlir::weft";
    let summary = "GEMM warp partitioning policy";
}

def LayoutAttr : AttrDef<Weft_Dialect, "Layout"> {
    let cppNamespace = "::mlir::weft";
    let summary = "Describes a logical-to-physical mapping for tile layouts";
    let mnemonic = "layout";
    let assemblyFormat = "`<` $inputShape `,` $forwardIndex (`,` $forwardThread^)? (`,` $replicateSize^)? `>`";

    let parameters = (ins
        AttrParameter<"::mlir::DenseI64ArrayAttr", "input shape">:$inputShape,
        AttrParameter<"::mlir::AffineMapAttr", "forward index mapping">:$forwardIndex,
        OptionalParameter<"::mlir::AffineMapAttr", "thread mapping">:$forwardThread,
        OptionalParameter<"::mlir::IntegerAttr", "replication factor">:$replicateSize
    );
}

def GPUSwizzleAttr : AttrDef<Weft_Dialect, "GPUSwizzle"> {
  let cppNamespace = "::mlir::weft";
  let summary = "GPU shared-memory swizzle parameters";
  let mnemonic = "gpu_swizzle";

  let parameters = (ins
    "int32_t":$groupBits,
    "int32_t":$elementShift,
    "int32_t":$baseShift
  );

  let assemblyFormat = "`<` $groupBits `,` $elementShift `,` $baseShift `>`";
}


// ------------- Layouts -------------
def SharedSwizzleLayoutAttr : AttrDef<Weft_Dialect, "SharedSwizzleLayout", [
    DeclareAttrInterfaceMethods<MemRefLayoutAttrInterface,
                                ["getAffineMap", "verifyLayout"]>
]> {
  let cppNamespace = "::mlir::weft";
  let summary = "GPU shared-memory swizzle layout( NV 下有 32B 64B 128B swizzle)";
  let mnemonic = "sm_swizzle";

  let parameters = (ins
    "int32_t":$groupBits,
    "int32_t":$elementShift,
    "int32_t":$baseShift
  );

  let assemblyFormat = "`<` $groupBits `,` $elementShift `,` $baseShift `>`";
}

def DotOperandLayoutAttr : AttrDef<Weft_Dialect, "DotOperandLayout", [
    DeclareAttrInterfaceMethods<MemRefLayoutAttrInterface,
                                ["getAffineMap", "verifyLayout"]>
]> {
    let cppNamespace = "::mlir::weft";
    let summary = "tile级别矩阵乘时, 寄存器上 ab fragment 的layout(如果为 nvidia wgmma_ss, 则应选择 shared_swizzle layout, 而非这个)";
    let mnemonic = "dot_operand";

    let parameters = (ins
    "int32_t" : $warp_id,
    "int32_t" : $lane_id,
    "int32_t" : $reg_id,
    ArrayRefParameter<"int32_t"> : $inst_mnk
    );

    let assemblyFormat = "`<` $warp_id `,` $lane_id `,` $reg_id `,` $inst_mnk `>`";
}

def DotAccumLayoutAttr : AttrDef<Weft_Dialect, "DotAccumLayout", [
    DeclareAttrInterfaceMethods<MemRefLayoutAttrInterface,
                                ["getAffineMap", "verifyLayout"]>
]> {
    let cppNamespace = "::mlir::weft";
    let summary = "tile级别矩阵乘时, 寄存器上 accumulator 的layout";
    let mnemonic = "dot_acc";

    let parameters = (ins
    "int32_t" : $warp_id,
    "int32_t" : $lane_id,
    "int32_t" : $reg_id,
    ArrayRefParameter<"int32_t"> : $inst_mnk
    );
    let assemblyFormat = "`<` $warp_id `,` $lane_id `,` $reg_id `,` $inst_mnk `>`";
}

def NaiveLayoutAttr : AttrDef<Weft_Dialect, "NaiveLayout", [
    DeclareAttrInterfaceMethods<MemRefLayoutAttrInterface,
                                ["getAffineMap", "verifyLayout"]>
]> {
    let cppNamespace = "::mlir::weft";
    let summary = "无要求的普通 layout";
    let mnemonic = "naive_distributed";

    let parameters = (ins
    "int32_t" : $warp_id,
    "int32_t" : $lane_id,
    "int32_t" : $reg_id
    );
    let assemblyFormat = "`<` $warp_id `,` $lane_id `,` $reg_id  `>`";
}

def GPULayoutAttr : AttrDef<Weft_Dialect, "GPULayout", [
    DeclareAttrInterfaceMethods<MemRefLayoutAttrInterface,
                                ["getAffineMap", "verifyLayout"]>
]> {
    let cppNamespace = "::mlir::weft";
    let summary = "Describes a GPU logical-to-physical tile layout";
    let mnemonic = "gpu_layout";

    let parameters = (ins
        AttrParameter<"::mlir::DenseI64ArrayAttr", "logical shape">:$logicalShape,
        AttrParameter<"::mlir::DenseI64ArrayAttr", "padded shape">:$paddedShape,
        AttrParameter<"::mlir::DenseI64ArrayAttr", "padding offsets">:$paddingOffsets,
        AttrParameter<"::mlir::weft::attr::GPUTargetSpace", "target space">:$targetSpace,
        AttrParameter<"::mlir::AffineMapAttr", "base mapping">:$baseMap,
        OptionalParameter<"::mlir::weft::GPUSwizzleAttr", "swizzle">:$swizzle
    );

    let assemblyFormat = "`<` $logicalShape `,` $paddedShape `,` $paddingOffsets `,` $targetSpace `,` $baseMap (`,` $swizzle^)? `>`";

}

#endif // WEFT_ATTRIBUTES_TD
