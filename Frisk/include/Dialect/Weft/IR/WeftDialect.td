#ifndef WEFT_DIALECT
#define WEFT_DIALECT

include "mlir/IR/OpBase.td"


def Weft_Dialect : Dialect {
  let name = "weft";

  let cppNamespace = "::mlir::weft";

  // Preserve the existing IR syntax with inherent attributes in attr-dict.
  let useStrictPropertiesInAssemblyFormat = 0;

  let summary = "Weft Dialact in MLIR";

  let description = [{
    Weft Dialect.
  }];

  let dependentDialects = [
    "::mlir::affine::AffineDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::func::FuncDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::math::MathDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::cf::ControlFlowDialect"
  ];

  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
  let extraClassDeclaration = [{
    void registerTypes();
  }];
}

#endif // WEFT_DIALECT
