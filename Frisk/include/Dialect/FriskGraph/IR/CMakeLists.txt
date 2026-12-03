set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

set(LLVM_TARGET_DEFINITIONS FriskGraphOps.td)
mlir_tablegen(FriskGraphOps.h.inc -gen-op-decls)
mlir_tablegen(FriskGraphOps.cpp.inc -gen-op-defs)
add_mlir_doc(FriskGraphOps FriskGraphOps FriskGraph/ -gen-op-doc)

set(LLVM_TARGET_DEFINITIONS FriskGraphDialect.td)
mlir_tablegen(FriskGraphDialect.h.inc -gen-dialect-decls)
mlir_tablegen(FriskGraphDialect.cpp.inc -gen-dialect-defs)
add_mlir_doc(FriskGraphDialect FriskGraphDialect FriskGraph/ -gen-dialect-doc)

add_public_tablegen_target(FriskGraphTableGen)
