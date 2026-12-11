set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

set(LLVM_TARGET_DEFINITIONS WeftGraphOps.td)
mlir_tablegen(WeftGraphOps.h.inc -gen-op-decls)
mlir_tablegen(WeftGraphOps.cpp.inc -gen-op-defs)
add_mlir_doc(WeftGraphOps WeftGraphOps WeftGraph/ -gen-op-doc)

set(LLVM_TARGET_DEFINITIONS WeftGraphDialect.td)
mlir_tablegen(WeftGraphDialect.h.inc -gen-dialect-decls)
mlir_tablegen(WeftGraphDialect.cpp.inc -gen-dialect-defs)
add_mlir_doc(WeftGraphDialect WeftGraphDialect WeftGraph/ -gen-dialect-doc)

add_public_tablegen_target(WeftGraphTableGen)
