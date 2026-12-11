set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

# set(LLVM_TARGET_DEFINITIONS WeftEnums.td)
# mlir_tablegen(WeftEnums.h.inc -gen-enum-decls)
# mlir_tablegen(WeftEnums.cpp.inc -gen-enum-defs)

set(LLVM_TARGET_DEFINITIONS WeftOps.td)
mlir_tablegen(WeftOps.h.inc -gen-op-decls)
mlir_tablegen(WeftOps.cpp.inc -gen-op-defs)
add_mlir_doc(WeftOps WeftOps Weft/ -gen-op-doc)

set(LLVM_TARGET_DEFINITIONS WeftDialect.td)
mlir_tablegen(WeftDialect.h.inc -gen-dialect-decls)
mlir_tablegen(WeftDialect.cpp.inc -gen-dialect-defs)
add_mlir_doc(WeftDialect WeftDialect Weft/ -gen-dialect-doc)

set(LLVM_TARGET_DEFINITIONS WeftAttributes.td)
mlir_tablegen(WeftAttributes.h.inc -gen-attrdef-decls -dialect=weft)
mlir_tablegen(WeftAttributes.cpp.inc -gen-attrdef-defs -dialect=weft)

set(LLVM_TARGET_DEFINITIONS WeftTypes.td)
mlir_tablegen(WeftTypes.h.inc -gen-typedef-decls)
mlir_tablegen(WeftTypes.cpp.inc -gen-typedef-defs)

set(LLVM_TARGET_DEFINITIONS WeftInterfaces.td)
mlir_tablegen(WeftInterfaces.h.inc -gen-op-interface-decls)
mlir_tablegen(WeftInterfaces.cpp.inc -gen-op-interface-defs)

set(LLVM_TARGET_DEFINITIONS WeftEnums.td)
mlir_tablegen(WeftEnums.h.inc -gen-enum-decls -dialect=weft)
mlir_tablegen(WeftEnums.cpp.inc -gen-enum-defs -dialect=weft)

add_public_tablegen_target(WeftTableGen)
