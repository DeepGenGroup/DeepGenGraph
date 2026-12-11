
add_subdirectory(Analysis) 
add_subdirectory(Conversion) 
add_subdirectory(Dialect) 
add_subdirectory(Pipeline) 
add_subdirectory(test) 

get_property(weft_libs GLOBAL PROPERTY WEFT_LIBS)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_executable(WeftExe main.cpp)
llvm_update_compile_flags(WeftExe)
target_link_libraries(WeftExe PRIVATE
    ${dialect_libs}
    ${conversion_libs}
    ${extension_libs}
    ${weft_libs}
    MLIRRegisterAllDialects
    MLIRRegisterAllExtensions

    # MLIR core
    MLIROptLib
    MLIRPass
    MLIRTransforms
    # LLVM IR 导出/导入核心库
    MLIRTargetLLVMIRExport
    MLIRTargetLLVMIRImport
    # Dialect 到 LLVM IR 的 Translation 库
    MLIRBuiltinToLLVMIRTranslation
    MLIRLLVMIRToLLVMTranslation
    MLIRLLVMToLLVMIRTranslation
    MLIRNVVMToLLVMIRTranslation
    MLIRLLVMIRToNVVMTranslation
    MLIRROCDLToLLVMIRTranslation

    DeepgengraphIR
    DeepgengraphTritonIR
    WeftIR
)
