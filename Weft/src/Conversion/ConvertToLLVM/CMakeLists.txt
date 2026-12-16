file(GLOB CPP_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/*.cpp")
add_weft_library(ConvertThreadToLLVMIR
  ${CPP_FILES}
  DEPENDS
  ThreadToLLVMPasseIncGen

  LINK_LIBS PUBLIC
  WeftAnalysis
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRAMDGPUDialect
  MLIRROCDLDialect
  MLIRLLVMCommonConversion
  MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation
  MLIRNVVMToLLVMIRTranslation
  MLIRROCDLToLLVMIRTranslation
  MLIRTargetLLVMIRExport
  WeftIR
  WeftToBase
)
