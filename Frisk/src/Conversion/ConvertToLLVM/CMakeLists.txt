file(GLOB CPP_FILES "${CMAKE_CURRENT_LIST_DIR}/*.cpp")
add_frisk_library(ConvertThreadToLLVMIR
  ${CPP_FILES}
  DEPENDS
  ThreadToLLVMPasseIncGen

  LINK_LIBS PUBLIC
  FriskAnalysis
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
  FriskIR 
  FriskToBase
)
