add_frisk_library(FriskAnalysis
  ThreadAnalysis.cpp
  ThreadBounds.cpp
  LowerInfo.cpp
  ShmDataIODesc.cpp
  SharedMemoryPlan.cpp
  SharedMemorySchedule.cpp
  HardwareSpecification.cpp
  LivelinessAnalyze.cpp
  RegisterPressure.cpp

  DEPENDS
  DeepgengraphTableGen

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRPass
  MLIRTransforms
  MLIRDataLayoutInterfaces
  MLIRControlFlowInterfaces
  MLIRFunctionInterfaces
  MLIRLoopLikeInterface
  MLIRLLVMDialect
  MLIRROCDLDialect
  MLIRIR
  MLIRAffineDialect
  MLIRArithDialect
  MLIRGPUDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRVectorDialect
  MLIRViewLikeInterface
  FriskIR
  DeepgengraphTritonIR
  DeepgengraphIR 
)
