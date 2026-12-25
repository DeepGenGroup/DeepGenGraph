add_weft_library(WeftAnalysis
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
  MLIRNVVMDialect
  MLIRROCDLDialect
  MLIRIR
  MLIRAffineDialect
  MLIRArithDialect
  MLIRGPUDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRVectorDialect
  MLIRViewLikeInterface
  WeftIR
  DeepgengraphTritonIR
  DeepgengraphIR 
)
