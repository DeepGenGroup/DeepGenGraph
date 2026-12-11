add_weft_library(WeftGraphLowering
  WeftGraphLowering.cpp
  LINK_LIBS PUBLIC
  WeftGraphIR WeftIR MLIRPass MLIRIR MLIRArithDialect MLIRAffineDialect
  MLIRFuncDialect MLIRGPUDialect MLIRSCFDialect MLIRVectorDialect)
