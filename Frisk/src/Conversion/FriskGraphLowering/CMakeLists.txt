add_frisk_library(FriskGraphLowering
  FriskGraphLowering.cpp
  LINK_LIBS PUBLIC
  FriskGraphIR FriskIR MLIRPass MLIRIR MLIRArithDialect MLIRAffineDialect
  MLIRFuncDialect MLIRGPUDialect MLIRSCFDialect MLIRVectorDialect)
