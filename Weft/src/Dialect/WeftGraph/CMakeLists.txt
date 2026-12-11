add_weft_library(WeftGraphIR
  WeftGraphOps.cpp
  DEPENDS WeftGraphTableGen
  LINK_LIBS PUBLIC MLIRIR MLIRSideEffectInterfaces MLIRInferTypeOpInterface
)
