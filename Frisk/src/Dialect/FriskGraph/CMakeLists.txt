add_frisk_library(FriskGraphIR
  FriskGraphOps.cpp
  DEPENDS FriskGraphTableGen
  LINK_LIBS PUBLIC MLIRIR MLIRSideEffectInterfaces MLIRInferTypeOpInterface
)
