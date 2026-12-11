file(GLOB CPP_FILES "${CMAKE_CURRENT_LIST_DIR}/*.cpp")
add_weft_library(WeftToBase
  ${CPP_FILES}
  
  DEPENDS
  WeftToBaseConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRAffineDialect
  MLIRArithDialect
  MLIRMemRefDialect
  MLIRVectorDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  WeftAnalysis
  WeftIR 
)
