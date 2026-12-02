file(GLOB CPP_FILES "${CMAKE_CURRENT_LIST_DIR}/*.cpp")
add_frisk_library(FriskToBase
  ${CPP_FILES}
  
  DEPENDS
  FriskToBaseConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRAffineDialect
  MLIRArithDialect
  MLIRMemRefDialect
  MLIRVectorDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  FriskAnalysis
  FriskIR 
)
