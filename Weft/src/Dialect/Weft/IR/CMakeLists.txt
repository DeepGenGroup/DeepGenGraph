add_weft_library(WeftIR
  WeftAttributes.cpp
  WeftEnums.cpp
  WeftInterfaces.cpp
  WeftOps.cpp
  WeftFragmentOps.cpp
  WeftOps_Reduce.cpp
  WeftTypes.cpp
  ../Utils/LayoutUtils.cpp
  ../Utils/Utils.cpp

  DEPENDS
  WeftTableGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRArithDialect
  MLIRMathDialect
  MLIRSCFDialect
)
