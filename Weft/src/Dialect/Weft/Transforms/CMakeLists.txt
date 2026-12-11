add_weft_library(WeftTransforms
    DeepgengraphToWeft.cpp
    DeepgengraphSimplify.cpp
    DgMemspaceAnalyze.cpp
    WeftOpFuse.cpp
    WeftCanonicalize.cpp
    WeftLayoutInfer.cpp
    overlap.cpp
    
    DEPENDS WeftTransformsIncGen

    LINK_LIBS PUBLIC
    MLIRPass
    MLIRTransformUtils
    WeftAnalysis
    WeftIR
)
