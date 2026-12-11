file(GLOB PIPELINE_CPP_FILES "${CMAKE_CURRENT_LIST_DIR}/*.cpp" )
add_weft_library(WeftPipeline
    ${PIPELINE_CPP_FILES}
    DEPENDS WeftPipelineIncGen

    LINK_LIBS PUBLIC
    MLIRPass
    MLIRTransformUtils
    MLIRTransforms
    MLIRAffineUtils
    MLIRSCFUtils
    MLIRAffineDialect
    MLIRArithDialect
    MLIRSCFDialect
    MLIRFuncDialect
    MLIRMemRefDialect
    WeftIR
    WeftAnalysis
    WeftToBase
)

# Generate test exe
add_executable(WeftPipelineTest
    test/pipeline_schedule_test.cpp
)

add_executable(WeftScheduleJSONTest test/schedule_json_test.cpp)

get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
target_link_libraries(WeftScheduleJSONTest PRIVATE
    ${dialect_libs} MLIRRegisterAllDialects WeftPipeline WeftIR DeepgengraphIR
    MLIRParser MLIRIR MLIRSupport LLVMSupport)

target_link_libraries(WeftPipelineTest PRIVATE
    ${dialect_libs}

    WeftPipeline
    WeftIR

    MLIROptLib
    MLIRPass
    MLIRTransforms
    MLIRParser
    MLIRIR
    MLIRSupport
    LLVMSupport
)
