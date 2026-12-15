# add_compile_options(-g)

add_executable(MyTestAsync test_src_async.cpp)
llvm_update_compile_flags(MyTestAsync)
target_link_libraries(MyTestAsync PRIVATE
  MLIRParser MLIRROCDLDialect MLIRLLVMDialect MLIRTargetLLVMIRExport
  MLIRBuiltinToLLVMIRTranslation MLIRLLVMToLLVMIRTranslation
  MLIRROCDLToLLVMIRTranslation)
add_executable(FragmentOptTest fragment_opt_test.cpp)
add_executable(WeftGraphOpt weft_graph_opt.cpp)
llvm_update_compile_flags(WeftGraphOpt)
target_link_libraries(WeftGraphOpt PRIVATE
  WeftGraphLowering WeftGraphIR MLIROptLib MLIRTransforms MLIRAffineDialect MLIRArithDialect
  MLIRFuncDialect MLIRGPUDialect MLIRMemRefDialect MLIRSCFDialect)
add_executable(ThreadTilingTest thread_tiling_test.cpp)
add_executable(LowerInfoLayoutTest lower_info_layout_test.cpp)
add_executable(LowerInfoInferenceTest lower_info_inference_test.cpp)
llvm_update_compile_flags(LowerInfoInferenceTest)
target_link_libraries(LowerInfoInferenceTest PRIVATE
  WeftAnalysis DeepgengraphTritonIR MLIRFuncDialect MLIRParser)
add_executable(ShmDataIOTest shm_data_io_test.cpp)
llvm_update_compile_flags(ShmDataIOTest)
target_link_libraries(ShmDataIOTest PRIVATE
  WeftAnalysis DeepgengraphTritonIR MLIRFuncDialect)
llvm_update_compile_flags(LowerInfoLayoutTest)
target_link_libraries(LowerInfoLayoutTest PRIVATE
  WeftAnalysis DeepgengraphTritonIR MLIRFuncDialect)
add_executable(LegacyLLVMExportTest legacy_llvm_export_test.cpp)
add_executable(WeftSemanticsTest weft_semantics_test.cpp)
llvm_update_compile_flags(WeftSemanticsTest)
llvm_update_compile_flags(ThreadTilingTest)
llvm_update_compile_flags(LegacyLLVMExportTest)
# add_executable(MyTest weftTest.cpp)

get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)
# get_property(triton_libs GLOBAL PROPERTY TRITON_LIBS)
target_link_libraries(WeftSemanticsTest PRIVATE
  ${dialect_libs} ${conversion_libs} ${extension_libs}
  WeftIR ConvertThreadToLLVMIR MLIRParser MLIRTargetLLVMIRExport
  MLIRBuiltinToLLVMIRTranslation MLIRLLVMToLLVMIRTranslation
  MLIRROCDLToLLVMIRTranslation LLVMPasses)
target_link_libraries(ThreadTilingTest PRIVATE
  MLIRRegisterAllDialects
  ${dialect_libs} ${conversion_libs} ${extension_libs}
  WeftToBase WeftTransforms WeftAnalysis WeftIR DeepgengraphIR
  DeepgengraphTritonIR ConvertThreadToLLVMIR WeftPipeline MLIROptLib)
target_link_libraries(FragmentOptTest PRIVATE
  ${dialect_libs} ${conversion_libs} ${extension_libs}
  ConvertThreadToLLVMIR MLIROptLib)
target_link_libraries(LegacyLLVMExportTest PRIVATE
  ${dialect_libs} ${conversion_libs} ${extension_libs}
  ConvertThreadToLLVMIR LLVMIRReader)

add_executable(SharedMemoryPlanTest shared_memory_plan_test.cpp)
llvm_update_compile_flags(SharedMemoryPlanTest)
target_link_libraries(SharedMemoryPlanTest PRIVATE
  WeftAnalysis DeepgengraphTritonIR MLIRFuncDialect MLIRParser)

add_executable(SharedExecutionPlanTest shared_execution_plan_test.cpp)
llvm_update_compile_flags(SharedExecutionPlanTest)
target_link_libraries(SharedExecutionPlanTest PRIVATE
  WeftAnalysis DeepgengraphTritonIR MLIRFuncDialect MLIRParser)

add_executable(SharedBudgetTest shared_budget_test.cpp)
llvm_update_compile_flags(SharedBudgetTest)
target_link_libraries(SharedBudgetTest PRIVATE
  WeftPipeline WeftAnalysis WeftIR DeepgengraphTritonIR MLIRParser)
