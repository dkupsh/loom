if(LOOM_ENABLE_LEARNED_CORRECTION)
  add_executable(loom-policy-runtime-probe RuntimeProbe.cpp NativeCoexistence.cpp)
  llvm_update_compile_flags(loom-policy-runtime-probe)
  target_include_directories(loom-policy-runtime-probe PRIVATE "${LOOM_SOURCE_DIR}/lib/PnR/CpSat")
  target_link_libraries(loom-policy-runtime-probe PRIVATE
    LoomEvaluation LoomPnRCpSat MLIRArithDialect MLIRFuncDialect
    MLIRParser MLIRTransforms)
endif()

# Built without the policy runtime too: its `replay` mode replays a journal a
# learned run recorded, which needs no policy runtime.
add_executable(loom-correction-policy-dse-test CorrectionPolicyDseTest.cpp)
llvm_update_compile_flags(loom-correction-policy-dse-test)
target_link_libraries(loom-correction-policy-dse-test PRIVATE
  LoomDSE LoomDSEMappingGenerator LoomEvaluation LoomPnRGenerator
  LLVMSupport)

add_executable(loom-correction-policy-contract-test CorrectionPolicyContractTest.cpp)
llvm_update_compile_flags(loom-correction-policy-contract-test)
target_link_libraries(loom-correction-policy-contract-test PRIVATE LoomEvaluation)

if(LOOM_BUILD_PYTHON)
  add_executable(loom-correction-environment-fixture
    CorrectionEnvironmentFixture.cpp)
  llvm_update_compile_flags(loom-correction-environment-fixture)
  target_link_libraries(loom-correction-environment-fixture PRIVATE
    LoomADGBuilder LoomCorrectionEnvironment LoomPnR LoomPnRGenerator
    LoomTechMapping MLIRArithDialect MLIRDataflow MLIRDLTIDialect
    MLIRFuncDialect MLIRIR MLIRLLVMDialect MLIRMapping MLIRParser LLVMSupport)
  # The lit targets are defined after this directory; build the fixture for
  # them once they exist. Deferred arguments expand when the call runs.
  cmake_path(GET CMAKE_CURRENT_SOURCE_DIR PARENT_PATH _loom_test_dir)
  cmake_language(DEFER DIRECTORY "${_loom_test_dir}" CALL
    add_dependencies check-loom loom-correction-environment-fixture)
  cmake_language(DEFER DIRECTORY "${_loom_test_dir}" CALL
    add_dependencies check-loom-ml loom-correction-environment-fixture)
endif()
