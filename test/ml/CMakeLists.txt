if(LOOM_ENABLE_LEARNED_CORRECTION)
  add_executable(loom-policy-runtime-probe RuntimeProbe.cpp NativeCoexistence.cpp)
  llvm_update_compile_flags(loom-policy-runtime-probe)
  target_include_directories(loom-policy-runtime-probe PRIVATE "${LOOM_SOURCE_DIR}/lib/PnR/CpSat")
  target_link_libraries(loom-policy-runtime-probe PRIVATE
    LoomScriptedPolicyCPU LoomPnRCpSat MLIRArithDialect MLIRFuncDialect
    MLIRParser MLIRTransforms)
endif()

add_executable(loom-correction-policy-contract-test CorrectionPolicyContractTest.cpp)
llvm_update_compile_flags(loom-correction-policy-contract-test)
target_compile_definitions(loom-correction-policy-contract-test PRIVATE
  LOOM_TEST_CPU_POLICY=$<BOOL:${LOOM_ENABLE_LEARNED_CORRECTION}>)
target_link_libraries(loom-correction-policy-contract-test PRIVATE LoomEvaluation)

if(LOOM_BUILD_PYTHON)
  # loomml._core owns the process's only OR-Tools copy, so this module carries
  # no OR-Tools or Loom code and resolves them from the loaded _core.
  add_library(loom-policy-native-joint MODULE NativeCoexistence.cpp)
  llvm_update_compile_flags(loom-policy-native-joint)
  target_include_directories(loom-policy-native-joint PRIVATE
    "${LOOM_SOURCE_DIR}/lib/PnR/CpSat"
    $<TARGET_PROPERTY:ortools::ortools,INTERFACE_INCLUDE_DIRECTORIES>)
  target_compile_definitions(loom-policy-native-joint PRIVATE
    $<TARGET_PROPERTY:ortools::ortools,INTERFACE_COMPILE_DEFINITIONS>)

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
