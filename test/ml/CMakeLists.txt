if(LOOM_ENABLE_LEARNED_CORRECTION)
  add_executable(loom-policy-runtime-probe RuntimeProbe.cpp NativeCoexistence.cpp)
  llvm_update_compile_flags(loom-policy-runtime-probe)
  target_include_directories(loom-policy-runtime-probe PRIVATE "${LOOM_SOURCE_DIR}/lib/PnR/CpSat")
  target_link_libraries(loom-policy-runtime-probe PRIVATE
    LoomScriptedPolicyCPU LoomPnRCpSat MLIRArithDialect MLIRFuncDialect
    MLIRParser MLIRTransforms)
endif()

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
endif()
