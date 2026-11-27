if(LOOM_ENABLE_LEARNED_CORRECTION)
  add_executable(loom-policy-runtime-probe RuntimeProbe.cpp NativeCoexistence.cpp)
  llvm_update_compile_flags(loom-policy-runtime-probe)
  target_include_directories(loom-policy-runtime-probe PRIVATE "${LOOM_SOURCE_DIR}/lib/PnR/CpSat")
  target_link_libraries(loom-policy-runtime-probe PRIVATE
    LoomScriptedPolicyCPU LoomPnRCpSat MLIRArithDialect MLIRFuncDialect
    MLIRParser MLIRTransforms)
endif()

if(LOOM_BUILD_PYTHON)
  add_library(loom-policy-native-joint MODULE NativeCoexistence.cpp)
  llvm_update_compile_flags(loom-policy-native-joint)
  target_include_directories(loom-policy-native-joint PRIVATE "${LOOM_SOURCE_DIR}/lib/PnR/CpSat")
  target_link_libraries(loom-policy-native-joint PRIVATE
    LoomPnRCpSat MLIRArithDialect MLIRFuncDialect MLIRParser MLIRTransforms)
  target_link_options(loom-policy-native-joint PRIVATE "LINKER:--exclude-libs,ALL")
endif()
