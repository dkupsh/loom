set(_nanobind "${LOOM_EXTERNAL_SOURCE_DIR}/nanobind")
if(NOT EXISTS "${_nanobind}/ext/robin_map/include")
  message(FATAL_ERROR "Initialize the nanobind submodule recursively")
endif()
add_subdirectory("${_nanobind}" nanobind EXCLUDE_FROM_ALL)

nanobind_add_module(_core NB_STATIC Core.cpp CoreCorrection.cpp CoreCorpus.cpp)
target_compile_options(_core PRIVATE -fexceptions -frtti)
set_property(TARGET _core PROPERTY LOOM_USES_TORCH_WHEEL ON)
target_link_libraries(_core PRIVATE LoomCorrectionEnvironment
  LoomDSEHardwareGenerator LoomEvaluation LoomPnR LoomSynthetic)
set_target_properties(_core PROPERTIES
  INSTALL_RPATH
    "\$ORIGIN/../torch/lib;${LLVM_LIBRARY_DIR};${_loom_ortools_prefix}/lib")

install(TARGETS _core LIBRARY DESTINATION loomml COMPONENT loomml)
install(DIRECTORY env rllib train DESTINATION loomml COMPONENT loomml
  FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
install(FILES "${LOOM_SOURCE_DIR}/config/ml/correction-policy-operations.1.0.json"
  DESTINATION loomml/rllib/correction COMPONENT loomml)
install(FILES __init__.py real_inventory.py DESTINATION loomml COMPONENT loomml)
