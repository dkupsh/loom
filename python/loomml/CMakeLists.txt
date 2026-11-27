set(_nanobind "${LOOM_EXTERNAL_SOURCE_DIR}/nanobind")
if(NOT EXISTS "${_nanobind}/ext/robin_map/include")
  message(FATAL_ERROR "Initialize the nanobind submodule recursively")
endif()
add_subdirectory("${_nanobind}" nanobind EXCLUDE_FROM_ALL)

nanobind_add_module(_core NB_STATIC Core.cpp)
target_compile_options(_core PRIVATE -fexceptions -frtti)
target_link_libraries(_core PRIVATE LoomPnR LoomScriptedPolicyWheel)
target_link_options(_core PRIVATE "LINKER:--exclude-libs,ALL")
set_target_properties(_core PROPERTIES
  INSTALL_RPATH "\$ORIGIN/../torch/lib;${LLVM_LIBRARY_DIR}")

install(TARGETS _core LIBRARY DESTINATION loomml COMPONENT loomml)
install(DIRECTORY env rllib train DESTINATION loomml COMPONENT loomml
  FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
install(FILES __init__.py DESTINATION loomml COMPONENT loomml)
