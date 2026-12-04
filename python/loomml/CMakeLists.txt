set(_nanobind "${LOOM_EXTERNAL_SOURCE_DIR}/nanobind")
if(NOT EXISTS "${_nanobind}/ext/robin_map/include")
  message(FATAL_ERROR "Initialize the nanobind submodule recursively")
endif()
add_subdirectory("${_nanobind}" nanobind EXCLUDE_FROM_ALL)

nanobind_add_module(_core NB_STATIC Core.cpp CoreCorrection.cpp CoreCorrectionRoots.cpp CoreCorpus.cpp
  CoreSpatialPnr.cpp)
target_compile_options(_core PRIVATE -fexceptions -frtti)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # CXX_LINKER_LAUNCHER restricts the export table. Older CMake ignores the
  # property without a diagnostic and would export every linked symbol.
  if(CMAKE_VERSION VERSION_LESS 3.21)
    message(FATAL_ERROR "Building loomml._core requires CMake 3.21 or newer")
  endif()
  set(_core_export_script "${CMAKE_CURRENT_SOURCE_DIR}/CoreExports.cmake")
  # Match the native linker convention. Localizing the toolchain symbols
  # must not relax indirect accesses to their MLIR type-ID data.
  target_link_options(_core PRIVATE "LINKER:--no-relax")
  set_property(TARGET _core APPEND PROPERTY LINK_DEPENDS "${_core_export_script}")
  if(TARGET MLIR AND TARGET LLVM)
    # Resolve toolchain references before scanning the transitive component
    # archives. Keeping two copies would give MLIR conflicting type IDs.
    target_link_options(_core PRIVATE
      "LINKER:--push-state,--no-as-needed,$<TARGET_FILE:MLIR>,$<TARGET_FILE:LLVM>,--pop-state")
    set(_core_mlir "$<TARGET_FILE:MLIR>")
  endif()
  set_property(TARGET _core PROPERTY CXX_LINKER_LAUNCHER
    "${CMAKE_COMMAND}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/Core.exports"
    "-DNM=${CMAKE_NM}" "-DMLIR_LIBRARY=${_core_mlir}"
    -P "${_core_export_script}" --)
endif()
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
install(FILES __init__.py _source_snapshot.py real_inventory.py
  DESTINATION loomml COMPONENT loomml)
