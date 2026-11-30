# Fingerprint source translation, raising, admission against the builtin
# Fabric, and the finalized Dataflow projection. Embed the revision in the
# compiler driver and in-process consumers of this frontend contract. Target
# executable glue and freestanding libraries are outside that contract.
file(GLOB_RECURSE _loom_frontend_owners CONFIGURE_DEPENDS
  RELATIVE "${LOOM_SOURCE_DIR}"
  "${LOOM_SOURCE_DIR}/include/Common/*"
  "${LOOM_SOURCE_DIR}/lib/Common/*"
  "${LOOM_SOURCE_DIR}/include/Frontend/*"
  "${LOOM_SOURCE_DIR}/lib/Frontend/*"
  "${LOOM_SOURCE_DIR}/include/Config/*"
  "${LOOM_SOURCE_DIR}/lib/Config/*"
  "${LOOM_SOURCE_DIR}/include/ADG/*"
  "${LOOM_SOURCE_DIR}/lib/ADG/*.cpp"
  "${LOOM_SOURCE_DIR}/lib/ADG/*.h"
  "${LOOM_SOURCE_DIR}/lib/Synthetic/Admission.cpp"
  "${LOOM_SOURCE_DIR}/include/Dataflow/*"
  "${LOOM_SOURCE_DIR}/lib/Dataflow/*"
  "${LOOM_SOURCE_DIR}/include/Mapping/IR/*"
  "${LOOM_SOURCE_DIR}/include/Fabric/IR/*"
  "${LOOM_SOURCE_DIR}/include/Fabric/Artifact/*"
  "${LOOM_SOURCE_DIR}/include/Fabric/Identity/*"
  "${LOOM_SOURCE_DIR}/lib/Fabric/IR/*"
  "${LOOM_SOURCE_DIR}/lib/Fabric/Artifact/*"
  "${LOOM_SOURCE_DIR}/lib/Fabric/Identity/*"
  "${LOOM_SOURCE_DIR}/include/Runtime/SpatialInvocationWire.h"
  "${LOOM_SOURCE_DIR}/include/Runtime/GuestStackABI.h"
  "${LOOM_SOURCE_DIR}/include/Runtime/HostSpecialMath.def"
  "${LOOM_SOURCE_DIR}/include/Runtime/StrictHostSpecialMath.h"
  "${LOOM_SOURCE_DIR}/include/Application/ProductBuild.h"
  "${LOOM_SOURCE_DIR}/lib/Application/ProductBuild.cpp"
  "${LOOM_SOURCE_DIR}/tools/loom-cc/*"
  "${LOOM_SOURCE_DIR}/tools/loom-tblgen/*"
  "${LOOM_SOURCE_DIR}/test/frontend/Inputs/minimal-c-runtime/*")
list(REMOVE_ITEM _loom_frontend_owners lib/ADG/Export.cpp include/ADG/Export.h)
list(APPEND _loom_frontend_owners
  CMakeLists.txt lib/CMakeLists.txt tools/CMakeLists.txt
  config/cmake/FrontendRevision.cmake config/cmake/WriteFrontendRevision.cmake
  config/timeout-budgets.json .gitmodules
  lib/Simulator/NativeAllocatorRuntime.cpp)
list(REMOVE_DUPLICATES _loom_frontend_owners)
list(SORT _loom_frontend_owners)
set(_loom_frontend_contents "")
foreach(_loom_owner IN LISTS _loom_frontend_owners)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${LOOM_SOURCE_DIR}/${_loom_owner}")
  file(SHA256 "${LOOM_SOURCE_DIR}/${_loom_owner}" _loom_owner_sha)
  string(APPEND _loom_frontend_contents "${_loom_owner} ${_loom_owner_sha}\n")
endforeach()

string(TOUPPER "${CMAKE_BUILD_TYPE}" _loom_build_type)
foreach(_loom_option IN ITEMS
    CMAKE_BUILD_TYPE CMAKE_CXX_STANDARD CMAKE_CXX_COMPILER_ID
    CMAKE_C_COMPILER_TARGET CMAKE_CXX_COMPILER_VERSION
    CMAKE_CXX_COMPILER_TARGET CMAKE_SYSROOT
    CMAKE_INTERPROCEDURAL_OPTIMIZATION
    CMAKE_CXX_FLAGS CMAKE_CXX_FLAGS_${_loom_build_type}
    CMAKE_C_FLAGS CMAKE_C_FLAGS_${_loom_build_type}
    CMAKE_EXE_LINKER_FLAGS CMAKE_EXE_LINKER_FLAGS_${_loom_build_type}
    CMAKE_SHARED_LINKER_FLAGS CMAKE_SHARED_LINKER_FLAGS_${_loom_build_type}
    CMAKE_MODULE_LINKER_FLAGS CMAKE_MODULE_LINKER_FLAGS_${_loom_build_type}
    LOOM_ENABLE_ASSERTIONS LOOM_HAVE_CIRCT LOOM_ENABLE_LEARNED_CORRECTION
    LOOM_ORTOOLS_SOURCE_COMMIT LOOM_PNR_INDEX_BITS
    LLVM_ENABLE_ASSERTIONS LLVM_ENABLE_EH LLVM_ENABLE_RTTI
    LLVM_ENABLE_LTO LLVM_LINK_LLVM_DYLIB LLVM_TARGETS_TO_BUILD
    LLVM_LOOMCANDIDATEPROJECTIONPASS_LINK_INTO_TOOLS
    LLVM_LOOMRELOCATABLEPAYLOADPASS_LINK_INTO_TOOLS
    LLVM_DEFINITIONS MLIR_LINK_MLIR_DYLIB)
  string(APPEND _loom_frontend_contents "${_loom_option}=${${_loom_option}}\n")
endforeach()
foreach(_loom_compiler IN ITEMS CMAKE_C_COMPILER CMAKE_CXX_COMPILER)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${${_loom_compiler}}")
  file(SHA256 "${${_loom_compiler}}" _loom_compiler_sha)
  string(APPEND _loom_frontend_contents "${_loom_compiler} ${_loom_compiler_sha}\n")
endforeach()

# The imported package includes both handwritten and generated compiler
# headers. Its CMake modules also select generator and link behavior.
set(_loom_toolchain_roots
  ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS}
  ${LLD_INCLUDE_DIRS} ${Polly_INCLUDE_DIRS}
  "${LLVM_LIBRARY_DIR}/clang/${LLVM_VERSION_MAJOR}/include"
  "${LLVM_CMAKE_DIR}" "${MLIR_CMAKE_DIR}" "${Clang_DIR}" "${LLD_DIR}" "${Polly_DIR}")
list(REMOVE_DUPLICATES _loom_toolchain_roots)
set(_loom_root_index 0)
foreach(_loom_root IN LISTS _loom_toolchain_roots)
  math(EXPR _loom_root_index "${_loom_root_index} + 1")
  file(GLOB_RECURSE _loom_toolchain_inputs CONFIGURE_DEPENDS
    LIST_DIRECTORIES FALSE RELATIVE "${_loom_root}"
    "${_loom_root}/*.h" "${_loom_root}/*.hpp" "${_loom_root}/*.inc"
    "${_loom_root}/*.td" "${_loom_root}/*.def" "${_loom_root}/*.cmake")
  foreach(_loom_input IN LISTS _loom_toolchain_inputs)
    set(_loom_file "${_loom_root}/${_loom_input}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_loom_file}")
    file(SHA256 "${_loom_file}" _loom_input_sha)
    string(APPEND _loom_frontend_contents
      "toolchain/${_loom_root_index}/${_loom_input} ${_loom_input_sha}\n")
  endforeach()
endforeach()

# loom-cc embeds toolchain components in addition to its shared providers.
file(GLOB _loom_toolchain_archives CONFIGURE_DEPENDS LIST_DIRECTORIES FALSE
  "${LLVM_LIBRARY_DIR}/libclang*.a"
  "${LLVM_LIBRARY_DIR}/libLLVM*.a"
  "${LLVM_LIBRARY_DIR}/liblld*.a"
  "${LLVM_LIBRARY_DIR}/libPolly*.a")
list(SORT _loom_toolchain_archives)
foreach(_loom_archive IN LISTS _loom_toolchain_archives)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_loom_archive}")
  get_filename_component(_loom_archive_name "${_loom_archive}" NAME)
  file(SHA256 "${_loom_archive}" _loom_archive_sha)
  string(APPEND _loom_frontend_contents "${_loom_archive_name} ${_loom_archive_sha}\n")
endforeach()

function(loom_add_frontend_revision)
  set(_prefile "${LOOM_BINARY_DIR}/FrontendRevisionInputs.txt")
  string(SHA256 _source_revision "${_loom_frontend_contents}")
  file(CONFIGURE OUTPUT "${_prefile}" CONTENT "${_source_revision}\n" @ONLY)

  # Collect the generated files from their owners so changes to the generation
  # graph cannot silently leave the observed revision on an older registry.
  set(_generated
    "${LOOM_BINARY_DIR}/include/Common/TimeoutBudgets.h"
    "${LOOM_BINARY_DIR}/include/Frontend/Payload/BuildConfig.h")
  foreach(_dialect IN ITEMS Dataflow Fabric Frontend Mapping)
    get_directory_property(_dialect_outputs
      DIRECTORY "${LOOM_SOURCE_DIR}/include/${_dialect}/IR" DEFINITION TABLEGEN_OUTPUT)
    list(APPEND _generated ${_dialect_outputs})
  endforeach()
  list(REMOVE_DUPLICATES _generated)
  list(SORT _generated)
  set(_header "${LOOM_BINARY_DIR}/include/Frontend/ContentRevision.h")
  set(_writer "${LOOM_SOURCE_DIR}/config/cmake/WriteFrontendRevision.cmake")
  add_custom_command(OUTPUT "${_header}"
    COMMAND "${CMAKE_COMMAND}" "-Dseed=${_prefile}" "-Doutput=${_header}"
      "-Droot=${LOOM_BINARY_DIR}" "-Dinputs=${_generated}" -P "${_writer}"
    DEPENDS "${_prefile}" "${_writer}" ${_generated}
    VERBATIM)
  add_custom_target(LoomFrontendContentRevision DEPENDS "${_header}")
  add_dependencies(LoomFrontendContentRevision
    LoomOperationSchemasIncGen LoomImplementationFamiliesIncGen
    MLIRLoomOpsIncGen MLIRMappingOpsIncGen)
endfunction()
