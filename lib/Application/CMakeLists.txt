find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Git REQUIRED)

add_library(LoomApplicationPortfolio
  Manifest.cpp
  SourceAdmission.cpp
)

target_include_directories(LoomApplicationPortfolio PUBLIC
  $<BUILD_INTERFACE:${LOOM_SOURCE_DIR}/include>
)

target_link_libraries(LoomApplicationPortfolio PUBLIC
  LoomCommon
  LLVMSupport
)

add_library(LoomApplicationHostRunner
  HostRunner.cpp
)

target_include_directories(LoomApplicationHostRunner PUBLIC
  $<BUILD_INTERFACE:${LOOM_SOURCE_DIR}/include>
)

target_link_libraries(LoomApplicationHostRunner PUBLIC
  LoomApplicationPortfolio
  LLVMSupport
)

add_library(LoomApplicationRuntimeManifest
  ActivationInputs.cpp
  ActivationDecision.cpp
  ApplicationRuntimeEvidenceJoin.cpp
  ActivationRepairLineage.cpp
  Package.cpp
  ProductOracleEvaluation.cpp
  RuntimeManifest.cpp
  RuntimeManifestValidation.cpp
  RuntimeProductContract.cpp
  SystemQor.cpp
)

target_include_directories(LoomApplicationRuntimeManifest PUBLIC
  $<BUILD_INTERFACE:${LOOM_SOURCE_DIR}/include>
)

target_link_libraries(LoomApplicationRuntimeManifest PUBLIC
  LoomCommon
  LoomDeployment
  LoomDSE
  LoomDSECompilerGenerator
  LoomDSEFeedback
  LoomEvaluation
  LoomFabricArtifact
  LoomFrontendCompilation
  LoomMappingArtifact
  LoomPnR
  LoomSimulator
  LoomStructuredFabricAnalyticModel
  LLVMSupport
)

file(GLOB_RECURSE LOOM_LLVM_LIBC_RUNTIME_HEADERS CONFIGURE_DEPENDS
  "${LOOM_EXTERNAL_SOURCE_DIR}/llvm/libc/hdr/*.h"
  "${LOOM_EXTERNAL_SOURCE_DIR}/llvm/libc/src/__support/*.h"
  "${LOOM_EXTERNAL_SOURCE_DIR}/llvm/libc/src/string/*.h"
)
set(LOOM_FREESTANDING_TARGET_OPTIONS
    --target=riscv64-unknown-elf
    -march=rv64imafdc_zicsr_zifencei
    -mabi=lp64d
    -mcmodel=medany
    -mcpu=generic-rv64
    -O2
    -ffreestanding
    -emit-llvm
)
set(LOOM_FREESTANDING_RUNTIME_COMPILE_OPTIONS
    ${LOOM_FREESTANDING_TARGET_OPTIONS}
    -std=c++17
    -fno-exceptions
    -fno-rtti
    -DLIBC_NAMESPACE=loom_libc
    -DLIBC_FULL_BUILD
    -DLIBC_COPT_PUBLIC_PACKAGING
    -I${LOOM_EXTERNAL_SOURCE_DIR}/llvm/libc
)
set(LOOM_FREESTANDING_MATH_BITCODE
  "${CMAKE_CURRENT_BINARY_DIR}/LoomFreestandingMath.bc")
set(LOOM_FREESTANDING_MATH_HEADER
  "${CMAKE_CURRENT_BINARY_DIR}/LoomFreestandingMathBitcode.h")
add_custom_command(
  OUTPUT "${LOOM_FREESTANDING_MATH_BITCODE}"
  COMMAND "${LLVM_TOOLS_BINARY_DIR}/clang++"
    ${LOOM_FREESTANDING_RUNTIME_COMPILE_OPTIONS}
    -fno-math-errno
    -DLIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    -DLIBC_MATH_HAS_NO_ERRNO
    -DLIBC_MATH_HAS_NO_EXCEPT
    -c "${LOOM_EXTERNAL_SOURCE_DIR}/llvm/libc/src/math/generic/expf.cpp"
    -o "${LOOM_FREESTANDING_MATH_BITCODE}"
  DEPENDS
    "${LOOM_EXTERNAL_SOURCE_DIR}/llvm/libc/src/math/generic/expf.cpp"
    ${LOOM_LLVM_LIBC_RUNTIME_HEADERS}
  VERBATIM
)
set(special_math_sources "${CMAKE_CURRENT_SOURCE_DIR}/FreestandingMath")
set(special_math_provenance "${CMAKE_CURRENT_BINARY_DIR}/CoreMathVerified")
set(special_math_table "${LOOM_SOURCE_DIR}/include/Runtime/HostSpecialMath.def")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${special_math_table}")
file(STRINGS "${special_math_table}" special_math_rows)
set(special_math_operations)
foreach(row IN LISTS special_math_rows)
  string(STRIP "${row}" row)
  if(row STREQUAL "" OR row MATCHES "^//")
    continue()
  endif()
  if(NOT row MATCHES "^LOOM_HOST_SPECIAL_MATH[(]([a-z][a-z0-9]*), [a-z][a-z0-9]*, ([12]), (Binary32|Binary32AndBinary64)[)]$")
    message(FATAL_ERROR "Invalid HostCore special-math table entry: ${row}")
  endif()
  set(name "${CMAKE_MATCH_1}")
  set(arity "${CMAKE_MATCH_2}")
  string(SUBSTRING "${name}" 0 1 initial)
  string(TOUPPER "${initial}" initial)
  string(SUBSTRING "${name}" 1 -1 suffix)
  list(APPEND special_math_operations "${initial}${suffix}f")
  set(special_math_arity_${initial}${suffix}f "${arity}")
  if(CMAKE_MATCH_3 STREQUAL "Binary32AndBinary64")
    list(APPEND special_math_operations "${initial}${suffix}")
    set(special_math_arity_${initial}${suffix} "${arity}")
  endif()
endforeach()
list(SORT special_math_operations)
set(special_math_vendored_files)
set(special_math_inputs)
foreach(operation IN LISTS special_math_operations)
  list(APPEND special_math_vendored_files "CoreMath${operation}.inc")
  list(APPEND special_math_inputs "${special_math_sources}/CoreMath${operation}.inc")
endforeach()
add_custom_command(
  OUTPUT "${special_math_provenance}"
  COMMAND "${Python3_EXECUTABLE}" "${special_math_sources}/verify_core_math.py"
    "${special_math_sources}/core-math.json" "${GIT_EXECUTABLE}"
    ${special_math_vendored_files}
  COMMAND "${CMAKE_COMMAND}" -E touch "${special_math_provenance}"
  DEPENDS "${special_math_table}" "${special_math_sources}/verify_core_math.py"
    "${special_math_sources}/core-math.json"
    "${special_math_sources}/core-math.patch.json"
    "${special_math_sources}/SpecialMath.c" "${special_math_sources}/SpecialMath.h"
    "${special_math_sources}/CoreMathDint.h" ${special_math_inputs}
  VERBATIM
)
set(special_math_bitcode)
foreach(operation IN LISTS special_math_operations)
  set(part "${CMAKE_CURRENT_BINARY_DIR}/LoomFreestanding_${operation}.bc")
  string(TOLOWER "${operation}" function)
  set(format double)
  if(operation MATCHES "f$")
    set(format float)
  endif()
  add_custom_command(
    OUTPUT "${part}"
    COMMAND "${LLVM_TOOLS_BINARY_DIR}/clang"
      ${LOOM_FREESTANDING_TARGET_OPTIONS} -std=c17 -ffp-contract=off -fno-math-errno
      "-DLOOM_CORE_MATH_SOURCE=\"CoreMath${operation}.inc\""
      "-DLOOM_CORE_MATH_OPERATION=${function}" "-DLOOM_FLOAT_TYPE=${format}"
      "-DLOOM_CORE_MATH_ARITY=${special_math_arity_${operation}}"
      -c "${special_math_sources}/SpecialMath.c" -o "${part}"
    DEPENDS "${special_math_provenance}"
    VERBATIM
  )
  list(APPEND special_math_bitcode "${part}")
endforeach()
set(special_math_runtime "${CMAKE_CURRENT_BINARY_DIR}/LoomFreestandingSpecialMath.bc")
set(LOOM_FREESTANDING_SPECIAL_MATH_HEADER
  "${CMAKE_CURRENT_BINARY_DIR}/LoomFreestandingSpecialMathBitcode.h")
add_custom_command(
  OUTPUT "${special_math_runtime}"
  COMMAND "${LLVM_TOOLS_BINARY_DIR}/llvm-link"
    ${special_math_bitcode} -o "${special_math_runtime}"
  DEPENDS "${special_math_provenance}" ${special_math_bitcode}
  VERBATIM
)
add_custom_command(
  OUTPUT "${LOOM_FREESTANDING_SPECIAL_MATH_HEADER}"
  COMMAND "${Python3_EXECUTABLE}"
    "${LOOM_SOURCE_DIR}/scripts/embed_binary.py"
    --input "${special_math_runtime}"
    --output "${LOOM_FREESTANDING_SPECIAL_MATH_HEADER}"
    --symbol freestandingSpecialMathBitcode
  DEPENDS "${special_math_runtime}" "${LOOM_SOURCE_DIR}/scripts/embed_binary.py"
  VERBATIM
)
add_custom_command(
  OUTPUT "${LOOM_FREESTANDING_MATH_HEADER}"
  COMMAND "${Python3_EXECUTABLE}"
    "${LOOM_SOURCE_DIR}/scripts/embed_binary.py"
    --input "${LOOM_FREESTANDING_MATH_BITCODE}"
    --output "${LOOM_FREESTANDING_MATH_HEADER}"
    --symbol freestandingMathBitcode
  DEPENDS
    "${LOOM_FREESTANDING_MATH_BITCODE}"
    "${LOOM_SOURCE_DIR}/scripts/embed_binary.py"
  VERBATIM
)

set(LOOM_FREESTANDING_MEMORY_PARTS)
foreach(operation IN ITEMS memcpy memmove memset)
  set(part "${CMAKE_CURRENT_BINARY_DIR}/LoomFreestanding_${operation}.bc")
  add_custom_command(
    OUTPUT "${part}"
    COMMAND "${LLVM_TOOLS_BINARY_DIR}/clang++"
      ${LOOM_FREESTANDING_RUNTIME_COMPILE_OPTIONS}
      -c "${LOOM_EXTERNAL_SOURCE_DIR}/llvm/libc/src/string/${operation}.cpp"
      -o "${part}"
    DEPENDS
      "${LOOM_EXTERNAL_SOURCE_DIR}/llvm/libc/src/string/${operation}.cpp"
      ${LOOM_LLVM_LIBC_RUNTIME_HEADERS}
    VERBATIM
  )
  list(APPEND LOOM_FREESTANDING_MEMORY_PARTS "${part}")
endforeach()
set(LOOM_FREESTANDING_MEMORY_BITCODE
  "${CMAKE_CURRENT_BINARY_DIR}/LoomFreestandingMemory.bc")
set(LOOM_FREESTANDING_MEMORY_HEADER
  "${CMAKE_CURRENT_BINARY_DIR}/LoomFreestandingMemoryBitcode.h")
add_custom_command(
  OUTPUT "${LOOM_FREESTANDING_MEMORY_BITCODE}"
  COMMAND "${LLVM_TOOLS_BINARY_DIR}/llvm-link"
    ${LOOM_FREESTANDING_MEMORY_PARTS}
    -o "${LOOM_FREESTANDING_MEMORY_BITCODE}"
  DEPENDS ${LOOM_FREESTANDING_MEMORY_PARTS}
  VERBATIM
)
add_custom_command(
  OUTPUT "${LOOM_FREESTANDING_MEMORY_HEADER}"
  COMMAND "${Python3_EXECUTABLE}"
    "${LOOM_SOURCE_DIR}/scripts/embed_binary.py"
    --input "${LOOM_FREESTANDING_MEMORY_BITCODE}"
    --output "${LOOM_FREESTANDING_MEMORY_HEADER}"
    --symbol freestandingMemoryBitcode
  DEPENDS
    "${LOOM_FREESTANDING_MEMORY_BITCODE}"
    "${LOOM_SOURCE_DIR}/scripts/embed_binary.py"
  VERBATIM
)

add_library(LoomApplicationBuild
  ApplicationRuntimeValidation.cpp
  Build.cpp
  BuildDiagnostics.cpp
  PairDecisionDiagnostics.cpp
  DeploymentBuild.cpp
  ExecutionGlue.cpp
  SpatialInvocationPlan.cpp
  MappingExecution.cpp
  PairDecision.cpp
  ProductBuild.cpp
  ProductVisualization.cpp
  Quality.cpp
  "${LOOM_FREESTANDING_MATH_HEADER}"
  "${LOOM_FREESTANDING_SPECIAL_MATH_HEADER}"
  "${LOOM_FREESTANDING_MEMORY_HEADER}"
)

add_library(LoomApplicationDeploymentRuntime
  DeploymentRuntime.cpp
  ResourceTimeExecution.cpp
)

target_include_directories(LoomApplicationDeploymentRuntime PUBLIC
  $<BUILD_INTERFACE:${LOOM_SOURCE_DIR}/include>
)

target_link_libraries(LoomApplicationDeploymentRuntime PUBLIC
  LoomApplicationRuntimeManifest
  LoomCommon
  LoomDeployment
  LoomRuntimeResourceTime
  LoomSimulator
  LLVMSupport
)

target_include_directories(LoomApplicationBuild PUBLIC
  $<BUILD_INTERFACE:${LOOM_SOURCE_DIR}/include>
)
target_include_directories(LoomApplicationBuild PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}"
)

target_compile_definitions(LoomApplicationBuild PRIVATE
  LOOM_LLVM_TOOLS_DIR="${LLVM_TOOLS_BINARY_DIR}"
)

target_link_libraries(LoomApplicationBuild PUBLIC
  LoomApplicationRuntimeManifest
  LoomCommon
  LoomDeployment
  LoomDSE
  LoomDSECompilerGenerator
  LoomDSEProductionOwners
  LoomFabricArtifact
  LoomFrontendCompilation
  LoomFrontendExecutable
  LoomFrontendExecutableLinker
  LoomHardwareConfiguration
  LoomHardwareImplementation
  LoomMappingArtifact
  LoomRuntimePlatformBinding
  LoomSimulator
  LLVMCore
  LLVMipo
  LLVMTransformUtils
  LLVMSupport
)

target_link_libraries(LoomApplicationBuild PRIVATE
  LoomADGBuilder
  LoomApplicationDeploymentRuntime
  LoomApplicationPortfolio
  LoomExternalTool
)

mlir_target_link_libraries(LoomApplicationBuild PRIVATE
  MLIRArithToLLVM
  MLIRBuiltinToLLVMIRTranslation
  MLIRControlFlowToLLVM
  MLIRConvertToLLVM
  MLIRFuncToLLVM
  MLIRIndexToLLVM
  MLIRLLVMDialect
  MLIRLLVMToLLVMIRTranslation
  MLIRMathToLLVM
  MLIRMemRefToLLVM
  MLIRPass
  MLIRSCFToControlFlow
  MLIRTargetLLVMIRExport
  MLIRUBToLLVM
  MLIRVectorToLLVM
)
