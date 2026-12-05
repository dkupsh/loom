add_library(LoomEvaluation
  ArtifactImportCache.cpp
  CanonicalSupport.cpp
  CaseSignature.cpp
  CaseText.cpp
  Condition.cpp
  ConditionText.cpp
  Evidence.cpp
  EvidenceText.cpp
  Finding.cpp
  Metric.cpp
  ModelDescriptor.cpp
  ModelParameterBundle.cpp
  ModelParameterContract.cpp
  ../LearnedPolicy/CorrectionPolicyContract.cpp
  ModelProvider.cpp
  NumericValue.cpp
  OwnerError.cpp
  PhysicalRailAnalysis.cpp
  QueryText.cpp
  Request.cpp
  RequestText.cpp
  Scope.cpp
  StandardFindings.cpp
)
add_dependencies(LoomEvaluation LoomImplementationFamiliesIncGen
  LoomOperationSchemasIncGen MLIRDataflowEnumsIncGen MLIRFabricEnumsIncGen)

function(loom_read_policy_digest variable name)
  set(path "${LOOM_SOURCE_DIR}/config/ml/correction-policy-${name}.2.0.sha256")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  file(STRINGS "${path}" digest)
  string(LENGTH "${digest}" length)
  if(NOT length EQUAL 64 OR NOT digest MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "Invalid correction policy digest in ${path}")
  endif()
  set(${variable} "${digest}" PARENT_SCOPE)
endfunction()
loom_read_policy_digest(architecture_digest architecture)
loom_read_policy_digest(load_records_digest load-records)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/CorrectionPolicyArchitectureDigest.inc"
  CONTENT
  "constexpr llvm::StringLiteral architectureDigestHex = \"@architecture_digest@\";\nconstexpr llvm::StringLiteral loadRecordsDigestHex = \"@load_records_digest@\";\n"
  @ONLY)

if(LOOM_ENABLE_LEARNED_CORRECTION)
  set(native_policy_runtime LoomScriptedPolicyCPU)
else()
  add_library(LoomScriptedPolicyUnavailable STATIC
    ../LearnedPolicy/ScriptedPolicyUnavailable.cpp)
  set_target_properties(LoomScriptedPolicyUnavailable PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
  llvm_update_compile_flags(LoomScriptedPolicyUnavailable)
  set(native_policy_runtime LoomScriptedPolicyUnavailable)
endif()
if(LOOM_BUILD_PYTHON)
  # _core shares its process with PyTorch. Resolve the codec against the
  # wheel for that module and the native runtime for all other consumers.
  set(policy_runtime
    "$<IF:$<BOOL:$<TARGET_PROPERTY:LOOM_USES_TORCH_WHEEL>>,LoomScriptedPolicyWheel,${native_policy_runtime}>")
else()
  set(policy_runtime "${native_policy_runtime}")
endif()

target_include_directories(LoomEvaluation PUBLIC
  $<BUILD_INTERFACE:${LOOM_SOURCE_DIR}/include>
)
target_include_directories(LoomEvaluation PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

target_link_libraries(LoomEvaluation PUBLIC
  LoomCommon
  LoomExternalTool
  LoomImplementationPlatform
  LLVMSupport
)
target_link_libraries(LoomEvaluation PRIVATE
  LoomCorrectionOperationTable
  "${policy_runtime}"
)
