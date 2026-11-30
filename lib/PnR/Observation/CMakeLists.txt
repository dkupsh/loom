add_executable(loom-generate-correction-operation-table EXCLUDE_FROM_ALL
  GenerateOperationTable.cpp
)
target_link_libraries(loom-generate-correction-operation-table PRIVATE
  LoomFabricImplementationFamily
  LLVMSupport
)

set(operation_table "${LOOM_SOURCE_DIR}/config/ml/correction-policy-operations.1.0.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${operation_table}")
file(READ "${operation_table}" operation_table_json)
string(JSON operation_count LENGTH "${operation_table_json}")
math(EXPR composite "${operation_count} - 1")
set(operation_literals "")
foreach(index RANGE 0 ${composite})
  string(JSON operation GET "${operation_table_json}" ${index})
  string(REPLACE "\\" "\\\\" operation "${operation}")
  string(REPLACE "\"" "\\\"" operation "${operation}")
  string(APPEND operation_literals "    \"${operation}\",\n")
endforeach()
configure_file(CorrectionOperationTable.inc.in
  "${CMAKE_BINARY_DIR}/include/PnR/CorrectionOperationTable.inc" @ONLY
)

add_library(LoomCorrectionOperationTable STATIC CorrectionOperationTable.cpp)
set_target_properties(LoomCorrectionOperationTable PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
llvm_update_compile_flags(LoomCorrectionOperationTable)
target_link_libraries(LoomCorrectionOperationTable PRIVATE LLVMSupport)
