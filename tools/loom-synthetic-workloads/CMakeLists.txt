add_llvm_executable(loom-synthetic-workloads loom-synthetic-workloads.cpp)
llvm_update_compile_flags(loom-synthetic-workloads)
target_link_libraries(loom-synthetic-workloads PRIVATE LoomSynthetic)
target_compile_definitions(loom-synthetic-workloads PRIVATE
  LOOM_SYNTHETIC_INVENTORY_SCRIPT="${CMAKE_CURRENT_SOURCE_DIR}/inventory.py"
)
set_target_properties(loom-synthetic-workloads PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_dependencies(loom-synthetic-workloads loom-cc)
