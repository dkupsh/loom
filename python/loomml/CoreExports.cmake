# Preserve the upstream MLIR type identities shared across the two binaries.
set(exports "{\n  global:\n    PyInit__core;\n")
if(MLIR_LIBRARY)
  execute_process(
    COMMAND "${NM}" -D --defined-only --format=posix "${MLIR_LIBRARY}"
    OUTPUT_VARIABLE symbols
    COMMAND_ERROR_IS_FATAL ANY)
  string(REGEX MATCHALL
    "_Z(GVZ|Z)N4mlir6detail14TypeIDResolver[A-Za-z0-9_]+E2id [uVv] "
    type_ids "${symbols}")
  foreach(entry IN LISTS type_ids)
    string(REGEX REPLACE " .*" "" symbol "${entry}")
    string(APPEND exports "    ${symbol};\n")
  endforeach()
endif()
string(APPEND exports "  local: *;\n};\n")
file(CONFIGURE OUTPUT "${OUTPUT}" CONTENT "${exports}" @ONLY)
