# Link _core so that it exports its Python initializer and exactly the MLIR
# type IDs it both defines and shares with the pinned MLIR library. Used as the
# target's linker launcher; the arguments after `--` are the link command.
# A version script may only name symbols the link defines, so a first link
# exports every MLIR type ID by pattern and the final script names the defined
# ones that the MLIR library also exports.
set(type_id "_Z(GVZ|Z)N4mlir6detail14TypeIDResolver[A-Za-z0-9_]+E2id")

function(exported_type_ids library result)
  execute_process(
    COMMAND "${NM}" -D --defined-only --format=posix "${library}"
    OUTPUT_VARIABLE symbols
    COMMAND_ERROR_IS_FATAL ANY)
  string(REGEX MATCHALL "(^|\n)${type_id} " matches "${symbols}")
  set(names)
  foreach(match IN LISTS matches)
    string(STRIP "${match}" name)
    list(APPEND names "${name}")
  endforeach()
  set(${result} "${names}" PARENT_SCOPE)
endfunction()

function(link_with exported)
  set(script "{\n  global:\n    PyInit__core;\n")
  foreach(symbol IN LISTS exported)
    string(APPEND script "    ${symbol};\n")
  endforeach()
  string(APPEND script "  local: *;\n};\n")
  file(WRITE "${OUTPUT}" "${script}")
  execute_process(
    COMMAND ${command} "-Wl,--version-script,${OUTPUT}"
    COMMAND_ERROR_IS_FATAL ANY)
endfunction()

set(command)
set(separator OFF)
set(target)
set(next_is_target OFF)
math(EXPR last "${CMAKE_ARGC} - 1")
foreach(index RANGE ${last})
  set(argument "${CMAKE_ARGV${index}}")
  if(separator)
    list(APPEND command "${argument}")
    if(next_is_target)
      set(target "${argument}")
    endif()
    string(COMPARE EQUAL "${argument}" "-o" next_is_target)
  elseif(argument STREQUAL "--")
    set(separator ON)
  endif()
endforeach()
if(NOT command OR NOT target)
  message(FATAL_ERROR "CoreExports.cmake expects `-- <link command> -o <target>`")
endif()

if(NOT MLIR_LIBRARY)
  link_with("")
  return()
endif()
link_with("_ZZN4mlir6detail14TypeIDResolver*E2id;_ZGVZN4mlir6detail14TypeIDResolver*E2id")
exported_type_ids("${target}" defined)
exported_type_ids("${MLIR_LIBRARY}" shared)
set(exported)
foreach(symbol IN LISTS defined)
  if(symbol IN_LIST shared)
    list(APPEND exported "${symbol}")
  endif()
endforeach()
link_with("${exported}")
