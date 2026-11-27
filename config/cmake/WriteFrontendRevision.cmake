file(READ "${seed}" _contents)
foreach(_file IN LISTS inputs)
  file(RELATIVE_PATH _name "${root}" "${_file}")
  file(SHA256 "${_file}" _digest)
  string(APPEND _contents "${_name} ${_digest}\n")
endforeach()
string(SHA256 _revision "${_contents}")
file(CONFIGURE OUTPUT "${output}"
  CONTENT "#define LOOM_ACTUAL_FRONTEND_REVISION \"${_revision}\"\n" @ONLY)
