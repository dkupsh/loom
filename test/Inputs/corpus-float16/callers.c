// Separate translation unit so ordinary casts exercise the runtime ABI.
_Float16 from_double(double value) { return (_Float16)value; }
_Float16 from_float(float value) { return (_Float16)value; }
float to_float(_Float16 value) {
  // The half argument is in fa0. Clear an unrelated caller-saved register
  // so an incidental integer copy cannot hide a mismatched helper ABI.
  __asm__ volatile("li a0, 0" : : : "a0");
  return (float)value;
}
