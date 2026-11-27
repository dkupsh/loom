extern _Float16 from_double(double);
extern _Float16 from_float(float);
extern float to_float(_Float16);

int check(void) {
  const double wide[] = {1.0, -2.0, 0x1.002p0, 0x1.0020000000001p0,
                         0x1p-24, 0x1.ffep15};
  const unsigned short wide_bits[] = {0x3c00, 0xc000, 0x3c00, 0x3c01,
                                      0x0001, 0x7c00};
  const float narrow[] = {1.0f, -2.0f, 0x1.002p0f, 0x1.004p0f, 0x1p-24f};
  const unsigned short narrow_bits[] = {0x3c00, 0xc000, 0x3c00, 0x3c01, 0x0001};
  union { _Float16 value; unsigned short bits; } half;
  for (unsigned i = 0; i < sizeof(wide) / sizeof(wide[0]); ++i) {
    half.value = from_double(wide[i]);
    if (half.bits != wide_bits[i])
      return 1;
  }
  for (unsigned i = 0; i < sizeof(narrow) / sizeof(narrow[0]); ++i) {
    half.value = from_float(narrow[i]);
    if (half.bits != narrow_bits[i])
      return 2;
    half.bits = narrow_bits[i];
    float expected = i == 2 ? 1.0f : narrow[i];
    if (to_float(half.value) != expected)
      return 3;
  }
  return 0;
}
