__attribute__((noinline)) void real_band(const unsigned *restrict x, const unsigned *restrict y,
               unsigned *restrict z) {
  z[0] = x[0] + y[0];
  z[1] = x[1] + y[1];
  z[2] = x[2] + y[2];
  z[3] = x[3] + y[3];
}

__attribute__((noinline)) int real_scalar(int a, int b, int c) {
  return (a ^ b) + c;
}

__attribute__((noinline)) int real_mix(int a, int b, int c, int d) {
  return ((a ^ b) + c) & d;
}

int main(void) {
  unsigned a[] = {1, 2, 3, 4}, b[] = {4, 5, 6, 7}, z[4];
  real_band(a, b, z);
  return real_mix(real_scalar(z[1], z[2], z[3]), z[0], z[1], z[2]);
}
