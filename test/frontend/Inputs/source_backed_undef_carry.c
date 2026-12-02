/* Back substitution whose singular-pivot return leaves placeholder loop carries. */
typedef struct {
  unsigned short rows;
  unsigned short cols;
  float *data;
} matrix;

__attribute__((noinline)) int solve_upper(const matrix *ut, const matrix *a,
                                          matrix *dst) {
  int n = dst->rows, cols = dst->cols;
  float *x = dst->data, *u = ut->data, *b = a->data;
  for (int j = 0; j < cols; j++) {
    for (int i = n - 1; i >= 0; i--) {
      float sum = b[i * cols + j];
      for (int k = n - 1; k > i; k--)
        sum -= u[n * i + k] * x[cols * k + j];
      if (u[n * i + i] == 0.0f)
        return -5;
      x[i * cols + j] = sum / u[n * i + i];
    }
  }
  return 0;
}

int main(void) {
  float u[4] = {2.0f, 1.0f, 0.0f, 4.0f};
  float b[2] = {4.0f, 8.0f};
  float x[2] = {0.0f, 0.0f};
  matrix ut = {2, 2, u}, a = {2, 1, b}, dst = {2, 1, x};
  return solve_upper(&ut, &a, &dst) != 0 || x[0] != 1.0f || x[1] != 2.0f;
}
