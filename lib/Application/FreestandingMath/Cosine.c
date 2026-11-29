#include "Cosine.h"

#ifdef LOOM_FREESTANDING_BINARY32
#include "CoreMathCosf.inc"
#define RESULT_TYPE float
#define CORE_MATH_COSINE cr_cosf
#define LOOM_COSINE LOOM_FREESTANDING_COSF
#else
#include "CoreMathCos.inc"
#define RESULT_TYPE double
#define CORE_MATH_COSINE cr_cos
#define LOOM_COSINE LOOM_FREESTANDING_COS
#endif

RESULT_TYPE LOOM_COSINE(RESULT_TYPE x) {
  unsigned long environment;
  // Install round-to-nearest with clear flags. The tied register operands
  // keep the computation between the two changes to floating-point state.
  __asm__ volatile("csrrw %0, fcsr, zero" : "=r"(environment), "+f"(x));
  RESULT_TYPE result = CORE_MATH_COSINE(x);
  __asm__ volatile("csrw fcsr, %1" : "+f"(result) : "r"(environment));
  return result;
}
