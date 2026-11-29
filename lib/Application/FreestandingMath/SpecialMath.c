#include "SpecialMath.h"

#include LOOM_CORE_MATH_SOURCE

#define CORE_MATH_ENTRY_IMPL(operation) cr_##operation
#define CORE_MATH_ENTRY(operation) CORE_MATH_ENTRY_IMPL(operation)

LOOM_FLOAT_TYPE LOOM_FREESTANDING_MATH_ENTRY(LOOM_CORE_MATH_OPERATION)(
    LOOM_FLOAT_TYPE x) {
  unsigned long environment;
  // Install round-to-nearest with clear flags. The tied register operands
  // keep the computation between the two changes to floating-point state.
  __asm__ volatile("csrrw %0, fcsr, zero" : "=r"(environment), "+f"(x));
  LOOM_FLOAT_TYPE result = CORE_MATH_ENTRY(LOOM_CORE_MATH_OPERATION)(x);
  __asm__ volatile("csrw fcsr, %1" : "+f"(result) : "r"(environment));
  return result;
}
