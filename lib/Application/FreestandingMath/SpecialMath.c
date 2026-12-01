#include "SpecialMath.h"

#include LOOM_CORE_MATH_SOURCE

#define CORE_MATH_ENTRY_IMPL(operation) cr_##operation
#define CORE_MATH_ENTRY(operation) CORE_MATH_ENTRY_IMPL(operation)

#if LOOM_CORE_MATH_ARITY == 1
#define LOOM_PARAMETERS LOOM_FLOAT_TYPE x
#define LOOM_ARGUMENTS x
#define LOOM_TIED_ARGUMENTS "+f"(x)
#elif LOOM_CORE_MATH_ARITY == 2
#define LOOM_PARAMETERS LOOM_FLOAT_TYPE x, LOOM_FLOAT_TYPE y
#define LOOM_ARGUMENTS x, y
#define LOOM_TIED_ARGUMENTS "+f"(x), "+f"(y)
#else
#error "HostCore special math takes one or two operands"
#endif

LOOM_FLOAT_TYPE
LOOM_FREESTANDING_MATH_ENTRY(LOOM_CORE_MATH_OPERATION)(LOOM_PARAMETERS) {
  unsigned long environment;
  // Install round-to-nearest with clear flags. The tied register operands
  // keep the computation between the two changes to floating-point state.
  __asm__ volatile("csrrw %0, fcsr, zero"
                   : "=r"(environment), LOOM_TIED_ARGUMENTS);
  LOOM_FLOAT_TYPE result =
      CORE_MATH_ENTRY(LOOM_CORE_MATH_OPERATION)(LOOM_ARGUMENTS);
  __asm__ volatile("csrw fcsr, %1" : "+f"(result) : "r"(environment));
  return result;
}
