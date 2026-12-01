#ifndef LOOM_SIMULATOR_DETERMINISTIC_TRANSCENDENTAL_H
#define LOOM_SIMULATOR_DETERMINISTIC_TRANSCENDENTAL_H

#include "Dataflow/IR/OperationSchema.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/Support/Error.h"

namespace loom::sim::detail {

/// `Operation` keeps the evaluator's own NaN result: a unary NaN operand is
/// quieted, and every other NaN result is the MPFR NaN. `Canonical` returns
/// the positive canonical quiet NaN of strict HostCore special math.
enum class MathNaNPolicy { Operation, Canonical };

llvm::Expected<llvm::APFloat> evaluateDeterministicUnaryMath(
    dataflow::OperationSchemaId schema, const llvm::APFloat &operand,
    MathNaNPolicy nanPolicy = MathNaNPolicy::Operation);

llvm::Expected<llvm::APFloat> evaluateDeterministicBinaryMath(
    dataflow::OperationSchemaId schema, const llvm::APFloat &lhs,
    const llvm::APFloat &rhs,
    MathNaNPolicy nanPolicy = MathNaNPolicy::Operation);

} // namespace loom::sim::detail

#endif // LOOM_SIMULATOR_DETERMINISTIC_TRANSCENDENTAL_H
