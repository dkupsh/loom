#ifndef LOOM_LIB_PNR_ENDPOINTLABELSEARCH_H
#define LOOM_LIB_PNR_ENDPOINTLABELSEARCH_H

#include "PnR/EndpointRouter.h"

#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace loom::pnr::endpoint_search {

template <typename... Parts> std::string renderMessage(Parts &&...parts) {
  std::string message;
  llvm::raw_string_ostream stream(message);
  (stream << ... << parts);
  return message;
}

template <typename... Parts>
llvm::Error failure(EndpointRouteSearchFailureKind kind, Parts &&...parts) {
  return llvm::make_error<EndpointRouteSearchFailure>(
      kind, renderMessage("endpoint route search: ", parts...));
}

template <typename... Parts> llvm::Error invalid(Parts &&...parts) {
  return failure(EndpointRouteSearchFailureKind::Invalid,
                 std::forward<Parts>(parts)...);
}

template <typename... Parts> llvm::Error overflow(Parts &&...parts) {
  return failure(EndpointRouteSearchFailureKind::ArithmeticOverflow,
                 std::forward<Parts>(parts)...);
}

inline llvm::Error
completeEndpointExpansionFailure(SpatialPnrWorkLedgerView workLedger,
                                 llvm::Error failure) {
  bool completed = false;
  llvm::Error classified = llvm::handleErrors(
      std::move(failure),
      [&](std::unique_ptr<EndpointRouteSearchFailure> typed) -> llvm::Error {
        completed = typed->kind() != EndpointRouteSearchFailureKind::Invalid;
        return llvm::Error(std::move(typed));
      });
  if (!completed)
    return classified;
  if (llvm::Error error =
          workLedger.consume(SpatialPnrWorkKind::EndpointExpansion))
    return llvm::joinErrors(std::move(classified), std::move(error));
  return classified;
}

/// A label whose accumulated cost is not representable is strictly worse than
/// every finite alternative, so the search drops it instead of failing. The
/// negotiation prices, not the topology, excluded that path, so a search that
/// dropped one and reaches no target reports CostRangeExhausted, not
/// Unreachable.
inline std::optional<RouteCost> representableSum(RouteCost lhs, RouteCost rhs) {
  if (lhs == routeCostInfinity || rhs == routeCostInfinity ||
      lhs > maxFiniteRouteCost - rhs)
    return std::nullopt;
  return lhs + rhs;
}

inline void advanceGeneration(std::vector<std::uint64_t> &epochs,
                       std::uint64_t &generation) {
  ++generation;
  if (generation != 0)
    return;
  std::fill(epochs.begin(), epochs.end(), 0);
  generation = 1;
}

} // namespace loom::pnr::endpoint_search

#endif // LOOM_LIB_PNR_ENDPOINTLABELSEARCH_H
