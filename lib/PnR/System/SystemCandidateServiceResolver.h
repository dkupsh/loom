#ifndef LOOM_PNR_SYSTEM_SYSTEMCANDIDATESERVICERESOLVER_H
#define LOOM_PNR_SYSTEM_SYSTEMCANDIDATESERVICERESOLVER_H

#include "PnR/System/SystemCandidateState.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace loom::pnr::detail {

class SystemCandidateInfeasible final
    : public llvm::ErrorInfo<SystemCandidateInfeasible> {
public:
  static char ID;

  enum class Kind : std::uint8_t { FixedConstraint, SelectedCapacity };

  SystemCandidateInfeasible(Kind kind, std::string message)
      : kind_(kind), message_(std::move(message)) {}

  Kind kind() const { return kind_; }
  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;

private:
  Kind kind_;
  std::string message_;
};

llvm::Expected<SystemServiceTargetDomain>
resolveSystemServiceTargetDomain(const FrozenSystemPnrProblem &problem,
                                 PnrIndex context,
                                 llvm::ArrayRef<PnrIndex> threadChoices,
                                 llvm::ArrayRef<PnrIndex> graphChoices);

llvm::Expected<const FrozenSystemMemoryServiceBinding *>
resolveSystemMemoryServiceBinding(const FrozenSystemPnrProblem &problem,
                                  PnrIndex context,
                                  const SystemServiceTargetSubject &subject,
                                  llvm::ArrayRef<PnrIndex> threadChoices,
                                  llvm::ArrayRef<PnrIndex> graphChoices);

llvm::Expected<std::vector<PnrIndex>>
resolveSystemServiceTerminalDomain(const FrozenSystemPnrProblem &problem,
                                   PnrIndex leg, PnrIndex terminal,
                                   llvm::ArrayRef<PnrIndex> threadChoices,
                                   llvm::ArrayRef<PnrIndex> graphChoices);

llvm::Error
verifySystemServiceTargetDomains(const FrozenSystemPnrProblem &problem,
                                 llvm::ArrayRef<PnrIndex> threadChoices,
                                 llvm::ArrayRef<PnrIndex> graphChoices);

} // namespace loom::pnr::detail

#endif // LOOM_PNR_SYSTEM_SYSTEMCANDIDATESERVICERESOLVER_H
