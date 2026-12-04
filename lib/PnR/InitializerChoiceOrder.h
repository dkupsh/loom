#ifndef LOOM_PNR_INITIALIZERCHOICEORDER_H
#define LOOM_PNR_INITIALIZERCHOICEORDER_H

#include "PnR/DeterministicSearchProtocol.h"
#include "PnR/PnrIndex.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

namespace loom::pnr::detail {

/// Samples without replacement from a canonical domain. Each requested entry,
/// including the last, consumes one bounded draw when a stream is present.
class InitializerChoiceCursor final {
public:
  InitializerChoiceCursor(llvm::ArrayRef<PnrIndex> canonicalChoices,
                          DeterministicPnrRandomStream *stream,
                          llvm::MutableArrayRef<PnrIndex> fenwickScratch);
  llvm::Expected<PnrIndex> next();

private:
  llvm::ArrayRef<PnrIndex> choices_;
  DeterministicPnrRandomStream *stream_;
  llvm::MutableArrayRef<PnrIndex> fenwick_;
  PnrIndex position_ = 0;
};

/// Builds the exact initializer choice order into caller-owned storage.
/// Canonical choices must already be sorted by their typed choice key.
llvm::Error
buildInitializerChoiceOrder(llvm::ArrayRef<PnrIndex> canonicalChoices,
                            DeterministicPnrRandomStream *diversificationStream,
                            llvm::MutableArrayRef<PnrIndex> choiceOrder,
                            llvm::MutableArrayRef<PnrIndex> fenwickScratch);

} // namespace loom::pnr::detail

#endif // LOOM_PNR_INITIALIZERCHOICEORDER_H
