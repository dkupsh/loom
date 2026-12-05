#include "InitializerChoiceOrder.h"

#include <algorithm>
#include <cassert>
#include <cstdint>

using namespace loom::pnr;
using namespace loom::pnr::detail;

namespace {

PnrIndex selectRemainingChoice(llvm::MutableArrayRef<PnrIndex> fenwick,
                               std::uint64_t selectedRank) {
  const PnrIndex count = static_cast<PnrIndex>(fenwick.size());
  PnrIndex stride = 1;
  while (stride <= count / 2)
    stride *= 2;

  PnrIndex prefix = 0;
  for (; stride != 0; stride /= 2) {
    const PnrIndex next = prefix + stride;
    if (next > count)
      continue;
    const PnrIndex subtreeCount = fenwick[next - 1];
    if (subtreeCount <= selectedRank) {
      selectedRank -= subtreeCount;
      prefix = next;
    }
  }
  assert(prefix < count && "selected rank exceeds initializer domain");

  for (PnrIndex index = prefix + 1; index <= count;
       index += index & (0 - index)) {
    assert(fenwick[index - 1] != 0 &&
           "initializer choice was selected more than once");
    --fenwick[index - 1];
  }
  return prefix;
}

} // namespace

InitializerChoiceCursor::InitializerChoiceCursor(
    llvm::ArrayRef<PnrIndex> canonicalChoices,
    DeterministicPnrRandomStream *stream,
    llvm::MutableArrayRef<PnrIndex> fenwickScratch)
    : choices_(canonicalChoices), stream_(stream),
      fenwick_(fenwickScratch.take_front(canonicalChoices.size())) {
  if (stream_)
    for (PnrIndex index = 1; index <= choices_.size(); ++index)
      fenwick_[index - 1] = index & (0 - index);
}

llvm::Expected<PnrIndex> InitializerChoiceCursor::next() {
  assert(position_ < choices_.size());
  if (!stream_)
    return choices_[position_++];
  auto rank = stream_->nextBounded(choices_.size() - position_);
  if (!rank)
    return rank.takeError();
  ++position_;
  return choices_[selectRemainingChoice(fenwick_, *rank)];
}

llvm::Error loom::pnr::detail::buildInitializerChoiceOrder(
    llvm::ArrayRef<PnrIndex> canonicalChoices,
    DeterministicPnrRandomStream *diversificationStream,
    llvm::MutableArrayRef<PnrIndex> choiceOrder,
    llvm::MutableArrayRef<PnrIndex> fenwickScratch) {
  assert(choiceOrder.size() >= canonicalChoices.size());
  assert(fenwickScratch.size() >= canonicalChoices.size());
  choiceOrder = choiceOrder.take_front(canonicalChoices.size());

  if (!diversificationStream) {
    std::copy(canonicalChoices.begin(), canonicalChoices.end(),
              choiceOrder.begin());
    return llvm::Error::success();
  }
  InitializerChoiceCursor cursor(canonicalChoices, diversificationStream,
                                 fenwickScratch);
  for (PnrIndex &choice : choiceOrder) {
    auto next = cursor.next();
    if (!next)
      return next.takeError();
    choice = *next;
  }
  return llvm::Error::success();
}
