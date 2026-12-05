#ifndef LOOM_LIB_PNR_SPATIALTAGCONFLICTGRAPH_H
#define LOOM_LIB_PNR_SPATIALTAGCONFLICTGRAPH_H

#include "PnR/PnrIndex.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

namespace loom::pnr::detail {

/// A sorted adjacency row backed by ordinals or by words with one bit per
/// vertex. Dense rows avoid one ordinal allocation for every conflict.
class SpatialTagNeighbors final {
public:
  explicit SpatialTagNeighbors(llvm::ArrayRef<PnrIndex> sparse)
      : sparse_(sparse) {}
  explicit SpatialTagNeighbors(llvm::ArrayRef<std::uint64_t> words,
                               std::size_t vertices)
      : words_(words), vertices_(vertices) {}

  class Iterator final {
  public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = PnrIndex;
    using difference_type = std::ptrdiff_t;
    using pointer = void;
    using reference = PnrIndex;

    Iterator() = default;
    Iterator(const SpatialTagNeighbors *row, bool end) : row_(row) {
      if (row_->words_.empty()) {
        position_ = end ? row_->sparse_.size() : 0;
      } else if (end) {
        position_ = row_->words_.size();
      } else {
        remaining_ = row_->words_.front();
        skipEmptyWords();
      }
    }
    PnrIndex operator*() const {
      return row_->words_.empty()
                 ? row_->sparse_[position_]
                 : static_cast<PnrIndex>(position_ * 64 +
                                         llvm::countr_zero(remaining_));
    }
    Iterator &operator++() {
      if (row_->words_.empty()) {
        ++position_;
      } else {
        remaining_ &= remaining_ - 1;
        skipEmptyWords();
      }
      return *this;
    }
    Iterator operator++(int) {
      Iterator previous = *this;
      ++*this;
      return previous;
    }
    friend bool operator==(const Iterator &lhs, const Iterator &rhs) {
      return lhs.row_ == rhs.row_ && lhs.position_ == rhs.position_ &&
             lhs.remaining_ == rhs.remaining_;
    }
    friend bool operator!=(const Iterator &lhs, const Iterator &rhs) {
      return !(lhs == rhs);
    }

  private:
    void skipEmptyWords() {
      while (remaining_ == 0 && ++position_ < row_->words_.size())
        remaining_ = row_->words_[position_];
    }
    const SpatialTagNeighbors *row_ = nullptr;
    std::size_t position_ = 0;
    std::uint64_t remaining_ = 0;
  };

  Iterator begin() const { return Iterator(this, false); }
  Iterator end() const { return Iterator(this, true); }
  std::size_t size() const {
    if (words_.empty())
      return sparse_.size();
    std::size_t count = 0;
    for (const auto word : words_)
      count += llvm::popcount(word);
    return count;
  }
  bool contains(PnrIndex vertex) const {
    if (words_.empty())
      return std::binary_search(sparse_.begin(), sparse_.end(), vertex);
    return vertex < vertices_ && ((words_[vertex / 64] >> (vertex % 64)) & 1);
  }

private:
  llvm::ArrayRef<PnrIndex> sparse_;
  llvm::ArrayRef<std::uint64_t> words_;
  std::size_t vertices_ = 0;
};

inline constexpr std::size_t spatialTagDenseConflictThreshold = 512;

class SpatialTagConflictGraph final {
public:
  std::size_t size() const { return vertices_; }
  std::size_t retainedBytes() const {
    return words_.capacity() * sizeof(std::uint64_t);
  }
  bool reset(std::size_t vertices) {
    const std::size_t words = vertices / 64 + (vertices % 64 != 0);
    if (words != 0 && vertices > words_.max_size() / words)
      return false;
    vertices_ = vertices;
    wordsPerVertex_ = words;
    words_.assign(vertices * words, 0);
    return true;
  }
  void release() { *this = SpatialTagConflictGraph{}; }
  SpatialTagNeighbors neighbors(PnrIndex vertex) const {
    assert(vertex < vertices_);
    return SpatialTagNeighbors(
        llvm::ArrayRef(words_).slice(static_cast<std::size_t>(vertex) *
                                         wordsPerVertex_,
                                     wordsPerVertex_),
        vertices_);
  }
  bool insert(PnrIndex vertex, PnrIndex neighbor) {
    assert(vertex < vertices_ && neighbor < vertices_);
    auto &word = words_[static_cast<std::size_t>(vertex) * wordsPerVertex_ +
                        neighbor / 64];
    const std::uint64_t mask = std::uint64_t{1} << (neighbor % 64);
    const bool added = (word & mask) == 0;
    word |= mask;
    return added;
  }
  friend bool operator==(const SpatialTagConflictGraph &lhs,
                         const SpatialTagConflictGraph &rhs) {
    return lhs.vertices_ == rhs.vertices_ && lhs.words_ == rhs.words_;
  }

private:
  std::size_t vertices_ = 0;
  std::size_t wordsPerVertex_ = 0;
  std::vector<std::uint64_t> words_;
};

} // namespace loom::pnr::detail

#endif // LOOM_LIB_PNR_SPATIALTAGCONFLICTGRAPH_H
