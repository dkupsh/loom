#ifndef LOOM_SYNTHETIC_EMISSION_H
#define LOOM_SYNTHETIC_EMISSION_H

#include "Synthetic/Catalog.h"

#include "llvm/Support/raw_ostream.h"

namespace loom::synthetic::detail {

constexpr unsigned arrayLength = 2048;
// Input buffers leave slack for the offset a Nest applies to its child.
constexpr unsigned inputLength = arrayLength + 16;
constexpr llvm::StringLiteral sourceName = "workload.c";
constexpr llvm::StringLiteral sourceLocation = "/synthetic/workload.c";

struct LineRange {
  unsigned first, last;
};

struct ScatterPhases {
  LineRange initialization, measured;
  unsigned initializationUpdates, measuredUpdates, conflicts;
};

struct EmittedInstance {
  LineRange range;
  ShapeWitnessRequest shape;
  std::optional<ScatterPhases> scatter;
  std::optional<unsigned> dagEdges;
};

struct Emission {
  std::string source;
  std::vector<EmittedInstance> instances;
};

class Source {
public:
  explicit Source(std::string &bytes, unsigned indent = 0)
      : indent(indent), stream(bytes) {}

  template <typename... Args> void line(const Args &...args) {
    stream.indent(indent);
    (stream << ... << args) << '\n';
    ++nextLine;
  }

  unsigned nextLine = 1;
  unsigned indent;

private:
  llvm::raw_string_ostream stream;
};

struct Element {
  ElementType type;
  OperationFamily family;

  llvm::StringRef spelling() const;
  unsigned width() const;
  bool floating() const;
  bool fixed() const;
  std::string add(llvm::StringRef a, llvm::StringRef b) const;
  std::string subtract(llvm::StringRef a, llvm::StringRef b) const;
  std::string multiply(llvm::StringRef a, llvm::StringRef b) const;
  std::string less(llvm::StringRef a, llvm::StringRef b) const;
  std::string bits(llvm::StringRef value) const;
  std::string fromBits(llvm::StringRef value) const;
  std::string operation(llvm::StringRef a, llvm::StringRef b,
                        unsigned ordinal) const;
  dataflow::OperationSchemaId bandOperation(unsigned ordinal) const;
};

struct Motif {
  explicit Motif(Source &code, const ArchetypeInstance &instance, unsigned id,
                 std::uint64_t seed);

  Source &code;
  const ArchetypeInstance &instance;
  Element element;
  unsigned id;
  std::uint64_t seed;
  std::string initializer;
  unsigned signalIndex = 0;
  std::optional<ScatterPhases> scatter;
  std::optional<unsigned> dagEdges;
  // Each lane of a loop motif owns one region of every leaf buffer.
  unsigned regions;

  std::string a(unsigned index) const;
  std::string b(unsigned index) const;
  std::string out(unsigned index) const;
  std::string table() const;
  std::string op(llvm::StringRef lhs, llvm::StringRef rhs,
                 unsigned ordinal) const;
  void store(unsigned index, llvm::StringRef value);
  void declare(llvm::StringRef name, llvm::StringRef value);
  ShapeWitnessRequest emit();
  void emitInputInitializer(Source &target) const;
};

// The number of payload regions of a leaf: a loop motif's lanes, else one.
unsigned payloadRegions(const ArchetypeParameters &parameters);
// `index` within payload region `region`: region r spans elements
// [r inputLength, (r + 1) inputLength) of a leaf buffer, and region 0 is the
// motif's own unshifted index.
std::string regionIndex(llvm::StringRef index, unsigned region);

std::uint64_t nextRandom(std::uint64_t &state);
Emission emitWorkload(const WorkloadTree &realized, std::uint64_t seed);

} // namespace loom::synthetic::detail

#endif // LOOM_SYNTHETIC_EMISSION_H
