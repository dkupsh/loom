#include "Emission.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"

#include <algorithm>
#include <cstdint>

namespace loom::synthetic::detail {
namespace {

using llvm::StringRef;
using std::to_string;

constexpr Element channelType{ElementType::I64,
                              OperationFamily::ModularArithmetic};

std::string buffer(StringRef stem, unsigned index) {
  return stem.str() + to_string(index);
}

unsigned leaves(const WorkloadTree &tree) {
  if (std::holds_alternative<ArchetypeInstance>(tree.node))
    return 1;
  unsigned count = 0;
  for (const auto &child : tree.children)
    count += leaves(child);
  return count;
}

const ArchetypeInstance &firstLeaf(const WorkloadTree &tree) {
  if (const auto *instance = std::get_if<ArchetypeInstance>(&tree.node))
    return *instance;
  return firstLeaf(tree.children.front());
}

struct Channel {
  Element element;
  std::string data;
  unsigned signal;
};

struct Input {
  std::optional<Channel> upstream;
  std::optional<Channel> shared;
  std::vector<unsigned> loopIndexes;
};

struct Storage {
  std::string name;
  Element element;
  unsigned length;
  bool output;
};

class TranslationUnit {
public:
  TranslationUnit(const WorkloadTree &tree, std::uint64_t seed)
      : body(bodyText, 2), initialization(initText, 2), seed(seed) {
    instances.reserve(leaves(tree));
  }

  Emission emit(const WorkloadTree &tree);

private:
  Channel emitTree(const WorkloadTree &tree, const Input &input);
  Channel emitLeaf(const ArchetypeInstance &instance, const Input &input);
  Channel emitNest(const Nest &nest, const WorkloadTree &child, Input input);
  Channel emitForkJoin(const WorkloadTree &tree, const Input &input);

  std::string bodyText, initText, tables;
  Source body, initialization;
  std::vector<Storage> storage;
  std::vector<EmittedInstance> instances;
  std::uint64_t seed;
  unsigned nextLoop = 0, nextAux = 0;
};

std::string channelValue(const Channel &channel, StringRef index) {
  return channel.element.bits(channel.data + "[" + index.str() + "]");
}

std::string convert(Element output, const Channel &input, StringRef index) {
  const std::string expression = input.data + "[" + index.str() + "]";
  if (output.type == input.element.type)
    return expression;
  if (output.floating() && input.element.floating())
    return "((" + output.spelling().str() + ")" + expression + ")";
  return output.fromBits(input.element.bits(expression));
}

Channel TranslationUnit::emitLeaf(const ArchetypeInstance &instance,
                                  const Input &input) {
  unsigned id = instances.size();
  auto element = Element{instance.element, instance.operations};
  auto aName = buffer("a", id), bName = buffer("b", id),
       idxName = buffer("ix", id);
  auto outName = buffer("out", id);
  Element u32{ElementType::I32, OperationFamily::ModularArithmetic};
  const unsigned regions = payloadRegions(instance.parameters);
  const unsigned length = regions * inputLength;
  storage.push_back({aName, element, length, false});
  storage.push_back({bName, element, length, false});
  storage.push_back({idxName, u32, length, false});
  storage.push_back({outName, element, length, true});

  body.line("{");
  body.indent += 2;
  body.line("typedef ", element.spelling(), " e_t;");
  std::string data = aName;
  if (input.shared || input.upstream) {
    const auto &primary = input.shared ? *input.shared : *input.upstream;
    if (primary.element.type == element.type &&
        !(input.shared && input.upstream) && regions == 1) {
      data = primary.data;
    } else {
      // Every payload region receives its own copy of the input channel.
      data = buffer("input", id);
      storage.push_back({data, element, length, false});
      body.line("for (unsigned j = 0; j < ", inputLength, "u; ++j) {");
      std::string expr = convert(element, primary, "j");
      if (input.shared && input.upstream)
        expr = element.add(expr, convert(element, *input.upstream,
                                         to_string(input.upstream->signal)));
      if (regions == 1) {
        body.line("  ", data, "[j] = ", expr, ";");
      } else {
        body.line("  e_t v = ", expr, ";");
        for (unsigned region = 0; region < regions; ++region)
          body.line("  ", data, "[", regionIndex("j", region), "] = v;");
      }
      body.line("}");
    }
  }
  if (!input.loopIndexes.empty()) {
    std::string offset = "0u";
    for (unsigned loop : input.loopIndexes)
      offset += " + " + buffer("n", loop);
    data += " + ((" + offset + ") & 15u)";
  }
  body.line("const e_t *a = ", data, ", *b = ", bName, ";");
  body.line("const u32 *ix = ", idxName, ";");
  body.line("e_t *out = ", outName, ";");
  if (!input.loopIndexes.empty()) {
    if (const auto *scatter =
            std::get_if<ScatterUpdateParameters>(&instance.parameters)) {
      body.line("/* Clear storage before this scatter invocation. */");
      if (regions == 1) {
        body.line("for (unsigned j = 0; j < ", scatter->bins,
                  "u; ++j) out[j] = 0;");
      } else {
        body.line("for (unsigned j = 0; j < ", scatter->bins, "u; ++j) {");
        for (unsigned region = 0; region < regions; ++region)
          body.line("  out[", regionIndex("j", region), "] = 0;");
        body.line("}");
      }
    }
  }
  const unsigned firstLine = body.nextLine;

  Motif motif(body, instance, id, nextRandom(seed));
  auto shape = motif.emit();
  instances.push_back({{firstLine, body.nextLine - 1},
                       std::move(shape),
                       motif.scatter,
                       motif.dagEdges});

  body.indent -= 2;
  body.line("}");
  motif.emitInputInitializer(initialization);
  if (const auto *table =
          std::get_if<TableLookupParameters>(&instance.parameters)) {
    Source decl(tables);
    decl.line("static const ", element.spelling(), " ", motif.table(), "[",
              table->entries, "] = {");
    auto rng = motif.seed;
    for (unsigned i = 0; i < table->entries; ++i)
      decl.line("  ", element.fromBits(to_string(nextRandom(rng)) + "ull"),
                ",");
    decl.line("};");
  }
  return {element, outName, motif.signalIndex};
}

Channel TranslationUnit::emitForkJoin(const WorkloadTree &tree,
                                      const Input &input) {
  std::vector<Channel> branches;
  for (const auto &branch : tree.children)
    branches.push_back(emitTree(branch, input));
  std::string result = buffer("joined", nextAux++);
  storage.push_back({result, channelType, inputLength, true});
  // The branch buffers are independent. Combine corresponding results, and
  // fold the representative values into the leading element for scalar paths.
  body.line("for (unsigned j = 0; j < ", arrayLength, "u; ++j) {");
  std::string combination = "0ull";
  for (const auto &branch : branches)
    combination =
        "(" + combination + " * 33ull + " + channelValue(branch, "j") + ")";
  body.line("  ", result, "[j] = ", combination, ";");
  body.line("}");
  for (const auto &branch : branches)
    body.line(result, "[0] = ", result, "[0] * 33ull + ",
              channelValue(branch, to_string(branch.signal)), ";");
  return {channelType, result, 0};
}

Channel TranslationUnit::emitNest(const Nest &nest, const WorkloadTree &child,
                                  Input input) {
  const unsigned id = nextAux++;
  std::string result = buffer("nested", id), accumulator = buffer("acc", id);
  storage.push_back({result, channelType, inputLength, true});
  body.line("u64 ", accumulator, " = 0ull;");
  for (unsigned depth = 0; depth < nest.depth; ++depth) {
    unsigned loop = nextLoop++;
    std::string index = buffer("n", loop);
    if (nest.bounds == NestBounds::Tiled) {
      std::string tile = buffer("tile", loop);
      body.line("for (unsigned ", tile, " = 0; ", tile, " < 3u; ", tile,
                " += 2u) {");
      body.indent += 2;
      body.line("for (unsigned ", index, " = ", tile, "; ", index, " < 3u && ",
                index, " < ", tile, " + 2u; ++", index, ") {");
    } else {
      std::string limit = "3u";
      if (nest.bounds == NestBounds::Triangular && depth)
        limit = buffer("n", input.loopIndexes.back()) + " + 1u";
      body.line("for (unsigned ", index, " = 0; ", index, " < ", limit, "; ++",
                index, ") {");
    }
    body.indent += 2;
    input.loopIndexes.push_back(loop);
    if (!nest.perfect)
      body.line(accumulator, " = ", accumulator, " * 33ull + ", index, ";");
  }
  Channel childOutput = emitTree(child, input);
  body.line(accumulator, " = ", accumulator, " * 33ull + ",
            channelValue(childOutput, to_string(childOutput.signal)), ";");
  for (unsigned depth = 0; depth < nest.depth; ++depth) {
    body.indent -= 2;
    body.line("}");
    if (nest.bounds == NestBounds::Tiled) {
      body.indent -= 2;
      body.line("}");
    }
  }
  body.line(result, "[0] = ", accumulator, ";");
  return {channelType, result, 0};
}

Channel TranslationUnit::emitTree(const WorkloadTree &tree,
                                  const Input &input) {
  if (const auto *instance = std::get_if<ArchetypeInstance>(&tree.node))
    return emitLeaf(*instance, input);
  if (const auto *nest = std::get_if<Nest>(&tree.node))
    return emitNest(*nest, tree.children.front(), input);
  if (std::holds_alternative<ForkJoin>(tree.node))
    return emitForkJoin(tree, input);
  Input next = input;
  if (std::holds_alternative<MultiPass>(tree.node)) {
    if (!next.shared) {
      const auto &first = firstLeaf(tree);
      next.shared = next.upstream.value_or(Channel{
          {first.element, first.operations}, buffer("a", instances.size()), 0});
    }
    next.upstream.reset();
  }
  Channel channel = emitTree(tree.children.front(), next);
  for (const auto &child : llvm::drop_begin(tree.children)) {
    next.upstream = channel;
    channel = emitTree(child, next);
  }
  return channel;
}

void emitFixedPoint(Source &source, unsigned width) {
  const auto id = to_string(width);
  const auto type = "i" + id;
  const unsigned fractional = width - 1;
  const std::int64_t maximum = (std::int64_t(1) << fractional) - 1;
  source.line("static inline __attribute__((always_inline)) ", type, " qsat",
              id, "(i64 x) {");
  source.line("  return (", type, ")(x > ", maximum, "ll ? ", maximum, "ll :");
  source.line("      (x < ", -maximum - 1, "ll ? ", -maximum - 1, "ll : x));");
  source.line("}");
  source.line("static inline __attribute__((always_inline)) ", type, " qadd",
              id, "(", type, " a, ", type, " b) { return qsat", id,
              "((i64)a + b); }");
  source.line("static inline __attribute__((always_inline)) ", type, " qsub",
              id, "(", type, " a, ", type, " b) { return qsat", id,
              "((i64)a - b); }");
  source.line("static inline __attribute__((always_inline)) ", type, " qmul",
              id, "(", type, " a, ", type, " b) {");
  source.line("  i64 product = (i64)a * b;");
  source.line("  return qsat", id, "((product + ",
              std::int64_t(1) << (fractional - 1), "ll) >> ", fractional,
              "u);");
  source.line("}");
}

void emitPreamble(Source &source, const std::vector<Storage> &storage) {
  source.line("typedef unsigned char u8;");
  source.line("typedef unsigned short u16;");
  source.line("typedef unsigned int u32;");
  source.line("typedef unsigned long long u64;");
  source.line("typedef signed char i8;");
  source.line("typedef short i16;");
  source.line("typedef int i32;");
  source.line("typedef long long i64;");
  source.line("extern int printf(const char *, ...);");
  source.line("");
  for (unsigned width : {8u, 16u, 32u})
    if (llvm::any_of(storage, [&](const Storage &slot) {
          return slot.element.fixed() && slot.element.width() == width;
        }))
      emitFixedPoint(source, width);
  source.line("static inline u64 next(u64 *p) {");
  source.line("  u64 z = (*p += 0x9e3779b97f4a7c15ull);");
  source.line("  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;");
  source.line("  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;");
  source.line("  return z ^ (z >> 31);");
  source.line("}");
  source.line("");
}

Emission TranslationUnit::emit(const WorkloadTree &tree) {
  emitTree(tree, {});
  Emission output;
  Source source(output.source);
  emitPreamble(source, storage);
  for (StringRef line : llvm::split(StringRef(tables), '\n'))
    if (!line.empty())
      source.line(line);
  for (const auto &slot : storage)
    source.line("static ", slot.element.spelling(), " storage_", slot.name, "[",
                slot.length, "];");
  source.line("");
  source.line("__attribute__((noinline)) static void initialize(void) {");
  for (StringRef line : llvm::split(StringRef(initText), '\n'))
    if (!line.empty())
      source.line(line);
  source.line("}");
  source.line("");
  source.line("__attribute__((noinline)) void kernel(");
  for (auto [i, slot] : llvm::enumerate(storage))
    source.line("    ", slot.element.spelling(), " *restrict ", slot.name,
                i + 1 == storage.size() ? ") {" : ",");
  const unsigned bodyOffset = source.nextLine - 1;
  for (StringRef line : llvm::split(StringRef(bodyText), '\n'))
    if (!line.empty())
      source.line(line);
  source.line("}");
  source.line("");
  source.line("int main(void) {");
  source.line("  initialize();");
  source.line("  kernel(");
  for (auto [i, slot] : llvm::enumerate(storage))
    source.line("      storage_", slot.name,
                i + 1 == storage.size() ? ");" : ",");
  source.line("  u64 checksum = 0;");
  for (const auto &slot : storage) {
    if (!slot.output)
      continue;
    source.line("  for (unsigned j = 0; j < ", slot.length, "u; ++j)");
    source.line("    checksum = checksum * 33ull + ",
                slot.element.bits("storage_" + slot.name + "[j]"), ";");
  }
  source.line("  printf(\"%llu\\n\", checksum);");
  source.line("  return 0;");
  source.line("}");

  auto shift = [&](LineRange &span) {
    span.first += bodyOffset;
    span.last += bodyOffset;
  };
  for (auto &instance : instances) {
    shift(instance.range);
    if (instance.scatter) {
      shift(instance.scatter->initialization);
      shift(instance.scatter->measured);
    }
  }
  output.instances = std::move(instances);
  return output;
}

} // namespace

std::uint64_t nextRandom(std::uint64_t &state) {
  std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

Motif::Motif(Source &code, const ArchetypeInstance &instance, unsigned id,
             std::uint64_t seed)
    : code(code), instance(instance),
      element{instance.element, instance.operations}, id(id), seed(seed),
      regions(payloadRegions(instance.parameters)) {}
std::string Motif::a(unsigned index) const {
  return "a[" + to_string(index) + "]";
}
std::string Motif::b(unsigned index) const {
  return "b[" + to_string(index) + "]";
}
std::string Motif::out(unsigned index) const {
  return "out[" + to_string(index) + "]";
}
std::string Motif::table() const { return buffer("table", id); }
std::string Motif::op(StringRef lhs, StringRef rhs, unsigned ordinal) const {
  return element.operation(lhs, rhs, ordinal);
}
void Motif::store(unsigned index, StringRef value) {
  code.line(out(index), " = ", value, ";");
}
void Motif::declare(StringRef name, StringRef value) {
  code.line("e_t ", name, " = ", value, ";");
}
void Motif::emitInputInitializer(Source &target) const {
  target.line("{");
  target.indent += 2;
  target.line("u64 rng = ", seed, "ull;");
  target.line("u32 *ix = storage_", buffer("ix", id), ";");
  target.line("for (unsigned k = 0; k < ", regions * inputLength, "u; ++k) {");
  target.line("  storage_", buffer("a", id),
              "[k] = ", element.fromBits("next(&rng)"), ";");
  target.line("  storage_", buffer("b", id),
              "[k] = ", element.fromBits("next(&rng)"), ";");
  target.line("  ix[k] = (u32)next(&rng);");
  target.line("}");
  // Every payload region holds the motif's own index structure.
  if (regions > 1 && !initializer.empty()) {
    target.line("for (unsigned region = 0; region < ", regions,
                "u; ++region) {");
    target.indent += 2;
    target.line("u32 *ix = storage_", buffer("ix", id), " + region * ",
                inputLength, "u;");
  }
  for (StringRef line : llvm::split(StringRef(initializer), '\n'))
    if (!line.empty())
      target.line(line);
  if (regions > 1 && !initializer.empty()) {
    target.indent -= 2;
    target.line("}");
  }
  target.indent -= 2;
  target.line("}");
}
std::string regionIndex(StringRef index, unsigned region) {
  if (region == 0)
    return index.str();
  const bool simple =
      llvm::all_of(index, [](char c) { return llvm::isAlnum(c) || c == '_'; });
  const std::string operand = simple ? index.str() : "(" + index.str() + ")";
  return operand + " + " + to_string(region * inputLength) + "u";
}
Emission emitWorkload(const WorkloadTree &tree, std::uint64_t seed) {
  return TranslationUnit(tree, seed).emit(tree);
}

} // namespace loom::synthetic::detail
