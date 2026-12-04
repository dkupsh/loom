#include "Synthetic/Catalog.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <limits>
#include <numeric>

namespace loom::synthetic {
namespace {

using llvm::StringRef;
using llvm::json::Array;
using llvm::json::Object;
using llvm::json::Value;

constexpr StringRef archetypes[] = {
    "SerialChain", "SimdBand",      "ReductionTree",     "Accumulate",
    "Broadcast",   "Reconvergent",  "IrregularFanIn",    "StencilWindow",
    "LoopCarried", "Butterfly",     "Systolic",          "SortNetwork",
    "RandomDag",   "Predicated",    "DataDependentLoop", "BitSerial",
    "Strided",     "Gather",        "ScatterUpdate",     "Compaction",
    "TableLookup", "MemoryCarried", "Worklist"};
static_assert(std::size(archetypes) ==
              std::variant_size_v<ArchetypeParameters>);

constexpr StringRef elements[] = {"I8",  "I16", "I32", "I64", "F16",
                                  "F32", "Q7",  "Q15", "Q31"};
constexpr StringRef families[] = {"IntegerArithmetic",     "FloatArithmetic",
                                  "DivisionAndSquareRoot", "Transcendental",
                                  "BitwiseAndShift",       "CompareAndSelect",
                                  "ModularArithmetic"};
constexpr StringRef reductions[] = {"Sum", "Max", "Min", "ArgMax"};
constexpr StringRef boundaries[] = {"None", "Clamp", "Predicated"};
constexpr StringRef networks[] = {"Bitonic", "OddEven"};
constexpr StringRef predicates[] = {"Select", "IfElse"};
constexpr StringRef dynamics[] = {"While", "EarlyExit", "VariableBound"};
constexpr StringRef gathers[] = {"Permutation", "Random", "Csr"};
constexpr StringRef directions[] = {"Forward", "Backward"};
constexpr StringRef worklists[] = {"Queue", "Stack"};
constexpr StringRef bounds[] = {"Rectangular", "Triangular", "Tiled"};

template <typename T> bool valid(T value, llvm::ArrayRef<StringRef> spellings) {
  return static_cast<unsigned>(value) < spellings.size();
}
template <typename T, size_t N>
StringRef spell(T value, const StringRef (&spellings)[N]) {
  if (!valid(value, spellings))
    return "<invalid>";
  return spellings[static_cast<unsigned>(value)];
}

llvm::Error invalid(llvm::Twine detail) {
  return llvm::make_error<InvalidWorkloadRequest>(
      RequestRejection::InvalidDomain, detail.str());
}
llvm::Error unsupported(llvm::Twine detail) {
  return llvm::make_error<InvalidWorkloadRequest>(
      RequestRejection::UnsupportedFrontend, detail.str());
}

template <typename T> constexpr bool between(T value, T min, T max) {
  return min <= value && value <= max;
}

bool powerBetween(unsigned value, unsigned min, unsigned max) {
  return between(value, min, max) && llvm::isPowerOf2_32(value);
}

// Loop motifs place each lane in its own slice of the leaf's buffers.
constexpr unsigned maximumLanes = 32;

bool lanes(unsigned value) { return between(value, 1u, maximumLanes); }

bool domain(SerialChainShape p) { return between(p.depth, 2u, 256u); }
bool domain(SimdBandParameters p) { return between(p.lanes, 2u, 256u); }
bool domain(ReductionTreeShape p) {
  return between(p.lanes, 2u, 64u) && valid(p.kind, reductions);
}
bool domain(AccumulateParameters p) {
  return between(p.lanes, 1u, 64u) && between(p.tripCount, 4u, 1024u);
}
bool domain(BroadcastShape p) { return between(p.consumers, 2u, 256u); }
bool domain(ReconvergentShape p) {
  return p.shortDepth < p.longDepth && between(p.shortDepth, 1u, 128u) &&
         between(p.longDepth, 1u, 128u);
}
bool domain(const IrregularFanInParameters &p) {
  if (!between(p.fanIns.size(), std::size_t(2), std::size_t(64)))
    return false;
  auto [minimum, maximum] =
      std::minmax_element(p.fanIns.begin(), p.fanIns.end());
  return *minimum >= 1 && *maximum <= 32 && *minimum < *maximum;
}
bool domain(StencilWindowParameters p) {
  return between(p.dimensions, 1u, 3u) && between(p.radius, 1u, 5u) &&
         valid(p.boundary, boundaries);
}
bool domain(LoopCarriedShape p) {
  return between(p.distance, 1u, 8u) && between(p.bodyDepth, 1u, 64u);
}
bool domain(ButterflyShape p) { return powerBetween(p.points, 4, 64); }
bool domain(SystolicShape p) {
  return between(p.rows, 2u, 32u) && between(p.columns, 2u, 32u);
}
bool domain(SortNetworkShape p) {
  return powerBetween(p.width, 4, 32) && valid(p.kind, networks);
}
bool domain(RandomDagParameters p) {
  return between(p.nodes, 4u, 128u) && between(p.edgeDensity, 1u, 1000u);
}
bool domain(PredicatedParameters p) {
  return between(p.branches, 1u, 32u) && valid(p.form, predicates);
}
bool domain(DataDependentLoopParameters p) {
  return valid(p.form, dynamics) && lanes(p.lanes);
}
bool domain(BitSerialParameters p) {
  return between(p.bits, 8u, 32u) && lanes(p.lanes);
}
bool domain(StridedParameters p) {
  return between(p.stride, 2u, 8u) && lanes(p.lanes);
}
bool domain(GatherParameters p) {
  return valid(p.pattern, gathers) && lanes(p.lanes);
}
bool domain(ScatterUpdateParameters p) {
  return between(p.bins, 4u, 256u) && p.conflictRate <= 1000 && lanes(p.lanes);
}
bool domain(CompactionParameters p) {
  return between(p.keepRate, 1u, 999u) && lanes(p.lanes);
}
bool domain(TableLookupParameters p) {
  return between(p.entries, 16u, 256u) && lanes(p.lanes);
}
bool domain(MemoryCarriedParameters p) {
  return between(p.distance, 1u, 8u) && valid(p.direction, directions) &&
         lanes(p.lanes);
}
bool domain(WorklistParameters p) {
  return between(p.capacity, 4u, 64u) && valid(p.form, worklists) &&
         lanes(p.lanes);
}

bool integer(ElementType type) { return type <= ElementType::I64; }
bool floating(ElementType type) {
  return type == ElementType::F16 || type == ElementType::F32;
}

llvm::Error validateInstance(const ArchetypeInstance &instance) {
  using A = SyntheticArchetype;
  using F = OperationFamily;
  if (!valid(instance.element, elements) ||
      !valid(instance.operations, families))
    return invalid("unknown element type or operation family");
  if (!std::visit([](const auto &p) { return domain(p); }, instance.parameters))
    return invalid(llvm::Twine(toString(instance.archetype())) +
                   " parameters outside their domain");
  if (auto *scatter =
          std::get_if<ScatterUpdateParameters>(&instance.parameters)) {
    unsigned fresh =
        (1000 - scatter->conflictRate) / std::gcd(1000u, scatter->conflictRate);
    if (fresh > scatter->bins)
      return invalid("requested exact scatter rate needs more distinct bins");
  }

  auto family = instance.operations;
  auto archetype = instance.archetype();
  auto element = instance.element;
  bool match = true;
  switch (family) {
  case F::IntegerArithmetic:
    match = !floating(element);
    break;
  case F::FloatArithmetic:
  case F::DivisionAndSquareRoot:
  case F::Transcendental:
    match = floating(element);
    break;
  case F::BitwiseAndShift:
  case F::ModularArithmetic:
    match = integer(element);
    break;
  case F::CompareAndSelect:
    break;
  }
  if (family == F::DivisionAndSquareRoot && integer(element))
    match = true;

  switch (archetype) {
  case A::SerialChain:
  case A::SimdBand:
  case A::Broadcast:
  case A::Reconvergent:
  case A::RandomDag:
  case A::LoopCarried:
    break;
  case A::SortNetwork:
    match &= family == F::CompareAndSelect || family == F::ModularArithmetic ||
             family == F::IntegerArithmetic || family == F::FloatArithmetic;
    break;
  case A::ReductionTree:
    match &= family == F::IntegerArithmetic || family == F::ModularArithmetic ||
             family == F::FloatArithmetic ||
             (family == F::CompareAndSelect &&
              std::get<ReductionTreeShape>(instance.parameters).kind !=
                  ReductionKind::Sum);
    break;
  case A::Accumulate:
  case A::Systolic:
  case A::Butterfly:
  case A::StencilWindow:
  case A::Strided:
  case A::ScatterUpdate:
  case A::MemoryCarried:
    match &= family == F::IntegerArithmetic || family == F::ModularArithmetic ||
             family == F::FloatArithmetic;
    break;
  case A::Gather:
  case A::Compaction:
  case A::TableLookup:
    // Address and selection arithmetic is independent of the payload type.
    break;
  case A::IrregularFanIn:
  case A::Worklist:
  case A::DataDependentLoop:
  case A::BitSerial:
    break;
  case A::Predicated:
    break;
  }
  if (!match)
    return unsupported(llvm::Twine(toString(archetype)) + " cannot express " +
                       spell(family, families) + " on " +
                       spell(element, elements) + " in this frontend profile");
  return llvm::Error::success();
}

Array numberArray(llvm::ArrayRef<unsigned> elements) {
  Array result;
  for (unsigned value : elements)
    result.push_back(value);
  return result;
}

Object parameters(SerialChainShape p) { return Object{{"depth", p.depth}}; }
Object parameters(SimdBandParameters p) { return Object{{"lanes", p.lanes}}; }
Object parameters(ReductionTreeShape p) {
  return Object{{"kind", spell(p.kind, reductions)}, {"lanes", p.lanes}};
}
Object parameters(AccumulateParameters p) {
  return Object{{"lanes", p.lanes}, {"trip_count", p.tripCount}};
}
Object parameters(BroadcastShape p) { return Object{{"fan_out", p.consumers}}; }
Object parameters(ReconvergentShape p) {
  return Object{{"short_depth", p.shortDepth}, {"long_depth", p.longDepth}};
}
Object parameters(const IrregularFanInParameters &p) {
  return Object{{"fan_ins", numberArray(p.fanIns)}};
}
Object parameters(StencilWindowParameters p) {
  return Object{{"dimensions", p.dimensions},
                {"radius", p.radius},
                {"boundary", spell(p.boundary, boundaries)}};
}
Object parameters(LoopCarriedShape p) {
  return Object{{"distance", p.distance}, {"body_depth", p.bodyDepth}};
}
Object parameters(ButterflyShape p) { return Object{{"points", p.points}}; }
Object parameters(SystolicShape p) {
  return Object{{"rows", p.rows}, {"columns", p.columns}};
}
Object parameters(SortNetworkShape p) {
  return Object{{"width", p.width}, {"network", spell(p.kind, networks)}};
}
Object parameters(RandomDagParameters p) {
  return Object{{"nodes", p.nodes}, {"edge_density", p.edgeDensity}};
}
Object parameters(PredicatedParameters p) {
  return Object{{"branches", p.branches}, {"form", spell(p.form, predicates)}};
}
Object parameters(DataDependentLoopParameters p) {
  return Object{{"form", spell(p.form, dynamics)}, {"lanes", p.lanes}};
}
Object parameters(BitSerialParameters p) {
  return Object{{"bits", p.bits}, {"lanes", p.lanes}};
}
Object parameters(StridedParameters p) {
  return Object{{"stride", p.stride}, {"lanes", p.lanes}};
}
Object parameters(GatherParameters p) {
  return Object{{"pattern", spell(p.pattern, gathers)}, {"lanes", p.lanes}};
}
Object parameters(ScatterUpdateParameters p) {
  return Object{
      {"bins", p.bins}, {"conflict_rate", p.conflictRate}, {"lanes", p.lanes}};
}
Object parameters(CompactionParameters p) {
  return Object{{"keep_rate", p.keepRate}, {"lanes", p.lanes}};
}
Object parameters(TableLookupParameters p) {
  return Object{{"table_size", p.entries}, {"lanes", p.lanes}};
}
Object parameters(MemoryCarriedParameters p) {
  return Object{{"distance", p.distance},
                {"direction", spell(p.direction, directions)},
                {"lanes", p.lanes}};
}
Object parameters(WorklistParameters p) {
  return Object{{"form", spell(p.form, worklists)},
                {"capacity", p.capacity},
                {"lanes", p.lanes}};
}

struct Fields {
  const Object &object;
  std::size_t read = 0;
  bool valid = true;

  unsigned number(StringRef key) {
    ++read;
    const Value *value = object.get(key);
    auto n = value ? value->getAsUINT64() : std::nullopt;
    if (n && *n <= std::numeric_limits<unsigned>::max())
      return *n;
    valid = false;
    return 0;
  }

  template <typename T, size_t N>
  T enumeration(StringRef key, const StringRef (&names)[N]) {
    ++read;
    if (auto name = object.getString(key)) {
      auto found = llvm::find(names, *name);
      if (found != std::end(names))
        return static_cast<T>(found - std::begin(names));
    }
    valid = false;
    return static_cast<T>(0);
  }

  std::vector<unsigned> fanIns() {
    ++read;
    std::vector<unsigned> result;
    if (const auto *values = object.getArray("fan_ins")) {
      for (const auto &value : *values) {
        auto n = value.getAsUINT64();
        if (!n || *n > std::numeric_limits<unsigned>::max()) {
          valid = false;
          break;
        }
        result.push_back(*n);
      }
    } else {
      valid = false;
    }
    return result;
  }
};

ArchetypeParameters decodeParameters(SyntheticArchetype archetype, Fields &f) {
  using A = SyntheticArchetype;
  switch (archetype) {
  case A::SerialChain:
    return SerialChainShape{f.number("depth")};
  case A::SimdBand:
    return SimdBandParameters{f.number("lanes")};
  case A::ReductionTree:
    return ReductionTreeShape{f.number("lanes"),
                              f.enumeration<ReductionKind>("kind", reductions)};
  case A::Accumulate:
    return AccumulateParameters{f.number("lanes"), f.number("trip_count")};
  case A::Broadcast:
    return BroadcastShape{f.number("fan_out")};
  case A::Reconvergent:
    return ReconvergentShape{f.number("short_depth"), f.number("long_depth")};
  case A::IrregularFanIn:
    return IrregularFanInParameters{f.fanIns()};
  case A::StencilWindow:
    return StencilWindowParameters{
        f.number("dimensions"), f.number("radius"),
        f.enumeration<StencilBoundary>("boundary", boundaries)};
  case A::LoopCarried:
    return LoopCarriedShape{f.number("distance"), f.number("body_depth")};
  case A::Butterfly:
    return ButterflyShape{f.number("points")};
  case A::Systolic:
    return SystolicShape{f.number("rows"), f.number("columns")};
  case A::SortNetwork:
    return SortNetworkShape{
        f.number("width"), f.enumeration<SortNetworkKind>("network", networks)};
  case A::RandomDag:
    return RandomDagParameters{f.number("nodes"), f.number("edge_density")};
  case A::Predicated:
    return PredicatedParameters{
        f.number("branches"),
        f.enumeration<PredicatedForm>("form", predicates)};
  case A::DataDependentLoop:
    return DataDependentLoopParameters{
        f.enumeration<DynamicLoopForm>("form", dynamics), f.number("lanes")};
  case A::BitSerial:
    return BitSerialParameters{f.number("bits"), f.number("lanes")};
  case A::Strided:
    return StridedParameters{f.number("stride"), f.number("lanes")};
  case A::Gather:
    return GatherParameters{f.enumeration<GatherPattern>("pattern", gathers),
                            f.number("lanes")};
  case A::ScatterUpdate:
    return ScatterUpdateParameters{f.number("bins"), f.number("conflict_rate"),
                                   f.number("lanes")};
  case A::Compaction:
    return CompactionParameters{f.number("keep_rate"), f.number("lanes")};
  case A::TableLookup:
    return TableLookupParameters{f.number("table_size"), f.number("lanes")};
  case A::MemoryCarried:
    return MemoryCarriedParameters{
        f.number("distance"),
        f.enumeration<SweepDirection>("direction", directions),
        f.number("lanes")};
  case A::Worklist:
    return WorklistParameters{f.enumeration<WorklistForm>("form", worklists),
                              f.number("capacity"), f.number("lanes")};
  }
  llvm_unreachable("closed archetype");
}

llvm::Expected<WorkloadTree> decodeTree(const Value &value) {
  const auto *object = value.getAsObject();
  if (!object)
    return invalid("composition node must be an object");
  if (object->get("archetype")) {
    const auto *parameterObject = object->getObject("parameters");
    if (!parameterObject || object->size() != 4)
      return invalid(
          "archetype requires archetype, element, operations, parameters");
    Fields f{*object};
    auto archetype = f.enumeration<SyntheticArchetype>("archetype", archetypes);
    auto element = f.enumeration<ElementType>("element", elements);
    auto family = f.enumeration<OperationFamily>("operations", families);
    Fields p{*parameterObject};
    auto params = decodeParameters(archetype, p);
    if (!f.valid || !p.valid || p.read != parameterObject->size())
      return invalid(
          "unrecognized archetype, element, operation family or parameters");
    return WorkloadTree{ArchetypeInstance{std::move(params), element, family},
                        {}};
  }
  auto kind = object->getString("combinator");
  auto *children = object->getArray("children");
  if (!kind || !children)
    return invalid("combinator requires a known name and children");
  WorkloadTree tree;
  if (*kind == "Nest") {
    Fields f{*object};
    auto depth = f.number("depth");
    auto policy = f.enumeration<NestBounds>("bounds", bounds);
    auto perfect = object->getBoolean("perfect");
    if (object->size() != 5 || !perfect || !f.valid)
      return invalid("Nest requires depth, bounds and perfect");
    tree.node = Nest{depth, policy, *perfect};
  } else if (object->size() != 2) {
    return invalid("unexpected compositional parameter");
  } else if (*kind == "Sequence") {
    tree.node = Sequence{};
  } else if (*kind == "ForkJoin") {
    tree.node = ForkJoin{};
  } else if (*kind == "MultiPass") {
    tree.node = MultiPass{};
  } else {
    return invalid("unknown combinator");
  }
  for (const Value &child : *children) {
    auto decoded = decodeTree(child);
    if (!decoded)
      return decoded.takeError();
    tree.children.push_back(std::move(*decoded));
  }
  return tree;
}

llvm::Error validateTree(const WorkloadTree &tree) {
  const auto count = tree.children.size();
  if (const auto *instance = std::get_if<ArchetypeInstance>(&tree.node)) {
    if (count != 0)
      return invalid("archetype instance has children");
    return validateInstance(*instance);
  }
  if (const auto *nest = std::get_if<Nest>(&tree.node)) {
    if (count != 1 || !between(nest->depth, 1u, 6u) ||
        !valid(nest->bounds, bounds))
      return invalid("Nest requires one child, depth 1–6 and known bounds");
  } else {
    const std::size_t max =
        std::holds_alternative<MultiPass>(tree.node) ? 4 : 8;
    if (count < 2 || count > max)
      return invalid("combinator arity outside its domain");
  }
  for (const auto &child : tree.children)
    if (auto error = validateTree(child))
      return error;
  return llvm::Error::success();
}

void writeCanonical(llvm::raw_ostream &stream, const Value &value) {
  if (const auto *object = value.getAsObject()) {
    std::vector<StringRef> keys;
    for (const auto &entry : *object)
      keys.push_back(entry.first);
    llvm::sort(keys);
    stream << '{';
    llvm::interleave(
        keys, stream,
        [&](StringRef key) {
          stream << Value(key) << ':';
          writeCanonical(stream, *object->get(key));
        },
        ",");
    stream << '}';
  } else if (const auto *array = value.getAsArray()) {
    stream << '[';
    llvm::interleave(
        *array, stream,
        [&](const Value &entry) { writeCanonical(stream, entry); }, ",");
    stream << ']';
  } else {
    stream << value;
  }
}

// One retry moves every size parameter toward the target along the secant
// through the last two sized attempts. Compiled size is treated as affine in
// each parameter raised to its degree (the number of factors it contributes
// to a product), so the secant is exact for a fixed infrastructure floor plus
// a power law. Before the second attempt the other point is the empty workload
// (every parameter and the size zero), which reduces the step to the k-th root
// of target / observed.
struct Scale {
  std::uint64_t observed, target, entropy;
  // The attempt before the last one, absent for the first retry or when that
  // attempt has the same size and so defines no secant.
  std::optional<std::uint64_t> previousSize;

  unsigned operator()(unsigned v, unsigned previous, unsigned minimum,
                      unsigned maximum, unsigned degree = 1) {
    if (observed == target)
      return v;
    // Exact for the full u64 size domain: every value and candidate is at most
    // 257 and the degree at most 3, so each product stays below 2^90.
    auto raise = [&](std::uint64_t base) {
      __int128 result = 1;
      for (unsigned i = 0; i < degree; ++i)
        result *= base;
      return result;
    };
    const __int128 last = observed, goal = target;
    const __int128 before = previousSize.value_or(0);
    const __int128 prior = previousSize ? raise(previous) : 0;
    // The secant reaches the target at u = want / denominator in the raised
    // parameter u = v^degree.
    __int128 want = raise(v) * (goal - before) - prior * (goal - last);
    __int128 denominator = last - before;
    if (denominator < 0) {
      want = -want;
      denominator = -denominator;
    }
    // The largest n <= maximum + 1 with n^degree * denominator <= want, then
    // the nearer of n and n + 1, rounding ties up.
    std::uint64_t low = 0, high = std::uint64_t(maximum) + 1;
    while (low < high) {
      auto middle = (low + high + 1) / 2;
      if (raise(middle) * denominator <= want)
        low = middle;
      else
        high = middle - 1;
    }
    std::uint64_t next = low;
    if (next <= maximum && raise(next + 1) * denominator - want <=
                               want - raise(next) * denominator)
      ++next;
    if (next == v && ((entropy++ & 1u) || minimum == maximum))
      next = target > observed ? std::uint64_t(v) + 1 : std::uint64_t(v) - 1;
    return static_cast<unsigned>(
        std::clamp<std::uint64_t>(next, minimum, maximum));
  }

  unsigned power(unsigned v, unsigned previous, unsigned minimum,
                 unsigned maximum) {
    auto next = (*this)(v, previous, minimum, maximum);
    unsigned lower = llvm::bit_floor(next);
    if (lower == next || target < observed)
      return lower;
    return std::min(maximum, lower * 2);
  }

  unsigned lanes(unsigned v, unsigned previous) {
    return (*this)(v, previous, 1, maximumLanes);
  }

  // Every archetype has an explicit rule; none is silently left unscaled.
  void operator()(SerialChainShape &p, const SerialChainShape &q) {
    p.depth = (*this)(p.depth, q.depth, 2, 256);
  }
  void operator()(SimdBandParameters &p, const SimdBandParameters &q) {
    p.lanes = (*this)(p.lanes, q.lanes, 2, 256);
  }
  void operator()(ReductionTreeShape &p, const ReductionTreeShape &q) {
    p.lanes = (*this)(p.lanes, q.lanes, 2, 64);
  }
  void operator()(AccumulateParameters &p, const AccumulateParameters &q) {
    p.lanes = (*this)(p.lanes, q.lanes, 1, 64);
  }
  void operator()(BroadcastShape &p, const BroadcastShape &q) {
    p.consumers = (*this)(p.consumers, q.consumers, 2, 256);
  }
  void operator()(ReconvergentShape &p, const ReconvergentShape &q) {
    p.shortDepth = (*this)(p.shortDepth, q.shortDepth, 1, 127);
    p.longDepth = (*this)(p.longDepth, q.longDepth, p.shortDepth + 1, 128);
  }
  // Only the profile length is sized: the profile repeats or truncates
  // cyclically, and its extreme fan-ins stay present so the witnessed maximum
  // and spread are those of the request.
  void operator()(IrregularFanInParameters &p,
                  const IrregularFanInParameters &q) {
    const auto length = (*this)(p.fanIns.size(), q.fanIns.size(), 2, 64);
    const auto [low, high] =
        std::minmax_element(p.fanIns.begin(), p.fanIns.end());
    const unsigned minimum = *low, maximum = *high;
    std::vector<unsigned> fanIns;
    for (unsigned i = 0; i < length; ++i)
      fanIns.push_back(p.fanIns[i % p.fanIns.size()]);
    if (!llvm::is_contained(fanIns, maximum))
      fanIns.back() = maximum;
    if (!llvm::is_contained(fanIns, minimum)) {
      const bool soleMaximumFirst =
          fanIns.front() == maximum && llvm::count(fanIns, maximum) == 1;
      fanIns[soleMaximumFirst ? 1 : 0] = minimum;
    }
    p.fanIns = std::move(fanIns);
  }
  // A window covers (2 radius + 1)^dimensions points.
  void operator()(StencilWindowParameters &p,
                  const StencilWindowParameters &q) {
    p.radius = (*this)(p.radius, q.radius, 1, 5, p.dimensions);
  }
  void operator()(LoopCarriedShape &p, const LoopCarriedShape &q) {
    p.bodyDepth = (*this)(p.bodyDepth, q.bodyDepth, 1, 64);
  }
  void operator()(ButterflyShape &p, const ButterflyShape &q) {
    p.points = power(p.points, q.points, 4, 64);
  }
  void operator()(SystolicShape &p, const SystolicShape &q) {
    p.rows = (*this)(p.rows, q.rows, 2, 32, 2);
    p.columns = (*this)(p.columns, q.columns, 2, 32, 2);
  }
  void operator()(SortNetworkShape &p, const SortNetworkShape &q) {
    p.width = power(p.width, q.width, 4, 32);
  }
  void operator()(RandomDagParameters &p, const RandomDagParameters &q) {
    p.nodes = (*this)(p.nodes, q.nodes, 4, 128);
  }
  void operator()(PredicatedParameters &p, const PredicatedParameters &q) {
    p.branches = (*this)(p.branches, q.branches, 1, 32);
  }
  void operator()(DataDependentLoopParameters &p,
                  const DataDependentLoopParameters &q) {
    p.lanes = lanes(p.lanes, q.lanes);
  }
  void operator()(BitSerialParameters &p, const BitSerialParameters &q) {
    p.lanes = lanes(p.lanes, q.lanes);
  }
  void operator()(StridedParameters &p, const StridedParameters &q) {
    p.lanes = lanes(p.lanes, q.lanes);
  }
  void operator()(GatherParameters &p, const GatherParameters &q) {
    p.lanes = lanes(p.lanes, q.lanes);
  }
  void operator()(ScatterUpdateParameters &p,
                  const ScatterUpdateParameters &q) {
    p.lanes = lanes(p.lanes, q.lanes);
  }
  void operator()(CompactionParameters &p, const CompactionParameters &q) {
    p.lanes = lanes(p.lanes, q.lanes);
  }
  void operator()(TableLookupParameters &p, const TableLookupParameters &q) {
    p.lanes = lanes(p.lanes, q.lanes);
  }
  void operator()(MemoryCarriedParameters &p,
                  const MemoryCarriedParameters &q) {
    p.lanes = lanes(p.lanes, q.lanes);
  }
  void operator()(WorklistParameters &p, const WorklistParameters &q) {
    p.lanes = lanes(p.lanes, q.lanes);
  }
};

// Walks the last attempt's tree and, in step, the previous attempt's tree,
// which has the same structure and archetypes because sizing changes neither.
void rescale(WorkloadTree &tree, const WorkloadTree &previous, Scale &scale) {
  if (auto *instance = std::get_if<ArchetypeInstance>(&tree.node))
    std::visit(
        [&](auto &parameters) {
          using Parameters = std::decay_t<decltype(parameters)>;
          scale(parameters,
                std::get<Parameters>(
                    std::get<ArchetypeInstance>(previous.node).parameters));
        },
        instance->parameters);
  for (auto [child, prior] : llvm::zip_equal(tree.children, previous.children))
    rescale(child, prior, scale);
}

} // namespace

char InvalidWorkloadRequest::ID = 0;

void InvalidWorkloadRequest::log(llvm::raw_ostream &stream) const {
  stream << toString(reason) << ": " << detail;
}
std::error_code InvalidWorkloadRequest::convertToErrorCode() const {
  return std::make_error_code(std::errc::invalid_argument);
}
StringRef toString(RequestRejection reason) {
  switch (reason) {
  case RequestRejection::InvalidDomain:
    return "InvalidDomain";
  case RequestRejection::UnsupportedFrontend:
    return "UnsupportedFrontend";
  }
  llvm_unreachable("closed request rejection");
}
StringRef toString(SyntheticArchetype archetype) {
  return spell(archetype, archetypes);
}
SyntheticArchetype ArchetypeInstance::archetype() const {
  return static_cast<SyntheticArchetype>(parameters.index());
}

llvm::Error validateRequest(const WorkloadRequest &request) {
  if (request.targetSize == 0)
    return invalid("target size must be positive");
  return validateTree(request.tree);
}
llvm::Expected<WorkloadRequest> parseRequest(const Value &value) {
  const auto *object = value.getAsObject();
  if (!object || (object->size() != 3 && object->size() != 4) ||
      !object->get("tree") || !object->get("target_size") ||
      !object->get("seed"))
    return invalid("identity requires tree, target_size, seed and optional "
                   "generator_version");
  if (object->size() == 4 &&
      object->getString("generator_version") != generatorVersion)
    return invalid("unknown generator version or identity field");
  auto target = object->get("target_size")->getAsUINT64();
  auto seed = object->get("seed")->getAsUINT64();
  if (!target || !seed)
    return invalid("target_size and seed must be unsigned integers");
  auto tree = decodeTree(*object->get("tree"));
  if (!tree)
    return tree.takeError();
  WorkloadRequest request{std::move(*tree), *target, *seed};
  if (auto error = validateRequest(request))
    return std::move(error);
  return request;
}

Value serializeTree(const WorkloadTree &tree) {
  if (const auto *archetype = std::get_if<ArchetypeInstance>(&tree.node))
    return Object{
        {"archetype", toString(archetype->archetype())},
        {"element", spell(archetype->element, elements)},
        {"operations", spell(archetype->operations, families)},
        {"parameters", std::visit([](const auto &p) { return parameters(p); },
                                  archetype->parameters)}};
  Array children;
  for (const auto &child : tree.children)
    children.push_back(serializeTree(child));
  if (const auto *nest = std::get_if<Nest>(&tree.node))
    return Object{{"combinator", "Nest"},
                  {"children", std::move(children)},
                  {"bounds", spell(nest->bounds, bounds)},
                  {"depth", nest->depth},
                  {"perfect", nest->perfect}};
  StringRef name = "Sequence";
  if (std::holds_alternative<ForkJoin>(tree.node))
    name = "ForkJoin";
  if (std::holds_alternative<MultiPass>(tree.node))
    name = "MultiPass";
  return Object{{"combinator", name}, {"children", std::move(children)}};
}
Value serializeIdentity(const WorkloadRequest &request) {
  return Object{{"generator_version", generatorVersion},
                {"tree", serializeTree(request.tree)},
                {"target_size", request.targetSize},
                {"seed", request.seed}};
}
Value serializeLineage(const WorkloadRequest &request) {
  return Object{{"generator_version", generatorVersion},
                {"tree", serializeTree(request.tree)}};
}
std::string canonicalJson(const Value &value) {
  std::string result;
  llvm::raw_string_ostream stream(result);
  writeCanonical(stream, value);
  return result;
}
WorkloadTree resize(SizedAttempt last, std::optional<SizedAttempt> previous,
                    std::uint64_t target, std::uint64_t entropy) {
  if (previous && previous->observed == last.observed)
    previous.reset();
  WorkloadTree result = last.tree;
  Scale scale{last.observed, target, entropy,
              previous ? std::optional(previous->observed) : std::nullopt};
  rescale(result, previous ? previous->tree : last.tree, scale);
  return result;
}

} // namespace loom::synthetic
