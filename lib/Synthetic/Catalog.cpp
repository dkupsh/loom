#include "Synthetic/Catalog.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <set>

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

// A closed integer domain. Each code-owned bound of a request parameter is
// defined once here; validation and size retries both read it.
struct Bounds {
  unsigned minimum, maximum;
  constexpr bool contains(std::uint64_t value) const {
    return minimum <= value && value <= maximum;
  }
  constexpr bool containsPower(unsigned value) const {
    return contains(value) && llvm::isPowerOf2_32(value);
  }
};

constexpr Bounds serialDepths{2, 256};
constexpr Bounds simdLanes{2, 256};
constexpr Bounds reductionLanes{2, 64};
constexpr Bounds accumulateLanes{1, 64};
constexpr Bounds tripCounts{4, 1024};
constexpr Bounds fanOuts{2, 256};
constexpr Bounds reconvergentDepths{1, 128};
constexpr Bounds fanInLengths{2, 64};
constexpr Bounds fanIns{1, 32};
constexpr Bounds stencilDimensions{1, 3};
constexpr Bounds stencilRadii{1, 5};
constexpr Bounds carryDistances{1, 8};
constexpr Bounds bodyDepths{1, 64};
constexpr Bounds butterflyPoints{4, 64};
constexpr Bounds systolicExtents{2, 32};
constexpr Bounds sortWidths{4, 32};
constexpr Bounds dagNodes{4, 128};
constexpr Bounds edgeDensities{1, 1000};
constexpr Bounds predicatedBranches{1, 32};
constexpr Bounds serialBits{8, 32};
constexpr Bounds strides{2, 8};
constexpr Bounds scatterBins{4, 256};
constexpr Bounds conflictRates{0, 1000};
constexpr Bounds keepRates{1, 999};
constexpr Bounds tableEntries{16, 256};
constexpr Bounds memoryDistances{1, 8};
constexpr Bounds worklistCapacities{4, 64};
// Loop motifs place each lane in its own region of the leaf's buffers.
constexpr Bounds payloadLanes{1, 32};
constexpr Bounds nestDepths{1, 6};

bool domain(SerialChainShape p) { return serialDepths.contains(p.depth); }
bool domain(SimdBandParameters p) { return simdLanes.contains(p.lanes); }
bool domain(ReductionTreeShape p) {
  return reductionLanes.contains(p.lanes) && valid(p.kind, reductions);
}
bool domain(AccumulateParameters p) {
  return accumulateLanes.contains(p.lanes) && tripCounts.contains(p.tripCount);
}
bool domain(BroadcastShape p) { return fanOuts.contains(p.consumers); }
bool domain(ReconvergentShape p) {
  return p.shortDepth < p.longDepth &&
         reconvergentDepths.contains(p.shortDepth) &&
         reconvergentDepths.contains(p.longDepth);
}
bool domain(const IrregularFanInParameters &p) {
  if (!fanInLengths.contains(p.fanIns.size()))
    return false;
  auto [minimum, maximum] =
      std::minmax_element(p.fanIns.begin(), p.fanIns.end());
  return fanIns.contains(*minimum) && fanIns.contains(*maximum) &&
         *minimum < *maximum;
}
bool domain(StencilWindowParameters p) {
  return stencilDimensions.contains(p.dimensions) &&
         stencilRadii.contains(p.radius) && valid(p.boundary, boundaries);
}
bool domain(LoopCarriedShape p) {
  return carryDistances.contains(p.distance) &&
         bodyDepths.contains(p.bodyDepth);
}
bool domain(ButterflyShape p) {
  return butterflyPoints.containsPower(p.points);
}
bool domain(SystolicShape p) {
  return systolicExtents.contains(p.rows) &&
         systolicExtents.contains(p.columns);
}
bool domain(SortNetworkShape p) {
  return sortWidths.containsPower(p.width) && valid(p.kind, networks);
}
bool domain(RandomDagParameters p) {
  return dagNodes.contains(p.nodes) && edgeDensities.contains(p.edgeDensity);
}
bool domain(PredicatedParameters p) {
  return predicatedBranches.contains(p.branches) && valid(p.form, predicates);
}
bool domain(DataDependentLoopParameters p) {
  return valid(p.form, dynamics) && payloadLanes.contains(p.lanes);
}
bool domain(BitSerialParameters p) {
  return serialBits.contains(p.bits) && payloadLanes.contains(p.lanes);
}
bool domain(StridedParameters p) {
  return strides.contains(p.stride) && payloadLanes.contains(p.lanes);
}
bool domain(GatherParameters p) {
  return valid(p.pattern, gathers) && payloadLanes.contains(p.lanes);
}
bool domain(ScatterUpdateParameters p) {
  return scatterBins.contains(p.bins) &&
         conflictRates.contains(p.conflictRate) &&
         payloadLanes.contains(p.lanes);
}
bool domain(CompactionParameters p) {
  return keepRates.contains(p.keepRate) && payloadLanes.contains(p.lanes);
}
bool domain(TableLookupParameters p) {
  return tableEntries.contains(p.entries) && payloadLanes.contains(p.lanes);
}
bool domain(MemoryCarriedParameters p) {
  return memoryDistances.contains(p.distance) &&
         valid(p.direction, directions) && payloadLanes.contains(p.lanes);
}
bool domain(WorklistParameters p) {
  return worklistCapacities.contains(p.capacity) && valid(p.form, worklists) &&
         payloadLanes.contains(p.lanes);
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
    if (count != 1 || !nestDepths.contains(nest->depth) ||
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

// Size retries move the sized parameters of every archetype instance in the
// tree. Each archetype names its sized parameters once, in `SizedParameters`;
// every sizing step visits them through it.
enum class Grid { Unit, PowerOfTwo };

struct SizedParameter {
  unsigned &value;
  // The same parameter in a reference tree of the same structure.
  unsigned reference;
  Bounds bounds;
  // The number of factors the parameter contributes to the compiled size.
  unsigned degree = 1;
  Grid grid = Grid::Unit;
};

// The profile of `length` fan-ins repeating or truncating `profile`
// cyclically, keeping its extreme fan-ins so its maximum and spread stay.
std::vector<unsigned> cyclicProfile(const std::vector<unsigned> &profile,
                                    unsigned length) {
  const auto [low, high] = std::minmax_element(profile.begin(), profile.end());
  const unsigned minimum = *low, maximum = *high;
  std::vector<unsigned> result;
  for (unsigned i = 0; i < length; ++i)
    result.push_back(profile[i % profile.size()]);
  if (!llvm::is_contained(result, maximum))
    result.back() = maximum;
  if (!llvm::is_contained(result, minimum)) {
    const bool soleMaximumFirst =
        result.front() == maximum && llvm::count(result, maximum) == 1;
    result[soleMaximumFirst ? 1 : 0] = minimum;
  }
  return result;
}

template <typename Visit> struct SizedParameters {
  Visit &visit;

  void operator()(SerialChainShape &p, const SerialChainShape &q) {
    visit({p.depth, q.depth, serialDepths});
  }
  void operator()(SimdBandParameters &p, const SimdBandParameters &q) {
    visit({p.lanes, q.lanes, simdLanes});
  }
  void operator()(ReductionTreeShape &p, const ReductionTreeShape &q) {
    visit({p.lanes, q.lanes, reductionLanes});
  }
  void operator()(AccumulateParameters &p, const AccumulateParameters &q) {
    visit({p.lanes, q.lanes, accumulateLanes});
  }
  void operator()(BroadcastShape &p, const BroadcastShape &q) {
    visit({p.consumers, q.consumers, fanOuts});
  }
  // The long path stays deeper than the short one.
  void operator()(ReconvergentShape &p, const ReconvergentShape &q) {
    visit({p.shortDepth,
           q.shortDepth,
           {reconvergentDepths.minimum, reconvergentDepths.maximum - 1}});
    visit({p.longDepth,
           q.longDepth,
           {p.shortDepth + 1, reconvergentDepths.maximum}});
  }
  // Size follows the profile length; the fan-ins themselves are the
  // requested shape.
  void operator()(IrregularFanInParameters &p,
                  const IrregularFanInParameters &q) {
    unsigned length = p.fanIns.size();
    visit({length, static_cast<unsigned>(q.fanIns.size()), fanInLengths});
    if (length != p.fanIns.size())
      p.fanIns = cyclicProfile(p.fanIns, length);
  }
  // A window covers (2 radius + 1)^dimensions points.
  void operator()(StencilWindowParameters &p,
                  const StencilWindowParameters &q) {
    visit({p.radius, q.radius, stencilRadii, p.dimensions});
  }
  void operator()(LoopCarriedShape &p, const LoopCarriedShape &q) {
    visit({p.bodyDepth, q.bodyDepth, bodyDepths});
  }
  void operator()(ButterflyShape &p, const ButterflyShape &q) {
    visit({p.points, q.points, butterflyPoints, 1, Grid::PowerOfTwo});
  }
  void operator()(SystolicShape &p, const SystolicShape &q) {
    visit({p.rows, q.rows, systolicExtents, 2});
    visit({p.columns, q.columns, systolicExtents, 2});
  }
  void operator()(SortNetworkShape &p, const SortNetworkShape &q) {
    visit({p.width, q.width, sortWidths, 1, Grid::PowerOfTwo});
  }
  void operator()(RandomDagParameters &p, const RandomDagParameters &q) {
    visit({p.nodes, q.nodes, dagNodes});
  }
  void operator()(PredicatedParameters &p, const PredicatedParameters &q) {
    visit({p.branches, q.branches, predicatedBranches});
  }
  void operator()(DataDependentLoopParameters &p,
                  const DataDependentLoopParameters &q) {
    visit({p.lanes, q.lanes, payloadLanes});
  }
  void operator()(BitSerialParameters &p, const BitSerialParameters &q) {
    visit({p.lanes, q.lanes, payloadLanes});
  }
  void operator()(StridedParameters &p, const StridedParameters &q) {
    visit({p.lanes, q.lanes, payloadLanes});
  }
  void operator()(GatherParameters &p, const GatherParameters &q) {
    visit({p.lanes, q.lanes, payloadLanes});
  }
  void operator()(ScatterUpdateParameters &p,
                  const ScatterUpdateParameters &q) {
    visit({p.lanes, q.lanes, payloadLanes});
  }
  void operator()(CompactionParameters &p, const CompactionParameters &q) {
    visit({p.lanes, q.lanes, payloadLanes});
  }
  void operator()(TableLookupParameters &p, const TableLookupParameters &q) {
    visit({p.lanes, q.lanes, payloadLanes});
  }
  void operator()(MemoryCarriedParameters &p,
                  const MemoryCarriedParameters &q) {
    visit({p.lanes, q.lanes, payloadLanes});
  }
  void operator()(WorklistParameters &p, const WorklistParameters &q) {
    visit({p.lanes, q.lanes, payloadLanes});
  }
};

// Visits every sized parameter of `tree` with the same parameter of
// `reference`, which has the same structure because sizing changes neither
// the combinators nor the archetypes.
template <typename Visit>
void forEachSized(WorkloadTree &tree, const WorkloadTree &reference,
                  Visit visit) {
  if (auto *instance = std::get_if<ArchetypeInstance>(&tree.node)) {
    const auto &other = std::get<ArchetypeInstance>(reference.node).parameters;
    std::visit(
        [&](auto &parameters) {
          using Parameters = std::decay_t<decltype(parameters)>;
          SizedParameters<Visit>{visit}(parameters,
                                        std::get<Parameters>(other));
        },
        instance->parameters);
  }
  for (auto [child, other] : llvm::zip_equal(tree.children, reference.children))
    forEachSized(child, other, visit);
}

// A secant step moves a parameter at most this many times as far as the
// proportional step would.
constexpr unsigned maximumExtrapolation = 4;

// Exact for the full u64 size domain: every signed product below stays under
// 2^160.
using Wide = llvm::APInt;
constexpr unsigned wideBits = 256;
Wide wide(std::uint64_t value) { return Wide(wideBits, value); }

// The line the next attempt follows: through the last attempt and either the
// attempt before it or, for the proportional step, the empty workload.
struct SizeLine {
  std::uint64_t goal, last, other;
  bool proportional, grow;
};

// The value whose compiled size the line predicts to just reach the goal:
// the smallest such value when growing, the largest when shrinking.
unsigned sizedValue(const SizedParameter &p, const SizeLine &line) {
  auto raise = [&](std::uint64_t base) {
    Wide result = wide(1);
    for (unsigned i = 0; i < p.degree; ++i)
      result *= wide(base);
    return result;
  };
  const Wide u = raise(p.value);
  const Wide uOther = line.proportional ? wide(0) : raise(p.reference);
  const Wide goal = wide(line.goal), last = wide(line.last),
             other = wide(line.other);
  // In u = value^degree, the line reaches the goal at numerator / denominator.
  Wide numerator = u * (goal - other) - uOther * (goal - last);
  Wide denominator = last - other;
  if (denominator.isNegative()) {
    numerator.negate();
    denominator.negate();
  }
  // Bound the step by the proportional one: |numerator / denominator - u| <=
  // maximumExtrapolation * u * |goal - last| / last.
  const Wide step = numerator - u * denominator;
  const Wide limit = wide(maximumExtrapolation) * u * (goal - last).abs();
  if ((step.abs() * last).sgt(limit * denominator)) {
    numerator = step.isNegative() ? u * last - limit : u * last + limit;
    denominator = last;
  }
  // The largest n <= maximum + 1 with n^degree * denominator <= numerator,
  // then one more when growing past an inexact root.
  std::uint64_t low = 0, high = std::uint64_t(p.bounds.maximum) + 1;
  while (low < high) {
    auto middle = (low + high + 1) / 2;
    if ((raise(middle) * denominator).sle(numerator))
      low = middle;
    else
      high = middle - 1;
  }
  if (line.grow && (raise(low) * denominator).slt(numerator))
    ++low;
  auto next = static_cast<unsigned>(
      std::clamp<std::uint64_t>(low, p.bounds.minimum, p.bounds.maximum));
  if (p.grid == Grid::PowerOfTwo)
    next = line.grow ? llvm::bit_ceil(next) : llvm::bit_floor(next);
  return std::clamp(next, p.bounds.minimum, p.bounds.maximum);
}

// The parameter moved one grid step up or down, within its bounds.
unsigned gridStep(const SizedParameter &p, bool up) {
  unsigned next = p.value;
  if (p.grid == Grid::PowerOfTwo)
    next = up ? p.value * 2 : p.value / 2;
  else
    next = up ? p.value + 1 : p.value - 1;
  return std::clamp(next, p.bounds.minimum, p.bounds.maximum);
}

std::string treeKey(const WorkloadTree &tree) {
  return canonicalJson(serializeTree(tree));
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
SizeWindow sizeWindow(std::uint64_t target) {
  const auto t = static_cast<__uint128_t>(target);
  const __uint128_t highest = 6 * t / 5;
  return {static_cast<std::uint64_t>((4 * t + 4) / 5),
          static_cast<std::uint64_t>(std::min<__uint128_t>(
              highest, std::numeric_limits<std::uint64_t>::max()))};
}

std::optional<WorkloadTree> resize(llvm::ArrayRef<SizedAttempt> attempts,
                                   std::uint64_t target) {
  const SizeWindow window = sizeWindow(target);
  const SizedAttempt &last = attempts.back();
  const bool grow = last.observed < window.lowest;
  SizeLine line{grow ? window.lowest : window.highest, last.observed, 0, true,
                grow};
  WorkloadTree reference = *last.tree;
  if (attempts.size() > 1) {
    // The secant applies when the size moved the way the parameters did,
    // toward the window the attempt before missed.
    const SizedAttempt &before = attempts[attempts.size() - 2];
    const bool grew = before.observed < window.lowest;
    if (before.observed != last.observed &&
        (last.observed > before.observed) == grew) {
      line.other = before.observed;
      line.proportional = false;
      reference = *before.tree;
    }
  }
  WorkloadTree candidate = *last.tree;
  forEachSized(candidate, reference,
               [&](SizedParameter p) { p.value = sizedValue(p, line); });

  // A tree already attempted is never compiled again; its observation moves
  // the search beyond it while it falls short of the window on the last
  // attempt's side, and back toward the last attempt once it passes the
  // window.
  const std::string lastKey = treeKey(*last.tree);
  auto attempted = [&](const std::string &key) {
    return llvm::find_if(attempts, [&](const SizedAttempt &a) {
      return treeKey(*a.tree) == key;
    });
  };
  std::set<std::string> considered;
  while (true) {
    const std::string key = treeKey(candidate);
    if (key == lastKey || !considered.insert(key).second)
      break;
    const auto *seen = attempted(key);
    if (seen == attempts.end())
      return candidate;
    const bool beyond =
        grow ? seen->observed < window.lowest : seen->observed > window.highest;
    const WorkloadTree towards = beyond ? candidate : *last.tree;
    forEachSized(candidate, towards, [&](SizedParameter p) {
      if (beyond)
        p.value = gridStep(p, grow);
      else if (p.value != p.reference)
        p.value = std::clamp(p.value < p.reference
                                 ? std::min(gridStep(p, true), p.reference)
                                 : std::max(gridStep(p, false), p.reference),
                             p.bounds.minimum, p.bounds.maximum);
    });
  }

  // When moving every parameter together leaves no unattempted tree, the
  // last attempt moves one parameter one grid step toward the window, in
  // visiting order; the first unattempted such tree is next. Parameters left
  // in place keep the bounds the moved one sets for them.
  for (unsigned moved = 0;; ++moved) {
    WorkloadTree single = *last.tree;
    unsigned position = 0;
    forEachSized(single, *last.tree, [&](SizedParameter p) {
      p.value = position++ == moved
                    ? gridStep(p, grow)
                    : std::clamp(p.value, p.bounds.minimum, p.bounds.maximum);
    });
    if (moved >= position)
      return std::nullopt;
    const std::string key = treeKey(single);
    if (key != lastKey && attempted(key) == attempts.end())
      return single;
  }
}

} // namespace loom::synthetic
