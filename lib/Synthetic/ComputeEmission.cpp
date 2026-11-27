#include "Emission.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <numeric>
#include <tuple>

namespace loom::synthetic::detail {
namespace {

using llvm::StringRef;
using std::to_string;

std::string name(StringRef prefix, unsigned i) {
  return prefix.str() + to_string(i);
}
std::string name(StringRef prefix, unsigned i, unsigned j) {
  return name(prefix, i) + "_" + to_string(j);
}

ShapeWitnessRequest emitCompute(Motif &m, SerialChainShape p) {
  m.declare("x", m.a(0));
  for (unsigned i = 0; i < p.depth; ++i)
    m.code.line("x = ", m.op("x", m.a(i + 1), i), ";");
  m.store(0, "x");
  return p;
}

ShapeWitnessRequest emitCompute(Motif &m, SimdBandParameters p) {
  unsigned ordinal = m.element.fixed() ? 1 : 0;
  if (m.element.family == OperationFamily::Transcendental)
    ordinal = m.seed % 5;
  for (unsigned i = 0; i < p.lanes; ++i)
    m.store(i, m.op(m.a(i), m.b(i), ordinal));
  return SimdBandShape{p.lanes, m.element.bandOperation(ordinal)};
}

struct ReductionResult {
  std::string value, index;
};

ReductionResult reduce(Motif &m, ReductionKind kind, unsigned first,
                       unsigned last) {
  if (first + 1 == last)
    return {m.a(first), to_string(first) + "u"};
  unsigned middle = first + (last - first) / 2;
  auto lhs = reduce(m, kind, first, middle);
  auto rhs = reduce(m, kind, middle, last);
  std::string value = name("r", first, last);
  std::string index = name("ix", first, last);
  if (kind == ReductionKind::Sum) {
    m.declare(value, m.element.add(lhs.value, rhs.value));
  } else {
    std::string cmp = name("c", first, last);
    m.code.line("unsigned ", cmp, " = ",
                kind == ReductionKind::Min
                    ? m.element.less(lhs.value, rhs.value)
                    : m.element.less(rhs.value, lhs.value),
                ";");
    m.code.line("e_t ", value, " = ", cmp, " ? ", lhs.value, " : ", rhs.value,
                ";");
    if (kind == ReductionKind::ArgMax)
      m.code.line("u32 ", index, " = ", cmp, " ? ", lhs.index, " : ", rhs.index,
                  ";");
  }
  return {value, index};
}

ShapeWitnessRequest emitCompute(Motif &m, ReductionTreeShape p) {
  auto result = reduce(m, p.kind, 0, p.lanes);
  m.store(0, result.value);
  if (p.kind == ReductionKind::ArgMax)
    m.store(1, result.index);
  return p;
}

ShapeWitnessRequest emitCompute(Motif &m, AccumulateParameters p) {
  for (unsigned i = 0; i < p.lanes; ++i)
    m.declare(name("s", i), m.a(i));
  m.code.line("for (unsigned i = 0; i < ", p.tripCount, "u; ++i) {");
  m.code.indent += 2;
  for (unsigned i = 0; i < p.lanes; ++i) {
    std::string acc = name("s", i);
    m.code.line(acc, " = ",
                m.element.add(acc, m.element.multiply(
                                       "a[i]", "b[i + " + to_string(i) + "u]")),
                ";");
  }
  m.code.indent -= 2;
  m.code.line("}");
  for (unsigned i = 0; i < p.lanes; ++i)
    m.store(i, name("s", i));
  return AccumulateShape{};
}

ShapeWitnessRequest emitCompute(Motif &m, BroadcastShape p) {
  m.declare("x", m.op(m.a(0), m.b(0), 0));
  for (unsigned i = 0; i < p.consumers; ++i)
    m.store(i, m.op("x", m.a(i + 1), 1));
  return p;
}

ShapeWitnessRequest emitCompute(Motif &m, ReconvergentShape p) {
  m.declare("x", m.op(m.a(0), m.b(0), 0));
  m.declare("y", "x");
  m.declare("z", "x");
  for (unsigned i = 0; i < p.shortDepth; ++i)
    m.code.line("y = ", m.op("y", m.b(i + 1), i + 1), ";");
  for (unsigned i = 0; i < p.longDepth; ++i)
    m.code.line("z = ", m.op("z", m.a(i + 1), i), ";");
  m.store(0, m.element.add("y", "z"));
  return p;
}

ShapeWitnessRequest emitCompute(Motif &m, const IrregularFanInParameters &p) {
  llvm::MapVector<unsigned, std::vector<unsigned>> profile;
  for (auto [index, fanIn] : llvm::enumerate(p.fanIns))
    profile[fanIn].push_back(index);
  for (const auto &[fanIn, outputs] : profile) {
    if (fanIn == 1) {
      for (unsigned output : outputs)
        m.store(output, m.element.subtract("0", m.a(1024 + output)));
      continue;
    }
    const unsigned selector = outputs.front();
    m.code.line("switch (ix[", selector, "]) {");
    for (unsigned arm = 0; arm < fanIn; ++arm) {
      if (arm + 1 == fanIn)
        m.code.line("default:");
      else
        m.code.line("case ", arm * (arm + 7), "u:");
      for (unsigned output : outputs) {
        const auto offset = output * 32 + arm;
        auto value = m.element.add(
            m.element.multiply(m.b(offset), to_string(arm * 2 + 3) + "u"),
            m.a(offset));
        using F = OperationFamily;
        if (m.element.family != F::IntegerArithmetic &&
            m.element.family != F::ModularArithmetic &&
            m.element.family != F::FloatArithmetic)
          value = m.op(m.a(offset), m.b(offset), arm);
        m.store(output, value);
      }
      m.code.line("break;");
    }
    m.code.line("}");
    const std::string idx = "ix[" + to_string(selector) + "]";
    m.initializer += idx + " %= " + to_string(fanIn) + "u; " + idx +
                     " *= " + idx + " + 7u;\n";
  }
  auto [minimum, maximum] =
      std::minmax_element(p.fanIns.begin(), p.fanIns.end());
  return IrregularFanInShape{*minimum, *maximum};
}

std::vector<unsigned> window(StencilWindowParameters p, unsigned xCenter) {
  const int r = p.radius;
  const int height = p.dimensions >= 2 ? r : 0;
  const int depth = p.dimensions == 3 ? r : 0;
  std::vector<unsigned> indices;
  for (int dz = -depth; dz <= depth; ++dz)
    for (int dy = -height; dy <= height; ++dy)
      for (int dx = -r; dx <= r; ++dx) {
        int x = static_cast<int>(xCenter) + dx, y = dy, z = dz;
        switch (p.boundary) {
        case StencilBoundary::None:
          x += r;
          y += height;
          z += depth;
          break;
        case StencilBoundary::Predicated:
          if (x < 0 || y < 0 || z < 0)
            continue;
          break;
        case StencilBoundary::Clamp:
          x = std::max(0, x);
          y = std::max(0, y);
          z = std::max(0, z);
          break;
        }
        indices.push_back((z * (2 * height + 1) + y) * (2 * r + 2) + x);
      }
  return indices;
}

ShapeWitnessRequest emitCompute(Motif &m, StencilWindowParameters p) {
  auto left = window(p, 0);
  auto right = window(p, 1);
  std::vector<unsigned> indices = left;
  llvm::append_range(indices, right);
  llvm::sort(indices);
  indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
  for (unsigned index : indices)
    m.declare(name("v", index), m.a(index));
  for (unsigned i = 0; i < 2; ++i) {
    const auto &footprint = i == 0 ? left : right;
    auto sum = name("w", i);
    m.declare(sum, name("v", footprint.front()));
    for (unsigned index : llvm::drop_begin(footprint))
      m.code.line(sum, " = ", m.element.add(sum, name("v", index)), ";");
    m.store(i, sum);
  }
  return StencilWindowShape{};
}

ShapeWitnessRequest emitCompute(Motif &m, LoopCarriedShape p) {
  for (unsigned i = 0; i < p.distance; ++i)
    m.declare(name("x", i), m.a(i));
  m.code.line("for (unsigned i = 0; i < 128u; ++i) {");
  m.code.indent += 2;
  m.declare("v", name("x", p.distance - 1));
  for (unsigned i = 0; i < p.bodyDepth; ++i)
    m.code.line("v = ", m.op("v", "b[i + " + to_string(i) + "u]", i), ";");
  for (unsigned i = p.distance - 1; i > 0; --i)
    m.code.line(name("x", i), " = ", name("x", i - 1), ";");
  m.code.line("x0 = v;");
  m.code.line("out[i] = v;");
  m.code.indent -= 2;
  m.code.line("}");
  return p;
}

ShapeWitnessRequest emitCompute(Motif &m, ButterflyShape p) {
  for (unsigned i = 0; i < p.points; ++i)
    m.declare(name("x", 0, i), m.a(i));
  unsigned stage = 0;
  for (unsigned stride = 1; stride < p.points; stride *= 2, ++stage) {
    auto twiddle = name("w", stage);
    m.declare(twiddle, m.b(stage));
    for (unsigned i = 0; i < p.points; ++i) {
      if (i & stride)
        continue;
      unsigned j = i | stride;
      unsigned coeff = stage * p.points + i;
      std::string product = name("t", stage, i);
      m.code.line(twiddle, " = ",
                  m.element.add(m.element.multiply(twiddle, m.b(16 + coeff)),
                                m.b(512 + coeff)),
                  ";");
      m.declare(product, m.element.multiply(name("x", stage, j), twiddle));
      m.declare(name("x", stage + 1, i),
                m.element.add(name("x", stage, i), product));
      m.declare(name("x", stage + 1, j),
                m.element.subtract(name("x", stage, i), product));
    }
  }
  for (unsigned i = 0; i < p.points; ++i)
    m.store(i, name("x", stage, i));
  return p;
}

ShapeWitnessRequest emitCompute(Motif &m, SystolicShape p) {
  for (unsigned r = 0; r < p.rows; ++r)
    for (unsigned c = 0; c < p.columns; ++c)
      m.declare(name("s", r, c), m.a(r * p.columns + c));
  m.code.line("for (unsigned k = 0; k < 16u; ++k) {");
  m.code.indent += 2;
  for (unsigned r = 0; r < p.rows; ++r)
    m.declare(name("r", r), "a[256u + " + to_string(p.rows) + "u * k + " +
                                to_string(r) + "u]");
  for (unsigned c = 0; c < p.columns; ++c)
    m.declare(name("c", c),
              "b[" + to_string(p.columns) + "u * k + " + to_string(c) + "u]");
  for (unsigned r = 0; r < p.rows; ++r)
    for (unsigned c = 0; c < p.columns; ++c) {
      std::string acc = name("s", r, c);
      m.code.line(
          acc, " = ",
          m.element.add(acc, m.element.multiply(name("r", r), name("c", c))),
          ";");
    }
  m.code.indent -= 2;
  m.code.line("}");
  for (unsigned r = 0; r < p.rows; ++r)
    for (unsigned c = 0; c < p.columns; ++c)
      m.store(r * p.columns + c, name("s", r, c));
  return p;
}

struct Comparator {
  unsigned lhs, rhs;
  bool ascending;
};
using Stage = std::vector<Comparator>;
using Network = std::vector<Stage>;

Network parallel(Network lhs, Network rhs) {
  for (auto [x, y] : llvm::zip_equal(lhs, rhs))
    llvm::append_range(x, y);
  return lhs;
}

Network oddEvenMerge(unsigned first, unsigned width, unsigned stride) {
  unsigned step = 2 * stride;
  if (step >= width)
    return {{{first, first + stride, true}}};
  auto stages = parallel(oddEvenMerge(first, width, step),
                         oddEvenMerge(first + stride, width, step));
  Stage last;
  for (unsigned i = first + stride; i + stride < first + width; i += step)
    last.push_back({i, i + stride, true});
  stages.push_back(std::move(last));
  return stages;
}

Network oddEvenSort(unsigned first, unsigned width) {
  if (width == 1)
    return {};
  unsigned half = width / 2;
  auto stages =
      parallel(oddEvenSort(first, half), oddEvenSort(first + half, half));
  llvm::append_range(stages, oddEvenMerge(first, width, 1));
  return stages;
}

Network bitonic(unsigned width) {
  Network stages;
  for (unsigned block = 2; block <= width; block *= 2)
    for (unsigned stride = block / 2; stride > 0; stride /= 2) {
      Stage stage;
      for (unsigned i = 0; i < width; ++i) {
        unsigned j = i ^ stride;
        if (i < j)
          stage.push_back({i, j, (i & block) == 0});
      }
      stages.push_back(std::move(stage));
    }
  return stages;
}

ShapeWitnessRequest emitCompute(Motif &m, SortNetworkShape p) {
  for (unsigned i = 0; i < p.width; ++i)
    m.declare(name("x", i), m.a(i));
  auto network = p.kind == SortNetworkKind::Bitonic ? bitonic(p.width)
                                                    : oddEvenSort(0, p.width);
  for (auto [stage, comparisons] : llvm::enumerate(network))
    for (auto [lhs, rhs, ascending] : comparisons) {
      std::string x = name("x", lhs), y = name("x", rhs);
      std::string keep = name("c", stage, lhs), tmp = name("t", stage, lhs);
      m.code.line("unsigned ", keep, " = ",
                  ascending ? m.element.less(x, y) : m.element.less(y, x), ";");
      m.code.line("e_t ", tmp, " = ", keep, " ? ", x, " : ", y, ";");
      m.code.line(y, " = ", keep, " ? ", y, " : ", x, ";");
      m.code.line(x, " = ", tmp, ";");
    }
  for (unsigned i = 0; i < p.width; ++i)
    m.store(i, name("x", i));
  return p;
}

ShapeWitnessRequest emitCompute(Motif &m, RandomDagParameters p) {
  struct Edge {
    std::uint64_t rank;
    unsigned from, to;
  };
  std::vector<Edge> edges;
  auto edgeSeed = m.seed;
  for (unsigned to = 1; to < p.nodes; ++to)
    for (unsigned from = 0; from < to; ++from)
      edges.push_back({nextRandom(edgeSeed), from, to});
  llvm::sort(edges, [](Edge lhs, Edge rhs) {
    return std::tie(lhs.rank, lhs.from, lhs.to) <
           std::tie(rhs.rank, rhs.from, rhs.to);
  });
  // A finite DAG quantizes density to a whole edge, in increasing rank order.
  edges.resize((edges.size() * p.edgeDensity + 500) / 1000);
  m.dagEdges = edges.size();
  llvm::sort(edges, [](Edge lhs, Edge rhs) {
    return std::tie(lhs.to, lhs.from) < std::tie(rhs.to, rhs.from);
  });
  auto edge = edges.begin();
  m.code.line("/* DAG vertices x0 through x", p.nodes - 1,
              "; incoming edges are reduced before each vertex operation. */");
  for (unsigned i = 0; i < p.nodes; ++i) {
    auto node = name("x", i);
    std::string input = m.a(i);
    if (edge != edges.end() && edge->to == i) {
      const auto operands = name("incoming", i);
      m.declare(operands, name("x", edge++->from));
      for (; edge != edges.end() && edge->to == i; ++edge)
        m.code.line(operands, " = ",
                    m.element.add(operands, name("x", edge->from)), ";");
      input = operands;
    }
    m.declare(node, m.op(input, m.b(i), i));
    m.store(i, node);
  }
  return RandomDagShape{};
}

} // namespace

ShapeWitnessRequest emitControlsAndMemory(Motif &);

template <typename T>
auto dispatchCompute(Motif &m, const T &p, int) -> decltype(emitCompute(m, p)) {
  return emitCompute(m, p);
}
template <typename T>
ShapeWitnessRequest dispatchCompute(Motif &, const T &, long) {
  llvm_unreachable("not a compute motif");
}

ShapeWitnessRequest Motif::emit() {
  if (instance.archetype() >= SyntheticArchetype::Predicated)
    return emitControlsAndMemory(*this);
  return std::visit(
      [&](const auto &p) -> ShapeWitnessRequest {
        return dispatchCompute(*this, p, 0);
      },
      instance.parameters);
}

} // namespace loom::synthetic::detail
