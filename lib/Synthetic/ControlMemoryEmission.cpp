#include "Emission.h"

#include "llvm/ADT/bit.h"

#include <algorithm>
#include <numeric>

namespace loom::synthetic::detail {
namespace {

using std::to_string;

std::string modulo(llvm::StringRef value, unsigned n) {
  if (llvm::has_single_bit(n))
    return "(" + value.str() + " & " + to_string(n - 1) + "u)";
  return "(" + value.str() + " % " + to_string(n) + "u)";
}

std::string laneName(llvm::StringRef stem, unsigned lane) {
  return lane ? stem.str() + to_string(lane) : stem.str();
}
// Element `index` of `array` in lane `lane`'s payload region.
std::string at(llvm::StringRef array, llvm::StringRef index, unsigned lane) {
  return array.str() + "[" + regionIndex(index, lane) + "]";
}

ShapeWitnessRequest emitMotif(Motif &m, PredicatedParameters p) {
  m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
  m.code.indent += 2;
  m.declare("x", "a[i]");
  m.declare("y", "b[i]");
  for (unsigned i = 0; i < p.branches; ++i) {
    std::string cond = "(ix[i] & " + to_string(1u << i) + "u)";
    auto lhs = m.op("x", "y", i);
    auto rhs = m.op("x", "y", i + 1);
    if (m.element.family == OperationFamily::CompareAndSelect) {
      cond = m.element.less("x", "y");
      if (i % 2)
        cond = "!" + cond;
      lhs = m.element.add("x", "y");
      rhs = i % 2 ? m.element.subtract("x", "y") : m.element.multiply("x", "y");
    }
    if (p.form == PredicatedForm::Select)
      m.code.line("x = ", cond, " ? ", lhs, " : ", rhs, ";");
    else
      m.code.line("if (", cond, ") x = ", lhs, "; else x = ", rhs, ";");
  }
  m.code.line("out[i] = x;");
  m.code.indent -= 2;
  m.code.line("}");
  return PredicatedShape{};
}

// Lanes carry their own states over their own regions; lane 0's input
// controls the shared loop exit.
ShapeWitnessRequest emitMotif(Motif &m, DataDependentLoopParameters p) {
  const bool modular = m.element.family == OperationFamily::ModularArithmetic;
  auto update = [&](llvm::StringRef state, llvm::StringRef index,
                    unsigned lane) {
    const auto input = at("a", index, lane), scale = at("b", "i", lane);
    if (modular)
      return m.element.multiply("(" + state.str() + " ^ " + input + ")", scale);
    return m.op(m.op(state, input, 0), scale, 1);
  };
  auto continues = [&](unsigned mask) {
    if (modular)
      return "(s & " + to_string(mask) + "u) != 0";
    return "(control & " + to_string(mask) + "u) != 0";
  };
  auto declareStates = [&] {
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.declare(laneName("s", lane), at("a", "0", lane));
  };
  auto updateStates = [&](llvm::StringRef index) {
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line("  ", laneName("s", lane), " = ",
                  update(laneName("s", lane), index, lane), ";");
  };
  switch (p.form) {
  case DynamicLoopForm::While:
    m.code.line("unsigned i = 0;");
    declareStates();
    if (!modular)
      m.code.line("unsigned control = ix[0];");
    m.code.line("while (i < 64u && ", continues(31), ") {");
    updateStates("i");
    if (!modular)
      m.code.line("  control = (control ^ ix[i + 1u]) * 33u;");
    m.code.line("  ++i;");
    m.code.line("}");
    break;
  case DynamicLoopForm::EarlyExit:
    declareStates();
    if (!modular)
      m.code.line("unsigned control = ix[0];");
    m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
    updateStates("i");
    if (!modular)
      m.code.line("  control = (control ^ ix[i + 1u]) * 33u;");
    m.code.line("  if (!(", continues(15), ")) break;");
    m.code.line("}");
    break;
  case DynamicLoopForm::VariableBound:
    m.code.line("unsigned n = (ix[0] & 63u) + 1u;");
    declareStates();
    m.code.line("for (unsigned i = 0; i < n; ++i) {");
    updateStates("i + 1u");
    m.code.line("}");
    break;
  }
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.code.line(at("out", "0", lane), " = ", laneName("s", lane), ";");
  return DataDependentLoopShape{};
}

ShapeWitnessRequest emitMotif(Motif &m, BitSerialParameters p) {
  m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.code.line("  e_t ", laneName("s", lane), " = ", at("b", "i", lane), ";");
  m.code.line("  for (unsigned bit = 0; bit < ", p.bits, "u; ++bit) {");
  for (unsigned lane = 0; lane < p.lanes; ++lane) {
    const auto s = laneName("s", lane), x = laneName("x", lane);
    const auto input = at("a", "i", lane), bits = at("ix", "i", lane);
    if (m.element.family == OperationFamily::ModularArithmetic) {
      m.code.line("    e_t ", x, " = ",
                  m.element.add(m.element.multiply(s, input), "3u"), ";");
      m.code.line("    if ((", bits, " >> bit) & 1u) ", s, " = ", x,
                  " ^ (e_t)0x82f63b78u;");
      m.code.line("    else ", s, " = ", m.element.add(x, s), ";");
    } else {
      m.code.line("    ", s, " = ((", bits, " >> bit) & 1u) ? ",
                  m.op(s, input, 0), " : ", m.op(s, input, 1), ";");
    }
  }
  m.code.line("  }");
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.code.line("  ", at("out", "i", lane), " = ", laneName("s", lane), ";");
  m.code.line("}");
  return BitSerialShape{p.bits};
}

ShapeWitnessRequest emitMotif(Motif &m, StridedParameters p) {
  const auto strided = to_string(p.stride) + "u * i";
  m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.code.line("  ", at("out", "i", lane), " = ",
                m.element.add(at("a", strided, lane), at("b", "i", lane)), ";");
  m.code.line("}");
  return StridedShape{p.stride};
}

ShapeWitnessRequest emitMotif(Motif &m, GatherParameters p) {
  // A lane gathers within its own region through its own indices.
  auto gathered = [&](llvm::StringRef index, llvm::StringRef mask,
                      unsigned lane) {
    return at("a", at("ix", index, lane) + " & " + mask.str(), lane);
  };
  switch (p.pattern) {
  case GatherPattern::Permutation: {
    auto offset = m.seed % 64;
    auto stride = ((m.seed >> 8) % 32) * 2 + 1;
    m.initializer += "for (unsigned k = 0; k < 64u; ++k) ix[k] = (k * " +
                     to_string(stride) + "u + " + to_string(offset) +
                     "u) & 63u;\n";
    m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line("  ", at("out", "i", lane), " = ", gathered("i", "63u", lane),
                  ";");
    m.code.line("}");
    break;
  }
  case GatherPattern::Random:
    m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line("  ", at("out", "i", lane), " = ",
                  gathered("i", "1023u", lane), ";");
    m.code.line("}");
    break;
  case GatherPattern::Csr:
    // Lanes share lane 0's row extents and gather their own columns.
    m.initializer += "ix[0] = 0;\n";
    m.initializer += "for (unsigned k = 1; k <= 64u; ++k) ix[k] = ix[k - 1u] + "
                     "(ix[k] % 7u) + 1u;\n";
    m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line("  e_t ", laneName("v", lane), " = 0;");
    m.code.line("  for (unsigned j = ix[i] & 511u, e = ix[i + 1u] & 511u; j < "
                "e; ++j) {");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line(
          "    ", laneName("v", lane), " = ",
          m.element.add(laneName("v", lane), gathered("65u + j", "255u", lane)),
          ";");
    m.code.line("  }");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line("  ", at("out", "i", lane), " = ", laneName("v", lane), ";");
    m.code.line("}");
    break;
  }
  return GatherShape{};
}

// Every lane replays the measured sequence on its own region, so each lane
// realizes the requested rate and the recorded counts sum over the lanes.
ShapeWitnessRequest emitMotif(Motif &m, ScatterUpdateParameters p) {
  const unsigned divisor = std::gcd(1000u, p.conflictRate);
  const unsigned denominator = 1000 / divisor;
  const unsigned fresh = (1000 - p.conflictRate) / divisor;
  const unsigned copies =
      fresh ? std::min(p.bins / fresh, 1024 / denominator) : p.bins;
  const unsigned measured = copies * denominator;
  const unsigned newBins = copies * fresh;
  const unsigned start = m.seed % p.bins;
  const unsigned initial = (newBins == 0);

  m.initializer += "for (unsigned k = 0; k < " + to_string(newBins) +
                   "u; ++k) ix[k] = (k + " + to_string(start) + "u) % " +
                   to_string(p.bins) + "u;\n";
  m.initializer += "for (unsigned k = " + to_string(newBins) +
                   "u; k <= " + to_string(measured) +
                   "u; ++k) ix[k] = " + to_string(start) + "u;\n";

  const unsigned initializationLine = m.code.nextLine;
  m.code.line("/* Scatter initialization updates: ", initial * p.lanes, ". */");
  if (initial) {
    for (unsigned lane = 0; lane < p.lanes; ++lane) {
      const auto bin = laneName("initial", lane);
      m.code.line("unsigned ", bin, " = ", modulo(at("ix", "0", lane), p.bins),
                  ";");
      m.code.line(at("out", bin, lane), " = ",
                  m.element.add(at("out", bin, lane),
                                at("a", to_string(measured), lane)),
                  ";");
    }
  }
  const unsigned measuredLine = m.code.nextLine;
  m.code.line("/* Measured scatter sequence: ", measured * p.lanes,
              " updates, ", (measured - newBins) * p.lanes, " conflicts. */");
  m.code.line("for (unsigned i = 0; i < ", measured, "u; ++i) {");
  for (unsigned lane = 0; lane < p.lanes; ++lane) {
    const auto bin = laneName("p", lane);
    m.code.line("  unsigned ", bin, " = ", modulo(at("ix", "i", lane), p.bins),
                ";");
    m.code.line("  ", at("out", bin, lane), " = ",
                m.element.add(at("out", bin, lane), at("a", "i", lane)), ";");
  }
  m.code.line("}");
  m.signalIndex = start;
  m.scatter = ScatterPhases{{initializationLine, measuredLine - 1},
                            {measuredLine, m.code.nextLine - 1},
                            initial * p.lanes,
                            measured * p.lanes,
                            (measured - newBins) * p.lanes};
  return ScatterUpdateShape{};
}

ShapeWitnessRequest emitMotif(Motif &m, CompactionParameters p) {
  m.initializer += "for (unsigned k = 0; k < 1000u; ++k) ix[k] = (k + " +
                   to_string(m.seed % 1000) + "u) % 1000u;\n";
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.code.line("unsigned ", laneName("k", lane), " = 0;");
  m.code.line("for (unsigned i = 0; i < 1000u; ++i) {");
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.code.line("  if ((", at("ix", "i", lane), " % 1000u) < ", p.keepRate,
                "u) ", at("out", laneName("k", lane) + "++", lane), " = ",
                at("a", "i", lane), ";");
  m.code.line("}");
  for (unsigned lane = 0; lane < p.lanes; ++lane) {
    const auto k = laneName("k", lane);
    m.code.line(at("out", "1000", lane), " = ", k, ";");
    if (m.element.width() < 16)
      m.code.line(at("out", "1001", lane), " = ", k, " >> 8u;");
  }
  return CompactionShape{};
}

ShapeWitnessRequest emitMotif(Motif &m, TableLookupParameters p) {
  auto index = [&](unsigned lane) {
    if (m.element.family == OperationFamily::ModularArithmetic)
      return at("a", "i", lane) + " ^ " + at("b", "i", lane);
    return at("ix", "i", lane) + " ^ " + at("ix", "64u + i", lane);
  };
  m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.code.line("  ", at("out", "i", lane), " = ", m.table(), "[",
                modulo("(" + index(lane) + ")", p.entries), "];");
  m.code.line("}");
  return TableLookupShape{p.entries};
}

ShapeWitnessRequest emitMotif(Motif &m, MemoryCarriedParameters p) {
  const auto distance = to_string(p.distance) + "u";
  if (p.direction == SweepDirection::Forward) {
    m.code.line("for (unsigned i = ", p.distance, "u; i < 128u; ++i) {");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line(
          "  ", at("out", "i", lane), " = ",
          m.element.add(at("out", "i - " + distance, lane), at("a", "i", lane)),
          ";");
    m.signalIndex = 127;
  } else {
    m.code.line("for (unsigned i = ", 128 - p.distance, "u; i > 0; --i) {");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line("  ", at("out", "i - 1u", lane), " = ",
                  m.element.add(
                      at("out", "i + " + to_string(p.distance - 1) + "u", lane),
                      at("a", "i", lane)),
                  ";");
  }
  m.code.line("}");
  return MemoryCarriedShape{p.distance, p.direction};
}

// Each lane traverses its own worklist, held in its region of `out`.
ShapeWitnessRequest emitMotif(Motif &m, WorklistParameters p) {
  const std::string cap = to_string(p.capacity) + "u";
  const bool modular = m.element.family == OperationFamily::ModularArithmetic;
  for (unsigned lane = 0; lane < p.lanes; ++lane) {
    const auto buffer = laneName("buffer", lane);
    const auto checksum = laneName("checksum", lane);
    const auto initial = modulo(at("ix", "0", lane), p.capacity);
    m.code.line("e_t *", buffer, " = out",
                lane ? " + " + to_string(lane * inputLength) + "u" : "", ";");
    m.code.line("for (unsigned i = 0; i < ", cap, "; ++i) ", buffer,
                "[i] = ", at("a", "i + 1u", lane), ";");
    m.declare(checksum, "0");
    const std::string fold =
        modular ? checksum + " ^ item" : m.op(checksum, "item", 0);
    const std::string next =
        modular ? "item >> 1u" : m.op("item", at("b", "0", lane), 1);
    if (p.form == WorklistForm::Stack) {
      const auto top = laneName("top", lane), budget = laneName("budget", lane);
      m.code.line("unsigned ", top, " = ", initial, " + 1u, ", budget, " = ",
                  cap, ";");
      m.code.line("while (", top, " != 0 && ", budget, " != 0) {");
      m.code.line("  --", budget, ";");
      m.code.line("  e_t item = ", buffer, "[--", top, "];");
      m.code.line("  ", checksum, " = ", fold, ";");
      m.code.line("  if (",
                  modular ? "item & 1u" : at("ix", budget, lane) + " & 1u",
                  ") ", buffer, "[", top, "++] = ", next, ";");
    } else {
      const auto head = laneName("head", lane), tail = laneName("tail", lane);
      m.code.line("unsigned ", head, " = 0, ", tail, " = ", initial, " + 1u;");
      m.code.line("while (", head, " < ", tail, ") {");
      m.code.line("  e_t item = ", buffer, "[", head, "++];");
      m.code.line("  ", checksum, " = ", fold, ";");
      m.code.line("  if ((",
                  modular ? "item & 1u" : at("ix", head, lane) + " & 1u",
                  ") && ", tail, " < ", cap, ") ", buffer, "[", tail,
                  "++] = ", next, ";");
    }
    m.code.line("}");
    m.code.line(at("out", to_string(p.capacity), lane), " = ", checksum, ";");
  }
  m.signalIndex = p.capacity;
  return WorklistShape{};
}

template <typename T>
auto dispatch(Motif &m, const T &p, int) -> decltype(emitMotif(m, p)) {
  return emitMotif(m, p);
}
template <typename T> ShapeWitnessRequest dispatch(Motif &, const T &, long) {
  llvm_unreachable("not a control or memory motif");
}

} // namespace

namespace {
struct LaneCount {
  unsigned operator()(const DataDependentLoopParameters &p) { return p.lanes; }
  unsigned operator()(const BitSerialParameters &p) { return p.lanes; }
  unsigned operator()(const StridedParameters &p) { return p.lanes; }
  unsigned operator()(const GatherParameters &p) { return p.lanes; }
  unsigned operator()(const ScatterUpdateParameters &p) { return p.lanes; }
  unsigned operator()(const CompactionParameters &p) { return p.lanes; }
  unsigned operator()(const TableLookupParameters &p) { return p.lanes; }
  unsigned operator()(const MemoryCarriedParameters &p) { return p.lanes; }
  unsigned operator()(const WorklistParameters &p) { return p.lanes; }
  // Every other motif works on a single region.
  template <typename T> unsigned operator()(const T &) { return 1; }
};
} // namespace

unsigned payloadRegions(const ArchetypeParameters &parameters) {
  return std::visit(LaneCount{}, parameters);
}

ShapeWitnessRequest emitControlsAndMemory(Motif &m) {
  return std::visit([&](const auto &p) { return dispatch(m, p, 0); },
                    m.instance.parameters);
}

} // namespace loom::synthetic::detail
