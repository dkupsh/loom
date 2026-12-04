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

// Lane `lane` of a loop motif reads and writes its own slice of the leaf's
// buffers; lane 0 uses the motif's unshifted indices.
std::string shifted(llvm::StringRef index, unsigned offset) {
  if (offset == 0)
    return index.str();
  return index.str() + " + " + to_string(offset) + "u";
}
std::string laneName(llvm::StringRef stem, unsigned lane) {
  return lane ? stem.str() + to_string(lane) : stem.str();
}
std::string element(llvm::StringRef array, llvm::StringRef index) {
  return array.str() + "[" + index.str() + "]";
}

// Per-element loops run over 64 elements; lane `l` owns elements
// [64 l, 64 l + 64) of a buffer.
constexpr unsigned laneSpan = 64;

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

ShapeWitnessRequest emitMotif(Motif &m, DataDependentLoopParameters p) {
  const bool modular = m.element.family == OperationFamily::ModularArithmetic;
  auto update = [&](llvm::StringRef state, llvm::StringRef input) {
    if (modular)
      return m.element.multiply("(" + state.str() + " ^ " + input.str() + ")",
                                "b[i]");
    return m.op(m.op(state, input, 0), "b[i]", 1);
  };
  auto continues = [&](unsigned mask) {
    if (modular)
      return "(s & " + to_string(mask) + "u) != 0";
    return "(control & " + to_string(mask) + "u) != 0";
  };
  // Lane l carries its own state over the inputs shifted by l.
  auto declareStates = [&] {
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.declare(laneName("s", lane), element("a", shifted("0", lane)));
  };
  auto updateStates = [&](llvm::StringRef indent, llvm::StringRef index) {
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line(
          indent, laneName("s", lane), " = ",
          update(laneName("s", lane), element("a", shifted(index, lane))), ";");
  };
  switch (p.form) {
  case DynamicLoopForm::While:
    m.code.line("unsigned i = 0;");
    declareStates();
    if (!modular)
      m.code.line("unsigned control = ix[0];");
    m.code.line("while (i < 64u && ", continues(31), ") {");
    updateStates("  ", "i");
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
    updateStates("  ", "i");
    if (!modular)
      m.code.line("  control = (control ^ ix[i + 1u]) * 33u;");
    m.code.line("  if (!(", continues(15), ")) break;");
    m.code.line("}");
    break;
  case DynamicLoopForm::VariableBound:
    m.code.line("unsigned n = (ix[0] & 63u) + 1u;");
    declareStates();
    m.code.line("for (unsigned i = 0; i < n; ++i) {");
    updateStates("  ", "i + 1u");
    m.code.line("}");
    break;
  }
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.store(lane, laneName("s", lane));
  return DataDependentLoopShape{};
}

ShapeWitnessRequest emitMotif(Motif &m, BitSerialParameters p) {
  m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.code.line("  e_t ", laneName("s", lane), " = ",
                element("b", shifted("i", lane * laneSpan)), ";");
  m.code.line("  for (unsigned bit = 0; bit < ", p.bits, "u; ++bit) {");
  for (unsigned lane = 0; lane < p.lanes; ++lane) {
    const auto s = laneName("s", lane), x = laneName("x", lane);
    const auto index = shifted("i", lane * laneSpan);
    const auto input = element("a", index), bits = element("ix", index);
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
    m.code.line("  ", element("out", shifted("i", lane * laneSpan)), " = ",
                laneName("s", lane), ";");
  m.code.line("}");
  return BitSerialShape{p.bits};
}

// Lane l reads the l-th field of each stride-element record.
ShapeWitnessRequest emitMotif(Motif &m, StridedParameters p) {
  m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
  for (unsigned lane = 0; lane < p.lanes; ++lane) {
    const auto index = shifted("i", lane * laneSpan);
    m.code.line("  ", element("out", index), " = ",
                m.element.add(
                    element("a", shifted(to_string(p.stride) + "u * i", lane)),
                    element("b", index)),
                ";");
  }
  m.code.line("}");
  return StridedShape{p.stride};
}

// Lane l gathers from the source shifted by 32 l elements.
ShapeWitnessRequest emitMotif(Motif &m, GatherParameters p) {
  constexpr unsigned sourceShift = 32;
  auto source = [&](llvm::StringRef index, unsigned lane) {
    return element("a", shifted("(" + index.str() + ")", lane * sourceShift));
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
      m.code.line("  ", element("out", shifted("i", lane * laneSpan)), " = ",
                  source("ix[i] & 63u", lane), ";");
    m.code.line("}");
    break;
  }
  case GatherPattern::Random:
    m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line("  ", element("out", shifted("i", lane * laneSpan)), " = ",
                  source("ix[i] & 1023u", lane), ";");
    m.code.line("}");
    break;
  case GatherPattern::Csr:
    m.initializer += "ix[0] = 0;\n";
    m.initializer += "for (unsigned k = 1; k <= 64u; ++k) ix[k] = ix[k - 1u] + "
                     "(ix[k] % 7u) + 1u;\n";
    m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line("  e_t ", laneName("v", lane), " = 0;");
    m.code.line("  for (unsigned j = ix[i] & 511u, e = ix[i + 1u] & 511u; j < "
                "e; ++j) {");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line("    ", laneName("v", lane), " = ",
                  m.element.add(laneName("v", lane),
                                source("ix[65u + j] & 255u", lane)),
                  ";");
    m.code.line("  }");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line("  ", element("out", shifted("i", lane * laneSpan)), " = ",
                  laneName("v", lane), ";");
    m.code.line("}");
    break;
  }
  return GatherShape{};
}

// Every lane replays the same measured sequence into its own copy of the
// bins, [l bins, (l + 1) bins), so each lane realizes the requested rate.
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
  m.outputLength = std::max(m.outputLength, p.lanes * p.bins);

  m.initializer += "for (unsigned k = 0; k < " + to_string(newBins) +
                   "u; ++k) ix[k] = (k + " + to_string(start) + "u) % " +
                   to_string(p.bins) + "u;\n";
  m.initializer += "for (unsigned k = " + to_string(newBins) +
                   "u; k <= " + to_string(measured) +
                   "u; ++k) ix[k] = " + to_string(start) + "u;\n";

  const unsigned initializationLine = m.code.nextLine;
  m.code.line("/* Scatter initialization updates: ", initial * p.lanes, ". */");
  if (initial) {
    m.code.line("unsigned initial = ", modulo("ix[0]", p.bins), ";");
    for (unsigned lane = 0; lane < p.lanes; ++lane) {
      const auto bin = element("out", shifted("initial", lane * p.bins));
      m.code.line(
          bin, " = ",
          m.element.add(bin, element("a", shifted(to_string(measured), lane))),
          ";");
    }
  }
  const unsigned measuredLine = m.code.nextLine;
  m.code.line("/* Measured scatter sequence: ", measured * p.lanes,
              " updates, ", (measured - newBins) * p.lanes, " conflicts. */");
  m.code.line("for (unsigned i = 0; i < ", measured, "u; ++i) {");
  m.code.line("  unsigned p = ", modulo("ix[i]", p.bins), ";");
  for (unsigned lane = 0; lane < p.lanes; ++lane) {
    const auto bin = element("out", shifted("p", lane * p.bins));
    m.code.line("  ", bin, " = ",
                m.element.add(bin, element("a", shifted("i", lane))), ";");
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

// Lane l compacts its own selection, rotated by l over the 1000 residues, into
// [1000 l, 1000 l + 1000); its count follows all lanes' outputs.
ShapeWitnessRequest emitMotif(Motif &m, CompactionParameters p) {
  constexpr unsigned elements = 1000;
  const bool narrow = m.element.width() < 16;
  m.outputLength =
      std::max(m.outputLength, p.lanes * elements + p.lanes * (narrow ? 2 : 1));
  m.initializer += "for (unsigned k = 0; k < 1000u; ++k) ix[k] = (k + " +
                   to_string(m.seed % 1000) + "u) % 1000u;\n";
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.code.line("unsigned ", laneName("k", lane), " = 0;");
  m.code.line("for (unsigned i = 0; i < 1000u; ++i) {");
  for (unsigned lane = 0; lane < p.lanes; ++lane) {
    const auto residue = lane ? "((ix[i] + " + to_string(lane) + "u) % 1000u)"
                              : std::string("(ix[i] % 1000u)");
    m.code.line(
        "  if (", residue, " < ", p.keepRate, "u) ",
        element("out", shifted(laneName("k", lane) + "++", lane * elements)),
        " = a[i];");
  }
  m.code.line("}");
  const unsigned counts = p.lanes * elements;
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.store(counts + lane, laneName("k", lane));
  if (narrow)
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.store(counts + p.lanes + lane, laneName("k", lane) + " >> 8u");
  return CompactionShape{};
}

// Lane l looks up the entry l past the shared computed index.
ShapeWitnessRequest emitMotif(Motif &m, TableLookupParameters p) {
  std::string index = "ix[i] ^ ix[64u + i]";
  if (m.element.family == OperationFamily::ModularArithmetic)
    index = "a[i] ^ b[i]";
  m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.code.line("  ", element("out", shifted("i", lane * laneSpan)), " = ",
                m.table(), "[",
                modulo("(" + shifted("(" + index + ")", lane) + ")", p.entries),
                "];");
  m.code.line("}");
  return TableLookupShape{p.entries};
}

// Lane l runs its own recurrence over [128 l, 128 l + 128) of `out`.
ShapeWitnessRequest emitMotif(Motif &m, MemoryCarriedParameters p) {
  constexpr unsigned sweep = 128;
  m.outputLength = std::max(m.outputLength, p.lanes * sweep);
  const auto distance = to_string(p.distance) + "u";
  if (p.direction == SweepDirection::Forward) {
    m.code.line("for (unsigned i = ", p.distance, "u; i < 128u; ++i) {");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line("  ", element("out", shifted("i", lane * sweep)), " = ",
                  m.element.add(
                      element("out", shifted("i - " + distance, lane * sweep)),
                      element("a", shifted("i", lane))),
                  ";");
    m.signalIndex = 127;
  } else {
    m.code.line("for (unsigned i = ", sweep - p.distance, "u; i > 0; --i) {");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line(
          "  ", element("out", shifted("i - 1u", lane * sweep)), " = ",
          m.element.add(
              element("out", shifted("i + " + to_string(p.distance - 1) + "u",
                                     lane * sweep)),
              element("a", shifted("i", lane))),
          ";");
  }
  m.code.line("}");
  return MemoryCarriedShape{p.distance, p.direction};
}

// Lane l folds every visited item, offset by b[l], into its own checksum.
ShapeWitnessRequest emitMotif(Motif &m, WorklistParameters p) {
  m.code.line("e_t *buffer = out;");
  std::string cap = to_string(p.capacity) + "u";
  std::string initial = modulo("ix[0]", p.capacity);
  m.code.line("for (unsigned i = 0; i < ", cap,
              "; ++i) buffer[i] = a[i + 1u];");
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.declare(laneName("checksum", lane), "0");
  const bool modular = m.element.family == OperationFamily::ModularArithmetic;
  auto fold = [&](unsigned lane) {
    const auto checksum = laneName("checksum", lane);
    const std::string item =
        lane ? m.element.add("item", m.b(lane)) : std::string("item");
    return modular ? checksum + " ^ " + item : m.op(checksum, item, 0);
  };
  std::string next = modular ? "item >> 1u" : m.op("item", "b[0]", 1);
  if (p.form == WorklistForm::Stack) {
    m.code.line("unsigned top = ", initial, " + 1u, budget = ", cap, ";");
    m.code.line("while (top != 0 && budget != 0) {");
    m.code.line("  --budget;");
    m.code.line("  e_t item = buffer[--top];");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line("  ", laneName("checksum", lane), " = ", fold(lane), ";");
    m.code.line("  if (", modular ? "item & 1u" : "ix[budget] & 1u",
                ") buffer[top++] = ", next, ";");
  } else {
    m.code.line("unsigned head = 0, tail = ", initial, " + 1u;");
    m.code.line("while (head < tail) {");
    m.code.line("  e_t item = buffer[head++];");
    for (unsigned lane = 0; lane < p.lanes; ++lane)
      m.code.line("  ", laneName("checksum", lane), " = ", fold(lane), ";");
    m.code.line("  if ((", modular ? "item & 1u" : "ix[head] & 1u",
                ") && tail < ", cap, ") buffer[tail++] = ", next, ";");
  }
  m.code.line("}");
  for (unsigned lane = 0; lane < p.lanes; ++lane)
    m.store(p.capacity + lane, laneName("checksum", lane));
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

ShapeWitnessRequest emitControlsAndMemory(Motif &m) {
  return std::visit([&](const auto &p) { return dispatch(m, p, 0); },
                    m.instance.parameters);
}

} // namespace loom::synthetic::detail
