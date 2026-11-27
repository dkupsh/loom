#include "Emission.h"

#include "llvm/ADT/bit.h"

#include <numeric>

namespace loom::synthetic::detail {
namespace {

using std::to_string;

std::string modulo(llvm::StringRef value, unsigned n) {
  if (llvm::has_single_bit(n))
    return "(" + value.str() + " & " + to_string(n - 1) + "u)";
  return "(" + value.str() + " % " + to_string(n) + "u)";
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

ShapeWitnessRequest emitMotif(Motif &m, DataDependentLoopParameters p) {
  const bool modular = m.element.family == OperationFamily::ModularArithmetic;
  auto update = [&](llvm::StringRef input) {
    if (modular)
      return m.element.multiply("(s ^ " + input.str() + ")", "b[i]");
    return m.op(m.op("s", input, 0), "b[i]", 1);
  };
  auto continues = [&](unsigned mask) {
    if (modular)
      return "(s & " + to_string(mask) + "u) != 0";
    return "(control & " + to_string(mask) + "u) != 0";
  };
  switch (p.form) {
  case DynamicLoopForm::While:
    m.code.line("unsigned i = 0;");
    m.declare("s", "a[0]");
    if (!modular)
      m.code.line("unsigned control = ix[0];");
    m.code.line("while (i < 64u && ", continues(31), ") {");
    m.code.line("  s = ", update("a[i]"), ";");
    if (!modular)
      m.code.line("  control = (control ^ ix[i + 1u]) * 33u;");
    m.code.line("  ++i;");
    m.code.line("}");
    break;
  case DynamicLoopForm::EarlyExit:
    m.declare("s", "a[0]");
    if (!modular)
      m.code.line("unsigned control = ix[0];");
    m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
    m.code.line("  s = ", update("a[i]"), ";");
    if (!modular)
      m.code.line("  control = (control ^ ix[i + 1u]) * 33u;");
    m.code.line("  if (!(", continues(15), ")) break;");
    m.code.line("}");
    break;
  case DynamicLoopForm::VariableBound:
    m.code.line("unsigned n = (ix[0] & 63u) + 1u;");
    m.declare("s", "a[0]");
    m.code.line("for (unsigned i = 0; i < n; ++i)");
    m.code.line("  s = ", update("a[i + 1u]"), ";");
    break;
  }
  m.store(0, "s");
  return DataDependentLoopShape{};
}

ShapeWitnessRequest emitMotif(Motif &m, BitSerialShape p) {
  m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
  m.code.line("  e_t s = b[i];");
  m.code.line("  for (unsigned bit = 0; bit < ", p.bits, "u; ++bit) {");
  if (m.element.family == OperationFamily::ModularArithmetic) {
    m.code.line("    e_t x = ",
                m.element.add(m.element.multiply("s", "a[i]"), "3u"), ";");
    m.code.line("    if ((ix[i] >> bit) & 1u) s = x ^ (e_t)0x82f63b78u;");
    m.code.line("    else s = ", m.element.add("x", "s"), ";");
  } else {
    m.code.line("    s = ((ix[i] >> bit) & 1u) ? ", m.op("s", "a[i]", 0), " : ",
                m.op("s", "a[i]", 1), ";");
  }
  m.code.line("  }");
  m.code.line("  out[i] = s;");
  m.code.line("}");
  return p;
}

ShapeWitnessRequest emitMotif(Motif &m, StridedShape p) {
  m.code.line("for (unsigned i = 0; i < 64u; ++i)");
  m.code.line("  out[i] = ",
              m.element.add("a[" + to_string(p.stride) + "u * i]", "b[i]"),
              ";");
  return p;
}

ShapeWitnessRequest emitMotif(Motif &m, GatherParameters p) {
  switch (p.pattern) {
  case GatherPattern::Permutation: {
    auto offset = m.seed % 64;
    auto stride = ((m.seed >> 8) % 32) * 2 + 1;
    m.initializer += "for (unsigned k = 0; k < 64u; ++k) ix[k] = (k * " +
                     to_string(stride) + "u + " + to_string(offset) +
                     "u) & 63u;\n";
    m.code.line("for (unsigned i = 0; i < 64u; ++i) out[i] = a[ix[i] & 63u];");
    break;
  }
  case GatherPattern::Random:
    m.code.line(
        "for (unsigned i = 0; i < 64u; ++i) out[i] = a[ix[i] & 1023u];");
    break;
  case GatherPattern::Csr:
    m.initializer += "ix[0] = 0;\n";
    m.initializer += "for (unsigned k = 1; k <= 64u; ++k) ix[k] = ix[k - 1u] + "
                     "(ix[k] % 7u) + 1u;\n";
    m.code.line("for (unsigned i = 0; i < 64u; ++i) {");
    m.code.line("  e_t v = 0;");
    m.code.line(
        "  for (unsigned j = ix[i] & 511u, e = ix[i + 1u] & 511u; j < e; ++j)");
    m.code.line("    v = ", m.element.add("v", "a[ix[65u + j] & 255u]"), ";");
    m.code.line("  out[i] = v;");
    m.code.line("}");
    break;
  }
  return GatherShape{};
}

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
  m.code.line("/* Scatter initialization updates: ", initial, ". */");
  if (initial) {
    m.code.line("unsigned initial = ", modulo("ix[0]", p.bins), ";");
    m.code.line("out[initial] = ",
                m.element.add("out[initial]", "a[" + to_string(measured) + "]"),
                ";");
  }
  const unsigned measuredLine = m.code.nextLine;
  m.code.line("/* Measured scatter sequence: ", measured, " updates, ",
              measured - newBins, " conflicts. */");
  m.code.line("for (unsigned i = 0; i < ", measured, "u; ++i) {");
  m.code.line("  unsigned p = ", modulo("ix[i]", p.bins), ";");
  m.code.line("  out[p] = ", m.element.add("out[p]", "a[i]"), ";");
  m.code.line("}");
  m.signalIndex = start;
  m.scatter = ScatterPhases{{initializationLine, measuredLine - 1},
                            {measuredLine, m.code.nextLine - 1},
                            initial,
                            measured,
                            measured - newBins};
  return ScatterUpdateShape{};
}

ShapeWitnessRequest emitMotif(Motif &m, CompactionParameters p) {
  m.initializer += "for (unsigned k = 0; k < 1000u; ++k) ix[k] = (k + " +
                   to_string(m.seed % 1000) + "u) % 1000u;\n";
  m.code.line("unsigned k = 0;");
  m.code.line("for (unsigned i = 0; i < 1000u; ++i) {");
  m.code.line("  if ((ix[i] % 1000u) < ", p.keepRate, "u) out[k++] = a[i];");
  m.code.line("}");
  m.store(1000, "k");
  if (m.element.width() < 16)
    m.store(1001, "k >> 8u");
  return CompactionShape{};
}

ShapeWitnessRequest emitMotif(Motif &m, TableLookupShape p) {
  std::string index = "ix[i] ^ ix[64u + i]";
  if (m.element.family == OperationFamily::ModularArithmetic)
    index = "a[i] ^ b[i]";
  m.code.line("for (unsigned i = 0; i < 64u; ++i) out[i] = ", m.table(), "[",
              modulo("(" + index + ")", p.entries), "];");
  return p;
}

ShapeWitnessRequest emitMotif(Motif &m, MemoryCarriedShape p) {
  if (p.direction == SweepDirection::Forward) {
    m.code.line("for (unsigned i = ", p.distance, "u; i < 128u; ++i)");
    m.code.line(
        "  out[i] = ",
        m.element.add("out[i - " + to_string(p.distance) + "u]", "a[i]"), ";");
    m.signalIndex = 127;
  } else {
    m.code.line("for (unsigned i = ", 128 - p.distance, "u; i > 0; --i)");
    m.code.line(
        "  out[i - 1u] = ",
        m.element.add("out[i + " + to_string(p.distance - 1) + "u]", "a[i]"),
        ";");
  }
  return p;
}

ShapeWitnessRequest emitMotif(Motif &m, WorklistParameters p) {
  m.code.line("e_t *buffer = out;");
  std::string cap = to_string(p.capacity) + "u";
  std::string initial = modulo("ix[0]", p.capacity);
  m.code.line("for (unsigned i = 0; i < ", cap,
              "; ++i) buffer[i] = a[i + 1u];");
  m.declare("checksum", "0");
  const bool modular = m.element.family == OperationFamily::ModularArithmetic;
  std::string checksum =
      modular ? "checksum ^ item" : m.op("checksum", "item", 0);
  std::string next = modular ? "item >> 1u" : m.op("item", "b[0]", 1);
  if (p.form == WorklistForm::Stack) {
    m.code.line("unsigned top = ", initial, " + 1u, budget = ", cap, ";");
    m.code.line("while (top != 0 && budget != 0) {");
    m.code.line("  --budget;");
    m.code.line("  e_t item = buffer[--top];");
    m.code.line("  checksum = ", checksum, ";");
    m.code.line("  if (", modular ? "item & 1u" : "ix[budget] & 1u",
                ") buffer[top++] = ", next, ";");
  } else {
    m.code.line("unsigned head = 0, tail = ", initial, " + 1u;");
    m.code.line("while (head < tail) {");
    m.code.line("  e_t item = buffer[head++];");
    m.code.line("  checksum = ", checksum, ";");
    m.code.line("  if ((", modular ? "item & 1u" : "ix[head] & 1u",
                ") && tail < ", cap, ") buffer[tail++] = ", next, ";");
  }
  m.code.line("}");
  m.store(p.capacity, "checksum");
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
