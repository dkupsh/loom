#include "Emission.h"

#include "llvm/ADT/Twine.h"

namespace loom::synthetic::detail {
namespace {

using llvm::StringRef;
using llvm::Twine;

std::string binary(StringRef a, StringRef op, StringRef b) {
  return ("((" + Twine(a) + ") " + op + " (" + b + "))").str();
}

std::string call(StringRef name, StringRef a, StringRef b) {
  return (Twine(name) + "(" + a + ", " + b + ")").str();
}

StringRef bitType(unsigned width) {
  switch (width) {
  case 8:
    return "u8";
  case 16:
    return "u16";
  case 32:
    return "u32";
  case 64:
    return "u64";
  }
  llvm_unreachable("closed element width");
}

StringRef signedType(unsigned width) {
  switch (width) {
  case 8:
    return "i8";
  case 16:
    return "i16";
  case 32:
    return "i32";
  case 64:
    return "i64";
  }
  llvm_unreachable("closed element width");
}

std::string castTo(StringRef type, StringRef value) {
  return ("((" + Twine(type) + ")(" + value + "))").str();
}

} // namespace

StringRef Element::spelling() const {
  if (type == ElementType::F16)
    return "_Float16";
  if (type == ElementType::F32)
    return "float";
  return fixed() ? signedType(width()) : bitType(width());
}

unsigned Element::width() const {
  constexpr unsigned widths[] = {8, 16, 32, 64, 16, 32, 8, 16, 32};
  return widths[static_cast<unsigned>(type)];
}
bool Element::floating() const {
  return type == ElementType::F16 || type == ElementType::F32;
}
bool Element::fixed() const { return type >= ElementType::Q7; }

std::string Element::add(StringRef a, StringRef b) const {
  if (fixed())
    return call(("qadd" + Twine(width())).str(), a, b);
  return castTo(spelling(), binary(a, "+", b));
}
std::string Element::subtract(StringRef a, StringRef b) const {
  if (fixed())
    return call(("qsub" + Twine(width())).str(), a, b);
  return castTo(spelling(), binary(a, "-", b));
}
std::string Element::multiply(StringRef a, StringRef b) const {
  if (fixed())
    return call(("qmul" + Twine(width())).str(), a, b);
  if (!floating() && width() < 32)
    return castTo(spelling(), binary(castTo("u32", a), "*", castTo("u32", b)));
  return castTo(spelling(), binary(a, "*", b));
}
std::string Element::less(StringRef a, StringRef b) const {
  if (floating() || fixed() || family == OperationFamily::ModularArithmetic)
    return binary(a, "<", b);
  const auto bitCast = [&](StringRef value) {
    return ("__builtin_bit_cast(" + Twine(signedType(width())) + ", " +
            castTo(spelling(), value) + ")")
        .str();
  };
  return binary(bitCast(a), "<", bitCast(b));
}
std::string Element::bits(StringRef value) const {
  if (floating() || fixed())
    return ("__builtin_bit_cast(" + Twine(bitType(width())) + ", " +
            castTo(spelling(), value) + ")")
        .str();
  return castTo(spelling(), value);
}
std::string Element::fromBits(StringRef value) const {
  if (floating())
    return castTo(spelling(),
                  "((u32)(" + value.str() + ") & 63u) * (1.0f / 64.0f)");
  if (fixed())
    return ("__builtin_bit_cast(" + Twine(spelling()) + ", " +
            castTo(bitType(width()), value) + ")")
        .str();
  return castTo(spelling(), value);
}

std::string Element::operation(StringRef a, StringRef b,
                               unsigned ordinal) const {
  using F = OperationFamily;
  switch (family) {
  case F::IntegerArithmetic:
  case F::FloatArithmetic:
    switch (ordinal % 3) {
    case 0:
      return add(a, b);
    case 1:
      return multiply(a, b);
    default:
      return subtract(a, b);
    }
  case F::ModularArithmetic:
    switch (ordinal % 5) {
    case 0:
      return castTo(spelling(), binary(a, "^", b));
    case 1:
      return multiply(a, b);
    case 2:
      return add(a, b);
    case 3:
      return castTo(spelling(), binary(a, "|", b));
    default:
      return subtract(a, b);
    }
  case F::BitwiseAndShift:
    switch (ordinal % 4) {
    case 0:
      return castTo(spelling(), binary(a, "^", b));
    case 1:
      return castTo(spelling(), binary(a, "&", b));
    case 2:
      return castTo(spelling(), binary(a, ">>", binary(b, "&", "7u")));
    default:
      return castTo(spelling(), binary(a, "|", b));
    }
  case F::DivisionAndSquareRoot:
    if (!floating())
      return castTo(spelling(), binary(a, "/", binary(b, "|", "1u")));
    if (ordinal % 2)
      return castTo(spelling(), "__builtin_sqrtf(__builtin_fabsf((float)(" +
                                    a.str() + ")) + 1.0f)");
    return castTo(
        spelling(),
        binary(a, "/", "(__builtin_fabsf((float)(" + b.str() + ")) + 1.0f)"));
  case F::Transcendental: {
    // Bound the exp argument and make the log and rsqrt inputs positive.
    const std::string input =
        "((float)(" + a.str() + ") + (float)(" + b.str() + "))";
    const std::string positive = "(__builtin_fabsf(" + input + ") + 1.0f)";
    switch (ordinal % 5) {
    case 0:
      return castTo(spelling(),
                    "__builtin_expf(__builtin_sinf(" + input + "))");
    case 1:
      return castTo(spelling(), "__builtin_logf" + positive);
    case 2:
      return castTo(spelling(), "__builtin_sinf(" + input + ")");
    case 3:
      return castTo(spelling(), "__builtin_cosf(" + input + ")");
    default:
      return castTo(spelling(), "1.0f / __builtin_sqrtf" + positive);
    }
  }
  case F::CompareAndSelect:
    return "(" + less(a, b) + " ? (" + a.str() + ") : (" + b.str() + "))";
  }
  llvm_unreachable("closed family");
}

dataflow::OperationSchemaId Element::bandOperation(unsigned ordinal) const {
  using F = OperationFamily;
  StringRef schema;
  switch (family) {
  case F::IntegerArithmetic:
  case F::FloatArithmetic:
    if (ordinal % 3 == 1)
      schema = floating() ? "arith.mulf" : "arith.muli";
    else if (ordinal % 3 == 0)
      schema = floating() ? "arith.addf" : "arith.addi";
    else
      schema = floating() ? "arith.subf" : "arith.subi";
    break;
  case F::ModularArithmetic: {
    constexpr StringRef schemas[] = {"arith.xori", "arith.muli", "arith.addi",
                                     "arith.ori", "arith.subi"};
    schema = schemas[ordinal % 5];
    break;
  }
  case F::BitwiseAndShift: {
    constexpr StringRef schemas[] = {"arith.xori", "arith.andi", "arith.shrui",
                                     "arith.ori"};
    schema = schemas[ordinal % 4];
    break;
  }
  case F::DivisionAndSquareRoot:
    schema =
        floating() ? (ordinal % 2 ? "math.sqrt" : "arith.divf") : "arith.divui";
    break;
  case F::Transcendental: {
    constexpr StringRef schemas[] = {"math.exp", "math.log", "math.sin",
                                     "math.cos", "math.sqrt"};
    schema = schemas[ordinal % 5];
    break;
  }
  case F::CompareAndSelect:
    // Normal optimization recognizes minimum even when the source uses select.
    schema = floating() ? "arith.select" : "arith.minsi";
    break;
  }
  return *dataflow::findOperationSchema(schema);
}

} // namespace loom::synthetic::detail
