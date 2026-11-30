#include "ScriptedPolicyArchitecture.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/SHA256.h"

#include <caffe2/serialize/inline_container.h>
#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/serialization/import_read.h>

#include <algorithm>
#include <numeric>
#include <vector>

namespace loom::learned {
namespace {

using caffe2::serialize::PyTorchStreamReader;

enum class AttributeTag : std::uint8_t {
  None = 0,
  Bool = 1,
  Int = 2,
  Float = 3,
  String = 4,
  Tuple = 5,
  List = 6,
  Dict = 7,
  Module = 8,
  Parameter = 9,
  Tensor = 10,
};

using Bytes = std::vector<std::uint8_t>;

void appendU64(Bytes &bytes, std::uint64_t number) {
  const auto start = bytes.size();
  bytes.resize(start + sizeof(number));
  llvm::support::endian::write64be(bytes.data() + start, number);
}

void appendString(Bytes &bytes, std::string_view string) {
  appendU64(bytes, string.size());
  bytes.insert(bytes.end(), string.begin(), string.end());
}

void appendTag(Bytes &bytes, AttributeTag tag) {
  bytes.push_back(static_cast<std::uint8_t>(tag));
}

void hashLength(llvm::SHA256 &hash, std::uint64_t length) {
  std::array<std::uint8_t, sizeof(length)> bytes;
  llvm::support::endian::write64be(bytes.data(), length);
  hash.update(bytes);
}

void hashCodeRecords(llvm::SHA256 &hash, PyTorchStreamReader &reader) {
  auto records = reader.getAllRecords();
  records.erase(std::remove_if(records.begin(), records.end(),
                               [](llvm::StringRef path) {
                                 return !path.starts_with("code/") ||
                                        path.ends_with(".debug_pkl");
                               }),
                records.end());
  std::sort(records.begin(), records.end());
  std::uint64_t framedSize = 0;
  for (const auto &path : records)
    framedSize += sizeof(std::uint64_t) + reader.getRecordSize(path);
  hashLength(hash, framedSize);
  for (const auto &path : records) {
    const auto [data, size] = reader.getRecord(path);
    hashLength(hash, size);
    hash.update(
        llvm::ArrayRef(static_cast<const std::uint8_t *>(data.get()), size));
  }
}

ScriptedPolicyDigest hashTensorBytes(const at::Tensor &tensor) {
  const auto value = tensor.resolve_conj().resolve_neg();
  if (value.numel() == 0)
    return llvm::SHA256().final();
  const llvm::ArrayRef<std::uint8_t> bytes(
      static_cast<const std::uint8_t *>(value.const_data_ptr()),
      value.nbytes());
  if constexpr (llvm::endianness::native == llvm::endianness::little)
    return llvm::SHA256::hash(bytes);

  // Complex elements are two successive scalar components.
  const auto componentSize =
      value.is_complex() ? value.element_size() / 2 : value.element_size();
  if (componentSize == 1)
    return llvm::SHA256::hash(bytes);
  Bytes littleEndian(bytes.begin(), bytes.end());
  for (std::size_t offset = 0; offset < littleEndian.size();
       offset += componentSize) {
    auto component = littleEndian.begin() + offset;
    std::reverse(component, component + componentSize);
  }
  return llvm::SHA256::hash(littleEndian);
}

class AttributeEncoder {
public:
  void module(Bytes &bytes, const c10::IValue &value);
  void tensor(Bytes &bytes, const at::Tensor &tensor, bool parameter);
  ScriptedPolicyError error() const { return error_; }

private:
  void attribute(Bytes &bytes, const c10::IValue &value);
  void container(Bytes &bytes, const c10::IValue &value);

  llvm::SmallPtrSet<const void *, 16> active_;
  ScriptedPolicyError error_ = ScriptedPolicyError::None;
};

void AttributeEncoder::tensor(Bytes &bytes, const at::Tensor &tensor,
                              bool parameter) {
  if (!tensor.defined() || tensor.layout() != c10::kStrided ||
      tensor.is_nested() || !tensor.is_contiguous() ||
      !tensor.is_non_overlapping_and_dense()) {
    error_ = ScriptedPolicyError::InvalidTensorLayout;
    return;
  }
  appendString(bytes, c10::toString(tensor.scalar_type()));
  appendU64(bytes, tensor.dim());
  for (const auto size : tensor.sizes())
    appendU64(bytes, size);
  if (!parameter) {
    const auto hash = hashTensorBytes(tensor);
    bytes.insert(bytes.end(), hash.begin(), hash.end());
  }
}

void AttributeEncoder::module(Bytes &bytes, const c10::IValue &value) {
  const auto object = value.toObject();
  const auto type = object->type();
  std::vector<std::size_t> slots(type->numAttributes());
  std::iota(slots.begin(), slots.end(), std::size_t{0});
  std::sort(slots.begin(), slots.end(), [&](auto lhs, auto rhs) {
    return type->getAttributeName(lhs) < type->getAttributeName(rhs);
  });
  appendU64(bytes, slots.size());
  for (const auto slot : slots) {
    if (error_ != ScriptedPolicyError::None)
      return;
    appendString(bytes, type->getAttributeName(slot));
    const auto &member = object->getSlot(slot);
    if (member.isTensor() && type->is_parameter(slot)) {
      appendTag(bytes, AttributeTag::Parameter);
      tensor(bytes, member.toTensor(), /*parameter=*/true);
    } else {
      attribute(bytes, member);
    }
  }
}

void AttributeEncoder::container(Bytes &bytes, const c10::IValue &value) {
  const auto *identity = value.internalToPointer();
  if (!active_.insert(identity).second) {
    error_ = ScriptedPolicyError::InvalidArchitectureValue;
    return;
  }
  const auto pop = llvm::scope_exit([&] { active_.erase(identity); });
  if (value.isModule()) {
    appendTag(bytes, AttributeTag::Module);
    module(bytes, value);
  } else if (value.isTuple()) {
    appendTag(bytes, AttributeTag::Tuple);
    const auto &elements = value.toTupleRef().elements();
    appendU64(bytes, elements.size());
    for (const auto &element : elements)
      attribute(bytes, element);
  } else if (value.isList()) {
    appendTag(bytes, AttributeTag::List);
    const auto elements = value.toListRef();
    appendU64(bytes, elements.size());
    for (const auto &element : elements)
      attribute(bytes, element);
  } else {
    appendTag(bytes, AttributeTag::Dict);
    const auto entries = value.toGenericDict();
    std::vector<std::pair<Bytes, c10::IValue>> sorted;
    sorted.reserve(entries.size());
    for (const auto &entry : entries) {
      Bytes key;
      attribute(key, entry.key());
      if (error_ != ScriptedPolicyError::None)
        return;
      sorted.emplace_back(std::move(key), entry.value());
    }
    std::sort(
        sorted.begin(), sorted.end(),
        [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
    appendU64(bytes, sorted.size());
    for (const auto &[key, member] : sorted) {
      bytes.insert(bytes.end(), key.begin(), key.end());
      attribute(bytes, member);
    }
  }
}

void AttributeEncoder::attribute(Bytes &bytes, const c10::IValue &value) {
  if (error_ != ScriptedPolicyError::None)
    return;
  if (value.isNone()) {
    appendTag(bytes, AttributeTag::None);
  } else if (value.isBool()) {
    appendTag(bytes, AttributeTag::Bool);
    appendU64(bytes, value.toBool());
  } else if (value.isInt()) {
    appendTag(bytes, AttributeTag::Int);
    appendU64(bytes, value.toInt());
  } else if (value.isDouble()) {
    appendTag(bytes, AttributeTag::Float);
    appendU64(bytes, llvm::bit_cast<std::uint64_t>(value.toDouble()));
  } else if (value.isString()) {
    appendTag(bytes, AttributeTag::String);
    appendString(bytes, value.toStringView());
  } else if (value.isTensor()) {
    appendTag(bytes, AttributeTag::Tensor);
    tensor(bytes, value.toTensor(), /*parameter=*/false);
  } else if (value.isModule() || value.isTuple() || value.isList() ||
             value.isGenericDict()) {
    container(bytes, value);
  } else {
    error_ = ScriptedPolicyError::InvalidArchitectureValue;
  }
}

} // namespace

ScriptedPolicyDigestResult
digestArchitecture(PyTorchStreamReader &reader,
                   const torch::jit::Module &module) {
  AttributeEncoder encoder;
  Bytes attributes;
  encoder.module(attributes, module._ivalue());
  if (encoder.error() != ScriptedPolicyError::None)
    return {encoder.error()};

  const auto constants = torch::jit::readArchiveAndTensors(
      "constants", "", "", std::nullopt, std::nullopt, c10::Device(c10::kCPU),
      reader);
  Bytes tensors;
  for (const auto &value : constants.toTupleRef().elements()) {
    if (!value.isTensor())
      return {ScriptedPolicyError::InvalidArchitectureValue};
    encoder.tensor(tensors, value.toTensor(), /*parameter=*/false);
    if (encoder.error() != ScriptedPolicyError::None)
      return {encoder.error()};
  }

  llvm::SHA256 hash;
  hashCodeRecords(hash, reader);
  hashLength(hash, attributes.size());
  hash.update(attributes);
  hashLength(hash, tensors.size());
  hash.update(tensors);
  return {ScriptedPolicyError::None, hash.final()};
}

} // namespace loom::learned
