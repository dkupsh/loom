#include "LearnedPolicy/ScriptedPolicy.h"
#include "ScriptedPolicyArchitecture.h"

#include <torch/script.h>

#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>

namespace loom::learned {

class ScriptedPolicy {
public:
  explicit ScriptedPolicy(torch::jit::Module module)
      : module(std::move(module)) {}

  const torch::jit::Module module;
};

namespace {

const c10::Device cpu(c10::kCPU);

class ArchiveView final : public caffe2::serialize::ReadAdapterInterface {
public:
  explicit ArchiveView(std::string_view bytes) : bytes_(bytes) {}

  std::size_t size() const override { return bytes_.size(); }

  std::size_t read(std::uint64_t position, void *buffer, std::size_t length,
                   const char *what) const override {
    TORCH_CHECK(position <= bytes_.size() && length <= bytes_.size() - position,
                "Truncated TorchScript archive while reading ", what);
    if (length != 0)
      std::memcpy(buffer, bytes_.data() + position, length);
    return length;
  }

private:
  std::string_view bytes_;
};

bool hasSignature(
    const torch::jit::Module &module, const char *name,
    std::initializer_list<std::pair<const char *, c10::TypePtr>> arguments) {
  auto method = module.find_method(name);
  if (!method)
    return false;
  const auto &schema = method->function().getSchema();
  if (schema.is_vararg() || schema.is_varret() ||
      schema.arguments().size() != arguments.size() + 1 ||
      schema.returns().size() != 1 ||
      *schema.returns().front().type() != *c10::TensorType::get())
    return false;
  auto actual = schema.arguments().begin() + 1;
  for (const auto &[argumentName, type] : arguments) {
    if (actual->name() != argumentName || *actual->type() != *type ||
        actual->kwarg_only() || actual->default_value())
      return false;
    ++actual;
  }
  return true;
}

ScriptedPolicyError checkInterface(const torch::jit::Module &module) {
  const auto dictionary =
      c10::DictType::create(c10::StringType::get(), c10::TensorType::get());
  if (!hasSignature(module, "anchor_logits", {{"input", dictionary}}) ||
      !hasSignature(module, "value_logits",
                    {{"input", dictionary},
                     {"anchor", c10::IntType::get()},
                     {"candidates", dictionary}}))
    return ScriptedPolicyError::InterfaceMismatch;
  return ScriptedPolicyError::None;
}

bool matchesContract(caffe2::serialize::PyTorchStreamReader &reader,
                     std::string_view expected) {
  if (!reader.hasRecord(policyContractRecord) ||
      reader.getRecordSize(policyContractRecord) != expected.size())
    return false;
  const auto [data, size] = reader.getRecord(policyContractRecord);
  return std::string_view(static_cast<const char *>(data.get()), size) ==
         expected;
}

} // namespace

ScriptedPolicyDigestResult
scriptedPolicyReferenceDigests(std::string_view archive) noexcept {
  try {
    if (const auto error = checkPolicyZip(archive);
        error != ScriptedPolicyError::None)
      return {error};
    const auto view = std::make_shared<ArchiveView>(archive);
    caffe2::serialize::PyTorchStreamReader reader(view);
    const auto hashes = hashPolicyArchive(reader);
    const auto module = torch::jit::load(view, cpu, /*load_debug_files=*/false);
    return digestArchitecture(reader, module, hashes);
  } catch (const c10::Error &) {
    return {ScriptedPolicyError::TorchFailure};
  } catch (...) {
    return {ScriptedPolicyError::InternalError};
  }
}

ScriptedPolicyAdoption
adoptScriptedPolicy(std::string_view archive, std::string_view expectedContract,
                    const ScriptedPolicyDigests &expected) noexcept {
  try {
    if (const auto error = checkPolicyZip(archive);
        error != ScriptedPolicyError::None)
      return {error, {}};
    const auto view = std::make_shared<ArchiveView>(archive);
    caffe2::serialize::PyTorchStreamReader reader(view);
    if (!matchesContract(reader, expectedContract))
      return {ScriptedPolicyError::ContractMismatch, {}};
    const auto hashes = hashPolicyArchive(reader);
    if (hashes.loadRecords != expected.loadRecords)
      return {ScriptedPolicyError::ArchitectureMismatch, {}};

    auto module = torch::jit::load(view, cpu, /*load_debug_files=*/false);
    const auto interface = checkInterface(module);
    if (interface != ScriptedPolicyError::None)
      return {interface, {}};

    const auto architecture = digestArchitecture(reader, module, hashes);
    if (architecture.error != ScriptedPolicyError::None)
      return {architecture.error, {}};
    if (architecture.digests.architecture != expected.architecture)
      return {ScriptedPolicyError::ArchitectureMismatch, {}};

    // Only the pinned architecture supplies the method used to derive scale.
    c10::InferenceMode inference;
    const auto scale = module.attr("core")
                           .toModule()
                           .get_method("score_scale")({})
                           .toTensor()
                           .item<double>();
    if (!(scale >= 1.0 && scale <= 8.0))
      return {ScriptedPolicyError::InvalidLogitScale, {}};
    for (const auto &parameter : module.parameters())
      if (!at::isfinite(parameter).all().item<bool>())
        return {ScriptedPolicyError::NonfiniteParameter, {}};
    return {ScriptedPolicyError::None,
            std::make_shared<const ScriptedPolicy>(std::move(module))};
  } catch (const c10::Error &) {
    return {ScriptedPolicyError::TorchFailure, {}};
  } catch (...) {
    return {ScriptedPolicyError::InternalError, {}};
  }
}

} // namespace loom::learned
