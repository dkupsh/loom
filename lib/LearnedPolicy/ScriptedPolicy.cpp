#include "LearnedPolicy/ScriptedPolicy.h"

#include "CategoricalFactor.h"
#include "PnR/CorrectionObservationData.h"
#include "ScriptedPolicyArchitecture.h"
#include "ScriptedPolicyMemory.h"

#include <ATen/CPUGeneratorImpl.h>
#include <torch/script.h>

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <string>
#include <utility>

namespace loom::learned {

class ScriptedPolicy {
public:
  ScriptedPolicy(torch::jit::Module module, ScriptedPolicyMemory memory)
      : module(std::move(module)), memory(memory) {}

  const torch::jit::Module module;
  const ScriptedPolicyMemory memory;
};

class CorrectionSamplingStream {
public:
  explicit CorrectionSamplingStream(std::uint64_t seed)
      : generator(at::detail::createCPUGenerator(seed)) {}

  at::Generator generator;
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

using TensorDict = c10::Dict<std::string, at::Tensor>;

// The scripted methods only read these CPU inputs, which outlive each call.
template <typename T>
at::Tensor inputTensor(const T *data, at::IntArrayRef shape) {
  const auto options =
      at::TensorOptions().device(cpu).dtype(c10::CppTypeToScalarType<T>::value);
  return data ? at::from_blob(const_cast<T *>(data), shape, options)
              : at::empty(shape, options);
}

template <typename Range> at::Tensor inputTensor(const Range &range) {
  return inputTensor(range.data(), {static_cast<std::int64_t>(range.size())});
}

TensorDict observationInput(const pnr::CorrectionObservation &obs) {
  TensorDict input;
  const auto &node = obs.nodes;
  input.insert("node.Kind", inputTensor(node.kind));
  input.insert("node.Operation", inputTensor(node.operation));
  input.insert("node.CoveredOperations", inputTensor(node.coveredOperations));
  input.insert("node.BitWidth", inputTensor(node.bitWidth));
  input.insert("node.ContextCapacity", inputTensor(node.contextCapacity));
  input.insert("node.ContextOccupied", inputTensor(node.contextOccupied));
  input.insert("node.Overuse", inputTensor(node.overuse));
  input.insert("node.RoutePressure", inputTensor(node.routePressure));
  input.insert("node.RouteHeadroom", inputTensor(node.routeHeadroom));
  input.insert("node.DomainSize", inputTensor(node.domainSize));
  input.insert("node.Movable", inputTensor(node.movable));
  input.insert("node.ResidentDemand", inputTensor(node.residentDemand));
  input.insert("node.Bound", inputTensor(node.bound));
  input.insert("node.FanIn", inputTensor(node.fanIn));
  input.insert("node.FanOut", inputTensor(node.fanOut));
  input.insert("node.Sinks", inputTensor(node.sinks));
  input.insert("node.UnroutedSinks", inputTensor(node.unroutedSinks));
  input.insert("node.TagState", inputTensor(node.tagState));
  input.insert("arc.source", inputTensor(obs.arcs.source));
  input.insert("arc.target", inputTensor(obs.arcs.target));
  input.insert("arc.kind", inputTensor(obs.arcs.kind));
  input.insert("arc.attribute", inputTensor(obs.arcs.attribute));
  input.insert("global", inputTensor(obs.global));
  return input;
}

TensorDict candidateInput(const pnr::CorrectionCandidateSet &set) {
  const auto count = static_cast<std::int64_t>(set.occurrence.size());
  const auto width = std::tuple_size_v<decltype(set.features)::value_type>;
  static_assert(sizeof(decltype(set.features)::value_type) ==
                width * sizeof(float));
  TensorDict input;
  input.insert("occurrence", inputTensor(set.occurrence));
  input.insert("context", inputTensor(set.context));
  input.insert(
      "features",
      inputTensor(set.features.empty() ? nullptr : set.features.front().data(),
                  {count, width}));
  input.insert("context_state", inputTensor(set.contextState));
  input.insert("supported", inputTensor(set.supported.get(), {count}));
  return input;
}

at::Tensor factorLogits(const c10::IValue &result, std::int64_t count) {
  if (!result.isTensor())
    return {};
  const auto logits = result.toTensor();
  if (!logits.defined() || !logits.device().is_cpu() ||
      logits.layout() != at::kStrided || logits.scalar_type() != at::kFloat ||
      logits.dim() != 1 || logits.size(0) != count || count <= 0 ||
      count > std::numeric_limits<std::int32_t>::max())
    return {};
  return logits.contiguous();
}

at::Tensor anchorLogits(const ScriptedPolicy &policy, const TensorDict &input,
                        std::int64_t anchors) {
  return factorLogits(policy.module.get_method("anchor_logits")({input}),
                      anchors);
}

at::Tensor valueLogits(const ScriptedPolicy &policy, const TensorDict &input,
                       std::int32_t anchor,
                       const pnr::CorrectionCandidateSet &candidates) {
  return factorLogits(policy.module.get_method("value_logits")(
                          {input, static_cast<std::int64_t>(anchor),
                           candidateInput(candidates)}),
                      candidates.occurrence.size());
}

struct FactorSample final {
  CorrectionScoringError error;
  std::int32_t ordinal = 0;
};

FactorSample sampleFactor(const at::Tensor &logits,
                          CorrectionSamplingStream &sampling,
                          const bool *supported = nullptr) {
  using Error = CorrectionScoringError;
  if (!logits.defined())
    return {Error::InvalidScoreTensor};

  const auto *scores = static_cast<const float *>(logits.const_data_ptr());
  std::lock_guard<std::mutex> lock(sampling.generator.mutex());
  auto *generator = sampling.generator.get<at::CPUGeneratorImpl>();
  const auto ordinal = detail::sampleCategoricalFactor(
      scores, static_cast<std::int32_t>(logits.size(0)), supported,
      [&] { return generator->random64(); });
  if (!ordinal)
    return {Error::InvalidLogit};
  return {Error::None, *ordinal};
}

} // namespace

std::optional<CorrectionInferenceMemory>
boundCorrectionInference(const ScriptedPolicy &policy,
                         CorrectionInferenceShape shape) noexcept {
  return policy.memory.bound(shape);
}

std::optional<std::uint64_t> correctionSamplingSeed() noexcept {
  try {
    return at::detail::createCPUGenerator().seed();
  } catch (...) {
    return std::nullopt;
  }
}

std::shared_ptr<CorrectionSamplingStream>
createCorrectionSamplingStream(std::uint64_t seed) noexcept {
  try {
    return std::make_shared<CorrectionSamplingStream>(seed);
  } catch (...) {
    return {};
  }
}

CorrectionScoringResult sampleCorrectionAction(
    const ScriptedPolicy &policy, CorrectionSamplingStream &sampling,
    const pnr::CorrectionObservation &observation, std::int32_t anchors,
    CorrectionCandidateProjection project) noexcept {
  using Error = CorrectionScoringError;
  try {
    c10::InferenceMode inference;
    const auto input = observationInput(observation);
    const auto anchor =
        sampleFactor(anchorLogits(policy, input, anchors), sampling);
    if (anchor.error != Error::None)
      return {anchor.error};
    const auto set = project(observation, anchor.ordinal);
    const auto value =
        sampleFactor(valueLogits(policy, input, anchor.ordinal, set), sampling,
                     set.supported.get());
    if (value.error != Error::None)
      return {value.error};
    return {Error::None, anchor.ordinal, value.ordinal};
  } catch (const c10::Error &) {
    return {Error::TorchFailure};
  } catch (...) {
    return {Error::InternalError};
  }
}

llvm::Expected<CorrectionPolicyLogits>
scoreCorrectionPolicy(const ScriptedPolicy &policy,
                      const pnr::CorrectionObservation &observation,
                      std::int32_t anchor, std::int64_t anchors,
                      const pnr::CorrectionCandidateSet &candidates) {
  try {
    c10::InferenceMode inference;
    const auto input = observationInput(observation);
    const auto anchorScores = anchorLogits(policy, input, anchors);
    if (!anchorScores.defined())
      return llvm::createStringError(
          "correction policy returned invalid anchor logits");
    const auto valueScores = valueLogits(policy, input, anchor, candidates);
    if (!valueScores.defined())
      return llvm::createStringError(
          "correction policy returned invalid value logits");
    const auto *anchorData =
        static_cast<const float *>(anchorScores.const_data_ptr());
    const auto *valueData =
        static_cast<const float *>(valueScores.const_data_ptr());
    return CorrectionPolicyLogits{
        std::vector<float>(anchorData, anchorData + anchorScores.numel()),
        std::vector<float>(valueData, valueData + valueScores.numel())};
  } catch (const c10::Error &error) {
    return llvm::createStringError("correction policy scoring failed: %s",
                                   error.what_without_backtrace());
  }
}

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
      return {ScriptedPolicyError::LoadRecordsMismatch, {}};

    auto module = torch::jit::load(view, cpu, /*load_debug_files=*/false);
    const auto interface = checkInterface(module);
    if (interface != ScriptedPolicyError::None)
      return {interface, {}};

    std::uint64_t moduleTensorBytes = 0;
    const auto architecture =
        digestArchitecture(reader, module, hashes, &moduleTensorBytes);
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
    auto memory = measureScriptedPolicyMemory(module, reader, archive.size(),
                                              moduleTensorBytes);
    return {ScriptedPolicyError::None,
            std::make_shared<const ScriptedPolicy>(std::move(module), memory)};
  } catch (const c10::Error &) {
    return {ScriptedPolicyError::TorchFailure, {}};
  } catch (...) {
    return {ScriptedPolicyError::InternalError, {}};
  }
}

} // namespace loom::learned
