#include "LearnedPolicy/ScriptedPolicy.h"

#include <torch/script.h>

#include <exception>
#include <initializer_list>
#include <sstream>
#include <string>
#include <utility>

namespace loom::learned {
namespace {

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

} // namespace

ScriptedPolicyError
checkScriptedPolicyInterface(std::string_view archive,
                             std::string_view expectedContract) noexcept {
  try {
    std::istringstream stream{std::string(archive)};
    torch::jit::ExtraFilesMap extraFiles{{"loom_contract", ""}};
    auto module = torch::jit::load(stream, c10::Device(c10::kCPU), extraFiles);
    if (extraFiles.at("loom_contract") != expectedContract)
      return ScriptedPolicyError::ContractMismatch;
    auto dictionary =
        c10::DictType::create(c10::StringType::get(), c10::TensorType::get());
    if (!hasSignature(module, "anchor_logits", {{"input", dictionary}}) ||
        !hasSignature(module, "value_logits",
                      {{"input", dictionary},
                       {"anchor", c10::IntType::get()},
                       {"candidates", dictionary}}))
      return ScriptedPolicyError::InterfaceMismatch;
    return ScriptedPolicyError::None;
  } catch (const c10::Error &) {
    return ScriptedPolicyError::TorchFailure;
  } catch (const std::exception &) {
    return ScriptedPolicyError::InternalError;
  } catch (...) {
    return ScriptedPolicyError::InternalError;
  }
}

} // namespace loom::learned
