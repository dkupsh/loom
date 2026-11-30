#include "LearnedPolicy/CorrectionPolicyContract.h"
#include "PnR/PnrIndex.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string_view.h>

#include <string>

namespace nb = nanobind;

namespace loomml {
void bindCorrection(nb::module_ &core);
void bindCorpus(nb::module_ &core);
} // namespace loomml

NB_MODULE(_core, module) {
  using loom::learned::ScriptedPolicyError;
  nb::enum_<ScriptedPolicyError>(module, "ScriptedPolicyError")
      .value("NONE", ScriptedPolicyError::None)
      .value("TORCH_FAILURE", ScriptedPolicyError::TorchFailure)
      .value("CONTRACT_MISMATCH", ScriptedPolicyError::ContractMismatch)
      .value("INTERFACE_MISMATCH", ScriptedPolicyError::InterfaceMismatch)
      .value("INTERNAL_ERROR", ScriptedPolicyError::InternalError)
      .value("LOAD_RECORDS_MISMATCH", ScriptedPolicyError::LoadRecordsMismatch)
      .value("ARCHITECTURE_MISMATCH", ScriptedPolicyError::ArchitectureMismatch)
      .value("INVALID_TENSOR_LAYOUT", ScriptedPolicyError::InvalidTensorLayout)
      .value("INVALID_ARCHITECTURE_VALUE",
             ScriptedPolicyError::InvalidArchitectureValue)
      .value("NONFINITE_PARAMETER", ScriptedPolicyError::NonfiniteParameter)
      .value("INVALID_LOGIT_SCALE", ScriptedPolicyError::InvalidLogitScale)
      .value("PAYLOAD_TOO_LARGE", ScriptedPolicyError::PayloadTooLarge);
  module.def("check_scripted_policy_interface",
             [](nb::bytes archive, std::string_view contract) {
               return loom::learned::checkCorrectionPolicyInterface(
                   {archive.c_str(), archive.size()}, contract);
             });
  auto capacityError = nb::steal<nb::object>(PyErr_NewException(
      "loomml._core.PnrIndexCapacityError", nullptr, nullptr));
  if (!capacityError.is_valid())
    throw nb::python_error();
  module.attr("PnrIndexCapacityError") = capacityError;
  module.def("checked_pnr_index", [capacityError](std::uint64_t index) {
    auto value = loom::pnr::checkedPnrIndex(
        {"Python", "PnR", "index", loom::pnr::PnrCapacityMeasure::Index},
        index);
    if (!value) {
      const std::string message = llvm::toString(value.takeError());
      PyErr_SetString(capacityError.ptr(), message.c_str());
      throw nb::python_error();
    }
    return *value;
  });
  loomml::bindCorrection(module);
  loomml::bindCorpus(module);
  module.attr("correction").attr("BlobStore") = module.attr("BlobStore");
}
