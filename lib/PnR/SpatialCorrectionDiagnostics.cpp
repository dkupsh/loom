#include "SpatialCorrectionInternal.h"

#include "Common/MappingDebugLog.h"

namespace loom::pnr::detail {

llvm::StringRef spelling(SpatialCorrectionResolution resolution) {
  switch (resolution) {
  case SpatialCorrectionResolution::Move:
    return "move";
  case SpatialCorrectionResolution::Exchange:
    return "exchange";
  case SpatialCorrectionResolution::Displace:
    return "displace";
  case SpatialCorrectionResolution::Refusal:
    return "refusal";
  }
  llvm_unreachable("unknown correction resolution");
}

llvm::StringRef spelling(SpatialCorrectionProbeOutcome outcome) {
  switch (outcome) {
  case SpatialCorrectionProbeOutcome::NotProbed:
    return "not_probed";
  case SpatialCorrectionProbeOutcome::Committed:
    return "committed";
  case SpatialCorrectionProbeOutcome::IntrinsicInvalid:
    return "intrinsic_invalid";
  case SpatialCorrectionProbeOutcome::WorkLimit:
    return "work_limit";
  case SpatialCorrectionProbeOutcome::Interrupted:
    return "interrupted";
  case SpatialCorrectionProbeOutcome::Internal:
    return "internal";
  }
  llvm_unreachable("unknown correction probe outcome");
}

void emitSpatialCorrectionStep(
    std::uint32_t restart, std::uint64_t step, SpatialCorrectionAction action,
    SpatialCorrectionAnchor anchor,
    std::optional<SpatialCorrectionResolution> resolution,
    SpatialCorrectionProbeOutcome outcome,
    dse::ObjectiveSignedDifference energyDifference) {
  mapping_debug::emit(
      mapping_debug::Level::Detail, mapping_debug::Stage::SpatialPnr,
      mapping_debug::Event::ActionOutcome, [&](llvm::json::Object &fields) {
        fields["operation"] = "correction_step";
        fields["restart_ordinal"] = restart;
        fields["step_ordinal"] = step;
        fields["anchor_ordinal"] = action.anchor;
        fields["anchor_kind"] = anchor.kind == SpatialRealizationKind::Compute
                                    ? "compute"
                                    : "memory";
        fields["realization_ordinal"] = anchor.realization;
        fields["value_ordinal"] = action.value;
        fields["resolution"] = resolution
                                   ? llvm::json::Value(spelling(*resolution))
                                   : llvm::json::Value(nullptr);
        fields["probe_outcome"] = spelling(outcome);
        fields["energy_difference_sign"] =
            static_cast<int>(energyDifference.sign);
        fields["energy_difference_high"] = energyDifference.magnitude.high;
        fields["energy_difference_low"] = energyDifference.magnitude.low;
      });
}

} // namespace loom::pnr::detail
