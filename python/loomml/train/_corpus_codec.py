"""Canonical JSON for correction corpus files and their native references."""

import hashlib
import json

from loomml._core import correction as core


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def canonical_bytes(value):
    return canonical_json(value).encode("utf-8")


def decode_json(data):
    value = json.loads(data)
    if canonical_bytes(value) != data:
        raise ValueError("correction corpus file is not canonical JSON")
    return value


def hex_digest(value):
    raw = bytes.fromhex(value)
    if len(raw) != 32 or raw.hex() != value:
        raise ValueError("expected a canonical SHA-256 digest")
    return raw


def read_digest_file(directory, digest):
    expected = hex_digest(digest)
    data = (directory / digest).read_bytes()
    if hashlib.sha256(data).digest() != expected:
        raise ValueError(f"correction corpus file does not match digest {digest}")
    return data


def reference(ref):
    return {
        "schema_identity": ref.schema_identity,
        "schema_version": list(ref.schema_version),
        "artifact": ref.artifact.hex(),
    }


def decode_reference(row):
    return core.ArtifactRootReference(
        row["schema_identity"], tuple(row["schema_version"]), hex_digest(row["artifact"]),
    )


_PROBLEM_REFERENCES = (
    "dataflow", "tech_mapping", "fabric", "constraints", "physical_timing_profile",
)


def problem(ref):
    return {
        **{name: reference(getattr(ref, name)) for name in _PROBLEM_REFERENCES},
        "physical_timing_digest": ref.physical_timing_digest.hex(),
    }


def decode_problem(row):
    return core.ProblemRef(
        *(decode_reference(row[name]) for name in _PROBLEM_REFERENCES),
        hex_digest(row["physical_timing_digest"]),
    )


def config(value):
    return {"descriptor": value.descriptor.hex(), "digest": value.digest.hex(),
            "canonical_bytes": value.canonical_bytes.hex()}


def decode_config(row):
    return core.ConfigBytes(bytes.fromhex(row["descriptor"]),
                            bytes.fromhex(row["canonical_bytes"]),
                            hex_digest(row["digest"]))


# Source order is the curriculum's source table order.
SOURCE_NAMES = {
    core.RecipeKind.EMPTY: "Empty",
    core.RecipeKind.RESTART_START: "RestartStart",
    core.RecipeKind.ANNEALING_FAILURE: "AnnealingFailure",
    core.RecipeKind.ASSIGNMENT: "Assignment",
}
_SOURCE_KINDS = {name: kind for kind, name in SOURCE_NAMES.items()}


def binding(value):
    row = {"entity": value.entity, "occurrence": value.occurrence.hex()}
    if value.context is not None:
        row["context"] = value.context.hex()
    return row


def _decode_binding(row):
    occurrence = bytes.fromhex(row["occurrence"])
    if "context" in row:
        return core.AssignmentBinding.compute(row["entity"], occurrence,
                                              bytes.fromhex(row["context"]))
    return core.AssignmentBinding.memory(row["entity"], occurrence)


def recipe(value):
    row = {"kind": SOURCE_NAMES[value.kind], "restart_ordinal": value.restart_ordinal}
    if value.kind is core.RecipeKind.ASSIGNMENT:
        row["assignment"] = [binding(entry) for entry in value.bindings]
    return row


def _decode_recipe(row):
    ordinal = row["restart_ordinal"]
    match _SOURCE_KINDS[row["kind"]]:
        case core.RecipeKind.EMPTY:
            return core.RootRecipe.empty(ordinal)
        case core.RecipeKind.RESTART_START:
            return core.RootRecipe.restart_start(ordinal)
        case core.RecipeKind.ANNEALING_FAILURE:
            return core.RootRecipe.annealing_failure(ordinal)
        case core.RecipeKind.ASSIGNMENT:
            return core.RootRecipe.assignment([_decode_binding(x) for x in row["assignment"]],
                                              ordinal)


_FEASIBILITY = {
    core.FeasibilityLabel.WITNESS_KNOWN: "WitnessKnown",
    core.FeasibilityLabel.UNKNOWN: "Unknown",
}
_FEASIBILITY_LABELS = {name: label for label, name in _FEASIBILITY.items()}


def feasibility(label):
    return _FEASIBILITY[label]


def encode_root(record):
    replay = record.replay
    return canonical_bytes({
        "problem": problem(record.problem),
        "recipe": recipe(record.recipe),
        "replay": {
            "spatial_config_descriptor": replay.spatial_config_descriptor,
            "spatial_config_digest": replay.spatial_config_digest.hex(),
            "freeze_descriptor": replay.freeze_descriptor,
            "objective_registry": replay.objective_registry,
            "objective_registry_version": list(replay.objective_registry_version),
            "physical_timing_profile": reference(replay.physical_timing_profile),
            "physical_timing_digest": replay.physical_timing_digest.hex(),
            "correction_descriptor": replay.correction_descriptor,
        },
        "objective": record.objective_codes,
        "quality_anchor": record.quality_anchor,
        "feasibility": feasibility(record.feasibility),
    })


def decode_root(data):
    row = decode_json(data)
    replay = row["replay"]
    result = core.RootRecord(
        decode_problem(row["problem"]), _decode_recipe(row["recipe"]),
        core.RootReplay(
            replay["spatial_config_descriptor"], hex_digest(replay["spatial_config_digest"]),
            replay["freeze_descriptor"], replay["objective_registry"],
            tuple(replay["objective_registry_version"]),
            decode_reference(replay["physical_timing_profile"]),
            hex_digest(replay["physical_timing_digest"]), replay["correction_descriptor"],
        ),
        row["objective"], [tuple(level) for level in row["quality_anchor"]],
        _FEASIBILITY_LABELS[row["feasibility"]],
    )
    if encode_root(result) != data:
        raise ValueError("root file does not match the correction root schema")
    return result
