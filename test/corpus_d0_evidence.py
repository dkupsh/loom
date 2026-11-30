"""Decode the corpus gate's pre-Mapping CLI evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from corpus_native_allocator_evidence import (
    NativeAllocatorRuntimeEvidence,
    parse_native_allocator_runtime,
    read_native_evidence_json,
)

PRE_MAPPING_COUNT_FIELDS = (
    "actors",
    "central_generate_input_artifacts",
    "central_generate_invocations",
    "central_generate_lineage_edges",
    "central_generate_output_artifacts",
    "central_plan_executions",
    "graphs",
)
_INCOMPLETE_COUNT = "central_incomplete_generate_invocations"
_CURRENT_FIELDS = {
    *PRE_MAPPING_COUNT_FIELDS, _INCOMPLETE_COUNT,
    "schema", "status", "search_complete", "planning",
}
_IDENTITY = re.compile(r"[0-9a-f]{64}\Z")
# Common's family length, family, and schema major/minor frame.
_DATAFLOW_ROOT = re.compile(
    "000000176c6f6f6d2e63616e6f6e6963616c5f64617461666c6f770000000300000000"
    r"[0-9a-f]{64}\Z"
)


@dataclass(frozen=True)
class D0Evidence:
    counts: dict[str, int]
    selected_root: str | None
    native_allocator_runtime: NativeAllocatorRuntimeEvidence | None = None


def _natural(value: object) -> bool:
    return type(value) is int and 0 <= value < 2**64


def _selected_evidence(
    planning: object, actor_count: int,
) -> tuple[str, NativeAllocatorRuntimeEvidence | None]:
    if (
        not isinstance(planning, dict)
        or planning.get("schema") != "loom.pre_mapping.evidence.2"
        or planning.get("status") != "completed_selection"
    ):
        raise ValueError("invalid pre-Mapping planning schema or status")
    completeness = planning.get("completeness")
    if (
        not isinstance(completeness, dict)
        or completeness.get("selection_complete") is not True
        or completeness.get("evidence_complete") is not True
    ):
        raise ValueError("pre-Mapping planning lacks complete selection evidence")
    selected = planning.get("selected_candidates")
    inventory = planning.get("candidate_inventory")
    if not isinstance(selected, list) or len(selected) != 1 or not isinstance(inventory, list):
        raise ValueError("pre-Mapping planning requires one selected candidate")
    candidate = selected[0]
    fields = {"candidate_identity", "planning_record_ordinal", "preference_rank"}
    runtime_field = "native_allocator_runtime"
    if not isinstance(candidate, dict) or set(candidate) not in (
        fields, fields | {runtime_field},
    ):
        raise ValueError("invalid selected pre-Mapping candidate")
    identity = candidate["candidate_identity"]
    ordinal = candidate["planning_record_ordinal"]
    rank = candidate["preference_rank"]
    if not isinstance(identity, str) or not _IDENTITY.fullmatch(identity) or not (
        _natural(ordinal) and _natural(rank)
    ):
        raise ValueError("invalid selected pre-Mapping candidate identity or ordinal")
    if not all(isinstance(row, dict) for row in inventory):
        raise ValueError("invalid pre-Mapping candidate inventory")
    matches = [row for row in inventory if row.get("candidate_identity") == identity]
    if len(matches) != 1 or ordinal >= len(inventory) or inventory[ordinal] is not matches[0]:
        raise ValueError("selected candidate is missing or ambiguous in pre-Mapping inventory")
    row = matches[0]
    root = row.get("canonical_dataflow")
    projection = row.get("materialized_projection")
    if (
        row.get("disposition") != "retained"
        or not _natural(row.get("planning_record_ordinal"))
        or not _natural(row.get("preference_rank"))
        or row["planning_record_ordinal"] != ordinal
        or row["preference_rank"] != rank
        or not isinstance(root, str)
        or not _DATAFLOW_ROOT.fullmatch(root)
        or not isinstance(projection, dict)
        or not _natural(projection.get("actor_count"))
        or projection["actor_count"] != actor_count
    ):
        raise ValueError("selected candidate lacks consistent canonical Dataflow evidence")
    runtime = None
    if runtime_field in candidate:
        funnel = planning.get("funnel")
        replayed = funnel.get("selected_candidates_with_functional_replay") if isinstance(funnel, dict) else None
        if not _natural(replayed) or replayed != 1:
            raise ValueError("native allocator runtime lacks selected functional replay")
        runtime = parse_native_allocator_runtime(candidate[runtime_field])
    return root, runtime


def read_d0_evidence(path: Path) -> D0Evidence:
    try:
        payload = read_native_evidence_json(path)
    except OSError as exc:
        raise ValueError(f"cannot read pre-Mapping counts {path}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"malformed pre-Mapping counts {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"pre-Mapping counts are not a JSON object: {path}")
    current = "schema" in payload
    fields = _CURRENT_FIELDS if current else set(PRE_MAPPING_COUNT_FIELDS)
    if current and payload["schema"] != "loom.pre_mapping.cli_evidence.1":
        raise ValueError(f"unrecognized pre-Mapping counts schema: {path}")
    if current and payload.get("status") != "completed_selection":
        raise ValueError(f"pre-Mapping counts do not describe a completed selection: {path}")
    if set(payload) != fields:
        raise ValueError(
            "pre-Mapping counts contain missing or unexpected fields "
            f"(expected {sorted(fields)}): {path}"
        )
    count_fields = (*PRE_MAPPING_COUNT_FIELDS, _INCOMPLETE_COUNT) if current else PRE_MAPPING_COUNT_FIELDS
    for key in count_fields:
        if not _natural(payload[key]):
            raise ValueError(f"pre-Mapping counts lack a non-negative integer {key!r}: {path}")
    counts = {key: payload[key] for key in count_fields}
    root = None
    runtime = None
    if current:
        complete = payload["search_complete"]
        if type(complete) is not bool or (complete and counts[_INCOMPLETE_COUNT]):
            raise ValueError(f"inconsistent pre-Mapping search completeness: {path}")
        if payload["planning"] is not None:
            if not (counts["central_generate_invocations"] or counts[_INCOMPLETE_COUNT]):
                raise ValueError(f"selected pre-Mapping plan lacks Generate provenance: {path}")
            try:
                root, runtime = _selected_evidence(payload["planning"], counts["actors"])
            except ValueError as exc:
                raise ValueError(f"{exc}: {path}") from exc
        elif any(counts[key] for key in count_fields if key not in {"actors", "graphs"}):
            raise ValueError(f"pre-Mapping Generate counts lack planning evidence: {path}")
    return D0Evidence(counts, root, runtime)
