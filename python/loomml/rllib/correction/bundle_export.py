"""Export an authenticated correction checkpoint through native bundle authoring."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from ray.rllib.core.columns import Columns
from ray.rllib.utils.spaces.ragged import RaggedBatch

from loomml._core import correction as native
from loomml.env.correction import ACTION_SPACE, OBSERVATION_SPACE
from loomml.train import _corpus_codec as codec
from loomml.train.corpus import CorrectionCorpus, Split

from .actor import script_actor
from .distribution import CANDIDATE_SET
from .module import CorrectionRLModule
from .outcome_targets import OUTCOME_PRIORS, outcome_priors_from_manifest
from .sampling import CorrectionRunFormatError, parse_sampling_identity, saved_start_directory
from .training_state import (
    CheckpointIdentity,
    CheckpointProvenance,
    checkpoint_blob_store,
    require_correction_checkpoint,
    verify_checkpoint_chain,
)


_SCHEMA = "loom.ml.correction_bundle_export 2.0"
# The reader reads at most this many record bytes, so export refuses a larger record.
_RECORD_LIMIT = 4096
_PANEL_SIZE = 64
_BATCH_SIZE = 8
_TOLERANCE = 1e-3


class CorrectionBundleExportError(ValueError):
    """The Validation panel, learner parity, or export evidence was refused."""


@dataclass(frozen=True, slots=True)
class CorrectionBundleExport:
    """The content-addressed handoff to a claim consumer.

    `start_directory` is the checkpoint run's resolved absolute start
    directory, from which Validation restores its persisted starts.
    """

    identity: str
    bundle_root: native.ArtifactRootReference
    provenance: CheckpointProvenance
    start_directory: str


def _record_bytes(bundle_root, checkpoint, sampling_identity, start_directory):
    if type(start_directory) is not str or not Path(start_directory).is_absolute():
        raise ValueError("correction bundle export requires an absolute start directory")
    record = codec.canonical_bytes({
        "schema": _SCHEMA,
        "bundle_root": codec.reference(bundle_root),
        "checkpoint_identity": checkpoint,
        "sampling_identity": sampling_identity,
        "start_directory": start_directory,
    })
    if len(record) > _RECORD_LIMIT:
        raise ValueError(f"correction bundle export record exceeds {_RECORD_LIMIT} bytes")
    return record


def verify_correction_bundle_export(
    identity, *, export_store, checkpoint_store, bundle_root, provenance, corpus_digest,
):
    """Verify the trusted export record and the complete supplied checkpoint chain."""
    try:
        codec.hex_digest(identity)
        raw = export_store.get(identity, _RECORD_LIMIT)
        record = codec.decode_json(raw)
        schema = record.get("schema") if isinstance(record, dict) else None
        if schema != _SCHEMA:
            raise CorrectionRunFormatError(f"export record schema {schema!r} is not {_SCHEMA!r}")
        root = codec.decode_reference(record["bundle_root"])
        checkpoint = record["checkpoint_identity"]
        seal = record["sampling_identity"]
        start_directory = record["start_directory"]
        if raw != _record_bytes(root, checkpoint, seal, start_directory):
            raise ValueError("invalid correction bundle export record")
        if root != bundle_root:
            raise ValueError("export record names a different bundle root")
        if (type(provenance) is not CheckpointProvenance or type(provenance.chain) is not tuple
                or not provenance.chain
                or type(provenance.chain[0]) is not CheckpointIdentity):
            raise ValueError("export verification requires checkpoint provenance")
        if checkpoint != provenance.checkpoint_identity:
            raise ValueError("export record names a different checkpoint")
        if parse_sampling_identity(seal).corpus_digest != corpus_digest:
            raise ValueError("export record names a different corpus digest")
        store = checkpoint_blob_store(checkpoint_store, None, None)
        verified = verify_checkpoint_chain(store, checkpoint, seal)
        if provenance != verified:
            raise ValueError("export record requires the complete verified checkpoint chain")
        return CorrectionBundleExport(identity, root, verified, start_directory)
    except CorrectionRunFormatError:
        raise
    except (OSError, TypeError, KeyError, ValueError) as error:
        raise CorrectionBundleExportError(f"cannot verify correction bundle export: {error}") from error


@dataclass(frozen=True, slots=True)
class _PanelState:
    root: bytes
    observation: dict
    anchor: int
    candidates: dict


def _observation_identity(observation):
    digest = sha256()
    for name in sorted(observation):
        values = observation[name]
        digest.update(values.nbytes.to_bytes(8, "big"))
        digest.update(values.tobytes())
    return digest.digest()


def _exchange_anchor(environment, root, observation):
    """Find an anchor with a supported occupied value that commits an Exchange."""
    bound = observation["node_bound"][observation["node_movable"] == 1]
    for index in np.flatnonzero(bound == 1):
        anchor = int(index)
        candidates = native.candidate_set(observation, anchor)
        occupied = candidates["context_state"] == native.ContextState.OCCUPIED.value
        for value in np.flatnonzero(occupied & candidates["supported"]):
            environment.reset(root)
            _, _, _, _, step = environment.step(anchor, int(value))
            if (step.resolution == native.Resolution.EXCHANGE
                    and step.outcome == native.ProbeOutcome.COMMITTED):
                return anchor, candidates
    return None


def _validation_panel(directory, start_directory, manifest, view, payload):
    roots = sorted({codec.hex_digest(row["root_file_sha256"]) for row in payload["admitted"]})
    if len(roots) < _PANEL_SIZE:
        raise CorrectionBundleExportError(
            f"Validation manifest admits {len(roots)} roots, export requires {_PANEL_SIZE} distinct states"
        )
    corpus = manifest.adopt(directory, start_directory)
    environment = native.Environment(
        view, corpus, native.Split.VALIDATION, native.EpisodeId(0, 0, 0, 0), view.identity,
    )
    panel, seen = [], set()
    exchange = False
    for root in roots:
        observation, _ = environment.reset(root)
        observation = {name: values.copy() for name, values in observation.items()}
        anchors = int(np.count_nonzero(observation["node_movable"] == 1))
        identity = _observation_identity(observation)
        if not anchors or identity in seen:
            continue
        seen.add(identity)

        witness = None if exchange else _exchange_anchor(environment, root, observation)
        if witness is not None:
            anchor, candidates = witness
            exchange = True
        elif len(panel) < _PANEL_SIZE:
            anchor = len(panel) % anchors
            candidates = native.candidate_set(observation, anchor)
        else:
            continue

        state = _PanelState(root, observation, anchor, candidates)
        if len(panel) == _PANEL_SIZE:
            panel[-1] = state
        else:
            panel.append(state)
        if len(panel) == _PANEL_SIZE and exchange:
            return panel
    if len(panel) < _PANEL_SIZE:
        raise CorrectionBundleExportError(
            f"Validation has {len(panel)} distinct scorable starts, export requires {_PANEL_SIZE}"
        )
    raise CorrectionBundleExportError(
        "Validation panel has no supported occupied value that commits an Exchange"
    )


def _tensor_columns(rows, *, stack=()):
    columns = {}
    for name in rows[0]:
        tensors = [torch.from_numpy(row[name].copy()) for row in rows]
        columns[name] = torch.stack(tensors) if name in stack else RaggedBatch(tensors)
    return columns


def _compare_logits(learner, adopted, supported, root, factor):
    if (learner.shape != supported.shape or adopted.shape != supported.shape
            or learner.dtype != torch.float32 or adopted.dtype != torch.float32):
        raise CorrectionBundleExportError(f"{root.hex()} {factor} parity failed: logit shape or dtype")
    masked = ~supported
    for logits in (learner, adopted):
        if (not torch.equal(logits.isneginf(), masked)
                or not torch.isfinite(logits[supported]).all()):
            raise CorrectionBundleExportError(f"{root.hex()} {factor} parity failed: logit mask or finiteness")
    loaded = adopted[supported].double()
    difference = (learner[supported].double() - loaded).abs()
    if torch.any(difference > _TOLERANCE * (1 + loaded.abs())):
        raise CorrectionBundleExportError(f"{root.hex()} {factor} parity failed: logit tolerance exceeded")


@torch.no_grad()
def _check_parity(module, adopted, panel):
    for start in range(0, len(panel), _BATCH_SIZE):
        states = panel[start:start + _BATCH_SIZE]
        candidates = _tensor_columns([state.candidates for state in states])
        batch = {
            Columns.OBS: _tensor_columns([state.observation for state in states], stack=("global",)),
            Columns.ACTIONS: torch.tensor(
                [[state.anchor, 0] for state in states], dtype=torch.int32, device="cpu",
            ),
            Columns.ACTION_DIST_INPUTS: {CANDIDATE_SET: candidates},
        }
        learner = module.forward_train(batch)[Columns.ACTION_DIST_INPUTS]
        for index, state in enumerate(states):
            anchor, value = adopted.score(state.observation, state.anchor)
            anchor_logits = learner["anchor"][index]
            _compare_logits(
                anchor_logits, torch.from_numpy(anchor.copy()),
                torch.ones_like(anchor_logits, dtype=torch.bool), state.root, "anchor",
            )
            _compare_logits(
                learner["value"][index], torch.from_numpy(value.copy()),
                candidates["supported"][index], state.root, "value",
            )


def export_correction_bundle(
    checkpoint, *, corpus_directory, checkpoint_store, export_store,
    artifact_store, bundle_blob_store, filesystem=None,
):
    """Publish the actor and a trusted record only after Validation parity.

    Validation roots restore from the persisted starts of the checkpoint
    run's start directory.
    """
    directory = Path(corpus_directory)
    with require_correction_checkpoint(
        checkpoint, filesystem, blob_store=checkpoint_store,
    ) as verified:
        seal = verified.saved_config["_sampling_seal"]
        start_directory = saved_start_directory(verified.saved_config)
        binding = parse_sampling_identity(seal)
        corpus = CorrectionCorpus.open(directory)
        if corpus.digest != binding.corpus_digest:
            raise CorrectionBundleExportError("export corpus differs from the checkpoint corpus digest")
        validation = corpus.manifest(Split.VALIDATION)
        payload = codec.decode_json(validation.canonical_bytes)
        view = native.EnvironmentView.project(codec.decode_config(payload["config"]))
        if view.identity.fingerprint != binding.environment_fingerprint:
            raise CorrectionBundleExportError("Validation environment differs from the checkpoint fingerprint")
        panel = _validation_panel(directory, start_directory, validation, view, payload)

        priors = outcome_priors_from_manifest(corpus.manifest(Split.TRAIN))
        with torch.device("cpu"):
            module = CorrectionRLModule(
                observation_space=OBSERVATION_SPACE, action_space=ACTION_SPACE,
                model_config={OUTCOME_PRIORS: priors},
            ).eval()
        module.load_state_dict(
            {name: torch.as_tensor(weight, device="cpu") for name, weight in verified.weights.items()},
            strict=True, assign=True,
        )
        provenance = verified.provenance

    archive = script_actor(module.actor, loom_contract=native.policy_contract_text())
    adopted = native.adopt_policy(archive)
    _check_parity(module, adopted, panel)
    bundle_root = adopted.publish(artifact_store, bundle_blob_store)
    try:
        record = _record_bytes(bundle_root, provenance.checkpoint_identity, seal, start_directory)
    except ValueError as error:
        raise CorrectionBundleExportError(f"cannot record correction bundle export: {error}") from error
    identity = sha256(record).hexdigest()
    if export_store.put(record) != identity:
        raise CorrectionBundleExportError("BlobStore returned a different export record identity")
    return CorrectionBundleExport(identity, bundle_root, provenance, start_directory)
