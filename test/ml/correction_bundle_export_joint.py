"""Export through the native owner using an admitted fixture corpus and checkpoint."""

from hashlib import sha256
from itertools import combinations, islice
import json
from pathlib import Path
import pickle
import subprocess
import sys
from unittest.mock import patch

sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parent)]

import torch
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.rl_module import RLModule
from ray.rllib.utils.checkpoints import Checkpointable

from correction_sampling_joint import prepare_corpus
from loomml._core import BlobStore, correction as native
from loomml.env.correction import ACTION_SPACE, OBSERVATION_SPACE
from loomml.rllib.correction import bundle_export as export
from loomml.rllib.correction.curriculum_callbacks import COMPONENT_CURRICULUM
from loomml.rllib.correction.cursors import COMPONENT_EPISODE_CURSORS
from loomml.rllib.correction.module import CorrectionRLModule
from loomml.rllib.correction.outcome_targets import OUTCOME_PRIORS, outcome_priors_from_manifest
from loomml.rllib.correction.runner import CorrectionPPO
from loomml.rllib.correction.sampling import (
    CorrectionCurriculumBinding,
    CorrectionRunFormatError,
    encode_sampling_identity,
)
from loomml.rllib.correction.training_state import (
    CHECKPOINT_MANIFEST, COMPONENT_TRAINING_STATE, LEARNER_COMPONENT, MODULE_COMPONENT,
    CheckpointProvenance, CorrectionCheckpointError, checkpoint_payload_digests,
    checkpoint_record, learner_weights_digest, resolve_checkpoint_path,
)
from loomml.train import _corpus_codec as codec
from loomml.train.corpus import CorrectionCorpus, Split, _manifest_start_facts


def make_validation(directory, fixture, config):
    # Partial assignments on the fixture's nine-anchor crossbar give different
    # native observations, including bound realizations that can exchange.
    store_path = directory / "artifact-store"
    store = native.ArtifactStore(str(store_path))
    data = json.loads(subprocess.check_output([fixture, store_path, "--corpus"]))
    problem = codec.decode_problem(data["crossbar"])
    manifest_path = directory / "validation.manifest.json"
    payload = codec.decode_json(manifest_path.read_bytes())
    view = native.EnvironmentView.project(config)
    counterpart = codec.decode_config(payload["counterpart_config"])
    witness = native.counterpart_witnesses(view, problem, store, counterpart)[0]
    assert len(witness.anchor_bindings) == 9
    choices = islice(combinations(witness.anchor_bindings, 4), 63)
    starts = [
        (data["crossbar"], native.RootRecipe.assignment([witness.bindings[i] for i in keep], 0))
        for keep in choices
    ]
    # Include a different Fabric and graph size in the learner's ragged input.
    starts.append((data["feedback"], native.RootRecipe.empty(0)))
    for problem_row, recipe in starts:
        prepared = native.prepare_root(view, codec.decode_problem(problem_row), recipe, store, counterpart)
        assert isinstance(prepared, native.PreparedRoot), prepared.reason
        record = prepared.record(native.FeasibilityLabel.UNKNOWN)
        raw = codec.encode_root(record)
        digest = sha256(raw).hexdigest()
        (directory / "roots" / digest).write_bytes(raw)
        payload["admitted"].append({
            "root_file_sha256": digest, "problem": problem_row,
            "source": codec.SOURCE_NAMES[recipe.kind],
            "feasibility": codec.feasibility(record.feasibility),
            **_manifest_start_facts(prepared.facts),
        })
    payload["problems"] = [{"problem": data[name]} for name in ("crossbar", "feedback")]
    manifest_path.write_bytes(codec.canonical_bytes(payload))
    return view


def fixture_checkpoint(path, store, seal, weights, start_directory):
    """Write a pinned RLlib payload fixture and publish its authenticated chain."""
    state = Checkpointable.STATE_FILE_NAME + ".pkl"
    module_state = RLModule.STATE_FILE_NAME + ".pkl"
    components = {
        Checkpointable.CLASS_AND_CTOR_ARGS_FILE_NAME: {
            "class": CorrectionPPO,
            "ctor_args_and_kwargs": (({"_sampling_seal": seal,
                                       "_sampling_start_directory": str(start_directory.resolve())},), {}),
        },
        Algorithm.STATE_FILE_NAME + ".pkl": {},
        f"{COMPONENT_TRAINING_STATE}/{state}": {"sampling_identity": seal},
        f"{COMPONENT_CURRICULUM}/{state}": {"sampling_identity": seal},
        f"{COMPONENT_EPISODE_CURSORS}/{state}": {},
        f"{Path(LEARNER_COMPONENT).parent}/{state}": {},
        f"{LEARNER_COMPONENT}/{state}": {},
        f"{Path(MODULE_COMPONENT).parent}/{module_state}": {},
        f"{MODULE_COMPONENT}/{module_state}": weights,
    }
    for name, payload in components.items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(pickle.dumps(payload))
    files = checkpoint_payload_digests(*resolve_checkpoint_path(path))
    digest = learner_weights_digest(weights)
    parent = store.put(checkpoint_record(seal, digest, None, files))
    record = checkpoint_record(seal, digest, parent, files)
    (path / CHECKPOINT_MANIFEST).write_bytes(record)
    assert store.put(record) == sha256(record).hexdigest()


def refusal(message, call, error_type=export.CorrectionBundleExportError):
    try:
        call()
    except error_type as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"expected refusal: {message}")


def main(fixture, work):
    directory = work / "corpus"
    config, _, _, _ = prepare_corpus(directory, fixture)
    validation_path = directory / "validation.manifest.json"
    empty_validation = validation_path.read_bytes()
    view = make_validation(directory, fixture, config)
    corpus = CorrectionCorpus.open(directory)
    corpus.verify_starts(directory, workers=1)
    seal = encode_sampling_identity(CorrectionCurriculumBinding(
        corpus.digest, view.identity.fingerprint,
    ))
    torch.manual_seed(376)
    module = CorrectionRLModule(
        observation_space=OBSERVATION_SPACE, action_space=ACTION_SPACE,
        model_config={OUTCOME_PRIORS: outcome_priors_from_manifest(corpus.manifest(Split.TRAIN))},
    )
    # Exercise the feature and typed exchange projections that initialize
    # with zero output in a cold learner.
    with torch.no_grad():
        actor = module.actor.core
        actor.hardware_compatibility.pair_residual[-1].weight.normal_(std=0.01)
        actor.encoder.exchange_after_two.projection.weight.normal_(std=0.01)
        actor.encoder.exchange_after_four.projection.weight.normal_(std=0.01)
    checkpoint = work / "checkpoint"
    checkpoint_store, export_path, artifacts, blobs = (
        work / name for name in ("checkpoint-blobs", "exports", "bundle-artifacts", "bundle-blobs")
    )
    for path in (checkpoint_store, export_path, artifacts, blobs):
        path.mkdir()
    checkpoint_blobs = BlobStore(str(checkpoint_store))
    export_store = BlobStore(str(export_path))
    artifact_store = native.ArtifactStore(str(artifacts))
    blob_store = BlobStore(str(blobs))
    fixture_checkpoint(checkpoint, checkpoint_blobs, seal, module.get_state(), directory)

    def run(path=checkpoint):
        return export.export_correction_bundle(
            path, corpus_directory=directory, checkpoint_store=checkpoint_store,
            export_store=export_store, artifact_store=artifact_store, bundle_blob_store=blob_store,
        )

    archive, batch_sizes, graph_sizes = [], [], set()
    script_actor = export.script_actor
    forward_train = CorrectionRLModule.forward_train

    def record_archive(*args, **kwargs):
        data = script_actor(*args, **kwargs)
        archive.append(data)
        return data

    def record_batch(learner, batch):
        batch_sizes.append(len(batch[Columns.ACTIONS]))
        graph_sizes.update(len(nodes) for nodes in batch[Columns.OBS]["node_kind"])
        return forward_train(learner, batch)

    def corrupt_learner(learner, batch):
        output = forward_train(learner, batch)
        output[Columns.ACTION_DIST_INPUTS]["anchor"][0][0] += 1
        return output

    def corrupt_mask(learner, batch):
        output = forward_train(learner, batch)
        output[Columns.ACTION_DIST_INPUTS]["anchor"][0][0] = -torch.inf
        return output

    with patch.object(CorrectionRLModule, "forward_train", corrupt_learner):
        refusal("anchor parity failed: logit tolerance exceeded", run)
    with patch.object(CorrectionRLModule, "forward_train", corrupt_mask):
        refusal("anchor parity failed: logit mask or finiteness", run)
    assert not any(artifacts.iterdir()) and not any(blobs.iterdir()) and not any(export_path.iterdir())

    with patch.object(export, "script_actor", record_archive):
        with patch.object(CorrectionRLModule, "forward_train", record_batch):
            handoff = run()
    assert sum(batch_sizes) == 64 and min(batch_sizes) > 1
    assert len(graph_sizes) == 2
    assert len(archive) == 1 and len(handoff.provenance.chain) == 2
    payload = sha256(archive[0]).hexdigest()
    assert blob_store.get(payload, len(archive[0])) == archive[0]
    artifact_store.require_model_parameter_bundle_root(handoff.bundle_root)

    evidence = {
        "export_store": export_store, "checkpoint_store": checkpoint_store,
        "bundle_root": handoff.bundle_root, "provenance": handoff.provenance,
        "corpus_digest": corpus.digest,
    }

    def verify(identity=handoff.identity, **changes):
        return export.verify_correction_bundle_export(identity, **{**evidence, **changes})

    assert verify() == handoff
    root = handoff.bundle_root
    wrong_root = native.ArtifactRootReference(root.schema_identity, root.schema_version, bytes(32))
    refusal("different bundle root", lambda: verify(bundle_root=wrong_root))
    refusal("different corpus digest", lambda: verify(corpus_digest="0" * 64))
    head, parent = handoff.provenance.chain
    refusal("different checkpoint", lambda: verify(provenance=CheckpointProvenance((parent,))))
    refusal("complete verified checkpoint chain", lambda: verify(provenance=CheckpointProvenance((head,))))
    refusal("cannot verify correction bundle export", lambda: verify(export_store=blob_store))
    record = codec.decode_json(export_store.get(handoff.identity, 4096))
    assert record["start_directory"] == str(directory)
    earlier = {key: value for key, value in record.items() if key != "start_directory"}
    earlier["schema"] = "loom.ml.correction_bundle_export 1.0"
    refusal("start a new run", lambda: verify(export_store.put(codec.canonical_bytes(earlier))),
            CorrectionRunFormatError)
    record["foreign"] = True
    refusal("invalid correction bundle export record",
            lambda: verify(export_store.put(codec.canonical_bytes(record))))

    payload_file = checkpoint / MODULE_COMPONENT / (RLModule.STATE_FILE_NAME + ".pkl")
    payload_file.write_bytes(b"changed")
    with patch.object(export, "script_actor", side_effect=AssertionError("scripts unverified weights")):
        refusal("payload digest differs", run, CorrectionCheckpointError)
        wrong_fingerprint = _matching_checkpoint(
            work / "wrong-fingerprint", checkpoint_blobs, corpus.digest + "00" * 32, module,
        )
        refusal("Validation environment differs", lambda: run(wrong_fingerprint))
        validation_path.write_bytes(empty_validation)
        empty_corpus = CorrectionCorpus.open(directory)
        empty_seal = encode_sampling_identity(CorrectionCurriculumBinding(
            empty_corpus.digest, view.identity.fingerprint,
        ))
        foreign = _matching_checkpoint(work / "foreign", checkpoint_blobs, seal, module)
        refusal("export corpus differs", lambda: run(foreign))
        short = _matching_checkpoint(work / "short", checkpoint_blobs, empty_seal, module)
        refusal("Validation manifest admits 0 roots", lambda: run(short))
    print(f"fixture states={sum(batch_sizes)} batches={batch_sizes} graphs={sorted(graph_sizes)}")
    print(f"payload={payload}")
    print(f"export_record={handoff.identity} bundle={root.artifact.hex()} checkpoint={head.identity}")


def _matching_checkpoint(path, store, seal, module):
    fixture_checkpoint(path, store, seal, module.get_state(), path.parent / "corpus")
    return path


if __name__ == "__main__":
    main(*(Path(arg).resolve(strict=True) for arg in sys.argv[2:]))
