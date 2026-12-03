"""Non-Artifact provenance for one correction training run."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from ray import tune
from ray.tune.experiment import Trial
from ray.tune.result import DONE, TRAINING_ITERATION
from ray.tune.utils import flatten_dict

from loomml._core.correction import ArtifactRootReference, ArtifactStore
from loomml.train import _corpus_codec as codec
from loomml.train.corpus import CorrectionCorpus, Split

from .recipe import training_recipe_values
from .sampling import parse_sampling_identity, require_sampling_source
from .tracking import TrackerHistoryRange, VerifiedTrackerReceipt

if TYPE_CHECKING:
    from .training_state import CheckpointProvenance


class TrainingRunRecordError(ValueError):
    """The run record or its checkpoint lineage could not be published."""


class TrainingRunStopCriterionError(TrainingRunRecordError):
    """A correction run's stop criterion is not a non-empty dict of metric thresholds."""


class TrainingRunBudgetStopError(TrainingRunRecordError):
    """The run ended, usually at Tune's time budget, before its stop criterion stopped it."""


def require_stop_criterion(stop):
    """Require Tune's dict form of the stop criterion, the one way a correction run ends."""
    if (
        type(stop) is not dict or not stop
        or any(type(key) is not str or type(value) not in (int, float) for key, value in stop.items())
    ):
        raise TrainingRunStopCriterionError(
            "correction training requires RunConfig.stop as a non-empty dict of "
            f"metric thresholds, not {stop!r}"
        )


# Training iteration of the result Tune stopped the trial on by its
# criterion. The capture sets the attribute to None at the start of every
# attempt, so it also identifies a tracked trial.
_CRITERION_STOP = "correction_criterion_stop"


class _CriterionStopCapture(tune.Callback):
    """Record the training iteration at which Tune stopped a trial attempt by its criterion.

    It must be the first callback: Tune decides on a result before any
    callback sees it, and later callbacks may rewrite the result.
    """

    def on_trial_result(self, *, trial, result, **kwargs):
        if not result[DONE]:
            return
        # Tune's own threshold rule, without its done short-circuit. A
        # missing or None metric does not meet its threshold.
        available = {
            key: value for key, value in flatten_dict(result).items()
            if key != DONE and value is not None
        }
        if trial.should_stop(available):
            self._save(trial, result[TRAINING_ITERATION])

    def on_trial_start(self, *, trial, **kwargs):
        self._save(trial, None)

    on_trial_error = on_trial_recover = on_trial_start

    def _save(self, trial, iteration):
        setattr(trial, _CRITERION_STOP, iteration)
        trial.invalidate_json_state()

def require_tracked_restore(callbacks, saved_trials):
    """Require the saved capture and recorder when restoring a tracked run.

    `saved_trials` are the decoded trial states of the experiment snapshot.
    """
    callbacks = list(callbacks or ())
    recorders = [callback for callback in callbacks if isinstance(callback, _TrainingRunRecordCallback)]
    if not recorders and not any(_CRITERION_STOP in trial for trial in saved_trials):
        return
    if (len(recorders) != 1 or not isinstance(callbacks[0], _CriterionStopCapture)
            or getattr(recorders[0], "capture", None) is not callbacks[0]):
        raise TrainingRunRecordError(
            "the saved tracked correction run lacks its criterion stop capture and run "
            "record callbacks; start a new run"
        )


@dataclass(frozen=True, slots=True)
class CheckpointLineageEntry:
    training_iteration: int
    checkpoint: str
    provenance: CheckpointProvenance


def _validate_lineage(lineage, corpus_digest):
    if not lineage:
        return
    from .training_state import CheckpointIdentity, CheckpointProvenance

    previous = None
    for entry in lineage:
        if (
            type(entry) is not CheckpointLineageEntry
            or type(entry.training_iteration) is not int or entry.training_iteration <= 0
            or type(entry.checkpoint) is not str or not entry.checkpoint
        ):
            raise TrainingRunRecordError("invalid run record checkpoint entry")
        if type(entry.provenance) is not CheckpointProvenance or not entry.provenance.chain:
            raise TrainingRunRecordError("run record checkpoint requires its provenance chain")
        chain = entry.provenance.chain
        if previous is not None and (
            entry.training_iteration <= previous.training_iteration
            or chain[1:] != previous.provenance.chain
        ):
            raise TrainingRunRecordError("run record checkpoint lineage is out of order")
        seen = set()
        for identity in chain:
            if type(identity) is not CheckpointIdentity or identity.corpus_digest != corpus_digest:
                raise TrainingRunRecordError("run record checkpoint belongs to a different corpus")
            codec.hex_digest(identity.identity)
            if identity.identity in seen:
                raise TrainingRunRecordError("run record checkpoint lineage repeats an identity")
            seen.add(identity.identity)
        previous = entry


def _validate_receipt(receipt, project, lineage):
    if type(receipt) is not VerifiedTrackerReceipt or receipt.project != project or not receipt.entity:
        raise TrainingRunRecordError("run record requires a verified tracker receipt")
    codec.hex_digest(receipt.history_sha256)
    last = 0
    for segment in receipt.history:
        if (type(segment) is not TrackerHistoryRange or not segment.run_id
                or type(segment.first_iteration) is not int or type(segment.last_iteration) is not int
                or segment.first_iteration != last + 1 or segment.last_iteration < segment.first_iteration):
            raise TrainingRunRecordError("run record tracker history has invalid iteration ranges")
        last = segment.last_iteration
    if not last or (lineage and lineage[-1].training_iteration > last):
        raise TrainingRunRecordError("run record tracker receipt does not cover checkpoint lineage")


@dataclass(frozen=True, slots=True)
class TrainingRunRecord:
    run_name: str
    tracker_project: str
    environment_fingerprint: str
    corpus_manifest_digests: dict[str, str]
    recipe: dict
    run_seed: int
    loom_source_revision: str
    pinned_dependency_revisions: dict[str, str]
    resources: dict
    checkpoint_lineage: tuple[CheckpointLineageEntry, ...] = ()
    exported_bundle_roots: tuple[ArtifactRootReference, ...] = ()
    tracker_receipt: VerifiedTrackerReceipt | None = None

    @classmethod
    def from_config(cls, config, *, run_name, tracker_project, loom_source_revision,
                    pinned_dependency_revisions):
        if type(config.seed) is not int:
            raise TrainingRunRecordError("tracked correction training requires an explicit integer seed")
        directory = require_sampling_source(config)
        binding = parse_sampling_identity(config.sampling_seal)
        corpus = CorrectionCorpus.open(directory)
        if corpus.digest != binding.corpus_digest:
            raise ValueError("run record corpus differs from the sampling seal")
        placement = config.algo_class.default_resource_request(config.to_dict())
        return cls(
            run_name, tracker_project, binding.environment_fingerprint.hex(),
            {manifest.split.value: manifest.digest for manifest in corpus.manifests},
            training_recipe_values(config), config.seed, loom_source_revision,
            dict(pinned_dependency_revisions),
            {"bundles": placement.bundles, "strategy": placement.strategy},
        )

    def canonical_bytes(self, *, artifact_store: ArtifactStore | None = None):
        for value in (self.run_name, self.tracker_project, self.loom_source_revision):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("run record requires a name, tracker project and Loom revision")
        if type(self.run_seed) is not int:
            raise ValueError("run record requires an integer seed")
        codec.hex_digest(self.environment_fingerprint)
        if self.corpus_manifest_digests.keys() != {split.value for split in Split}:
            raise ValueError("run record requires a manifest digest for every corpus split")
        for digest in self.corpus_manifest_digests.values():
            codec.hex_digest(digest)
        if not self.pinned_dependency_revisions or any(
            not isinstance(part, str) or not part.strip()
            for item in self.pinned_dependency_revisions.items() for part in item
        ):
            raise ValueError("run record requires named pinned dependency revisions")
        if not self.recipe or not self.resources:
            raise ValueError("run record requires the recipe and resources")
        corpus_digest = sha256(b"".join(
            codec.hex_digest(self.corpus_manifest_digests[split.value]) for split in Split
        )).hexdigest()
        _validate_lineage(self.checkpoint_lineage, corpus_digest)
        if self.tracker_receipt is not None:
            _validate_receipt(self.tracker_receipt, self.tracker_project, self.checkpoint_lineage)
        for root in self.exported_bundle_roots:
            if self.tracker_receipt is None or not isinstance(artifact_store, ArtifactStore):
                raise TrainingRunRecordError("bundle roots require a completed run and its Artifact Store")
            artifact_store.require_model_parameter_bundle_root(root)
        payload = {
            "run_name": self.run_name,
            "tracker_project": self.tracker_project,
            "environment_fingerprint": self.environment_fingerprint,
            "corpus_manifest_digests": self.corpus_manifest_digests,
            "recipe": self.recipe,
            "run_seed": self.run_seed,
            "loom_source_revision": self.loom_source_revision,
            "pinned_dependency_revisions": self.pinned_dependency_revisions,
            "resources": self.resources,
            "checkpoint_lineage": [asdict(entry) for entry in self.checkpoint_lineage],
            "exported_bundle_roots": [codec.reference(root) for root in self.exported_bundle_roots],
            "tracker_receipt": asdict(self.tracker_receipt) if self.tracker_receipt is not None else None,
        }
        return codec.canonical_bytes(payload)

    @classmethod
    def read(cls, path, *, artifact_store: ArtifactStore | None = None):
        return cls._read(path, artifact_store=artifact_store, require_receipt=True)

    @classmethod
    def _read(cls, path, *, artifact_store=None, require_receipt=False):
        data = Path(path).read_bytes()
        payload = codec.decode_json(data)
        receipt = payload.get("tracker_receipt")
        if receipt is None and require_receipt:
            raise TrainingRunRecordError("run record has no verified tracker receipt")
        if receipt is not None:
            payload["tracker_receipt"] = VerifiedTrackerReceipt(
                **{**receipt, "history": tuple(TrackerHistoryRange(**item) for item in receipt["history"])},
            )
        lineage = payload["checkpoint_lineage"]
        if lineage:
            from .training_state import CheckpointIdentity, CheckpointProvenance

            payload["checkpoint_lineage"] = tuple(CheckpointLineageEntry(
                entry["training_iteration"], entry["checkpoint"],
                CheckpointProvenance(tuple(
                    CheckpointIdentity(**identity) for identity in entry["provenance"]["chain"]
                )),
            ) for entry in lineage)
        else:
            payload["checkpoint_lineage"] = ()
        payload["exported_bundle_roots"] = tuple(
            codec.decode_reference(root) for root in payload["exported_bundle_roots"]
        )
        record = cls(**payload)
        if record.canonical_bytes(artifact_store=artifact_store) != data:
            raise ValueError("run record does not match the training run schema")
        return record

    def write(self, path, *, overwrite=True, artifact_store: ArtifactStore | None = None):
        """Publish or replace the canonical JSON file atomically."""
        path = Path(path)
        data = self.canonical_bytes(artifact_store=artifact_store)
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            pending = Path(stream.name)
            try:
                stream.write(data)
                stream.close()
                if overwrite:
                    pending.replace(path)
                else:
                    path.hardlink_to(pending)
            finally:
                pending.unlink(missing_ok=True)


class _TrainingRunRecordCallback(tune.Callback):
    def __init__(self, path, tracker, blob_store, capture):
        self.path = path
        self.tracker = tracker
        self.blob_store = blob_store
        self.capture = capture
        self._checkpoint_failure = None

    def _verified(self, trial, checkpoint, iteration):
        from .training_state import require_correction_checkpoint

        with require_correction_checkpoint(
            checkpoint.path, checkpoint.filesystem, config=trial.config, blob_store=self.blob_store,
        ) as verified:
            return CheckpointLineageEntry(iteration, checkpoint.path, verified.provenance)

    def on_trial_start(self, *, trial, **kwargs):
        record = TrainingRunRecord._read(self.path)
        if not record.checkpoint_lineage:
            return
        saved = trial.latest_checkpoint_result
        surviving = ()
        if saved is not None:
            iteration = saved.metrics[TRAINING_ITERATION]
            restored = self._verified(trial, saved.checkpoint, iteration)
            surviving = tuple(entry for entry in record.checkpoint_lineage
                              if entry.training_iteration <= iteration)
            if not surviving or (surviving[-1].training_iteration != iteration
                                 or surviving[-1].provenance != restored.provenance):
                raise TrainingRunRecordError("restored checkpoint differs from the run record lineage")
            surviving = (*surviving[:-1], restored)
        if surviving != record.checkpoint_lineage:
            replace(record, checkpoint_lineage=surviving).write(self.path)

    def on_checkpoint(self, *, trial, checkpoint, **kwargs):
        try:
            record = TrainingRunRecord._read(self.path)
            entry = self._verified(trial, checkpoint, trial.last_result[TRAINING_ITERATION])
            if entry not in record.checkpoint_lineage:
                replace(record, checkpoint_lineage=(*record.checkpoint_lineage, entry)).write(self.path)
        except Exception as error:
            # Tune catches this hook's exception. Retain it for experiment completion.
            self._checkpoint_failure = str(error)
            raise

    def on_experiment_end(self, *, trials, **kwargs):
        if self._checkpoint_failure is not None:
            raise TrainingRunRecordError(f"checkpoint append failed: {self._checkpoint_failure}")
        if len(trials) == 1 and trials[0].status == Trial.TERMINATED:
            trial, = trials
            stop = getattr(trial, _CRITERION_STOP, None)
            if stop is None:
                iteration = trial.last_result.get(TRAINING_ITERATION, 0)
                raise TrainingRunBudgetStopError(
                    f"the run ended after training iteration {iteration} before its stop criterion "
                    f"{trial.stopping_criterion} stopped it, as when the time budget stops a "
                    "stalled or slow run"
                )
            if type(stop) is not int or stop <= 0:
                raise TrainingRunRecordError("run record has an invalid criterion stopping iteration")
            receipt = self.tracker.receipt
            if receipt is None:
                raise TrainingRunRecordError("run record has no verified tracker receipt")
            record = TrainingRunRecord._read(self.path)
            # The tracker state and the record may be saved apart from the trial.
            if not receipt.history or receipt.history[-1].last_iteration != stop:
                raise TrainingRunRecordError(
                    f"the tracked history does not end at training iteration {stop}, "
                    "where Tune stopped the run"
                )
            checkpoint = trial.latest_checkpoint_result
            saved = checkpoint.metrics[TRAINING_ITERATION] if checkpoint is not None else None
            lineage = record.checkpoint_lineage
            recorded = lineage[-1].training_iteration if lineage else None
            if recorded != saved or (recorded is not None and recorded > stop):
                raise TrainingRunRecordError(
                    f"the recorded checkpoint iteration {recorded} does not match Tune's "
                    f"checkpoint lineage at the stopping iteration {stop} (latest checkpoint: {saved})"
                )
            replace(record, tracker_receipt=receipt).write(self.path)

    def get_state(self):
        return {"checkpoint_failure": self._checkpoint_failure}

    def set_state(self, state):
        self._checkpoint_failure = state["checkpoint_failure"]
