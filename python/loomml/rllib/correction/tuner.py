"""Run a tracked correction trial and verify sealed sources before Tune restores."""

from dataclasses import replace
import json
import os
from pathlib import Path

from ray import tune
from ray.train._internal.storage import get_fs_and_path
from ray.tune.execution.experiment_state import _find_newest_experiment_checkpoint

from .runner import CorrectionPPO
from .run_record import TrainingRunRecord, TrainingRunRecordError, _TrainingRunRecordCallback
from .sampling import register_sampling_source
from .tracking import CorrectionWandbCallback


class CorrectionTuneRestoreError(RuntimeError):
    """The saved correction experiment could not be verified for resume."""


def fit_correction_run(config, *, run_config, record_path, tracker,
                       loom_source_revision, pinned_dependency_revisions):
    """Fit one correction trial, persist its lineage, and confirm tracker history."""
    if not isinstance(tracker, CorrectionWandbCallback):
        raise TypeError("correction training requires a verified W&B Tune callback")
    record_path = Path(record_path).resolve()
    record = TrainingRunRecord.from_config(
        config, run_name=tracker.name, tracker_project=tracker.project,
        loom_source_revision=loom_source_revision,
        pinned_dependency_revisions=pinned_dependency_revisions,
    )
    blob_store = getattr(config, "checkpoint_blob_store", None)
    if not blob_store:
        raise TrainingRunRecordError("tracked correction training requires a checkpoint BlobStore")
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record.write(record_path, overwrite=False)
    run_config = replace(run_config, callbacks=[
        *(run_config.callbacks or ()), tracker,
        _TrainingRunRecordCallback(record_path, tracker, blob_store),
    ])
    result, = tune.Tuner(
        config.algo_class, param_space=config.to_dict(), run_config=run_config,
    ).fit()
    if result.error is not None:
        raise result.error
    return result


def restore_correction_tuner(
    path,
    *,
    trainable=CorrectionPPO,
    resume_unfinished=True,
    resume_errored=False,
    storage_filesystem=None,
):
    """Verify every saved correction trial before handing a trusted experiment to Tune."""
    path = os.fspath(path)
    context = f"experiment {path}"
    try:
        filesystem, fs_path = get_fs_and_path(path, storage_filesystem)
        snapshot = _find_newest_experiment_checkpoint(fs_path, fs=filesystem)
        if snapshot is None:
            raise ValueError("no saved experiment snapshot")
        with filesystem.open_input_stream(snapshot) as stream:
            trials = json.load(stream)["trial_data"]
        if not isinstance(trials, list) or not trials:
            raise ValueError("experiment snapshot contains no saved trials")

        verified = set()
        for trial_json, _ in trials:
            # The seal and source are plain JSON strings. Leave the rest of
            # Tune's saved config, including encoded objects, untouched.
            trial = json.loads(trial_json)
            context = f"trial {trial['trial_id']} in experiment {path}"
            config = trial["config"]
            identity, directory = config["_sampling_seal"], config["_sampling_corpus_directory"]
            source = (identity, directory)
            if source not in verified:
                # Re-read the corpus even if placement previously verified it
                # in this process. Deduplicate only within this preflight.
                register_sampling_source(identity, directory)
                verified.add(source)
    except Exception as error:
        raise CorrectionTuneRestoreError(f"cannot verify correction Tune {context}: {error}") from error

    return tune.Tuner.restore(
        path,
        trainable=trainable,
        resume_unfinished=resume_unfinished,
        resume_errored=resume_errored,
        storage_filesystem=storage_filesystem,
    )
