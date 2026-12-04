"""Run a tracked correction trial and verify sealed sources before Tune restores."""

import json
import math
import os
from contextlib import suppress
from copy import copy
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from ray import cloudpickle, tune
from ray.train._internal.storage import get_fs_and_path
from ray.tune.error import TuneError
from ray.tune.execution.experiment_state import _find_newest_experiment_checkpoint
from ray.tune.experiment.trial import Trial
from ray.tune.impl.tuner_internal import _TUNER_PKL

from .run_record import (
    TrainingRunRecord,
    TrainingRunRecordError,
    _CRITERION_STOP,
    _CriterionStopCapture,
    _TrainingRunRecordCallback,
    require_stop_criterion,
    require_tracked_restore,
)
from .runner import CorrectionPPO
from .sampling import (
    CorrectionRunFormatError,
    CorrectionSampleTimeoutError,
    check_run_source,
    require_resumable_sampling,
    saved_sampling_source,
)
from .tracking import CorrectionWandbCallback
from .training_state import require_correction_checkpoint


class CorrectionTuneRestoreError(RuntimeError):
    """The saved correction experiment could not be verified for resume."""


def _clear_unfinished_stops(filesystem, snapshot, state, saved_trials):
    changed = False
    for entry, trial in zip(state["trial_data"], saved_trials, strict=True):
        if trial["status"] != Trial.TERMINATED and trial.get(_CRITERION_STOP) is not None:
            trial[_CRITERION_STOP] = None
            entry[0] = json.dumps(trial)
            changed = True
    if changed:
        # Tune can terminate a skipped or pending trial without starting it.
        # Replace the snapshot before Tune loads it or reclassifies its trials.
        staged = f"{snapshot}.{uuid4().hex}.pending"
        try:
            with filesystem.open_output_stream(staged) as stream:
                stream.write(json.dumps(state).encode())
            filesystem.move(staged, snapshot)
        except Exception:
            with suppress(OSError):
                filesystem.delete_file(staged)
            raise


def fit_correction_run(config, *, run_config, time_budget_s, record_path, tracker,
                       loom_source_revision, pinned_dependency_revisions):
    """Fit one correction trial, persist its lineage, and confirm tracker history.

    `run_config.stop`, a dict of metric thresholds, must end the run before
    `time_budget_s`, which is a stall safeguard: when it expires, Tune starts
    stopping the run, stalled or not. A learner or runner that stalls without
    failing and outside any collective ends only through it. A run that Tune
    did not stop on a result meeting the criterion in its final attempt raises
    `TrainingRunBudgetStopError` unless the tracker fails first, and its
    record gets no tracker receipt.
    """
    if not isinstance(tracker, CorrectionWandbCallback):
        raise TypeError("correction training requires a verified W&B Tune callback")
    if (isinstance(time_budget_s, bool) or not isinstance(time_budget_s, (int, float))
            or not math.isfinite(time_budget_s) or time_budget_s <= 0):
        raise ValueError("correction training requires a finite, positive wall-clock time budget")
    require_stop_criterion(run_config.stop)
    # Validate before the record or Tune saves the config.
    config.validate()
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
        _CriterionStopCapture(), *(run_config.callbacks or ()), tracker,
        _TrainingRunRecordCallback(record_path, tracker, blob_store),
    ])
    result, = tune.Tuner(
        config.algo_class, param_space=config.to_dict(), run_config=run_config,
        tune_config=tune.TuneConfig(time_budget_s=time_budget_s),
    ).fit()
    if isinstance(result.error, str):
        # Tune pickles only Ray task and actor errors. It returns any other
        # trial error, such as a failed callback, as its error file's text.
        raise TuneError(result.error)
    if result.error is not None:
        raise result.error
    return result


def restore_correction_tuner(
    path,
    *,
    blob_store,
    trainable=CorrectionPPO,
    resume_unfinished=True,
    resume_errored=False,
    storage_filesystem=None,
):
    """Verify every saved correction trial before handing a trusted experiment to Tune."""
    path = os.fspath(path)
    context = f"experiment {path}"
    try:
        trusted_store = Path(blob_store).resolve(strict=True)
        filesystem, fs_path = get_fs_and_path(path, storage_filesystem)
        snapshot = _find_newest_experiment_checkpoint(fs_path, fs=filesystem)
        if snapshot is None:
            raise ValueError("no saved experiment snapshot")
        with filesystem.open_input_stream(snapshot) as stream:
            state = json.load(stream)
        trials = state["trial_data"]
        if not isinstance(trials, list) or not trials:
            raise ValueError("experiment snapshot contains no saved trials")
        saved_trials = [json.loads(trial_json) for trial_json, _ in trials]
        # Tune.restore restores the callbacks saved here with the run config.
        with filesystem.open_input_stream(Path(fs_path, _TUNER_PKL).as_posix()) as stream:
            callbacks = cloudpickle.loads(stream.readall())["_run_config"].callbacks
        require_tracked_restore(callbacks, saved_trials)

        # Every resumed checkpoint is verified, and each distinct source is
        # checked once: by the first checkpoint verification that names it,
        # or afterwards when no resumed checkpoint names it.
        checked, unchecked = set(), {}
        for trial, (trial_json, runtime_metadata) in zip(saved_trials, trials, strict=True):
            # Verify the plain JSON seal and BlobStore before decoding Tune objects.
            context = f"trial {trial['trial_id']} in experiment {path}"
            config = trial["config"]
            # Tune saves a run that a Stopper or nothing ends with an empty criterion.
            require_stop_criterion(trial["stopping_criterion"])
            # Tune re-adds finished and skipped trials and validates their configs.
            require_resumable_sampling(config)
            saved_store = Path(config["_checkpoint_blob_store"]).resolve(strict=True)
            if saved_store != trusted_store:
                raise ValueError("saved trial uses a different checkpoint BlobStore")
            source = saved_sampling_source(config)

            status = trial["status"]
            checkpoint = None
            if status != Trial.TERMINATED and (
                resume_errored if status == Trial.ERROR else resume_unfinished
            ):
                saved_trial = Trial.from_json_state(trial_json, stub=True)
                saved_trial.restore_run_metadata(runtime_metadata)
                if saved_trial.checkpoint is not None:
                    # Apply the same storage relocation Tune will apply to the trial.
                    storage = copy(saved_trial.storage)
                    experiment = Path(fs_path)
                    storage.storage_filesystem = filesystem
                    storage.storage_fs_path = str(experiment.parent)
                    storage.experiment_dir_name = experiment.name
                    saved_trial.set_storage(storage)
                    checkpoint = saved_trial.checkpoint
            if checkpoint is None:
                unchecked.setdefault(source, context)
                continue
            with require_correction_checkpoint(
                checkpoint.path, checkpoint.filesystem, config=config,
                blob_store=trusted_store, resume=True, checked_sources=checked,
            ):
                pass
        for source, context in unchecked.items():
            if source not in checked:
                check_run_source(*source)
        context = f"experiment {path}"
        _clear_unfinished_stops(filesystem, snapshot, state, saved_trials)
    except (CorrectionSampleTimeoutError, CorrectionRunFormatError):
        raise
    except Exception as error:
        raise CorrectionTuneRestoreError(f"cannot verify correction Tune {context}: {error}") from error

    return tune.Tuner.restore(
        path,
        trainable=trainable,
        resume_unfinished=resume_unfinished,
        resume_errored=resume_errored,
        storage_filesystem=storage_filesystem,
    )
