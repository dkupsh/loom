"""Run a tracked correction trial and verify sealed sources before Tune restores."""

import fnmatch
import json
import math
import os
from copy import copy
from dataclasses import replace
from pathlib import Path

from ray import cloudpickle, tune
from ray.train._internal.storage import _list_at_fs_path, get_fs_and_path
from ray.tune.callback import CallbackList
from ray.tune.error import TuneError
from ray.tune.execution.experiment_state import _find_newest_experiment_checkpoint
from ray.tune.experiment.trial import Trial

from .run_record import (
    TrainingRunRecord,
    TrainingRunRecordError,
    _TrainingRunRecordCallback,
    require_record_callback_state,
    require_stop_criterion,
)
from .runner import CorrectionPPO
from .sampling import (
    CorrectionSampleTimeoutError,
    register_sampling_source,
    require_resumable_sampling,
)
from .tracking import CorrectionWandbCallback
from .training_state import require_correction_checkpoint


class CorrectionTuneRestoreError(RuntimeError):
    """The saved correction experiment could not be verified for resume."""


def fit_correction_run(config, *, run_config, time_budget_s, record_path, tracker,
                       loom_source_revision, pinned_dependency_revisions):
    """Fit one correction trial, persist its lineage, and confirm tracker history.

    `run_config.stop`, a dict of metric thresholds, must end the run before
    `time_budget_s`, which is a stall safeguard: when it expires, Tune starts
    stopping the run, stalled or not. A learner or runner that stalls without
    failing and outside any collective ends only through it. A run that Tune
    did not stop on a reported result in its final attempt raises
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
        *(run_config.callbacks or ()), tracker,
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
            trials = json.load(stream)["trial_data"]
        if not isinstance(trials, list) or not trials:
            raise ValueError("experiment snapshot contains no saved trials")
        # Tune restarts the experiment when a callback cannot restore its state.
        callback_states = fnmatch.filter(
            _list_at_fs_path(filesystem, fs_path), CallbackList.CKPT_FILE_TMPL.format("*"),
        )
        if callback_states:
            newest = Path(fs_path, max(callback_states)).as_posix()
            with filesystem.open_input_stream(newest) as stream:
                require_record_callback_state(cloudpickle.loads(stream.readall()))

        verified = set()
        for trial_json, runtime_metadata in trials:
            # Verify the plain JSON seal and source before decoding Tune objects.
            trial = json.loads(trial_json)
            context = f"trial {trial['trial_id']} in experiment {path}"
            config = trial["config"]
            # Tune saves a run that a Stopper or nothing ends with an empty criterion.
            require_stop_criterion(trial["stopping_criterion"])
            # Tune re-adds finished and skipped trials and validates their configs.
            require_resumable_sampling(config)
            saved_store = Path(config["_checkpoint_blob_store"]).resolve(strict=True)
            if saved_store != trusted_store:
                raise ValueError("saved trial uses a different checkpoint BlobStore")
            identity, directory = config["_sampling_seal"], config["_sampling_corpus_directory"]
            source = (identity, directory)
            if source not in verified:
                # Re-read the corpus even if placement previously verified it
                # in this process. Deduplicate only within this preflight.
                register_sampling_source(identity, directory)
                verified.add(source)

            status = trial["status"]
            if status == Trial.TERMINATED or not (
                resume_errored if status == Trial.ERROR else resume_unfinished
            ):
                continue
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
                with require_correction_checkpoint(
                    checkpoint.path, checkpoint.filesystem, config=config,
                    blob_store=trusted_store, resume=True,
                ):
                    pass
    except CorrectionSampleTimeoutError:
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
