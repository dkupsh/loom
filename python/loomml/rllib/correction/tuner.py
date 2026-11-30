"""Resume correction training only after verifying the saved trial sources."""

import json
import os
from copy import copy
from pathlib import Path

from ray import tune
from ray.train._internal.storage import get_fs_and_path
from ray.tune.execution.experiment_state import _find_newest_experiment_checkpoint
from ray.tune.experiment.trial import Trial

from .runner import CorrectionPPO
from .sampling import register_sampling_source
from .training_state import require_correction_checkpoint


class CorrectionTuneRestoreError(RuntimeError):
    """The saved correction experiment could not be verified for resume."""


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

        verified = set()
        for trial_json, runtime_metadata in trials:
            # Verify the plain JSON seal and source before decoding Tune objects.
            trial = json.loads(trial_json)
            context = f"trial {trial['trial_id']} in experiment {path}"
            config = trial["config"]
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
    except Exception as error:
        raise CorrectionTuneRestoreError(f"cannot verify correction Tune {context}: {error}") from error

    return tune.Tuner.restore(
        path,
        trainable=trainable,
        resume_unfinished=resume_unfinished,
        resume_errored=resume_errored,
        storage_filesystem=storage_filesystem,
    )
