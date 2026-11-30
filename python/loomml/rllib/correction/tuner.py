"""Resume correction training only after verifying the saved trial sources."""

import json
import os

from ray import tune
from ray.train._internal.storage import get_fs_and_path
from ray.tune.execution.experiment_state import _find_newest_experiment_checkpoint

from .runner import CorrectionPPO
from .sampling import register_sampling_source


class CorrectionTuneRestoreError(RuntimeError):
    """The saved correction experiment could not be verified for resume."""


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
