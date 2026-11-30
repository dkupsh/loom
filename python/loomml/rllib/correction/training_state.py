"""Checkpoint identity and ancestry for sealed correction training."""

import os
from pathlib import Path
import pickle

import pyarrow.fs
from ray.rllib.utils.checkpoints import Checkpointable, try_import_msgpack

from loomml.train._corpus_codec import hex_digest

from .curriculum_callbacks import COMPONENT_CURRICULUM
from .cursors import COMPONENT_EPISODE_CURSORS
from .sampling import parse_sampling_identity, require_matching_sampling_identity


COMPONENT_TRAINING_STATE = "correction_training_state"


class CorrectionTrainingState(Checkpointable):
    """Own lineage while the cursor and curriculum components own their state."""

    def __init__(self, sampling_identity):
        parse_sampling_identity(sampling_identity)
        self._identity = sampling_identity
        self._warm_start_corpus_digests = ()

    @property
    def warm_start_corpus_digests(self):
        return self._warm_start_corpus_digests

    def get_state(self, **kwargs):
        return {
            "sampling_identity": self._identity,
            "warm_start_corpus_digests": list(self.warm_start_corpus_digests),
        }

    def set_state(self, state):
        self._warm_start_corpus_digests = _require_lineage(self._identity, state)

    def record_warm_start(self, source_lineage):
        corpus = parse_sampling_identity(self._identity).corpus_digest
        state = self.get_state()
        state["warm_start_corpus_digests"].extend((*source_lineage, corpus))
        self.set_state(state)

    def get_ctor_args_and_kwargs(self):
        return (self._identity,), {}


def _require_lineage(identity, state):
    if not isinstance(state, dict):
        raise ValueError("invalid correction checkpoint training state")
    require_matching_sampling_identity(identity, state.get("sampling_identity"))
    lineage = state.get("warm_start_corpus_digests")
    if type(lineage) is not list or any(type(digest) is not str for digest in lineage):
        raise ValueError("invalid correction checkpoint warm-start lineage")
    corpus = parse_sampling_identity(identity).corpus_digest
    for digest in lineage:
        hex_digest(digest)
        if digest != corpus:
            raise ValueError("checkpoint warm-start lineage carries a different corpus digest")
    return tuple(lineage)


def _state_file(path, filesystem):
    base = path / Checkpointable.STATE_FILE_NAME
    candidates = [str(base.with_suffix(suffix)) for suffix in (".msgpack", ".pkl")]
    for info in filesystem.get_file_info(candidates):
        if info.is_file:
            return info.path
    raise ValueError(f"full correction checkpoint requires {path.name} state")


def _read_state(path, filesystem):
    with filesystem.open_input_stream(path) as stream:
        if path.endswith(".msgpack"):
            return try_import_msgpack(error=True).load(stream, strict_map_key=False)
        return pickle.load(stream)


def require_correction_checkpoint(path, filesystem=None, *, config=None):
    """Read and match the identity and lineage of a trusted Algorithm checkpoint."""
    path = os.fspath(path)
    if filesystem is None:
        filesystem, path = pyarrow.fs.FileSystem.from_uri(path)
    path = Path(path)
    training = _state_file(path / COMPONENT_TRAINING_STATE, filesystem)
    curriculum = _state_file(path / COMPONENT_CURRICULUM, filesystem)
    _state_file(path / COMPONENT_EPISODE_CURSORS, filesystem)
    with filesystem.open_input_stream(str(path / Checkpointable.CLASS_AND_CTOR_ARGS_FILE_NAME)) as stream:
        (saved_config,), _ = pickle.load(stream)["ctor_args_and_kwargs"]
    saved_identity = saved_config.get("_sampling_seal")
    if config is not None:
        require_matching_sampling_identity(config.get("_sampling_seal"), saved_identity)
        num_slots = config.get("num_env_runners")
        if num_slots is not None and num_slots != saved_config["num_env_runners"]:
            raise ValueError("checkpoint correction logical runner slots differ from the run")
    lineage = _require_lineage(saved_identity, _read_state(training, filesystem))
    require_matching_sampling_identity(saved_identity, _read_state(curriculum, filesystem)["sampling_identity"])
    return path, filesystem, lineage
