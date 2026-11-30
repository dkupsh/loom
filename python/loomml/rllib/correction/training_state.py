"""BlobStore-backed checkpoint identity and ancestry for correction training."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import pickle

import numpy as np
import pyarrow.fs
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.core import (
    COMPONENT_LEARNER,
    COMPONENT_LEARNER_GROUP,
    COMPONENT_RL_MODULE,
    DEFAULT_MODULE_ID,
)
from ray.rllib.core.rl_module.rl_module import RLModule
from ray.rllib.utils.checkpoints import Checkpointable, try_import_msgpack

from loomml._core import BlobStore
from loomml.train import _corpus_codec as codec

from .curriculum_callbacks import COMPONENT_CURRICULUM
from .cursors import COMPONENT_EPISODE_CURSORS
from .sampling import parse_sampling_identity, require_matching_sampling_identity


COMPONENT_TRAINING_STATE = "correction_training_state"
LEARNER_COMPONENT = f"{COMPONENT_LEARNER_GROUP}/{COMPONENT_LEARNER}"
MODULE_COMPONENT = f"{LEARNER_COMPONENT}/{COMPONENT_RL_MODULE}/{DEFAULT_MODULE_ID}"
_SCHEMA = "loom.ml.correction_checkpoint 1.0"
_RECORD_LIMIT = 1024


class CorrectionCheckpointError(ValueError):
    """Checkpoint provenance or payload could not be verified or restored."""


@dataclass(frozen=True, slots=True)
class CheckpointIdentity:
    identity: str
    corpus_digest: str


@dataclass(frozen=True, slots=True)
class CheckpointProvenance:
    """Verified identities and corpus digests, newest checkpoint first."""

    chain: tuple[CheckpointIdentity, ...]

    @property
    def checkpoint_identity(self):
        return self.chain[0].identity


@dataclass(frozen=True, slots=True)
class VerifiedCorrectionCheckpoint:
    """The learner weights checked against the chain passed to export."""

    path: Path
    filesystem: pyarrow.fs.FileSystem
    provenance: CheckpointProvenance
    weights: dict
    saved_config: dict


class CorrectionTrainingState(Checkpointable):
    """Record the current lineage alongside the cursor and curriculum components."""

    def __init__(self, sampling_identity):
        parse_sampling_identity(sampling_identity)
        self._identity = sampling_identity
        self._provenance = None
        self._saving_identity = None

    @property
    def provenance(self):
        return self._provenance

    @contextmanager
    def saving(self, identity):
        self._saving_identity = identity
        try:
            yield
        finally:
            self._saving_identity = None

    def get_state(self, **kwargs):
        identity = self._saving_identity
        if identity is None and self._provenance is not None:
            identity = self._provenance.checkpoint_identity
        return {"sampling_identity": self._identity, "checkpoint_identity": identity}

    def set_state(self, state):
        raise CorrectionCheckpointError("checkpoint provenance requires a verified learner restore")

    def adopt_verified(self, provenance):
        self._provenance = provenance

    def get_ctor_args_and_kwargs(self):
        return (self._identity,), {}


def resolve_checkpoint_path(path, filesystem=None):
    path = os.fspath(path)
    if filesystem is None:
        filesystem, path = pyarrow.fs.FileSystem.from_uri(path)
    return Path(path), filesystem


def checkpoint_blob_store(directory, path, filesystem):
    if not directory or not Path(directory).is_absolute():
        raise CorrectionCheckpointError("use an independently configured absolute checkpoint BlobStore")
    store_root = Path(directory).resolve()
    if isinstance(filesystem, pyarrow.fs.LocalFileSystem) and path is not None:
        checkpoint = path.resolve()
        if store_root.is_relative_to(checkpoint) or checkpoint.is_relative_to(store_root):
            raise CorrectionCheckpointError("the checkpoint and provenance BlobStore must be separate")
    return BlobStore(str(store_root))


def learner_weights_digest(weights):
    if not isinstance(weights, dict) or not weights or any(type(key) is not str for key in weights):
        raise CorrectionCheckpointError("invalid correction checkpoint learner weights")
    digest = sha256()
    for name, value in sorted(weights.items()):
        # The pinned RLlib converts zero-dimensional tensors to scalars.
        if not isinstance(value, (np.ndarray, np.generic, bool, int, float, complex)):
            raise CorrectionCheckpointError(f"invalid correction checkpoint tensor {name!r}")
        array = np.asarray(value)
        if array.dtype.kind not in "biufc":
            raise CorrectionCheckpointError(f"invalid correction checkpoint tensor {name!r}")
        dtype = array.dtype.newbyteorder("<")
        digest.update(codec.canonical_bytes([name, dtype.str, array.shape, array.nbytes]))
        digest.update(array.astype(dtype, copy=False).tobytes(order="C"))
    return digest.hexdigest()


def checkpoint_record(sampling_identity, weights_digest, parent):
    return codec.canonical_bytes({
        "schema": _SCHEMA,
        "sampling_identity": sampling_identity,
        "corpus_digest": parse_sampling_identity(sampling_identity).corpus_digest,
        "weights_digest": weights_digest,
        "parent_checkpoint_identity": parent,
    })


def verify_checkpoint_chain(store, identity, sampling_identity, *, weights_digest=None):
    chain = []
    visited = set()
    while identity is not None:
        try:
            codec.hex_digest(identity)
            if identity in visited:
                raise CorrectionCheckpointError("cyclic correction checkpoint provenance")
            raw = store.get(identity, _RECORD_LIMIT)
            record = codec.decode_json(raw)
            saved_seal = record["sampling_identity"]
            active_corpus = parse_sampling_identity(sampling_identity).corpus_digest
            if record["corpus_digest"] != active_corpus:
                raise CorrectionCheckpointError("checkpoint lineage carries a different corpus digest")
            require_matching_sampling_identity(sampling_identity, saved_seal)
            recorded_weights = record["weights_digest"]
            codec.hex_digest(recorded_weights)
            if weights_digest is not None and weights_digest != recorded_weights:
                raise CorrectionCheckpointError("checkpoint learner weights differ from the published identity")
            parent = record["parent_checkpoint_identity"]
            if raw != checkpoint_record(saved_seal, recorded_weights, parent):
                raise CorrectionCheckpointError("invalid published correction checkpoint identity")
        except (OSError, TypeError, KeyError, ValueError) as error:
            raise CorrectionCheckpointError(f"cannot verify correction checkpoint {identity}: {error}") from error
        chain.append(CheckpointIdentity(identity, active_corpus))
        visited.add(identity)
        identity = parent
        weights_digest = None
    if not chain:
        raise CorrectionCheckpointError("correction checkpoint requires a published identity")
    return CheckpointProvenance(tuple(chain))


def checkpoint_state_file(path, filesystem, *, state_name=Checkpointable.STATE_FILE_NAME):
    filename = path / state_name
    candidates = [str(filename.with_suffix(suffix)) for suffix in (".msgpack", ".pkl")]
    for info in filesystem.get_file_info(candidates):
        if info.is_file:
            return info.path
    raise CorrectionCheckpointError(f"full correction checkpoint requires {path.name} state")


def read_checkpoint_state(filename, filesystem):
    with filesystem.open_input_stream(filename) as stream:
        if filename.endswith(".msgpack"):
            return try_import_msgpack(error=True).load(stream, strict_map_key=False)
        return pickle.load(stream)


def require_correction_checkpoint(path, filesystem=None, *, config=None, blob_store=None):
    """Verify a trusted RLlib checkpoint against an independently supplied BlobStore."""
    path, filesystem = resolve_checkpoint_path(path, filesystem)
    training = checkpoint_state_file(path / COMPONENT_TRAINING_STATE, filesystem)
    curriculum = checkpoint_state_file(path / COMPONENT_CURRICULUM, filesystem)
    checkpoint_state_file(path / COMPONENT_EPISODE_CURSORS, filesystem)
    checkpoint_state_file(path, filesystem, state_name=Algorithm.STATE_FILE_NAME)
    with filesystem.open_input_stream(str(path / Checkpointable.CLASS_AND_CTOR_ARGS_FILE_NAME)) as stream:
        (saved_config,), _ = pickle.load(stream)["ctor_args_and_kwargs"]
    saved_identity = saved_config.get("_sampling_seal")
    if config is not None:
        require_matching_sampling_identity(config.get("_sampling_seal"), saved_identity)
        num_slots = config.get("num_env_runners")
        if num_slots is not None and num_slots != saved_config["num_env_runners"]:
            raise CorrectionCheckpointError("checkpoint correction logical runner slots differ from the run")
    state = read_checkpoint_state(training, filesystem)
    if not isinstance(state, dict) or set(state) != {"sampling_identity", "checkpoint_identity"}:
        raise CorrectionCheckpointError("invalid correction checkpoint training state")
    require_matching_sampling_identity(saved_identity, state["sampling_identity"])
    require_matching_sampling_identity(
        saved_identity, read_checkpoint_state(curriculum, filesystem)["sampling_identity"],
    )
    for component in (COMPONENT_LEARNER_GROUP, LEARNER_COMPONENT):
        checkpoint_state_file(path / component, filesystem)
    checkpoint_state_file(
        (path / MODULE_COMPONENT).parent, filesystem, state_name=RLModule.STATE_FILE_NAME,
    )
    module_file = checkpoint_state_file(
        path / MODULE_COMPONENT, filesystem, state_name=RLModule.STATE_FILE_NAME,
    )
    if blob_store is None and config is not None:
        blob_store = config.get("_checkpoint_blob_store")
    store = checkpoint_blob_store(blob_store, path, filesystem)
    weights = read_checkpoint_state(module_file, filesystem)
    provenance = verify_checkpoint_chain(
        store, state["checkpoint_identity"], saved_identity, weights_digest=learner_weights_digest(weights),
    )
    return VerifiedCorrectionCheckpoint(path, filesystem, provenance, weights, saved_config)
