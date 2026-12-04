"""Authenticated checkpoints for sealed correction training."""

from dataclasses import dataclass, replace
from hashlib import file_digest, sha256
import json
from math import isfinite
import os
from pathlib import Path
import pickle
from struct import pack
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.fs
import torch
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.ppo.ppo_learner import COMPONENT_PPO_CONTROL
from ray.rllib.core import (
    COMPONENT_LEARNER,
    COMPONENT_LEARNER_GROUP,
    COMPONENT_OPTIMIZER,
    COMPONENT_RL_MODULE,
    DEFAULT_MODULE_ID,
)
from ray.rllib.core.rl_module.rl_module import RLModule
from ray.rllib.utils.checkpoints import Checkpointable, try_import_msgpack

from loomml._core import BlobStore
from loomml.train import _corpus_codec as codec

from .curriculum_callbacks import COMPONENT_CURRICULUM
from .cursors import COMPONENT_EPISODE_CURSORS
from .sampling import (
    CorrectionRunFormatError,
    CorrectionSampleTimeoutError,
    check_run_source,
    parse_sampling_identity,
    require_matching_sampling_identity,
    require_resumable_sampling,
    saved_sampling_source,
    saved_start_directory,
)


COMPONENT_TRAINING_STATE = "correction_training_state"
LEARNER_COMPONENT = f"{COMPONENT_LEARNER_GROUP}/{COMPONENT_LEARNER}"
MODULE_COMPONENT = f"{LEARNER_COMPONENT}/{COMPONENT_RL_MODULE}/{DEFAULT_MODULE_ID}"
CHECKPOINT_MANIFEST = "correction_checkpoint.json"
_SCHEMA = "loom.ml.correction_checkpoint 2.0"
_RECORD_LIMIT = 1 << 20
_COPY_CHUNK = 1 << 20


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
    """An authenticated snapshot and the exact weights to be restored or exported.

    `saved_class` is the algorithm class the checkpoint was saved by, which
    RLlib's Algorithm constructor built from `saved_config` alone; for a Tune
    trial, it is the class that Ray's actor class wraps.
    `resume_source` is the sealed source a resume verification checked, and
    None for any other verification. Only a snapshot verified for resume
    may feed a full restore.
    """

    _directory: TemporaryDirectory
    provenance: CheckpointProvenance
    weights: dict
    weights_digest: str
    saved_config: dict
    learner_state: dict
    saved_class: type
    resume_source: tuple | None

    @property
    def path(self):
        return Path(self._directory.name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._directory.cleanup()


class CorrectionTrainingState(Checkpointable):
    """Record the seal alongside the cursor and curriculum components."""

    def __init__(self, sampling_identity):
        parse_sampling_identity(sampling_identity)
        self._identity = sampling_identity
        self._provenance = None

    @property
    def provenance(self):
        return self._provenance

    def get_state(self, **kwargs):
        return {"sampling_identity": self._identity}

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
    while isinstance(filesystem, pyarrow.fs.SubTreeFileSystem) and path is not None:
        path = Path(filesystem.base_path) / path
        filesystem = filesystem.base_fs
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
        _hash_tensor(digest, name, value)
    return digest.hexdigest()


def _hash_tensor(digest, name, value):
    array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
    if not isinstance(array, np.ndarray) or array.dtype.kind not in "biufc":
        raise CorrectionCheckpointError(f"invalid correction checkpoint tensor {name!r}")
    dtype = array.dtype.newbyteorder("<")
    digest.update(codec.canonical_bytes([name, dtype.str, array.shape, array.nbytes]))
    digest.update(array.astype(dtype, copy=False).tobytes(order="C"))


def optimizer_state_digest(state):
    """Hash optimizer buffers and the exact types and values of their metadata."""
    digest = sha256()

    def update(value):
        if isinstance(value, (np.ndarray, torch.Tensor)):
            _hash_tensor(digest, None, value)
        elif isinstance(value, dict):
            if any(type(key) not in (str, int) for key in value):
                raise CorrectionCheckpointError("invalid correction optimizer state key")
            digest.update(codec.canonical_bytes(["dict", len(value)]))
            for key in sorted(value, key=codec.canonical_bytes):
                update(key)
                update(value[key])
        elif type(value) in (list, tuple):
            digest.update(codec.canonical_bytes([type(value).__name__, len(value)]))
            for item in value:
                update(item)
        elif type(value) is float:
            digest.update(b'["float"]')
            digest.update(pack("<d", value))
        elif value is None or type(value) in (bool, int, str):
            digest.update(codec.canonical_bytes(["scalar", value]))
        else:
            raise CorrectionCheckpointError("invalid correction optimizer state value")

    update(state)
    return digest.hexdigest()


def checkpoint_record(sampling_identity, weights_digest, parent, files):
    return codec.canonical_bytes({
        "schema": _SCHEMA,
        "sampling_identity": sampling_identity,
        "corpus_digest": parse_sampling_identity(sampling_identity).corpus_digest,
        "weights_digest": weights_digest,
        "parent_checkpoint_identity": parent,
        "files": files,
    })


def verify_checkpoint_chain(store, identity, sampling_identity):
    corpus = parse_sampling_identity(sampling_identity).corpus_digest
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
            if record["corpus_digest"] != corpus:
                raise CorrectionCheckpointError("checkpoint lineage carries a different corpus digest")
            require_matching_sampling_identity(sampling_identity, saved_seal)
            weights_digest = record["weights_digest"]
            codec.hex_digest(weights_digest)
            parent = record["parent_checkpoint_identity"]
            files = record["files"]
            _validate_file_index(files)
            if raw != checkpoint_record(saved_seal, weights_digest, parent, files):
                raise CorrectionCheckpointError("invalid published correction checkpoint identity")
        except (OSError, TypeError, KeyError, ValueError) as error:
            raise CorrectionCheckpointError(f"cannot verify correction checkpoint {identity}: {error}") from error
        chain.append(CheckpointIdentity(identity, corpus))
        visited.add(identity)
        identity = parent
    if not chain:
        raise CorrectionCheckpointError("correction checkpoint requires a published identity")
    return CheckpointProvenance(tuple(chain))


def _validate_file_index(files):
    if not isinstance(files, dict) or not files:
        raise CorrectionCheckpointError("invalid correction checkpoint file index")
    for name, digest in files.items():
        relative = Path(name)
        if (
            relative.is_absolute() or relative.as_posix() != name or ".." in relative.parts
            or not relative.parts or name == CHECKPOINT_MANIFEST or name == "_dict_checkpoint.pkl"
        ):
            raise CorrectionCheckpointError(f"invalid correction checkpoint payload name {name!r}")
        codec.hex_digest(digest)


def _payload_files(path, filesystem):
    selector = pyarrow.fs.FileSelector(str(path), recursive=True)
    return {
        Path(info.path).relative_to(path).as_posix()
        for info in filesystem.get_file_info(selector)
        if info.is_file and Path(info.path) != path / CHECKPOINT_MANIFEST
    }


def checkpoint_payload_digests(path, filesystem):
    files = {}
    for name in sorted(_payload_files(path, filesystem)):
        with filesystem.open_input_stream(str(path / name)) as stream:
            files[name] = file_digest(stream, "sha256").hexdigest()
    _validate_file_index(files)
    return files


def require_empty_checkpoint_directory(path, filesystem):
    selector = pyarrow.fs.FileSelector(str(path), allow_not_found=True)
    if filesystem.get_file_info(selector):
        raise CorrectionCheckpointError("correction checkpoint destination must be empty")


def read_saved_learner_weights(path, filesystem, *, use_msgpack):
    suffix = ".msgpack" if use_msgpack else ".pkl"
    leaf = path / MODULE_COMPONENT / (RLModule.STATE_FILE_NAME + suffix)
    with filesystem.open_input_stream(str(leaf)) as stream:
        return _decode_state(stream, suffix)


def _copy_authenticated_payload(path, filesystem, directory, files):
    actual = _payload_files(path, filesystem)
    missing = files.keys() - actual
    unlisted = actual - files.keys()
    if missing or unlisted:
        raise CorrectionCheckpointError(
            f"correction checkpoint payload files missing {sorted(missing)}, unlisted {sorted(unlisted)}"
        )
    for name, expected in files.items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256()
        with filesystem.open_input_stream(str(path / name)) as source, target.open("xb") as snapshot:
            while chunk := source.read(_COPY_CHUNK):
                digest.update(chunk)
                snapshot.write(chunk)
        if digest.hexdigest() != expected:
            raise CorrectionCheckpointError(f"correction checkpoint payload digest differs for {name}")


def _state_file(directory, name=Checkpointable.STATE_FILE_NAME):
    candidates = [directory / (name + suffix) for suffix in (".msgpack", ".pkl")]
    found = [path for path in candidates if path.is_file()]
    if len(found) != 1:
        raise CorrectionCheckpointError(f"full correction checkpoint requires one {directory.name} state file")
    return found[0]


def _read_checkpoint_state(path):
    try:
        with path.open("rb") as stream:
            return _decode_state(stream, path.suffix)
    except Exception as error:
        raise CorrectionCheckpointError(f"cannot decode correction checkpoint payload {path.name}: {error}") from error


def _decode_state(stream, suffix):
    if suffix == ".msgpack":
        return try_import_msgpack(error=True).load(stream, strict_map_key=False)
    return pickle.load(stream)


def _require_resume_state(state):
    if not isinstance(state, dict) or COMPONENT_RL_MODULE in state:
        raise CorrectionCheckpointError("invalid correction checkpoint learner state")
    optimizers = state.get(COMPONENT_OPTIMIZER)
    if not isinstance(optimizers, dict) or not optimizers:
        raise CorrectionCheckpointError("full correction checkpoint requires optimizer state")
    for optimizer in optimizers.values():
        if (
            not isinstance(optimizer, dict) or optimizer.get("module_id") != DEFAULT_MODULE_ID
            or not isinstance(optimizer.get("state"), dict)
            or not isinstance(optimizer["state"].get("state"), dict)
            or not isinstance(optimizer["state"].get("param_groups"), list)
            or not optimizer["state"].get("param_groups")
        ):
            raise CorrectionCheckpointError("invalid correction checkpoint optimizer state")

    control = state.get(COMPONENT_PPO_CONTROL)
    if (
        not isinstance(control, dict) or set(control) != {"kl_coeff", "entropy_coeff"}
        or any(
            not isinstance(values, dict) or set(values) != {DEFAULT_MODULE_ID}
            or type(values[DEFAULT_MODULE_ID]) not in {float, int}
            or not isfinite(values[DEFAULT_MODULE_ID])
            for values in control.values()
        )
    ):
        raise CorrectionCheckpointError("full correction checkpoint requires PPO control state")


def _require_constructor_contract(saved_class, args, kwargs):
    """Return the algorithm class a checkpoint was saved by, requiring the
    only constructor a resume rebuilds: RLlib Algorithm's own, with no other
    __init__ or custom __new__, which the checkpoint records as the saved
    config as the one positional argument and no keywords.

    A Tune trial's checkpoint records the actor class Ray derived from the
    algorithm class, whose every method Ray wraps for tracing; the contract
    applies to, and a resume constructs, the algorithm class it wraps.
    """
    if not isinstance(saved_class, type):
        raise CorrectionCheckpointError("invalid correction checkpoint constructor state")
    algorithm_class = saved_class.__dict__.get("__ray_actor_class__", saved_class)
    if not (isinstance(algorithm_class, type)
            and algorithm_class.__init__ is Algorithm.__init__
            and algorithm_class.__new__ is object.__new__
            and isinstance(args, tuple) and len(args) == 1 and isinstance(args[0], dict)
            and kwargs == {}):
        raise CorrectionCheckpointError(
            f"correction checkpoint algorithm {saved_class.__qualname__} is not constructed by "
            "RLlib's Algorithm constructor from its saved config alone: no other __init__ or "
            "__new__, the config as the one positional argument, and no keywords")
    return algorithm_class


def _verify_checkpoint_states(root, files, seal, weights_digest):
    constructor = root / Checkpointable.CLASS_AND_CTOR_ARGS_FILE_NAME
    algorithm = _state_file(root, Algorithm.STATE_FILE_NAME)
    training = _state_file(root / COMPONENT_TRAINING_STATE)
    curriculum = _state_file(root / COMPONENT_CURRICULUM)
    _state_file(root / COMPONENT_EPISODE_CURSORS)
    _state_file(root / COMPONENT_LEARNER_GROUP)
    learner = _state_file(root / LEARNER_COMPONENT)
    _state_file((root / MODULE_COMPONENT).parent, RLModule.STATE_FILE_NAME)
    module = _state_file(root / MODULE_COMPONENT, RLModule.STATE_FILE_NAME)
    retained = {constructor, algorithm, training, curriculum, learner, module}
    decoded = {}
    for name in files:
        path = root / name
        if path.suffix in {".pkl", ".msgpack"}:
            value = _read_checkpoint_state(path)
            if path in retained:
                decoded[path] = value
        elif path.suffix == ".json":
            with path.open("rb") as stream:
                if not isinstance(json.load(stream), dict):
                    raise CorrectionCheckpointError(f"invalid correction checkpoint metadata {name}")
    ctor_args, ctor_kwargs = decoded[constructor]["ctor_args_and_kwargs"]
    saved_class = _require_constructor_contract(decoded[constructor]["class"], ctor_args, ctor_kwargs)
    saved_config, = ctor_args
    require_matching_sampling_identity(seal, saved_config["_sampling_seal"])
    if decoded[training] != {"sampling_identity": seal}:
        raise CorrectionCheckpointError("invalid correction checkpoint training state")
    require_matching_sampling_identity(seal, decoded[curriculum]["sampling_identity"])
    if not isinstance(decoded[algorithm], dict) or any(
        name in decoded[algorithm] for name in (COMPONENT_LEARNER_GROUP, COMPONENT_TRAINING_STATE)
    ):
        raise CorrectionCheckpointError("invalid correction checkpoint Algorithm state")
    weights = decoded[module]
    if learner_weights_digest(weights) != weights_digest:
        raise CorrectionCheckpointError("checkpoint learner weights differ from the published identity")
    return saved_config, weights, decoded[learner], saved_class


def _require_run_slots(saved_config, config):
    slots = config.get("num_env_runners")
    if slots is not None and slots != saved_config["num_env_runners"]:
        raise CorrectionCheckpointError("checkpoint correction logical runner slots differ from the run")


def require_resume(verified, config, checked_sources=None):
    """Return the snapshot verified to resume the run `config` names.

    The run must carry the snapshot's seal, logical runner slots, and sampling
    mode, and the snapshot must hold resumable learner state. The run's source
    must still admit the Train and Validation starts that the learners and
    Validation ranking restore. A caller verifying several checkpoints passes one
    `checked_sources` set, so each distinct source is checked once.
    """
    saved_config = verified.saved_config
    require_matching_sampling_identity(config.get("_sampling_seal"), saved_config["_sampling_seal"])
    _require_run_slots(saved_config, config)
    require_resumable_sampling(saved_config, config)
    _require_resume_state(verified.learner_state)
    # A resume continues the saved run, so the saved config must record its
    # start directory whichever config names the source.
    saved_start_directory(saved_config)
    source = saved_sampling_source(config)
    if checked_sources is None or source not in checked_sources:
        check_run_source(*source)
        if checked_sources is not None:
            checked_sources.add(source)
    return replace(verified, resume_source=source)


def require_correction_checkpoint(path, filesystem=None, *, config=None, blob_store=None, resume=False,
                                  checked_sources=None):
    """Authenticate every payload byte before decoding any checkpoint state.

    A `config` naming the run must carry the checkpoint's seal and logical
    runner slots. A resume verification also runs `require_resume` against
    `config`, or the saved config when none is given.
    """
    try:
        path, filesystem = resolve_checkpoint_path(path, filesystem)
        if blob_store is None and config is not None:
            blob_store = config.get("_checkpoint_blob_store")
        store = checkpoint_blob_store(blob_store, path, filesystem)
        with filesystem.open_input_stream(str(path / CHECKPOINT_MANIFEST)) as stream:
            raw = stream.read(_RECORD_LIMIT + 1)
        if len(raw) > _RECORD_LIMIT:
            raise CorrectionCheckpointError("correction checkpoint manifest exceeds its size limit")
        identity = sha256(raw).hexdigest()
        manifest = codec.decode_json(raw)
        seal = manifest["sampling_identity"]
        if config is not None:
            require_matching_sampling_identity(config.get("_sampling_seal"), seal)
        provenance = verify_checkpoint_chain(store, identity, seal)
        files = manifest["files"]
        weights_digest = manifest["weights_digest"]
        directory = TemporaryDirectory(prefix="loom-correction-checkpoint-")
        try:
            snapshot = Path(directory.name)
            _copy_authenticated_payload(path, filesystem, snapshot, files)
            (snapshot / CHECKPOINT_MANIFEST).write_bytes(raw)
            saved_config, weights, learner_state, saved_class = _verify_checkpoint_states(
                snapshot, files, seal, weights_digest)
            verified = VerifiedCorrectionCheckpoint(
                directory, provenance, weights, weights_digest, saved_config, learner_state,
                saved_class, None,
            )
            if resume:
                return require_resume(verified, saved_config if config is None else config,
                                      checked_sources)
            if config is not None:
                _require_run_slots(saved_config, config)
            return verified
        except BaseException:
            directory.cleanup()
            raise
    except (CorrectionCheckpointError, CorrectionRunFormatError, CorrectionSampleTimeoutError):
        raise
    except Exception as error:
        raise CorrectionCheckpointError(f"cannot verify correction checkpoint: {error}") from error
