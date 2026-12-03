"""Validated sampling inputs and the native environment that consumes them."""

from collections import namedtuple
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from loomml._core import correction as native
from loomml.env.correction import CorrectionEnv
from loomml.train import _corpus_codec as codec
from loomml.train.corpus import CorrectionCorpus, Split

from .curriculum import CorrectionCurriculum, CurriculumStage
from .cursors import call_episode_cursor


class CorrectionCurriculumBinding(
    namedtuple("CorrectionCurriculumBinding", ("corpus_digest", "environment_fingerprint"))
):
    """The corpus and environment identities of a prepared curriculum."""

    __slots__ = ()

    def __new__(cls, corpus_digest, environment_fingerprint):
        if (
            type(corpus_digest) is not str
            or len(corpus_digest) != 64
            or any(digit not in "0123456789abcdef" for digit in corpus_digest)
            or type(environment_fingerprint) is not bytes
            or len(environment_fingerprint) != 32
        ):
            raise ValueError("invalid correction curriculum identity")
        return super().__new__(cls, corpus_digest, environment_fingerprint)


def encode_sampling_identity(curriculum):
    if type(curriculum) is not CorrectionCurriculumBinding:
        raise TypeError("correction sampling requires a typed curriculum binding")
    binding = CorrectionCurriculumBinding(*curriculum)
    return binding.corpus_digest + binding.environment_fingerprint.hex()


def parse_sampling_identity(identity):
    if type(identity) is not str or len(identity) != 128:
        raise ValueError("invalid correction sampling seal identity")
    return CorrectionCurriculumBinding(identity[:64], codec.hex_digest(identity[64:]))


def sampling_identity_metadata(identity):
    binding = parse_sampling_identity(identity)
    record = {
        "corpus_digest": binding.corpus_digest,
        "environment_fingerprint": binding.environment_fingerprint.hex(),
    }
    return {**record, "curriculum": record.copy()}


def require_matching_sampling_identity(expected, saved):
    """Refuse a checkpoint from a different sealed sampling run."""
    parse_sampling_identity(expected)
    parse_sampling_identity(saved)
    if saved != expected:
        raise ValueError("checkpoint sampling seal differs from the running seal")


def _open_sealed_manifest(identity, directory):
    """Check a corpus's manifests against the seal and project its Train config."""
    binding = parse_sampling_identity(identity)
    if type(directory) is not str or not Path(directory).is_absolute():
        raise ValueError("correction sampling requires an absolute corpus directory")
    corpus = CorrectionCorpus.open(directory)
    if corpus.digest != binding.corpus_digest:
        raise ValueError("correction sampling source differs from the sealed corpus digest")
    manifest = corpus.manifest(Split.TRAIN)
    view = native.EnvironmentView.project(codec.decode_config(
        codec.decode_json(manifest.canonical_bytes)["config"]
    ))
    if view.identity.fingerprint != binding.environment_fingerprint:
        raise ValueError("correction sampling source differs from the sealed environment fingerprint")
    return view, manifest


def adopt_sampling_source(identity, directory):
    view, manifest = _open_sealed_manifest(identity, directory)
    adopted = manifest.adopt(directory)
    if view.identity != adopted.identity:
        raise ValueError("correction environment config differs from the adopted corpus")
    return view, adopted, manifest


# Each process caches the curriculum of a source whose manifests match the
# seal. A source is verified only in a process that adopted it.
_sealed_curricula = {}
_verified_sources = set()


def register_sampling_source(identity, directory, *, environment_identity=None):
    view, _, manifest = adopt_sampling_source(identity, directory)
    if environment_identity is not None and environment_identity != view.identity:
        raise ValueError("correction environment config differs from the adopted corpus")
    _sealed_curricula[identity, directory] = CorrectionCurriculum(manifest)
    _verified_sources.add((identity, directory))
    return manifest


def adopt_saved_sampling_source(config):
    """Adopt the source a saved config names before a fresh driver restores it.

    The source is re-read even if this process verified it earlier.
    """
    identity, directory = config.get("_sampling_seal"), config.get("_sampling_corpus_directory")
    register_sampling_source(identity, directory)
    return identity, directory


def seal_sampling(corpus_directory, environment_config, curriculum):
    if type(environment_config) is not native.ConfigBytes:
        raise TypeError("correction sampling requires native environment config bytes")
    identity = encode_sampling_identity(curriculum)
    environment_identity = native.EnvironmentView.project(environment_config).identity
    directory = str(Path(corpus_directory).resolve(strict=True))
    manifest = register_sampling_source(identity, directory, environment_identity=environment_identity)
    return identity, directory, manifest


def require_sampling_identity(config):
    identity = getattr(config, "sampling_seal", None)
    if identity is None:
        raise ValueError("seal correction sampling before building learners")
    parse_sampling_identity(identity)
    if config.env is not SealedCorrectionEnv:
        raise ValueError("correction sampling requires the sealed environment")
    return identity


def require_sampling_source(config):
    """Check the seal against the source's manifests and root files.

    Env runners adopt the source before they sample, so a process that only
    reads the Train manifest checks its root files without replaying them.
    """
    identity = require_sampling_identity(config)
    directory = config.sampling_corpus_directory
    if type(directory) is not str or (identity, directory) not in _sealed_curricula:
        _, manifest = _open_sealed_manifest(identity, directory)
        manifest.check_root_files(directory)
        _sealed_curricula[identity, directory] = CorrectionCurriculum(manifest)
    return directory


def require_verified_sampling_source(config):
    """Adopt the source in this process unless it already has."""
    identity = require_sampling_identity(config)
    directory = config.sampling_corpus_directory
    if type(directory) is not str or (identity, directory) not in _verified_sources:
        register_sampling_source(identity, directory)
    return directory


def require_sampling_curriculum(config):
    directory = require_sampling_source(config)
    return _sealed_curricula[config.sampling_seal, directory]


@dataclass(frozen=True, slots=True)
class TrainRunnerInputs:
    """Runtime arguments sent only to the algorithm's Train actors."""

    identity: str
    corpus_directory: str
    cursor_handle: object

    def __call__(self, context):
        return SealedCorrectionEnv(context)


_environment_inputs = ContextVar("correction_environment_inputs")


class SealedCorrectionEnv(CorrectionEnv):
    """The training slot uses only the adopted manifest and projected config."""

    def __init__(self, context):
        self._view, self._corpus, self._cursors = _environment_inputs.get()
        self._worker_index = context.worker_index
        self._identity = self._view.identity
        self._distribution = None
        self.curriculum_stage = CurriculumStage.FOUNDATION
        self._reserved_index = None
        cursor = call_episode_cursor(self._cursors.peek, self._worker_index)
        super().__init__(self._make_native(cursor))

    def _make_native(self, cursor):
        return native.Environment(
            self._view,
            self._corpus,
            native.Split.TRAIN,
            native.EpisodeId(*cursor),
            self._identity,
        )

    @property
    def next_episode(self):
        """Native cursor for the next successful reset of this slot."""
        return self._environment.next_episode

    def install_distribution(self, support, draw):
        """Install this slot's Train root distribution from a runner callback."""
        if self._distribution is not None:
            raise ValueError("the sealed Train root distribution is already installed")
        support = tuple(support)
        self._environment.install_distribution(
            self._identity, native.Split.TRAIN, support, draw
        )
        self._distribution = support, draw

    def reset(self, *, seed=None, options=None):
        # Commit before invoking the draw. A process that dies after receiving
        # its reservation cannot replay that episode ID in its replacement.
        cursor, self.curriculum_stage = call_episode_cursor(
            self._cursors.reserve_with_stage, self._worker_index
        )
        self._reserved_index = cursor[-1]
        if cursor[-1] != self.next_episode.local_episode_index:
            # The driver may have restored an advanced cursor after this
            # runner was constructed.
            environment = self._make_native(cursor)
            if self._distribution is not None:
                environment.install_distribution(
                    self._identity, native.Split.TRAIN, *self._distribution
                )
            self._environment = environment
        return super().reset(seed=seed, options=options)

    def complete_episode(self, success):
        call_episode_cursor(
            self._cursors.complete, self._worker_index, self._reserved_index, success
        )
