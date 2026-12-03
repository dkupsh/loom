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


class CorrectionRunFormatError(ValueError):
    """A record from an earlier run format, which this build cannot resume or export.

    No migration exists, so the only recovery is a new run.
    """

    def __init__(self, detail):
        super().__init__(f"{detail}; start a new run")


def _absolute_directory(directory, role):
    if type(directory) is not str or not Path(directory).is_absolute():
        raise ValueError(f"correction sampling requires an absolute {role} directory")
    return directory


def _sampling_source(identity, directory, start_directory):
    """Check the shape of a sealed source: seal, corpus, and start directory."""
    parse_sampling_identity(identity)
    return (identity, _absolute_directory(directory, "corpus"),
            _absolute_directory(start_directory, "start"))


def saved_start_directory(config):
    """The resolved start directory a saved run config records."""
    start_directory = config.get("_sampling_start_directory")
    if start_directory is None:
        raise CorrectionRunFormatError("correction run config records no start directory")
    return _absolute_directory(start_directory, "start")


def saved_sampling_source(config):
    """The sealed source a saved run config names."""
    return _sampling_source(config.get("_sampling_seal"), config.get("_sampling_corpus_directory"),
                            saved_start_directory(config))


def _open_sealed_corpus(identity, directory):
    """Read a corpus's manifests once, check them against the seal, and project Train's config."""
    binding = parse_sampling_identity(identity)
    corpus = CorrectionCorpus.open(directory)
    if corpus.digest != binding.corpus_digest:
        raise ValueError("correction sampling source differs from the sealed corpus digest")
    view = native.EnvironmentView.project(codec.decode_config(
        codec.decode_json(corpus.manifest(Split.TRAIN).canonical_bytes)["config"]
    ))
    if view.identity.fingerprint != binding.environment_fingerprint:
        raise ValueError("correction sampling source differs from the sealed environment fingerprint")
    return view, corpus


def adopt_sampling_source(identity, directory, start_directory):
    """Restore the sealed Train starts that a receipt admits. Nothing is replayed."""
    identity, directory, start_directory = _sampling_source(identity, directory, start_directory)
    view, corpus = _open_sealed_corpus(identity, directory)
    manifest = corpus.manifest(Split.TRAIN)
    adopted = manifest.adopt(directory, start_directory)
    if view.identity != adopted.identity:
        raise ValueError("correction environment config differs from the adopted corpus")
    return view, adopted, manifest


# Each process caches the curriculum of a source whose manifests, root files,
# and persisted starts match the seal.
_sealed_curricula = {}

# Training restores Train starts. Validation ranking and export restore
# Validation starts, so a run's driver refuses a source missing either.
_RUN_SPLITS = (Split.TRAIN, Split.VALIDATION)


def check_sampling_source(identity, directory, start_directory, splits=(Split.TRAIN,)):
    """Check a source's manifests, root files, and the start receipts of `splits`.

    Every split is checked against the one manifest snapshot whose digest
    matched the seal. Nothing is restored.
    """
    source = _sampling_source(identity, directory, start_directory)
    view, corpus = _open_sealed_corpus(identity, directory)
    for split in splits:
        corpus.manifest(split).check_starts(directory, start_directory)
    manifest = corpus.manifest(Split.TRAIN)
    _sealed_curricula[source] = CorrectionCurriculum(manifest)
    return view, manifest


def check_run_source(identity, directory, start_directory):
    """Check a run's whole source before its driver trains or resumes.

    The source is re-read even if this process checked it earlier.
    """
    return check_sampling_source(identity, directory, start_directory, _RUN_SPLITS)


def seal_sampling(corpus_directory, environment_config, curriculum, start_directory=None):
    """Seal a source. Starts default to the corpus directory, which the seal records."""
    if type(environment_config) is not native.ConfigBytes:
        raise TypeError("correction sampling requires native environment config bytes")
    identity = encode_sampling_identity(curriculum)
    environment_identity = native.EnvironmentView.project(environment_config).identity
    directory = str(Path(corpus_directory).resolve(strict=True))
    start_directory = str(Path(
        directory if start_directory is None else start_directory).resolve(strict=True))
    view, manifest = check_run_source(identity, directory, start_directory)
    if environment_identity != view.identity:
        raise ValueError("correction environment config differs from the sealed corpus")
    return identity, directory, start_directory, manifest


def require_sampling_identity(config):
    identity = getattr(config, "sampling_seal", None)
    if identity is None:
        raise ValueError("seal correction sampling before building learners")
    parse_sampling_identity(identity)
    if config.env is not SealedCorrectionEnv:
        raise ValueError("correction sampling requires the sealed environment")
    return identity


def _config_source(config):
    return _sampling_source(require_sampling_identity(config), config.sampling_corpus_directory,
                            config.sampling_start_directory)


def require_sampling_source(config):
    """Check the seal against the source's manifests, root files, and receipt once."""
    source = _config_source(config)
    if source not in _sealed_curricula:
        check_sampling_source(*source)
    return source[1]


def require_sampling_curriculum(config):
    require_sampling_source(config)
    return _sealed_curricula[_config_source(config)]


@dataclass(frozen=True, slots=True)
class TrainRunnerInputs:
    """Runtime arguments sent only to the algorithm's Train actors."""

    identity: str
    corpus_directory: str
    start_directory: str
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
