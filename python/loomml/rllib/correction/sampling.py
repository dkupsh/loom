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


class CorrectionSampleTimeoutError(ValueError):
    """A correction run would let RLlib drop the episodes of late sample calls."""


def require_untimed_sampling(sample_timeout_s, *, saved):
    """Refuse an RLlib sample timeout in a new or a saved correction run.

    RLlib drops the episodes of a call that misses the timeout, while the
    runner still completes it. A saved run with a timeout is not resumed.
    """
    if sample_timeout_s is None:
        return
    if saved:
        raise CorrectionSampleTimeoutError(
            f"the saved correction run sets sample_timeout_s={sample_timeout_s!r}, which drops "
            "late sample calls; start a new run instead of resuming it"
        )
    raise CorrectionSampleTimeoutError(
        "correction sampling waits for every sample call: sample_timeout_s must be None, "
        f"not {sample_timeout_s!r}; Tune's time_budget_s bounds a stalled run"
    )


class CorrectionWeightSyncError(ValueError):
    """Correction env runners would sample without the learner's weights."""


def require_runner_weight_sync(config):
    """Refuse a run whose env runners could sample without the learner's weights.

    RLlib sends the learner's initial weights to the env runners only within
    its state sync, which it skips when a run neither merges nor broadcasts
    env runner states. Every weight sync is an asynchronous `set_state`
    request that RLlib drops for an env runner at its in-flight request
    limit, so the limit must admit one. A runner's sample calls then follow
    its `set_state` in the actor's call order. A training step's own install
    waits a health probe timeout for each runner's acknowledgement, so the
    timeout must be positive. Otherwise the runners would act and record
    GAE's critic values with stale weights.
    """
    merges = config.merge_env_runner_states is True or (
        config.merge_env_runner_states == "training_only"
    )
    if not (merges or config.broadcast_env_runner_states):
        raise CorrectionWeightSyncError(
            "correction env runners record GAE's critic values with the learner's weights: "
            "merge_env_runner_states or broadcast_env_runner_states must stay enabled"
        )
    if config.max_requests_in_flight_per_env_runner < 1:
        raise CorrectionWeightSyncError(
            "correction env runners record GAE's critic values with the learner's weights: "
            "max_requests_in_flight_per_env_runner must be at least 1, not "
            f"{config.max_requests_in_flight_per_env_runner!r}"
        )
    if not config.env_runner_health_probe_timeout_s > 0:
        raise CorrectionWeightSyncError(
            "correction env runners acknowledge weight installs within the health probe "
            "timeout: env_runner_health_probe_timeout_s must be positive, not "
            f"{config.env_runner_health_probe_timeout_s!r}"
        )


def adopt_sampling_source(identity, directory):
    binding = parse_sampling_identity(identity)
    corpus = CorrectionCorpus.open(directory)
    if corpus.digest != binding.corpus_digest:
        raise ValueError("correction sampling source differs from the sealed corpus digest")
    manifest = corpus.manifest(Split.TRAIN)
    view = native.EnvironmentView.project(codec.decode_config(
        codec.decode_json(manifest.canonical_bytes)["config"]
    ))
    if view.identity.fingerprint != binding.environment_fingerprint:
        raise ValueError("correction sampling source differs from the sealed environment fingerprint")
    adopted = manifest.adopt(directory)
    if view.identity != adopted.identity:
        raise ValueError("correction environment config differs from the adopted corpus")
    return view, adopted, manifest


# Each driver verifies source bytes before caching the derived curriculum.
_verified_sources = {}


def register_sampling_source(identity, directory, *, environment_identity=None):
    if type(directory) is not str or not Path(directory).is_absolute():
        raise ValueError("correction sampling requires an absolute corpus directory")
    view, _, manifest = adopt_sampling_source(identity, directory)
    if environment_identity is not None and environment_identity != view.identity:
        raise ValueError("correction environment config differs from the adopted corpus")
    _verified_sources[identity, directory] = CorrectionCurriculum(manifest)
    return manifest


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
    identity = require_sampling_identity(config)
    directory = config.sampling_corpus_directory
    if type(directory) is not str or (identity, directory) not in _verified_sources:
        register_sampling_source(identity, directory)
    return directory


def require_sampling_curriculum(config):
    directory = require_sampling_source(config)
    return _verified_sources[config.sampling_seal, directory]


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
