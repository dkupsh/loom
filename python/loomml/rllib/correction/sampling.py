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
from .memory import RUNNER_MEMORY, EpisodeSteps, RunnerFootprint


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
        f"not {sample_timeout_s!r}; Tune's time_budget_s ends a stalled run"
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


def require_resumable_sampling(saved_config, restore_config=None):
    """Refuse resuming a saved correction run whose sampling would change.

    A run saved before the recipe recorded its sampling mode would resume
    under the current default instead of the mode it sampled with, and a
    `restore_config` under the other mode would switch it.
    """
    require_untimed_sampling(saved_config["sample_timeout_s"], saved=True)
    if "continuous_sampling" not in saved_config:
        raise ValueError(
            "the saved correction run predates its recorded sampling mode; "
            "start a new run instead of resuming it"
        )
    if restore_config is None:
        return
    if "continuous_sampling" not in restore_config:
        raise ValueError("the correction resume config does not record its sampling mode")
    saved_mode = saved_config["continuous_sampling"]
    if restore_config["continuous_sampling"] != saved_mode:
        raise ValueError(
            f"the saved correction run sampled with continuous_sampling={saved_mode}; "
            "resume it under the same sampling mode"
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


@dataclass(frozen=True)
class VerifiedSource:
    """What a process derives from one verified Train corpus."""

    curriculum: CorrectionCurriculum
    runner: RunnerFootprint


# Each process verifies source bytes before caching what it derives from them.
_verified_sources = {}


def register_sampling_source(identity, directory, *, environment_identity=None):
    if type(directory) is not str or not Path(directory).is_absolute():
        raise ValueError("correction sampling requires an absolute corpus directory")
    view, corpus, manifest = adopt_sampling_source(identity, directory)
    if environment_identity is not None and environment_identity != view.identity:
        raise ValueError("correction environment config differs from the adopted corpus")
    _verified_sources[identity, directory] = VerifiedSource(
        CorrectionCurriculum(manifest), runner_footprint(view, corpus, manifest)
    )
    return manifest


def runner_footprint(view, corpus, manifest):
    """The facts of a Train corpus that bound its env runners' memory.

    Roots of one problem share its graph up to the traversal nodes of their
    routes, so one root per problem, the first by digest, measures it.
    """
    rows = codec.decode_json(manifest.canonical_bytes)["admitted"]
    roots = {}
    for row in sorted(rows, key=lambda row: row["root_file_sha256"]):
        roots.setdefault(codec.canonical_bytes(row["problem"]), row["root_file_sha256"])
    environment = native.Environment(
        view, corpus, native.Split.TRAIN, native.EpisodeId(0, 0, 0, 0), view.identity
    )
    nodes = {
        problem: len(environment.reset(codec.hex_digest(root))[0]["node_kind"])
        for problem, root in roots.items()
    }
    return RunnerFootprint(
        nodes=max(nodes.values()),
        episodes=episode_steps(view, manifest),
        problem_nodes=sum(nodes.values()),
        root_nodes=sum(nodes[codec.canonical_bytes(row["problem"])] for row in rows),
    )


def episode_steps(view, manifest):
    """Step bounds of the completed episodes of a Train manifest's roots."""
    rows = codec.decode_json(manifest.canonical_bytes)["admitted"]
    bounds = [view.episode_steps(anchors) for anchors in {row["anchor_count"] for row in rows}]
    return EpisodeSteps(
        fewest=min(fewest for fewest, _ in bounds), most=max(most for _, most in bounds)
    )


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
    return _verified_sources[config.sampling_seal, directory].curriculum


def rollout_fragment(config, worker_index=1):
    """An env runner's rollout fragment, which is its default sampling quota.

    A fragment that is not a positive int is refused here, before PPO's batch
    validation or a runner's quota-free sample can act on it. RLlib gives the
    first runner the largest share of an automatic fragment, so its fragment
    sizes every runner's memory reservation.
    """
    fragment = config.get_rollout_fragment_length(worker_index)
    if type(fragment) is not int or fragment < 1:
        raise ValueError(
            f"a correction rollout fragment must be a positive int, not {fragment!r}")
    return fragment


def runner_memory(config):
    """Ray `memory` bytes for each env runner of a sealed correction config."""
    directory = require_sampling_source(config)
    footprint = _verified_sources[config.sampling_seal, directory].runner
    return RUNNER_MEMORY.reservation(footprint, rollout_fragment(config))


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
