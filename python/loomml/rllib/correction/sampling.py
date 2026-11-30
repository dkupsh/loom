"""Validated sampling inputs and the native environment that consumes them."""

from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

import ray

from loomml._core import correction as native
from loomml.env.correction import CorrectionEnv
from loomml.train.corpus import CorrectionCorpus, CorrectionCorpusManifest, Split


@dataclass(frozen=True, slots=True)
class CorrectionCurriculumBinding:
    """The corpus and environment identities of a prepared curriculum."""

    corpus_digest: str
    environment_fingerprint: bytes

    def __post_init__(self):
        if (
            type(self.corpus_digest) is not str
            or len(self.corpus_digest) != 64
            or any(digit not in "0123456789abcdef" for digit in self.corpus_digest)
            or type(self.environment_fingerprint) is not bytes
            or len(self.environment_fingerprint) != 32
        ):
            raise ValueError("invalid correction curriculum identity")


class _SealVerification(Enum):
    ADOPTED = auto()


@dataclass(frozen=True, slots=True, init=False)
class _SamplingSeal:
    corpus_directory: Path
    _train_manifest_bytes: bytes
    curriculum: CorrectionCurriculumBinding
    _config_bytes: tuple[bytes, bytes, bytes]
    _verification: _SealVerification

    def __init__(self, *, corpus_directory, environment_config, curriculum):
        if type(curriculum) is not CorrectionCurriculumBinding:
            raise TypeError("correction sampling requires a typed curriculum binding")
        if type(environment_config) is not native.ConfigBytes:
            raise TypeError("correction sampling requires native environment config bytes")

        directory = Path(corpus_directory).resolve(strict=True)
        corpus = CorrectionCorpus.open(directory)
        manifest = corpus.manifest(Split.TRAIN)
        view = native.EnvironmentView.project(environment_config)
        adopted = manifest.adopt(directory)
        if view.identity != adopted.identity:
            raise ValueError("correction environment config differs from the adopted corpus")
        if (
            curriculum.corpus_digest != corpus.digest
            or curriculum.environment_fingerprint != view.identity.fingerprint
        ):
            raise ValueError("correction curriculum does not match the corpus and environment")

        object.__setattr__(self, "corpus_directory", directory)
        object.__setattr__(self, "_train_manifest_bytes", manifest.canonical_bytes)
        object.__setattr__(self, "curriculum", curriculum)
        object.__setattr__(self, "_config_bytes", (
            environment_config.descriptor,
            environment_config.canonical_bytes,
            environment_config.digest,
        ))
        object.__setattr__(self, "_verification", _SealVerification.ADOPTED)

    @property
    def corpus_digest(self):
        return self.curriculum.corpus_digest

    @property
    def environment_fingerprint(self):
        return self.curriculum.environment_fingerprint

    def adopt_environment(self):
        view = native.EnvironmentView.project(native.ConfigBytes(*self._config_bytes))
        manifest = CorrectionCorpusManifest(Split.TRAIN, self._train_manifest_bytes)
        corpus = manifest.adopt(self.corpus_directory)
        if view.identity != corpus.identity:
            raise ValueError("correction environment config differs from the adopted corpus")
        return view, corpus


def require_sampling_seal(config):
    seal = getattr(config, "sampling_seal", None)
    if (
        type(seal) is not _SamplingSeal
        or getattr(seal, "_verification", None) is not _SealVerification.ADOPTED
    ):
        raise ValueError("seal correction sampling before building learners")
    if config.env is not SealedCorrectionEnv:
        raise ValueError("correction sampling requires the sealed environment")
    return seal


_ENVIRONMENT_INPUTS = "_correction_environment_inputs"


class SealedCorrectionEnv(CorrectionEnv):
    """The training slot uses only the adopted manifest and projected config."""

    def __init__(self, context):
        self._view, self._corpus, self._cursors = context[_ENVIRONMENT_INPUTS]
        self._worker_index = context.worker_index
        self._identity = self._view.identity
        self._distribution = None
        cursor = ray.get(self._cursors.peek.remote(self._worker_index))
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
        support = tuple(support)
        self._environment.install_distribution(
            self._identity, native.Split.TRAIN, support, draw
        )
        self._distribution = support, draw

    def reset(self, *, seed=None, options=None):
        # Commit before invoking the draw. A process that dies after receiving
        # its reservation cannot replay that episode ID in its replacement.
        cursor = ray.get(self._cursors.reserve.remote(self._worker_index))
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
