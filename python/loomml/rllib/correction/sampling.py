"""Validated sampling inputs and the native environment that consumes them."""

from dataclasses import dataclass
from pathlib import Path

from loomml._core import correction as native
from loomml.env.correction import CorrectionEnv
from loomml.train.corpus import CorrectionCorpus, Split

from .cursors import call_episode_cursor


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


_NO_MANIFEST = object()


def _adopt_sampling_inputs(directory, config, curriculum, *, expected_manifest=_NO_MANIFEST):
    if type(curriculum) is not CorrectionCurriculumBinding:
        raise TypeError("correction sampling requires a typed curriculum binding")
    curriculum.__post_init__()
    correction_corpus = CorrectionCorpus.open(directory)
    manifest = correction_corpus.manifest(Split.TRAIN)
    if expected_manifest is not _NO_MANIFEST and (
        type(expected_manifest) is not bytes or manifest.canonical_bytes != expected_manifest
    ):
        raise ValueError("sealed correction Train manifest differs from the corpus")
    view = native.EnvironmentView.project(config)
    adopted = manifest.adopt(directory)
    if view.identity != adopted.identity:
        raise ValueError("correction environment config differs from the adopted corpus")
    if (
        curriculum.corpus_digest != correction_corpus.digest
        or curriculum.environment_fingerprint != view.identity.fingerprint
    ):
        raise ValueError("correction curriculum does not match the corpus and environment")
    return manifest, view, adopted


def _restore_sampling_seal(directory, manifest_bytes, config_bytes, curriculum):
    return _SamplingSeal(
        corpus_directory=directory,
        environment_config=native.ConfigBytes(*config_bytes),
        curriculum=curriculum,
        _expected_manifest=manifest_bytes,
    )


@dataclass(frozen=True, slots=True, init=False)
class _SamplingSeal:
    corpus_directory: Path
    _train_manifest_bytes: bytes
    curriculum: CorrectionCurriculumBinding
    _config_bytes: tuple[bytes, bytes, bytes]
    def __init__(
        self, *, corpus_directory, environment_config, curriculum, _expected_manifest=_NO_MANIFEST
    ):
        if type(environment_config) is not native.ConfigBytes:
            raise TypeError("correction sampling requires native environment config bytes")

        directory = Path(corpus_directory).resolve(strict=True)
        manifest, _, _ = _adopt_sampling_inputs(
            directory, environment_config, curriculum, expected_manifest=_expected_manifest
        )

        object.__setattr__(self, "corpus_directory", directory)
        object.__setattr__(self, "_train_manifest_bytes", manifest.canonical_bytes)
        object.__setattr__(self, "curriculum", curriculum)
        object.__setattr__(self, "_config_bytes", (
            environment_config.descriptor,
            environment_config.canonical_bytes,
            environment_config.digest,
        ))

    def __reduce__(self):
        return _restore_sampling_seal, (
            self.corpus_directory,
            self._train_manifest_bytes,
            self._config_bytes,
            self.curriculum,
        )

    def __setstate__(self, state):
        raise TypeError("correction sampling seals must be restored through verified adoption")

    @property
    def corpus_digest(self):
        return self.curriculum.corpus_digest

    @property
    def environment_fingerprint(self):
        return self.curriculum.environment_fingerprint

    def adopt_environment(self):
        _, view, corpus = _adopt_sampling_inputs(
            self.corpus_directory,
            native.ConfigBytes(*self._config_bytes),
            self.curriculum,
            expected_manifest=self._train_manifest_bytes,
        )
        return view, corpus


def require_sampling_seal(config):
    seal = getattr(config, "sampling_seal", None)
    if type(seal) is not _SamplingSeal or not hasattr(seal, "_config_bytes"):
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
        support = tuple(support)
        self._environment.install_distribution(
            self._identity, native.Split.TRAIN, support, draw
        )
        self._distribution = support, draw

    def reset(self, *, seed=None, options=None):
        # Commit before invoking the draw. A process that dies after receiving
        # its reservation cannot replay that episode ID in its replacement.
        cursor = call_episode_cursor(self._cursors.reserve, self._worker_index)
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
