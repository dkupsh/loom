"""Validated sampling inputs and the native environment that consumes them."""

from dataclasses import dataclass
from pathlib import Path

from loomml._core import correction as native
from loomml.env.correction import CorrectionEnv
from loomml.train.corpus import CorrectionCorpus, CorrectionCorpusManifest, Split


@dataclass(frozen=True)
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


@dataclass(frozen=True, init=False)
class _SamplingSeal:
    corpus_directory: Path
    train_manifest: CorrectionCorpusManifest
    curriculum: CorrectionCurriculumBinding
    _config_bytes: tuple[bytes, bytes, bytes]

    def __init__(self, *, corpus_directory, environment_config, curriculum):
        if type(curriculum) is not CorrectionCurriculumBinding:
            raise TypeError("correction sampling requires a typed curriculum binding")
        if not isinstance(environment_config, native.ConfigBytes):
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
        object.__setattr__(self, "train_manifest", manifest)
        object.__setattr__(self, "curriculum", curriculum)
        object.__setattr__(self, "_config_bytes", (
            environment_config.descriptor,
            environment_config.canonical_bytes,
            environment_config.digest,
        ))

    @property
    def corpus_digest(self):
        return self.curriculum.corpus_digest

    @property
    def environment_fingerprint(self):
        return self.curriculum.environment_fingerprint

    def adopt_environment(self):
        view = native.EnvironmentView.project(native.ConfigBytes(*self._config_bytes))
        corpus = self.train_manifest.adopt(self.corpus_directory)
        if view.identity != corpus.identity:
            raise ValueError("correction environment config differs from the adopted corpus")
        return view, corpus


_ENVIRONMENT_INPUTS = "_correction_environment_inputs"


class SealedCorrectionEnv(CorrectionEnv):
    """The training slot uses only the adopted manifest and projected config."""

    def __init__(self, context):
        view, corpus, next_episode = context[_ENVIRONMENT_INPUTS]
        self._identity = view.identity
        super().__init__(native.Environment(
            view,
            corpus,
            native.Split.TRAIN,
            next_episode,
            self._identity,
        ))

    @property
    def next_episode(self):
        """Native cursor for the next successful reset of this slot."""
        return self._environment.next_episode

    def install_distribution(self, support, draw):
        """Install this slot's Train root distribution from a runner callback."""
        self._environment.install_distribution(
            self._identity, native.Split.TRAIN, support, draw
        )
