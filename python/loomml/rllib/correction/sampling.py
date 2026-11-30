"""Validated sampling inputs and the native environment that consumes them."""

from collections import namedtuple
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import ray

from loomml._core import correction as native
from loomml.env.correction import CorrectionEnv
from loomml.train.corpus import CorrectionCorpus, Split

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


class CorrectionSamplingIdentity(NamedTuple):
    """The immutable reference carried by config, checkpoints and results."""

    curriculum: CorrectionCurriculumBinding

    @property
    def corpus_digest(self):
        return self.curriculum.corpus_digest

    @property
    def environment_fingerprint(self):
        return self.curriculum.environment_fingerprint

    def metadata(self):
        fingerprint = self.environment_fingerprint.hex()
        return {
            "corpus_digest": self.corpus_digest,
            "environment_fingerprint": fingerprint,
            "curriculum": {
                "corpus_digest": self.curriculum.corpus_digest,
                "environment_fingerprint": fingerprint,
            },
        }


@dataclass(frozen=True, slots=True)
class _SamplingSource:
    directory: Path
    config_bytes: tuple[bytes, bytes, bytes]

    def adopt_environment(self, identity):
        corpus = CorrectionCorpus.open(self.directory)
        view = native.EnvironmentView.project(native.ConfigBytes(*self.config_bytes))
        if (
            corpus.digest != identity.corpus_digest
            or view.identity.fingerprint != identity.environment_fingerprint
        ):
            raise ValueError("correction curriculum does not match the corpus and environment")
        adopted = corpus.manifest(Split.TRAIN).adopt(self.directory)
        if view.identity != adopted.identity:
            raise ValueError("correction environment config differs from the adopted corpus")
        return view, adopted


# Driver-local verified records. Tune trial drivers in other processes use the
# job-owned publication to obtain the source and verify it before allocation.
_verified_sources = {}
_published_sources = {}


@ray.remote(num_cpus=0)
class _PublishedSamplingSource:
    def __init__(self, source):
        self._source = source

    def get(self):
        return self._source


def _source_name(identity):
    return f"loom.correction.seal.{identity.corpus_digest}.{identity.environment_fingerprint.hex()}"


def _check_sampling_identity(identity):
    if type(identity) is not CorrectionSamplingIdentity or len(identity) != 1:
        raise ValueError("seal correction sampling before building learners")
    if type(identity.curriculum) is not CorrectionCurriculumBinding:
        raise TypeError("correction sampling requires a typed curriculum binding")
    CorrectionCurriculumBinding(*identity.curriculum)


def register_sampling_source(identity, source):
    _check_sampling_identity(identity)
    if type(source) is not _SamplingSource:
        raise TypeError("correction sampling requires a corpus source")
    source.adopt_environment(identity)
    _verified_sources[identity] = source


def seal_sampling(corpus_directory, environment_config, curriculum):
    if type(environment_config) is not native.ConfigBytes:
        raise TypeError("correction sampling requires native environment config bytes")
    identity = CorrectionSamplingIdentity(curriculum)
    source = _SamplingSource(
        Path(corpus_directory).resolve(strict=True),
        (
            environment_config.descriptor,
            environment_config.canonical_bytes,
            environment_config.digest,
        ),
    )
    register_sampling_source(identity, source)
    return identity


def require_sampling_identity(config):
    identity = getattr(config, "sampling_seal", None)
    _check_sampling_identity(identity)
    if config.env is not SealedCorrectionEnv:
        raise ValueError("correction sampling requires the sealed environment")
    return identity


def require_sampling_source(config):
    identity = require_sampling_identity(config)
    if identity not in _verified_sources and ray.is_initialized():
        try:
            publication = ray.get_actor(_source_name(identity))
        except ValueError:
            pass
        else:
            register_sampling_source(identity, ray.get(publication.get.remote()))
    try:
        return _verified_sources[identity]
    except KeyError:
        raise ValueError("correction sampling identity has no verified driver entry") from None


def publish_sampling_source(config):
    source = require_sampling_source(config)
    if ray.is_initialized():
        identity = config.sampling_seal
        _published_sources[identity] = _PublishedSamplingSource.options(
            name=_source_name(identity), get_if_exists=True
        ).remote(source)


@dataclass(frozen=True, slots=True)
class TrainRunnerInputs:
    """Runtime arguments sent only to the algorithm's Train actors."""

    identity: CorrectionSamplingIdentity
    source: _SamplingSource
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
