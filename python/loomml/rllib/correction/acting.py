"""Where env runners compute the policy forward they act with."""

import threading
from contextlib import contextmanager
from enum import Enum
from math import ceil

import numpy as np
import ray
import torch
from ray.rllib.utils.spaces.ragged import RaggedBatch


class SamplingForward(Enum):
    """The device that scores the observations an env runner acts on."""

    # The env runner's own module, on the runner's CPU. The deployed policy
    # computes this forward, so it is the reference for export parity.
    RUNNER = "runner"
    # A learner's module on the learner's device, between updates. The learner
    # group owns device placement; each runner is served by one learner.
    LEARNER = "learner"


class SamplingForwardError(RuntimeError):
    """An env runner that acts on a learner has no learner to act on."""


class LearnerStateReentryError(RuntimeError):
    """A learner call that holds the learner's state entered it again.

    Acting is never called from inside a learner group call: that call holds
    the learner's state, so the request would wait for it forever.
    """


def require_sampling_forward(forward):
    """The one check that a sampling forward setting is a `SamplingForward`."""
    if type(forward) is not SamplingForward:
        raise ValueError("the correction sampling forward must be a SamplingForward")
    return forward


# The Ray concurrency group of a learner's acting requests.
ACTING_GROUP = "acting"


def acting_learner(worker_index, learners):
    """The learner, among `learners` in index order, that serves a runner."""
    return learners[(worker_index - 1) % len(learners)]


def runners_per_learner(num_env_runners, num_learners):
    """The most runners that `acting_learner` routes to one learner."""
    return ceil(num_env_runners / num_learners)


class LearnerStateExclusion:
    """Keep a learner's acting requests apart from changes to its state.

    Acting requests read the learner's weights and run concurrently with
    each other. Every other call changes or reads the learner's state as a
    whole and runs alone: it waits for the admitted acting requests to
    finish, and no acting request is admitted while it waits or runs. The
    thread that holds the state cannot enter again; it fails with
    `LearnerStateReentryError` instead of waiting on itself.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._acting = 0
        self._waiting_writers = 0
        self._writer = None

    def _refuse_reentry(self):
        if self._writer == threading.get_ident():
            raise LearnerStateReentryError(
                "acting and learner state changes cannot run inside a learner group call"
            )

    @contextmanager
    def acting(self):
        with self._condition:
            self._refuse_reentry()
            self._condition.wait_for(lambda: self._writer is None and not self._waiting_writers)
            self._acting += 1
        try:
            yield
        finally:
            with self._condition:
                self._acting -= 1
                self._condition.notify_all()

    @contextmanager
    def changing_state(self):
        with self._condition:
            self._refuse_reentry()
            self._waiting_writers += 1
            try:
                self._condition.wait_for(lambda: self._writer is None and not self._acting)
                self._writer = threading.get_ident()
            finally:
                self._waiting_writers -= 1
                if self._writer != threading.get_ident():
                    # It gave up waiting: wake the readers queued behind it.
                    self._condition.notify_all()
        try:
            yield
        finally:
            with self._condition:
                self._writer = None
                self._condition.notify_all()


def _host_arrays(observations, convert):
    return {
        key: column.map(convert) if isinstance(column, RaggedBatch) else convert(column)
        for key, column in observations.items()
    }


def observation_arrays(observations):
    """Host observation tensors as NumPy arrays, which Ray passes out of band."""
    return _host_arrays(observations, torch.Tensor.numpy)


def observation_tensors(arrays):
    """Writable host tensors over copies of received observation arrays."""
    return _host_arrays(arrays, lambda array: torch.from_numpy(np.array(array)))


class LearnerActing:
    """Act through one learner's module.

    Each request carries a seed from the runner's default Torch generator, so
    the runner's seeded stream decides every draw.
    """

    def __init__(self, learner=None):
        self._learner = learner

    def __call__(self, observations):
        if self._learner is None:
            raise SamplingForwardError("this env runner has not been bound to a learner")
        seed = int(torch.randint(torch.iinfo(torch.int64).max, ()))
        return ray.get(self._learner.act.remote(observation_arrays(observations), seed))
