"""Where env runners compute the policy forward they act with."""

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


# The Ray concurrency group of a learner's acting requests.
ACTING_GROUP = "acting"


def acting_learner(worker_index, learners):
    """The learner, among `learners` in index order, that serves a runner."""
    return learners[(worker_index - 1) % len(learners)]


def runners_per_learner(num_env_runners, num_learners):
    """The most runners that `acting_learner` routes to one learner."""
    return ceil(num_env_runners / num_learners)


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
