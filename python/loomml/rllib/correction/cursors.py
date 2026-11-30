"""Driver-owned reservations for native correction episode IDs."""

from functools import partial

import ray
from ray.rllib.utils.checkpoints import Checkpointable

from .curriculum import CurriculumStage


_EXHAUSTED = (1 << 64) - 1
COMPONENT_EPISODE_CURSORS = "correction_episode_cursors"


class CorrectionCursorServiceError(RuntimeError):
    """The algorithm cannot safely allocate any more native episode IDs."""


def call_episode_cursor(method, *args):
    try:
        return ray.get(method.remote(*args))
    except ray.exceptions.RayActorError as error:
        raise CorrectionCursorServiceError(
            "correction episode cursor service is unavailable"
        ) from error


@ray.remote(num_cpus=0, max_restarts=0)
class _CursorStore:
    def __init__(self, run_seed, num_slots):
        self._run_seed = run_seed
        self._next_indices = [0] * num_slots
        self._curriculum_stage = CurriculumStage.FOUNDATION

    def peek(self, worker_index):
        if not 1 <= worker_index <= len(self._next_indices):
            raise ValueError("unknown correction runner slot")
        return self._run_seed, worker_index, 0, self._next_indices[worker_index - 1]

    def reserve(self, worker_index):
        cursor = self.peek(worker_index)
        index = cursor[-1]
        if index == _EXHAUSTED:
            raise OverflowError("correction episode index exhausted")
        self._next_indices[worker_index - 1] = index + 1
        return cursor

    def reserve_with_stage(self, worker_index):
        return self.reserve(worker_index), self._curriculum_stage

    def set_curriculum_stage(self, stage):
        self._curriculum_stage = stage

    def get_state(self):
        return {"run_seed": self._run_seed, "next_indices": list(self._next_indices)}

    def ping(self):
        return None

    def set_state(self, state):
        indices = state["next_indices"]
        if (
            state["run_seed"] != self._run_seed
            or len(indices) != len(self._next_indices)
            or any(type(i) is not int or not 0 <= i <= _EXHAUSTED for i in indices)
        ):
            raise ValueError("correction episode cursor state differs from the driver")
        if any(saved < current for saved, current in zip(indices, self._next_indices)):
            raise ValueError("correction episode cursor restore would reuse a reservation")
        self._next_indices[:] = indices


class CorrectionEpisodeCursors(Checkpointable):
    """The algorithm owns this service and checkpoints its per-slot state."""

    def __init__(self, run_seed, num_slots):
        self._run_seed = run_seed
        self._num_slots = num_slots
        self.handle = _CursorStore.remote(run_seed, num_slots)

    def get_state(self, **kwargs):
        return call_episode_cursor(self.handle.get_state)

    def set_state(self, state):
        call_episode_cursor(self.handle.set_state, state)

    def require_available(self):
        call_episode_cursor(self.handle.ping)

    def availability_check(self):
        return partial(call_episode_cursor, self.handle.ping)

    def set_curriculum_stage(self, stage):
        call_episode_cursor(self.handle.set_curriculum_stage, stage)

    def get_ctor_args_and_kwargs(self):
        return (self._run_seed, self._num_slots), {}

    def close(self):
        ray.kill(self.handle)
