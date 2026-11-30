"""Driver-owned reservations for native correction episode IDs."""

from contextlib import contextmanager
from functools import partial

import ray
from ray.rllib.utils.checkpoints import Checkpointable

from .curriculum_gate import CurriculumGate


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


class _CursorStore:
    def __init__(self, run_seed, num_slots):
        self._run_seed = run_seed
        self._next_indices = [0] * num_slots
        self._active = [None] * num_slots
        self._gate = CurriculumGate(num_slots)

    def peek(self, worker_index):
        if not 1 <= worker_index <= len(self._next_indices):
            raise ValueError("unknown correction runner slot")
        return self._run_seed, worker_index, 0, self._next_indices[worker_index - 1]

    def reserve(self, worker_index):
        cursor = self.peek(worker_index)
        index = cursor[-1]
        if index == _EXHAUSTED:
            raise OverflowError("correction episode index exhausted")
        slot = worker_index - 1
        # Reset, including the first reset on a replacement worker, discards
        # the slot's previous reservation if it never completed.
        self._active[slot] = None
        self._advance_gate()
        self._active[slot] = (index, self._gate.stage)
        self._next_indices[slot] = index + 1
        return cursor

    def reserve_with_stage(self, worker_index):
        return self.reserve(worker_index), self._gate.stage

    def complete(self, worker_index, index, success):
        self.peek(worker_index)
        slot = worker_index - 1
        active = self._active[slot]
        if active is not None and active[0] == index:
            self._gate.record(index, slot, active[1], success)
            self._active[slot] = None
            self._advance_gate()

    def _advance_gate(self):
        self._gate.advance(
            index if active is None else active[0]
            for index, active in zip(self._next_indices, self._active, strict=True)
        )

    def get_curriculum_state(self):
        return self._gate.get_curriculum_state()

    def set_curriculum_state(self, state):
        self._gate.set_curriculum_state(state)

    def get_checkpoint_snapshot(self):
        return self.get_state(), self.get_curriculum_state()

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
        self._active[:] = [None] * len(indices)


_RemoteCursorStore = ray.remote(num_cpus=0, max_restarts=0)(_CursorStore)


class CorrectionEpisodeCursors(Checkpointable):
    """The algorithm owns this service and checkpoints its per-slot state."""

    def __init__(self, run_seed, num_slots):
        self._run_seed = run_seed
        self._num_slots = num_slots
        self._snapshot = None
        self.handle = _RemoteCursorStore.remote(run_seed, num_slots)

    def get_state(self, **kwargs):
        if self._snapshot is not None:
            return self._snapshot[0]
        return call_episode_cursor(self.handle.get_state)

    def get_curriculum_state(self):
        if self._snapshot is not None:
            return self._snapshot[1]
        return call_episode_cursor(self.handle.get_curriculum_state)

    def set_curriculum_state(self, state):
        call_episode_cursor(self.handle.set_curriculum_state, state)

    @contextmanager
    def checkpoint_snapshot(self):
        if self._snapshot is not None:
            yield
            return
        self._snapshot = call_episode_cursor(self.handle.get_checkpoint_snapshot)
        try:
            yield
        finally:
            self._snapshot = None

    def set_state(self, state):
        call_episode_cursor(self.handle.set_state, state)

    def require_available(self):
        call_episode_cursor(self.handle.ping)

    def availability_check(self):
        return partial(call_episode_cursor, self.handle.ping)

    def get_ctor_args_and_kwargs(self):
        return (self._run_seed, self._num_slots), {}

    def close(self):
        ray.kill(self.handle)
