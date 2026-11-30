"""Reduce resolved episodes in native episode ID order."""

from collections import deque
from heapq import heappop, heappush

from .curriculum import CurriculumStage


_WINDOW_SIZE = 400
_SUCCESSES_REQUIRED = _WINDOW_SIZE * 85 // 100


class CurriculumGate:
    def __init__(self, num_slots):
        self.num_slots = num_slots
        self.stage = CurriculumStage.FOUNDATION
        self.window = deque(maxlen=_WINDOW_SIZE)
        self._pending = []

    def record(self, local_index, slot, stage, success):
        if success is not None:
            order = local_index * self.num_slots + slot
            heappush(self._pending, (order, stage, success))

    def advance(self, unresolved_indices):
        """Apply the eligible completions strictly before the first unresolved ID."""
        boundary = min(
            index * self.num_slots + slot
            for slot, index in enumerate(unresolved_indices)
        )
        while self._pending and self._pending[0][0] < boundary:
            _, stage, success = heappop(self._pending)
            if stage is self.stage:
                self.window.append(success)
                if (
                    self.stage is not CurriculumStage.HARD
                    and len(self.window) == _WINDOW_SIZE
                    and sum(self.window) >= _SUCCESSES_REQUIRED
                ):
                    self.stage = CurriculumStage(self.stage + 1)
                    self.window.clear()

    def get_curriculum_state(self):
        return {
            "num_slots": self.num_slots,
            "stage": int(self.stage),
            "window": list(self.window),
            "pending": [[order, int(stage), success]
                        for order, stage, success in sorted(self._pending)],
        }

    def set_curriculum_state(self, state):
        stage, window, pending = state["stage"], state["window"], state["pending"]
        if (
            state["num_slots"] != self.num_slots
            or type(stage) is not int
            or type(window) is not list
            or len(window) > _WINDOW_SIZE
            or any(type(success) is not bool for success in window)
            or type(pending) is not list
        ):
            raise ValueError("invalid correction curriculum checkpoint state")
        stage = CurriculumStage(stage)
        ordered = []
        last = -1
        for order, sampled_stage, success in pending:
            if (
                type(order) is not int or order <= last
                or type(sampled_stage) is not int or type(success) is not bool
                or CurriculumStage(sampled_stage) > stage
            ):
                raise ValueError("invalid pending correction curriculum outcome")
            ordered.append((order, CurriculumStage(sampled_stage), success))
            last = order
        self.stage = stage
        self.window.clear()
        self.window.extend(window)
        self._pending = ordered
