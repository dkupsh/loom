"""Episode observations stored against the episode's first observation.

Consecutive correction observations differ in a few node-state entries and
in the placement arcs at the end of the arc columns. A complete episode
keeps its first observation whole. Each later ragged column that differs
from it is a `ColumnDelta`; a column equal to it is the first observation's
array itself. The fixed-width `global` column stays whole.

The episodes keep this form from the env runner through the driver to the
learners. A row is whole only while one learner pass computes it: the
learner materializes a training micro-batch's rows as it copies them to its
device, and GAE's value passes materialize each part's rows with
`materialize_row`.
"""

import numpy as np
import torch
from ray.rllib.utils.spaces.ragged import DeferredRow, RaggedBatch


class ColumnDelta(DeferredRow):
    """One ragged column of an observation, against the episode's first.

    The row is `base` up to the shorter of the two lengths, with `values`
    at `positions`. The positions include every index past the end of
    `base`. Ragged observation columns hold integers, whose equality is
    bitwise, so the materialized row is byte-identical to the original.
    """

    __slots__ = ("base", "length", "positions", "values")

    def __init__(self, base, length, positions, values):
        self.base = base
        self.length = length
        self.positions = positions
        self.values = values

    def __len__(self):
        return self.length

    @property
    def nbytes(self):
        """The size of the materialized row."""
        return self.length * self.base.itemsize

    def materialize(self):
        row = np.empty(self.length, dtype=self.base.dtype)
        shared = min(self.length, len(self.base))
        row[:shared] = self.base[:shared]
        row[self.positions] = self.values
        return row


def column_delta(base, row):
    """Return `base` itself if `row` equals it, otherwise their delta."""
    shared = min(len(base), len(row))
    positions = np.flatnonzero(base[:shared] != row[:shared])
    if len(row) == len(base) and not len(positions):
        return base
    positions = np.concatenate((positions, np.arange(shared, len(row))))
    return ColumnDelta(base, len(row), positions, row[positions])


def encode_episode_observations(episode):
    """Store a complete episode's later observations as deltas, in place.

    The first observation's ragged arrays become read-only, because its
    later rows read them.
    """
    data = episode.observations.data
    for name, column in data.items():
        if isinstance(column, RaggedBatch):
            base, *rows = column
            base.setflags(write=False)
            data[name] = RaggedBatch([base, *(column_delta(base, row) for row in rows)])
    # The episode's cache of its last added observation shares that row's
    # arrays only while the row is stored whole. A complete episode adds no
    # further steps, and the cache would otherwise carry a full copy.
    episode._last_added_observation = None


def materialize_row(row):
    """The full tensor of one batch row, which may be a `ColumnDelta`."""
    return torch.from_numpy(row.materialize()) if isinstance(row, ColumnDelta) else row
