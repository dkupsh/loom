"""Learner and env runner memory for graph rows of different sizes."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from math import ceil
from enum import Enum
from types import MappingProxyType

import numpy as np
import psutil
import torch
from ray.rllib.core.columns import Columns
from ray.rllib.utils.spaces import graph_space_utils
from ray.rllib.utils.spaces.ragged import RaggedBatch


# The learner process allocates CUDA memory in expandable segments. A
# training pass over one of the largest graphs leaves too little device
# memory for the fragmentation of fixed segments.
ALLOCATOR_ENVIRONMENT = "PYTORCH_CUDA_ALLOC_CONF"
ALLOCATOR_SETTING = "expandable_segments:True"

NODE_COLUMN = "node_kind"
ARC_COLUMN = "arc_source"


class LearnerMemoryError(MemoryError):
    """One graph row needs more device memory than a learner pass can use."""


class LearnerPass(Enum):
    """A learner computation whose device memory grows with its rows."""

    # GAE's value computation over the whole batch, without gradients.
    VALUE = "value"
    # The training forward, the outcome-channel VJPs, and the PPO backward.
    TRAINING = "training"


@dataclass(frozen=True)
class RowMemory:
    """Peak device bytes that one row adds to a pass, linear in its graph."""

    node_bytes: float
    arc_bytes: float

    def row_bytes(self, nodes, arcs):
        return self.node_bytes * nodes + self.arc_bytes * arcs


@dataclass(frozen=True)
class LearnerMemoryBudget:
    """Partition rows into passes that fit the learner's device.

    The learner's CUDA allocator may reserve at most `device_fraction` of the
    device; beyond it, the allocator releases its cached segments before it
    reserves more. A pass plans for `planned_fraction` of the device, less
    what the learner already holds. A row above that plan runs alone if it
    fits the allocator's limit. A row that does not is a `LearnerMemoryError`.
    """

    rows: MappingProxyType
    planned_fraction: float
    device_fraction: float

    def reserve(self, device):
        """Limit the learner allocator's reserve on a CUDA device."""
        if _device_capacity(device) is not None:
            torch.cuda.set_per_process_memory_fraction(self.device_fraction, device)

    def admit(self, observations, device):
        """Refuse rows that no pass of either kind can hold on the device."""
        capacity = _device_capacity(device)
        if capacity is None:
            return
        rows = range(len(observations[NODE_COLUMN]))
        for learner_pass in LearnerPass:
            self._check(observations, rows, learner_pass, capacity)

    def partition(self, observations, rows, learner_pass, device):
        """Split `rows`, in order, into consecutive parts for one pass each."""
        rows = list(rows)
        capacity = _device_capacity(device)
        if capacity is None:
            return [rows]
        sizes = self._check(observations, rows, learner_pass, capacity)
        total, held = capacity
        planned = self.planned_fraction * total - held
        parts, part, used = [], [], 0.0
        for row, size in zip(rows, sizes, strict=True):
            if part and used + size > planned:
                parts.append(part)
                part, used = [], 0.0
            part.append(row)
            used += size
        parts.append(part)
        return parts

    def _check(self, observations, rows, learner_pass, capacity):
        total, held = capacity
        limit = self.device_fraction * total - held
        sizes = [row_bytes(observations, row, self.rows[learner_pass]) for row in rows]
        for row, size in zip(rows, sizes, strict=True):
            if size > limit:
                raise LearnerMemoryError(
                    f"a {learner_pass.value} pass over row {row} "
                    f"({graph_size(observations, [row])}) needs {size:.0f} bytes, "
                    f"but the learner allocator has {limit:.0f} bytes left"
                )
        return sizes


def row_bytes(observations, row, cost):
    return cost.row_bytes(len(observations[NODE_COLUMN][row]), len(observations[ARC_COLUMN][row]))


def graph_size(observations, rows):
    """Describe the graphs of some rows for a memory diagnostic."""
    nodes = sum(len(observations[NODE_COLUMN][row]) for row in rows)
    arcs = sum(len(observations[ARC_COLUMN][row]) for row in rows)
    return f"{len(rows)} rows, {nodes} graph nodes, {arcs} arcs"


def _device_capacity(device):
    """Return the device's total and currently allocated bytes, if bounded."""
    if device is None or torch.device(device).type != "cuda":
        return None
    total = torch.cuda.get_device_properties(device).total_memory
    return total, torch.cuda.memory_allocated(device)


# Least-squares fits of the peak bytes per row on an RTX 4090, over rows of
# 104k to 427k graph nodes up to the largest Train size class (32x32
# Fabric), scaled up so that no measured row exceeds its model. One training
# row of the largest graphs exceeds the plan and runs alone. Without the
# allocator limit, its passes fragment the reserve above 90% of the device.
LEARNER_MEMORY = LearnerMemoryBudget(
    rows=MappingProxyType({
        LearnerPass.VALUE: RowMemory(node_bytes=3920.0, arc_bytes=1650.0),
        LearnerPass.TRAINING: RowMemory(node_bytes=21700.0, arc_bytes=7650.0),
    }),
    planned_fraction=0.8,
    device_fraction=0.88,
)


@dataclass(frozen=True)
class HostMemoryBudget:
    """Guard the host memory that one learner batch will hold.

    The driver already holds the batch's episodes. For remote learners, Ray
    serializes each shard into the object store, and each learner
    deserializes its own copy of the observation rows, which Ray serializes
    in-band. A shard's serialized observation bytes count an array once per
    shard it appears in and each distinct view of a buffer separately, as
    Ray serializes them. The driver's residency counts each allocation once,
    whole, however many views of it the observations hold. The projection
    may use at most `held_fraction` of the host memory available to the
    batch: what is free now plus what the driver already holds.
    """

    held_fraction: float

    def check(self, episodes, shards):
        driver = resident_observation_bytes(episodes)
        serialized = sum(serialized_observation_bytes(shard) for shard in shards)
        projected = driver + _REMOTE_SHARD_COPIES * serialized
        limit = self.held_fraction * (psutil.virtual_memory().available + driver)
        if projected > limit:
            raise LearnerMemoryError(
                f"the learner batch would hold {projected:.0f} host bytes "
                f"({driver:.0f} observation bytes in the driver and {serialized:.0f} "
                f"serialized for {len(shards)} remote learners, held twice), "
                f"above the host memory budget of {limit:.0f} bytes"
            )


# The object store holds each serialized shard, and its learner holds a
# deserialized copy.
_REMOTE_SHARD_COPIES = 2

LEARNER_HOST_MEMORY = HostMemoryBudget(held_fraction=0.8)


def _stored_observation_arrays(episode):
    """Yield the array objects that store an episode's observations."""
    pending = [episode.observations.data]
    while pending:
        value = pending.pop()
        if isinstance(value, np.ndarray):
            yield value
        elif isinstance(value, Mapping):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple, RaggedBatch)):
            pending.extend(value)


def _allocation(array):
    """The array that owns a view's memory, as far as NumPy tracks it."""
    while isinstance(array.base, np.ndarray):
        array = array.base
    return array


def resident_observation_bytes(episodes):
    """Bytes of the distinct allocations that hold the episodes' observations.

    Views of one allocation, overlapping or not, count it once and whole.
    """
    allocations = {
        (owner.__array_interface__["data"][0], owner.nbytes)
        for episode in episodes
        for owner in map(_allocation, _stored_observation_arrays(episode))
    }
    return sum(nbytes for _, nbytes in allocations)


def serialized_observation_bytes(episodes):
    """Observation bytes of one shard as Ray serializes it.

    Pickling stores each array object once per shard, so a view of a buffer
    counts separately from the buffer and from its other views.
    """
    arrays = {
        id(array): array.nbytes
        for episode in episodes
        for array in _stored_observation_arrays(episode)
    }
    return sum(arrays.values())


# Measured training time per row of the largest Train graphs (32x32 Fabric)
# on an RTX 4090, the longest of any admitted row.
_LARGEST_TRAINING_SECONDS_PER_ROW = 0.94


def collective_timeout_s(minibatch_size):
    """The learner process-group timeout for minibatches of this size.

    Between two collectives a learner computes at most one minibatch, or
    GAE's value passes over its shard, which take less. Work-balanced shards
    and shuffled minibatches keep the learners close, but a minibatch drawn
    entirely from the largest Train graphs bounds a peer's wait. Twice its
    measured time leaves room for host contention.
    """
    return ceil(2 * minibatch_size * _LARGEST_TRAINING_SECONDS_PER_ROW)


def episode_work(episode):
    """Estimate an episode's training work by its rows' modeled pass bytes."""
    cost = LEARNER_MEMORY.rows[LearnerPass.TRAINING]
    return sum(
        cost.row_bytes(len(observation[NODE_COLUMN]), len(observation[ARC_COLUMN]))
        for observation in (episode.get_observations(t) for t in range(len(episode)))
    )


def configure_learner_allocator():
    """Select expandable segments before the learner process uses CUDA."""
    if os.environ.get(ALLOCATOR_ENVIRONMENT) == ALLOCATOR_SETTING:
        return
    if torch.cuda.is_initialized():
        raise ValueError(
            f"the correction learner requires {ALLOCATOR_ENVIRONMENT}={ALLOCATOR_SETTING} "
            "before CUDA initializes"
        )
    os.environ[ALLOCATOR_ENVIRONMENT] = ALLOCATOR_SETTING


def select_rows(batch, rows, device):
    """Copy the given rows of a column batch to `device`, if one is given."""
    index = torch.as_tensor(rows, dtype=torch.long)

    def place(tensor):
        return tensor if device is None else tensor.to(device)

    def select(column):
        if column is None:
            return None
        if isinstance(column, RaggedBatch):
            return column[rows].map(place)
        return place(column[index.to(column.device)])

    return {key: graph_space_utils.map_structure(select, value) for key, value in batch.items()}


class ValueBatches:
    """Split GAE's value computation into passes that fit the learner device."""

    def __init__(self, device, budget=LEARNER_MEMORY):
        self.device = device
        self.budget = budget
        self.current = None

    def __call__(self, batch):
        observations = batch[Columns.OBS]
        rows = range(len(observations[NODE_COLUMN]))
        for part in self.budget.partition(observations, rows, LearnerPass.VALUE, self.device):
            self.current = graph_size(observations, part)
            yield select_rows({Columns.OBS: observations}, part, self.device)


@dataclass(frozen=True)
class EpisodeSteps:
    """The fewest and most steps of any completed Train episode."""

    fewest: int
    most: int

    def held_observations(self, *, timesteps=None, episodes=None):
        """Observations of the complete episodes one sample call returns.

        A timestep quota adds whole episodes until it is met: fewer than
        `timesteps` steps before the last episode, in episodes of at least
        `fewest` steps, each with one observation more than its steps, then
        one episode of at most `most` steps. An episode quota returns that
        many episodes.
        """
        if episodes is not None:
            return episodes * (self.most + 1)
        before = timesteps - 1
        return before + before // self.fewest + self.most + 1


@dataclass(frozen=True)
class RunnerFootprint:
    """The Train corpus facts that bound one env runner's host memory."""

    # Graph nodes of the largest initial observation.
    nodes: int
    episodes: EpisodeSteps
    # Graph nodes summed over the corpus's problems, and over its roots by
    # each root's problem.
    problem_nodes: int
    root_nodes: int


@dataclass(frozen=True)
class RunnerMemory:
    """Host memory that one CPU env runner holds.

    A runner keeps its largest policy forward's pages between steps, holds
    each observation of the episodes one sample returns, each at most the
    largest graph, and holds its adopted corpus: each problem's frozen model
    and each root's prepared start.
    """

    node_bytes: float
    observation_node_bytes: float
    problem_node_bytes: float
    root_node_bytes: float

    def reservation(self, footprint, fragment_steps):
        """Ray `memory` bytes for a runner sampling `fragment_steps` steps per call."""
        observations = footprint.episodes.held_observations(timesteps=fragment_steps)
        return ceil(
            footprint.nodes * (self.node_bytes + self.observation_node_bytes * observations)
            + self.problem_node_bytes * footprint.problem_nodes
            + self.root_node_bytes * footprint.root_nodes
        )


# Peak resident bytes of real two-thread env runner processes with retained
# heap pages, over 234k- and 427k-node Train corpora at 10 to 84 held
# observations, less each corpus's measured adoption, and the adoption of
# one to eight roots of a 234k-node problem, scaled up so that no measured
# runner or adoption exceeds its model.
RUNNER_MEMORY = RunnerMemory(
    node_bytes=16000.0,
    observation_node_bytes=200.0,
    problem_node_bytes=9000.0,
    root_node_bytes=250.0,
)
