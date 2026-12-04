"""Learner and env runner memory for graph rows of different sizes."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from math import ceil

import numpy as np
import psutil
import torch
from ray.rllib.utils.spaces import graph_space_utils
from ray.rllib.utils.spaces.ragged import RaggedBatch

from .observation_deltas import ColumnDelta
from .training_compile import TRAINING_COMPILE_SECONDS, learner_compiles


# The learner process allocates CUDA memory in expandable segments. A
# training pass over one of the largest graphs leaves too little device
# memory for the fragmentation of fixed segments.
ALLOCATOR_ENVIRONMENT = "PYTORCH_CUDA_ALLOC_CONF"
ALLOCATOR_SETTING = "expandable_segments:True"

NODE_COLUMN = "node_kind"
ARC_COLUMN = "arc_source"


class LearnerMemoryError(MemoryError):
    """One graph row needs more device memory than a training pass can use."""


@dataclass(frozen=True)
class RowMemory:
    """Peak device bytes that one row adds to a training pass, linear in its
    graph. A training pass is one micro-batch's forward, outcome-channel VJPs,
    and PPO backward."""

    node_bytes: float
    arc_bytes: float

    def row_bytes(self, nodes, arcs):
        return self.node_bytes * nodes + self.arc_bytes * arcs


@dataclass(frozen=True)
class LearnerMemoryBudget:
    """Admit and partition rows into training passes that fit the learner's device.

    The learner's CUDA allocator may reserve at most `device_fraction` of the
    device; beyond it, the allocator releases its cached segments before it
    reserves more. The learner holds what is allocated now plus the bytes of
    the update's parameter state that do not exist yet: each trainable
    parameter's gradient and Adam moments. Admission refuses an update's episodes with a
    row above the allocator's limit, less what the learner holds, as a
    `LearnerMemoryError`, before the update starts. A pass plans for
    `planned_fraction` of the device, less what the learner holds; an
    admitted row above that plan runs alone. On a device without a memory
    bound, the host, a pass holds at most `host_rows` rows.
    """

    row: RowMemory
    planned_fraction: float
    device_fraction: float

    def reserve(self, device):
        """Limit the learner allocator's reserve on a CUDA device."""
        if _device_capacity(device) is not None:
            torch.cuda.set_per_process_memory_fraction(self.device_fraction, device)

    def admit(self, episodes, device, optimizers):
        """Refuse episodes with a row that no training pass of their update can hold."""
        capacity = _update_capacity(device, optimizers)
        if capacity is None:
            return
        total, held = capacity
        limit = self.device_fraction * total - held
        for episode in episodes:
            for nodes, arcs in episode_graph_sizes(episode):
                size = self.row.row_bytes(nodes, arcs)
                if size > limit:
                    raise LearnerMemoryError(
                        f"a training pass over a row of {nodes} graph nodes and {arcs} arcs "
                        f"needs {size:.0f} bytes, but the learner allocator has {limit:.0f} "
                        "bytes left beside the update's parameter gradients and optimizer state"
                    )

    def partition(self, observations, rows, device, optimizers, host_rows):
        """Split admitted `rows`, in order, into consecutive parts for one pass each."""
        rows = list(rows)
        capacity = _update_capacity(device, optimizers)
        if capacity is None:
            return [rows[start:start + host_rows] for start in range(0, len(rows), host_rows)]
        total, held = capacity
        planned = self.planned_fraction * total - held
        parts, part, used = [], [], 0.0
        for row in rows:
            size = row_bytes(observations, row, self.row)
            if part and used + size > planned:
                parts.append(part)
                part, used = [], 0.0
            part.append(row)
            used += size
        parts.append(part)
        return parts


# Adam keeps two moments in each trainable parameter's shape and dtype.
_ADAM_MOMENTS = ("exp_avg", "exp_avg_sq")


def unallocated_update_bytes(optimizers):
    """The bytes of an update's parameter state that do not exist yet.

    Each trainable parameter holds a gradient while a minibatch computes,
    until the learner releases it after the minibatch's step, and keeps its
    Adam moments from its first step on. What already exists counts as
    allocated.
    """
    pending = 0
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            for param in group["params"]:
                if not param.requires_grad:
                    continue
                size = param.numel() * param.element_size()
                state = optimizer.state.get(param, {})
                pending += size * (
                    (param.grad is None) + sum(moment not in state for moment in _ADAM_MOMENTS)
                )
    return pending


def _update_capacity(device, optimizers):
    """The device's total bytes and those an update holds, if the device is bounded."""
    capacity = _device_capacity(device)
    if capacity is None:
        return None
    total, allocated = capacity
    return total, allocated + unallocated_update_bytes(optimizers)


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


# A least-squares fit of the peak bytes per row on an RTX 4090, over rows of
# 104k to 427k graph nodes up to the largest Train size class (32x32
# Fabric), scaled up so that no measured row exceeds its model. One row of
# the largest graphs exceeds the plan and runs alone. Without the allocator
# limit, its passes fragment the reserve above 90% of the device.
LEARNER_MEMORY = LearnerMemoryBudget(
    row=RowMemory(node_bytes=21700.0, arc_bytes=7650.0),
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

    Episodes store their later observations as deltas against their first,
    so an episode's first observation counts once in each copy, and each
    later row adds only its delta. Each learner also holds the rebuilt rows
    of one pass at a time, `pass_rows` of them at most; the projection adds
    the rebuilt bytes of each learner's largest such rows. A local learner
    works in the driver, over the whole batch.
    """

    held_fraction: float

    def check(self, episodes, shards, pass_rows):
        driver = resident_observation_bytes(episodes)
        serialized = sum(serialized_observation_bytes(shard) for shard in shards)
        rebuilt = sum(
            rebuilt_pass_bytes(learner_episodes, pass_rows)
            for learner_episodes in (shards or (episodes,))
        )
        projected = driver + _REMOTE_SHARD_COPIES * serialized + rebuilt
        limit = self.held_fraction * (psutil.virtual_memory().available + driver)
        if projected > limit:
            raise LearnerMemoryError(
                f"the learner batch would hold {projected:.0f} host bytes "
                f"({driver:.0f} observation bytes in the driver, {serialized:.0f} "
                f"serialized for {len(shards)} remote learners and held twice, and "
                f"{rebuilt:.0f} rebuilt for one pass of each learner), "
                f"above the host memory budget of {limit:.0f} bytes"
            )


# The object store holds each serialized shard, and its learner holds a
# deserialized copy.
_REMOTE_SHARD_COPIES = 2

LEARNER_HOST_MEMORY = HostMemoryBudget(held_fraction=0.8)


def rebuilt_pass_rows(config):
    """The most rows whose observations one learner pass holds rebuilt on the host.

    A CUDA learner rebuilds each row just before copying it to the device.
    On a CPU learner, a pass computes the rebuilt rows themselves, and its
    passes hold at most one minibatch.
    """
    return 1 if config.num_gpus_per_learner else config.minibatch_size


def rebuilt_row_bytes(episode):
    """The bytes of each of an episode's observations, rebuilt whole."""
    sizes = np.zeros(len(episode.observations), dtype=np.int64)
    for column in episode.observations.data.values():
        if isinstance(column, RaggedBatch):
            sizes += [row.nbytes for row in column]
        else:
            sizes += column[0].nbytes
    return sizes


def rebuilt_pass_bytes(episodes, pass_rows):
    """The rebuilt bytes of the `pass_rows` largest observations of the episodes."""
    sizes = np.concatenate([rebuilt_row_bytes(episode) for episode in episodes])
    return int(np.sort(sizes)[::-1][:pass_rows].sum())


def _stored_observation_arrays(episode):
    """Yield the array objects that store an episode's observations."""
    pending = [episode.observations.data]
    while pending:
        value = pending.pop()
        if isinstance(value, np.ndarray):
            yield value
        elif isinstance(value, ColumnDelta):
            pending.extend((value.base, value.positions, value.values))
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


def collective_timeout_s(config):
    """The learner process-group timeout for a recipe's minibatches.

    Between two collectives a learner computes at most one minibatch, or
    its shard's connectors, which take less. Work-balanced shards
    and shuffled minibatches keep the learners close, but a minibatch drawn
    entirely from the largest Train graphs bounds a peer's wait. A compiling
    learner may also compile its training graphs within that minibatch.
    Twice the measured time leaves room for host contention.
    """
    compile_s = TRAINING_COMPILE_SECONDS if learner_compiles(config) else 0
    return ceil(2 * (config.minibatch_size * _LARGEST_TRAINING_SECONDS_PER_ROW + compile_s))


def episode_graph_sizes(episode):
    """Yield the graph nodes and arcs of each of an episode's rows."""
    for t in range(len(episode)):
        observation = episode.get_observations(t)
        yield len(observation[NODE_COLUMN]), len(observation[ARC_COLUMN])


def episode_work(episode):
    """Estimate an episode's training work by its rows' modeled pass bytes."""
    return sum(LEARNER_MEMORY.row.row_bytes(*sizes) for sizes in episode_graph_sizes(episode))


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


def select_rows(batch, rows):
    """Select the given rows of a host column batch, in their stored form."""
    index = torch.as_tensor(rows, dtype=torch.long)

    def select(column):
        if column is None:
            return None
        if isinstance(column, RaggedBatch):
            return column[rows]
        return column[index]

    return {key: graph_space_utils.map_structure(select, value) for key, value in batch.items()}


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
