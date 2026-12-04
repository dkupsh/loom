"""Correction's learner-side episode and batch boundary."""

from copy import copy
from dataclasses import dataclass
from math import ceil

import torch
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core import DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.learner_group import LearnerGroup
from ray.rllib.core.learner.training_data import TrainingData
from ray.rllib.utils.spaces import graph_space_utils
from ray.rllib.utils.spaces.ragged import RaggedBatch

from .diagnostics import STALE_EPISODES
from .memory import (
    LEARNER_HOST_MEMORY,
    collective_timeout_s,
    episode_work,
    rebuilt_pass_rows,
)
from .sampling import require_sampling_source
from .training_state import learner_weights_digest


class CorrectionTrainingInputError(ValueError):
    """A training setting that correction training refuses."""


def require_no_policies_to_train(policies_to_train):
    """Correction trains its single module and supports no policies_to_train.

    Validation and the config's learner and learner group builders run this
    rule before they copy anything.
    """
    if policies_to_train is not None:
        raise CorrectionTrainingInputError(
            "correction training trains its single module and does not support "
            "policies_to_train"
        )


def refuse_module_change():
    """Correction trains exactly one module, the default one: the learner and
    the learner group refuse to add or remove a module."""
    raise CorrectionTrainingInputError(
        "correction training trains its single default module and does not support "
        "adding or removing modules"
    )


def without_policies_to_train(config):
    """A deep copy of the config without the policies_to_train correction ignores.

    The filter is cleared on a shallow snapshot first, so the deep copy never
    reaches it.
    """
    if config.policies_to_train is None:
        return config
    snapshot = copy(config)
    # Bypass the frozen-config gate: the snapshot is private to this copy.
    object.__setattr__(snapshot, "policies_to_train", None)
    return snapshot.copy()


def configured_minibatch_size(config, minibatch_size=None):
    """The configured minibatch size, which no update may override.

    The learner passes, the epoch padding, and the host memory plan all count
    rows per configured minibatch.
    """
    if minibatch_size is not None and minibatch_size != config.minibatch_size:
        raise CorrectionTrainingInputError(
            f"correction PPO minibatches use the configured size {config.minibatch_size}, "
            f"not {minibatch_size}"
        )
    return config.minibatch_size


def require_complete_episodes(episodes):
    for episode in episodes:
        if (
            not episode.is_terminated
            or episode.is_truncated
            or episode.t_started != 0
            or len(episode) == 0
        ):
            raise ValueError("correction training requires complete, terminated episodes")


class WholeEpisodeLossMask(ConnectorV2):
    """Mark each real transition for RLlib's GAE and PPO connectors."""

    def __call__(self, *, batch, episodes, **kwargs):
        require_complete_episodes(episodes)
        for episode in episodes:
            self.add_n_batch_items(
                batch, Columns.LOSS_MASK, [True] * len(episode), len(episode), episode
            )
        return batch


class PadPPOEpoch(ConnectorV2):
    """Give RLlib's cyclic iterator equally sized, aligned epochs.

    Every remote learner pads its batch to the row count that the learner
    group sets for the update, a multiple of the minibatch size that holds
    the largest shard. A local learner pads to its own next multiple.
    """

    def __init__(self, *, minibatch_size, **kwargs):
        super().__init__(**kwargs)
        self.minibatch_size = minibatch_size
        self.padded_rows = None

    def __call__(self, *, batch, **kwargs):
        # One trainable module per rank. Pad after GAE and any outcome
        # connectors so synthetic rows never enter trajectory computations.
        module_id, = batch
        data = batch[module_id]
        row_count = data[Columns.LOSS_MASK].numel()
        rows = row_count if self.padded_rows is None else self.padded_rows
        if rows < row_count:
            raise ValueError("correction PPO padding is below the learner's row count")
        padding = epoch_rows(rows, self.minibatch_size) - row_count
        if padding == 0:
            return batch

        def repeat_row(column):
            if isinstance(column, RaggedBatch):
                return column + RaggedBatch([column[0]] * padding)
            if column is None:
                return None
            return torch.cat((column, column[:1].expand((padding,) + column.shape[1:])))

        data = graph_space_utils.map_structure(repeat_row, data)
        data[Columns.LOSS_MASK][row_count:] = False
        batch[module_id] = data
        return batch


def whole_episode_ppo_loss(learner, upstream, *, module_id, config, batch, fwd_out):
    """Weight RLlib's PPO loss by each rank's number of real transitions."""
    if not batch[Columns.LOSS_MASK].any():
        # Keep the PPO graph alive for DDP on a rank that has only padding.
        mask = batch[Columns.LOSS_MASK].clone()
        mask[0] = True
        batch = {**batch, Columns.LOSS_MASK: mask}
        return upstream(module_id=module_id, config=config, batch=batch, fwd_out=fwd_out) * 0
    loss = upstream(module_id=module_id, config=config, batch=batch, fwd_out=fwd_out)
    # The learner reduces the logged KL across ranks once per minibatch.
    return loss * learner.minibatch_scale.ppo


def balanced_shards(episodes, num_shards):
    """Shard whole episodes, balancing their modeled training work.

    RLlib's default sharder slices episodes at exact transition counts. This
    keeps each trajectory on one learner and balances the work, so no learner
    waits long for its peers. The learner group supplies at least one
    episode per shard.
    """
    shards = [[] for _ in range(num_shards)]
    work = [0.0] * num_shards
    for episode, cost in sorted(
        ((episode, episode_work(episode)) for episode in episodes),
        key=lambda item: item[1], reverse=True,
    ):
        index = work.index(min(work))
        shards[index].append(episode)
        work[index] += cost
    return shards


def epoch_rows(rows, minibatch_size):
    """The next multiple of the minibatch size that holds `rows` rows."""
    return ceil(rows / minibatch_size) * minibatch_size


@dataclass
class _WholeEpisodeTrainingData(TrainingData):
    shards: tuple = ()
    padded_rows: int = 0

    def shard(self, num_shards, **kwargs):
        if len(self.shards) != num_shards:
            raise ValueError("correction PPO shards must match the remote learners")
        return [
            (TrainingData(episodes=shard), {"padded_rows": self.padded_rows})
            for shard in self.shards
        ]


class EpisodeShortageError(ValueError):
    """Fewer sampled episodes were acted with the learners' weights than there are learners."""


# The episode's `custom_data` key for the digest of the weights that acted it.
ACTING_WEIGHTS = "correction_acting_weights"


def acting_weights_digest(module):
    """The digest of the weights with which a module acts and records critic values.

    A runner's module holds exactly the learner module's inference-only state,
    so both sides hash the same tensors, by name, dtype, shape, and bytes.
    """
    return learner_weights_digest(module.get_state(inference_only=True))


def acted_with(episode, digest):
    """Whether an episode was acted with the weights of the given digest.

    An episode whose weights changed while its runner sampled it names no
    weights and was acted with none.
    """
    return episode.custom_data.get(ACTING_WEIGHTS) == digest


class WholeEpisodeLearnerGroup(LearnerGroup):
    """Send intact correction trajectories through RLlib's learner pipeline."""

    def __init__(self, *, config, **kwargs):
        # The base destructor also runs if validation refuses construction.
        self._is_shut_down = True
        require_sampling_source(config)
        self.check_cursor_available = None
        self.metrics = None
        config = config.copy(copy_frozen=False).learners(
            learner_collective_timeout_s=collective_timeout_s(config.minibatch_size)
        )
        super().__init__(config=config, **kwargs)

    def get_ctor_args_and_kwargs(self):
        args, kwargs = super().get_ctor_args_and_kwargs()
        return args, {**kwargs, "config": without_policies_to_train(kwargs["config"])}

    def add_module(self, **kwargs):
        refuse_module_change()

    def remove_module(self, module_id, **kwargs):
        refuse_module_change()

    def update(self, *, episodes=None, minibatch_size=None, **kwargs):
        if episodes is None:
            raise ValueError("correction PPO updates require sampled episodes")
        minibatch_size = configured_minibatch_size(self.config, minibatch_size)
        if self.check_cursor_available is not None:
            self.check_cursor_available()
        require_complete_episodes(episodes)
        episodes = self._current_episodes(episodes)
        shards = () if self.is_local else tuple(balanced_shards(episodes, len(self)))
        # Refuse before any shard is serialized, so that no learner starts.
        LEARNER_HOST_MEMORY.check(episodes, shards, rebuilt_pass_rows(self.config))
        padded_rows = max(
            (epoch_rows(sum(map(len, shard)), minibatch_size) for shard in shards),
            default=0,
        )
        return super().update(
            training_data=_WholeEpisodeTrainingData(
                episodes=episodes, shards=shards, padded_rows=padded_rows
            ),
            minibatch_size=minibatch_size,
            **kwargs,
        )

    def weights_seq_no(self):
        """The sequence number of the weights that every learner holds."""
        (current,) = {
            result.get() for result in self.foreach_learner(lambda learner: learner._weights_seq_no)
        }
        return current

    def weights_digest(self):
        """The acting-weights digest of the weights that every learner holds.

        An episode is current for an update only if its runner stamped it
        with this digest.
        """
        (current,) = {
            result.get() for result in self.foreach_learner(
                lambda learner: acting_weights_digest(learner.module[DEFAULT_MODULE_ID].unwrapped())
            )
        }
        return current

    def _current_episodes(self, episodes):
        """Keep the episodes acted with the learners' weights and count the rest.

        A runner stamps each episode with the digest of the weights it acted
        with. Any change to the learners' weights since, by an update, a
        restore, or any other install, or a runner that Ray restarted after a
        weight sync and acts with its constructor weights, leaves a different
        digest, and the episode's critic values would not come from the
        weights it trains. Fewer current episodes than learners, at least one
        with a local learner, is an `EpisodeShortageError` before any learner
        starts, whether stale episodes were dropped or the batch was already
        short.
        """
        current = self.weights_digest()
        accepted = [episode for episode in episodes if acted_with(episode, current)]
        if self.metrics is not None:
            self.metrics.log_value(STALE_EPISODES, len(episodes) - len(accepted), reduce="sum")
        if len(accepted) < max(1, len(self)):
            raise EpisodeShortageError(
                f"{len(accepted)} of {len(episodes)} sampled episodes were acted with the "
                f"learners' weights {current[:12]}, fewer than one per learner"
            )
        return accepted
