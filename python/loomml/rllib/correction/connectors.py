"""Correction's learner-side episode and batch boundary."""

from dataclasses import dataclass
from math import ceil

import numpy as np
import torch
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core import COMPONENT_LEARNER, COMPONENT_RL_MODULE
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.learner_group import LearnerGroup
from ray.rllib.core.learner.training_data import TrainingData
from ray.rllib.utils.metrics import WEIGHTS_SEQ_NO
from ray.rllib.utils.spaces import graph_space_utils
from ray.rllib.utils.spaces.ragged import RaggedBatch

from .diagnostics import STALE_EPISODES
from .memory import LEARNER_HOST_MEMORY, collective_timeout_s, episode_work
from .sampling import require_sampling_source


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
        if not self.minibatch_size:
            return batch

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
    return ceil(rows / minibatch_size) * minibatch_size if minibatch_size else rows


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


class WeightsSequenceError(ValueError):
    """A state would change the learner module without advancing its weights sequence number."""


VERIFIED_INSTALL_REQUIRED = "use the verified checkpoint restore or warm start"


def require_weights_sequence(state, weights_seq_no):
    """Refuse a learner state that would rename the weights at `weights_seq_no`.

    Runners record the sequence number of the weights they act with, and the
    learner group trains only on episodes recorded with its own. So a number
    names one set of weights. RLlib installs a state's module only above the
    learner's number, except that it forces a module without a number, as
    `LearnerGroup.set_weights` sends it, and it adopts a lower number.
    """
    incoming = state.get(WEIGHTS_SEQ_NO, 0)
    if (COMPONENT_RL_MODULE in state and not incoming) or 0 < incoming < weights_seq_no:
        raise WeightsSequenceError(
            f"a state with weights sequence number {incoming} would change the module of "
            f"a learner at {weights_seq_no}; {VERIFIED_INSTALL_REQUIRED}"
        )


def acted_with(episode, weights_seq_no):
    """Whether every step of an episode was acted with the given weights."""
    return bool((np.asarray(episode.get_extra_model_outputs(WEIGHTS_SEQ_NO)) == weights_seq_no).all())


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

    def update(self, *, episodes=None, minibatch_size=None, **kwargs):
        if episodes is None:
            raise ValueError("correction PPO updates require sampled episodes")
        if minibatch_size is not None and minibatch_size != self.config.minibatch_size:
            raise ValueError("correction PPO minibatches must use the configured size")
        if self.check_cursor_available is not None:
            self.check_cursor_available()
        require_complete_episodes(episodes)
        episodes = self._current_episodes(episodes)
        shards = () if self.is_local else tuple(balanced_shards(episodes, len(self)))
        # Refuse before any shard is serialized, so that no learner starts.
        LEARNER_HOST_MEMORY.check(episodes, shards)
        padded_rows = max(
            (epoch_rows(sum(map(len, shard)), self.config.minibatch_size) for shard in shards),
            default=0,
        )
        return super().update(
            training_data=_WholeEpisodeTrainingData(
                episodes=episodes, shards=shards, padded_rows=padded_rows
            ),
            minibatch_size=self.config.minibatch_size,
            **kwargs,
        )

    def set_state(self, state):
        # Refuse here, before a learner raises and so ends the group.
        if COMPONENT_LEARNER in state:
            require_weights_sequence(state[COMPONENT_LEARNER], self.weights_seq_no())
        super().set_state(state)

    def restore_from_path(self, *args, **kwargs):
        # RLlib's checkpoint restore installs each learner's module before its
        # state, and `load_module_state` restores only the module, so neither
        # reaches the sequence rule.
        raise WeightsSequenceError(f"a learner group restore bypasses its weights sequence; {VERIFIED_INSTALL_REQUIRED}")

    def add_module(self, **kwargs):
        # The torch learner replaces an existing module without advancing the
        # weights sequence number.
        raise WeightsSequenceError("correction training has one fixed learner module")

    def remove_module(self, module_id, **kwargs):
        raise WeightsSequenceError("correction training has one fixed learner module")

    def weights_seq_no(self):
        """The sequence number of the weights that every learner holds."""
        (current,) = {
            result.get() for result in self.foreach_learner(lambda learner: learner._weights_seq_no)
        }
        return current

    def _current_episodes(self, episodes):
        """Keep the episodes acted with the learners' weights and count the rest.

        A runner records the weights sequence number of each step. One that
        Ray restarted after a weight sync acts with its constructor weights
        until the next sync, and its episodes would bring their critic values
        into GAE. Fewer current episodes than learners, at least one with a
        local learner, is an `EpisodeShortageError` before any learner starts,
        whether stale episodes were dropped or the batch was already short.
        """
        current = self.weights_seq_no()
        accepted = [episode for episode in episodes if acted_with(episode, current)]
        if self.metrics is not None:
            self.metrics.log_value(STALE_EPISODES, len(episodes) - len(accepted), reduce="sum")
        if len(accepted) < max(1, len(self)):
            raise EpisodeShortageError(
                f"{len(accepted)} of {len(episodes)} sampled episodes were acted with the "
                f"learners' weights {current}, fewer than one per learner"
            )
        return accepted
