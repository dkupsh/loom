"""Correction's learner-side episode and batch boundary."""

from math import ceil

from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.learner_group import LearnerGroup
from ray.rllib.core.learner.training_data import TrainingData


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


class _WholeEpisodeTrainingData(TrainingData):
    def shard(self, num_shards, *, minibatch_size=None, num_epochs=1, **kwargs):
        if len(self.episodes) < num_shards:
            raise ValueError("correction PPO needs at least one episode per learner")

        # RLlib's default sharder slices episodes at exact transition counts.
        # Balance the row counts while keeping each trajectory on one learner.
        shards = [[] for _ in range(num_shards)]
        lengths = [0] * num_shards
        for episode in sorted(self.episodes, key=len, reverse=True):
            index = lengths.index(min(lengths))
            shards[index].append(episode)
            lengths[index] += len(episode)

        # The cyclic iterator must cover the largest shard and run the same
        # number of optimizer iterations on every DDP rank.
        iterations = ceil(num_epochs * max(lengths) / minibatch_size) if minibatch_size else 0
        return [
            (TrainingData(episodes=shard), {"num_total_minibatches": iterations})
            for shard in shards
        ]


class WholeEpisodeLearnerGroup(LearnerGroup):
    """Send intact correction trajectories through RLlib's learner pipeline."""

    def update(self, *, episodes=None, **kwargs):
        if episodes is None:
            raise ValueError("correction PPO updates require sampled episodes")
        require_complete_episodes(episodes)
        return super().update(
            training_data=_WholeEpisodeTrainingData(episodes=episodes), **kwargs
        )
