"""Training-only value networks for the correction policy."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .actor import GraphUnion, _Groups, _WIDTH, _group_max, _group_sum
from .outcome_targets import COUNT_CHANNELS, OutcomeChannel


_MIN_ZERO_PROBABILITY = 1 / 1000
_QUALITY_PRIOR = 1 / 2


def pool_nodes(graphs: GraphUnion, nodes: Tensor) -> Tensor:
    """Concatenate the mean, size-normalized sum, and maximum per graph."""
    lengths = graphs.node_offsets.diff()
    groups = _Groups(graphs.node_graph, lengths.numel(), lengths)
    counts = lengths.clamp_min(1).to(nodes.dtype).unsqueeze(1)
    sums = _group_sum(nodes, groups)
    maxima = _group_max(nodes, groups).masked_fill(lengths[:, None] == 0, 0.0)
    return torch.cat((sums / counts, sums / counts.sqrt(), maxima), dim=-1)


def _value_network(outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(3 * _WIDTH),
        nn.Linear(3 * _WIDTH, _WIDTH),
        nn.GELU(),
        nn.Linear(_WIDTH, outputs),
    )


class ScalarCritic(nn.Module):
    """Read the pooled encoder features through a stop-gradient."""

    def __init__(self):
        super().__init__()
        self.network = _value_network(1)

    def forward(self, pooled: Tensor) -> Tensor:
        return self.network(pooled.detach()).squeeze(-1)


class OutcomePredictions(NamedTuple):
    """Per-row count pairs (normalized count, zero-count logit) and quality."""

    pooled_leaf: Tensor
    predictions: dict[str, Tensor]


class OutcomeHeads(nn.Module):
    """Independent heads whose encoder gradients are requested per channel."""

    def __init__(self, priors):
        super().__init__()
        self.heads = nn.ModuleDict()
        if set(priors) != {channel.value for channel in COUNT_CHANNELS}:
            raise ValueError("correction outcomes require the three Train count priors")
        with torch.no_grad():
            for channel in COUNT_CHANNELS:
                count, zero = priors[channel.value]
                if not (0 <= count <= 1 and 0 <= zero <= 1):
                    raise ValueError("correction outcome priors must be in [0, 1]")
                zero = min(max(zero, _MIN_ZERO_PROBABILITY), 1 - _MIN_ZERO_PROBABILITY)
                head = _value_network(2)
                head[-1].weight.zero_()
                zero_logit = math.log(zero / (1 - zero))
                head[-1].bias.copy_(head[-1].bias.new_tensor([count, zero_logit]))
                self.heads[channel.value] = head
            quality = _value_network(1)
            quality[-1].weight.zero_()
            quality[-1].bias.fill_(_QUALITY_PRIOR)
            self.heads[OutcomeChannel.QUALITY.value] = quality

    def forward(self, pooled: Tensor) -> OutcomePredictions:
        # A loss can update its own head directly. The learner can then use
        # its gradient on this leaf as the VJP input on the original pooling.
        leaf = pooled.detach().requires_grad_(
            pooled.requires_grad and torch.is_grad_enabled()
        )
        predictions = {name: head(leaf) for name, head in self.heads.items()}
        quality = OutcomeChannel.QUALITY.value
        predictions[quality] = predictions[quality].squeeze(-1)
        return OutcomePredictions(leaf, predictions)
