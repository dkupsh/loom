"""Training-only value networks for the correction policy."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from loomml.env.correction import CLOCK_WIDTH

from .actor import _GLOBAL_WIDTH, _WIDTH
from .outcome_targets import COUNT_CHANNELS, OutcomeChannel, _OutcomePriors


_MIN_ZERO_PROBABILITY = 1 / 1000
_QUALITY_PRIOR = 1 / 2


class _ValueHead(nn.Module):
    def __init__(self, pool_width: int, state_width: int, outputs: int):
        super().__init__()
        self.pool_norm = nn.LayerNorm(pool_width)
        self.pool_projection = nn.Linear(pool_width, _WIDTH)
        self.state_projection = nn.Linear(state_width, _WIDTH, bias=False)
        self.activation = nn.GELU()
        self.readout = nn.Linear(_WIDTH, outputs)
        nn.init.zeros_(self.state_projection.weight)

    def forward(self, pooled: Tensor, state: Tensor) -> Tensor:
        hidden = self.pool_projection(self.pool_norm(pooled)) + self.state_projection(state)
        return self.readout(self.activation(hidden))


class ScalarCritic(nn.Module):
    """Read the pooled encoder features through a stop-gradient."""

    def __init__(self, pool_width: int):
        super().__init__()
        self.network = _ValueHead(pool_width, _GLOBAL_WIDTH + CLOCK_WIDTH, 1)

    def forward(self, pooled: Tensor, global_features: Tensor, clock: Tensor) -> Tensor:
        state = torch.cat((global_features, clock), dim=-1)
        return self.network(pooled.detach(), state).squeeze(-1)


class OutcomePredictions(NamedTuple):
    """Per-row count pairs (normalized count, zero-count logit) and quality."""

    pooled_leaf: Tensor
    predictions: dict[str, Tensor]


class OutcomeHeads(nn.Module):
    """Independent heads whose encoder gradients are requested per channel."""

    _FEASIBLE_INCUMBENT = slice(_GLOBAL_WIDTH - 1, _GLOBAL_WIDTH)
    _REMAINING_COUNTS = slice(1, 3)

    def __init__(self, priors: _OutcomePriors, pool_width: int):
        super().__init__()
        self.heads = nn.ModuleDict()
        with torch.no_grad():
            for channel, (count, zero) in zip(COUNT_CHANNELS, priors.counts, strict=True):
                if not (0 <= count <= 1 and 0 <= zero <= 1):
                    raise ValueError("correction outcome priors must be in [0, 1]")
                zero = min(max(zero, _MIN_ZERO_PROBABILITY), 1 - _MIN_ZERO_PROBABILITY)
                head = _ValueHead(pool_width, 3, 2)
                head.readout.weight.zero_()
                zero_logit = math.log(zero / (1 - zero))
                head.readout.bias.copy_(head.readout.bias.new_tensor([count, zero_logit]))
                self.heads[channel.value] = head
            quality = _ValueHead(pool_width, 3, 1)
            quality.readout.weight.zero_()
            quality.readout.bias.fill_(_QUALITY_PRIOR)
            self.heads[OutcomeChannel.QUALITY.value] = quality

    def forward(
        self, pooled: Tensor, global_features: Tensor, clock: Tensor
    ) -> OutcomePredictions:
        # A loss can update its own head directly. The learner can then use
        # its gradient on this leaf as the VJP input on the original pooling.
        leaf = pooled.detach().requires_grad_(
            pooled.requires_grad and torch.is_grad_enabled()
        )
        state = torch.cat(
            (global_features[:, self._FEASIBLE_INCUMBENT], clock[:, self._REMAINING_COUNTS]),
            dim=-1,
        )
        predictions = {name: head(leaf, state) for name, head in self.heads.items()}
        quality = OutcomeChannel.QUALITY.value
        predictions[quality] = predictions[quality].squeeze(-1)
        return OutcomePredictions(leaf, predictions)
