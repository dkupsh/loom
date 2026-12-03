"""The two categorical factors of a correction action."""

import torch
from ray.rllib.core.distribution.distribution import Distribution

from .actor import _offsets, _row_owners


CANDIDATE_SET = "candidate_set"


def action_inputs(anchor_logits, value_logits, taken_anchors, candidates):
    return {
        "anchor": anchor_logits,
        "value": value_logits,
        "taken_anchor": taken_anchors,
        CANDIDATE_SET: candidates,
    }


class _CategoricalRows:
    def __init__(self, rows, support=None):
        if any(row.ndim != 1 or row.dtype != torch.float32 for row in rows):
            raise ValueError("correction logits must be float32 vectors")
        self.lengths = [len(row) for row in rows]
        if not self.lengths or min(self.lengths) == 0:
            raise ValueError("a correction categorical factor needs a nonempty domain per row")
        logits = torch.cat(tuple(rows))
        if support is None:
            self.support = torch.ones_like(logits, dtype=torch.bool)
        else:
            if any(row.ndim != 1 or row.dtype != torch.bool for row in support):
                raise ValueError("correction value support must be boolean vectors")
            if [len(row) for row in support] != self.lengths:
                raise ValueError("value support must match the domain of every row")
            self.support = torch.cat(tuple(support))
        valid = torch.where(self.support, torch.isfinite(logits), torch.isneginf(logits))
        if not valid.all():
            raise ValueError("correction logits must be finite on support and -inf off support")

        counts = torch.tensor(self.lengths, device=logits.device, dtype=torch.long)
        self.offsets = _offsets(counts)
        self.owner = _row_owners(counts, logits.numel())
        # Finite float32 logits can span more than the largest float32 gap.
        logits = logits.double()
        maxima = logits.new_full((len(rows),), float("-inf"))
        maxima.scatter_reduce_(0, self.owner, logits.detach(), "amax", include_self=True)
        if not torch.isfinite(maxima).all():
            raise ValueError("every correction categorical factor needs a supported choice")
        centered = logits - maxima[self.owner]
        totals = self._sum_by_row(centered.exp())
        self.log_probs = centered - totals.log()[self.owner]
        self.supported_log_probs = self.log_probs.masked_fill(~self.support, 0.0)

    def _sum_by_row(self, terms):
        return terms.new_zeros(len(self.lengths)).index_add_(0, self.owner, terms)

    def logp(self, ordinals):
        starts, ends = self.offsets[:-1], self.offsets[1:]
        if ((ordinals < 0) | (ordinals >= ends - starts)).any():
            raise ValueError("correction action is outside its factor's domain")
        return self.log_probs[starts + ordinals]

    def draw(self, generator=None):
        return torch.stack([
            row.multinomial(1, generator=generator).squeeze(0)
            for row in self.log_probs.exp().split(self.lengths)
        ])

    def entropy(self):
        return self._sum_by_row(-self.log_probs.exp() * self.supported_log_probs)

    def top_two_margin(self):
        highest = self.log_probs.new_full((len(self.lengths),), float("-inf"))
        highest.scatter_reduce_(0, self.owner, self.log_probs, "amax")
        indices = torch.arange(self.log_probs.numel(), device=self.owner.device)
        first = self.offsets[1:].clone()
        first.scatter_reduce_(
            0, self.owner,
            torch.where(self.log_probs == highest[self.owner], indices, first[self.owner]), "amin",
        )
        remaining = self.log_probs.masked_fill(indices == first[self.owner], float("-inf"))
        second = highest.new_full(highest.shape, float("-inf"))
        second.scatter_reduce_(0, self.owner, remaining, "amax")
        return (highest - second).masked_fill(~second.isfinite(), float("nan"))

    def kl(self, other):
        if self.lengths != other.lengths or not torch.equal(self.support, other.support):
            raise ValueError("correction KL requires matching categorical supports")
        difference = self.supported_log_probs - other.supported_log_probs
        return self._sum_by_row(self.log_probs.exp() * difference)


class CorrectionActionDistribution(Distribution):
    """PPO statistics for an anchor factor and one recorded value factor per row."""

    def __init__(self, anchor_factors, value_factors, taken_anchors):
        if len(anchor_factors.lengths) != len(value_factors.lengths):
            raise ValueError("anchor and value factors must have the same batch size")
        if taken_anchors.shape != (len(anchor_factors.lengths),):
            raise ValueError("one taken anchor is required per correction action")
        self._anchors = anchor_factors
        self._values = value_factors
        self._taken_anchors = taken_anchors

    @classmethod
    def from_logits(cls, logits, **kwargs):
        return cls(
            _CategoricalRows(logits["anchor"]),
            _CategoricalRows(logits["value"], logits[CANDIDATE_SET]["supported"]),
            logits["taken_anchor"],
        )

    @classmethod
    def draw(cls, anchor_logits, score_values, generator=None):
        """Take the anchor first, then ask for its domain and sample within it.

        The scorer returns the value-logit rows and native candidate-set columns
        for the given anchor ordinals. The returned inputs reconstruct the same
        taken-prefix distribution on the learner. Both draws use `generator`,
        or Torch's default generator when it is None.
        """
        anchors = _CategoricalRows(anchor_logits)
        taken_anchors = anchors.draw(generator).int()
        value_logits, candidates = score_values(taken_anchors)
        values = _CategoricalRows(value_logits, candidates["supported"])
        taken_values = values.draw(generator).int()
        actions = torch.stack([taken_anchors, taken_values], dim=1)
        logp = anchors.logp(taken_anchors) + values.logp(taken_values)
        return actions, logp, action_inputs(anchor_logits, value_logits, taken_anchors, candidates)

    def sample(self, **kwargs):
        raise NotImplementedError("drawing a new prefix requires live value scoring via draw")

    def rsample(self, **kwargs):
        raise NotImplementedError("correction actions are discrete ordinals")

    @staticmethod
    def required_input_dim(space, **kwargs):
        raise NotImplementedError("correction action factors have ragged widths")

    def logp(self, actions, **kwargs):
        if actions.shape != (self._taken_anchors.numel(), 2):
            raise ValueError("correction actions must be pairs of ordinals")
        if actions.dtype not in (torch.int32, torch.int64):
            raise ValueError("correction actions must hold integer ordinals")
        if not torch.equal(actions[:, 0], self._taken_anchors):
            raise ValueError("value logits are conditioned on a different anchor")
        return self._anchors.logp(actions[:, 0]) + self._values.logp(actions[:, 1])

    def entropy(self, **kwargs):
        return self._anchors.entropy() + self._values.entropy()

    def factor_diagnostics(self):
        return (
            self._anchors.entropy(), self._values.entropy(),
            self._anchors.top_two_margin(), self._values.top_two_margin(),
        )

    def kl(self, other, **kwargs):
        if not torch.equal(self._taken_anchors, other._taken_anchors):
            raise ValueError("correction KL requires the same taken anchor")
        return self._anchors.kl(other._anchors) + self._values.kl(other._values)
