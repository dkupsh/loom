"""Learner diagnostics over real PPO minibatch rows."""

from collections import defaultdict

import numpy as np
import torch
from ray.rllib.core.columns import Columns
from ray.rllib.evaluation.postprocessing import Postprocessing
from torch.nn import functional as F

from loomml.env.correction import QUALITY_TARGET_PRESENT

from .diagnostics import DIAGNOSTIC_GROUP, LEARNER_ROWS, _breakdowns, _group_dict
from .outcome_targets import COUNT_CHANNELS, OUTCOME_TARGETS, OutcomeChannel


_POLICY_METRICS = (
    "kl", "clip_fraction", "anchor_entropy", "value_entropy", "anchor_margin", "value_margin",
)

_PREDICTIONS = (
    ("critic",),
    *((channel.value, target) for channel in COUNT_CHANNELS for target in ("count", "zero")),
    (OutcomeChannel.QUALITY.value,),
)


def _prediction_rows(eligible, target, prediction, error):
    target, residual = target.double(), target.double() - prediction.double()
    return torch.stack((eligible, target, residual, error), dim=-1).masked_fill(~eligible[:, None], 0)


@torch.no_grad()
def log_learner_rows(metrics, module_id, module, config, batch, fwd_out, outcomes):
    mask = batch[Columns.LOSS_MASK]
    labels = batch[DIAGNOSTIC_GROUP][mask]
    if not labels.numel():
        return
    keys, inverse = torch.unique(labels, dim=0, return_inverse=True)
    dist_cls = module.get_train_action_dist_cls()
    current = dist_cls.from_logits(fwd_out[Columns.ACTION_DIST_INPUTS])
    behavior = module.get_exploration_action_dist_cls().from_logits(batch[Columns.ACTION_DIST_INPUTS])
    ratio = (current.logp(batch[Columns.ACTIONS]) - batch[Columns.ACTION_LOGP]).exp()
    policy = (
        behavior.kl(current),
        (ratio < 1 - config.clip_param) | (ratio > 1 + config.clip_param),
        *current.factor_diagnostics(),
    )
    scalar = torch.stack(policy, dim=-1)[mask]
    present = scalar.isfinite()
    policy_stats = torch.stack((present, scalar.masked_fill(~present, 0)), dim=-1)

    value = module.compute_values(batch, embeddings=fwd_out[Columns.EMBEDDINGS])[mask]
    value_target = batch[Postprocessing.VALUE_TARGETS][mask]
    full = mask[mask]
    prediction_stats = [_prediction_rows(full, value_target, value, (value - value_target).square())]
    targets = batch[OUTCOME_TARGETS]
    for channel in COUNT_CHANNELS:
        count, zero = outcomes[channel.value][mask].unbind(-1)
        count_target, zero_target = targets[channel.value][mask].unbind(-1)
        prediction_stats.extend((
            _prediction_rows(full, count_target, count, (count - count_target).square()),
            _prediction_rows(full, zero_target, zero.sigmoid(),
                             F.binary_cross_entropy_with_logits(zero, zero_target, reduction="none")),
        ))
    quality = OutcomeChannel.QUALITY.value
    prediction, target = outcomes[quality][mask], targets[quality][mask]
    prediction_stats.append(_prediction_rows(
        targets[QUALITY_TARGET_PRESENT][mask], target, prediction, (prediction - target).square(),
    ))

    values = torch.cat((full[:, None], policy_stats.flatten(1)), dim=1).double()
    totals = values.new_zeros((len(keys), values.shape[1])).index_add_(0, inverse, values)

    predictions = torch.stack(prediction_stats, dim=1)
    counts, target, residual, error = predictions.new_zeros(
        (len(keys), len(_PREDICTIONS), predictions.shape[-1])
    ).index_add_(0, inverse, predictions).unbind(-1)
    means = torch.stack((target, residual), dim=-1) / counts.clamp_min(1)[..., None]
    centered = (predictions[..., 1:3] - means[inverse]).square()
    centered = centered.masked_fill(~predictions[..., :1].bool(), 0)
    moments = means.new_zeros(means.shape).index_add_(0, inverse, centered)
    totals = torch.cat((totals, torch.cat(
        (counts[..., None], means, moments, error[..., None]), dim=-1,
    ).flatten(1)), dim=1)
    metrics.log_value(
        (module_id, LEARNER_ROWS), (keys.cpu().tolist(), totals.cpu().tolist()), reduce="item_series"
    )


def compile_learner_rows(diagnostics, rows):
    grouped = defaultdict(list)
    for labels, totals in rows:
        for group, values in zip(labels, totals, strict=True):
            for path in _breakdowns(group):
                grouped[path].append(values)
    for path, totals in grouped.items():
        totals = np.asarray(totals, dtype=np.float64)
        policy_end = 1 + 2 * len(_POLICY_METRICS)
        trained, *values = totals[:, :policy_end].sum(axis=0)
        group = _group_dict(diagnostics, path)
        group["trained_steps"] = int(trained)
        for name, (count, total) in zip(
            _POLICY_METRICS, np.reshape(values, (-1, 2)), strict=True,
        ):
            if name in ("anchor_margin", "value_margin"):
                group[f"{name}_eligible"] = int(count)
            if count:
                group[name] = float(total / count)
        predictions = totals[:, policy_end:].reshape(len(totals), len(_PREDICTIONS), 6)
        for target, prediction in zip(_PREDICTIONS, predictions.swapaxes(0, 1), strict=True):
            weights = prediction[:, 0:1]
            count = weights.sum()
            result = _group_dict(group, ("predictions", *target))
            result["targets"] = int(count)
            if count:
                result["prediction_error"] = float(prediction[:, 5].sum() / count)
                means = prediction[:, 1:3]
                mean = (weights * means).sum(axis=0) / count
                target_variance, error_variance = (
                    prediction[:, 3:5] + weights * (means - mean) ** 2
                ).sum(axis=0)
                if count > 1 and target_variance > 0:
                    result["explained_variance"] = float(1 - error_variance / target_variance)
