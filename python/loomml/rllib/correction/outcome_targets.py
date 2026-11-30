"""Train priors and complete-episode targets for correction outcome heads."""

import json
import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
from ray.rllib.connectors.connector_v2 import ConnectorV2

from loomml._core import correction as native
from loomml.env.correction import QUALITY_TARGET, QUALITY_TARGET_PRESENT, VIOLATIONS
from loomml.train.corpus import CorrectionCorpusManifest, Split


class OutcomeChannel(str, Enum):
    OVERUSE = "overuse"
    OTHER = "other"
    UNROUTED = "unrouted"
    QUALITY = "quality"


COUNT_CHANNELS = (
    OutcomeChannel.OVERUSE,
    OutcomeChannel.OTHER,
    OutcomeChannel.UNROUTED,
)
OUTCOME_PRIORS = "outcome_priors"
OUTCOME_TARGETS = "correction_outcome_targets"


@dataclass(frozen=True)
class _OutcomePriors:
    """Per-root means in count-channel order."""

    counts: tuple[tuple[float, float], ...]


def _count_targets(violations, anchors):
    if anchors <= 0:
        raise ValueError("correction outcome targets require a positive anchor count")
    overuse = violations["CapacityOveruse"]
    unrouted = violations["UnroutedObligation"]
    other = sum(violations.values()) - overuse - unrouted
    return {
        channel.value: (count / (count + anchors), float(count == 0))
        for channel, count in zip(COUNT_CHANNELS, (overuse, other, unrouted))
    }


def outcome_priors_from_manifest(manifest: CorrectionCorpusManifest) -> _OutcomePriors:
    """Compute unweighted per-root means from the admitted Train start facts."""
    if (
        not isinstance(manifest, CorrectionCorpusManifest)
        or manifest.split is not Split.TRAIN
    ):
        raise ValueError("correction outcome priors require the Train manifest")
    rows = json.loads(manifest.canonical_bytes)["admitted"]
    if not rows:
        raise ValueError("correction outcome priors require admitted Train roots")
    violation_keys = set(native.mapping_violation_keys())
    targets = []
    for row in rows:
        counts = row.get("start_violation_counts")
        if not isinstance(counts, dict) or counts.keys() != violation_keys:
            raise ValueError("Train start violation counts must match the Mapping registry")
        targets.append(_count_targets(counts, row["anchor_count"]))
    means = tuple(
        tuple(
            math.fsum(target[channel.value][index] for target in targets) / len(targets)
            for index in range(2)
        )
        for channel in COUNT_CHANNELS
    )
    return _OutcomePriors(means)


class AddCorrectionOutcomeTargets(ConnectorV2):
    """Broadcast count pairs and presence-masked quality before learner batching."""

    def __call__(self, *, rl_module, batch, episodes, **kwargs):
        violation_keys = native.mapping_violation_keys()
        for episode in self.single_agent_episode_iterator(
            episodes, agents_that_stepped_only=False
        ):
            if not episode.is_terminated or episode.is_truncated or episode.t_started:
                raise ValueError(
                    "correction outcome targets require a complete terminated episode"
                )
            start = episode.get_observations(0)
            anchors = int(np.count_nonzero(start["node_movable"] == 1))
            terminal = episode.get_infos(-1)
            counts = dict(zip(violation_keys, terminal[VIOLATIONS], strict=True))
            count_targets = _count_targets(counts, anchors)
            targets = {
                name: np.asarray(pair, dtype=np.float32)
                for name, pair in count_targets.items()
            }
            present = terminal[QUALITY_TARGET_PRESENT]
            targets[OutcomeChannel.QUALITY.value] = np.float32(
                terminal[QUALITY_TARGET] if present else 0.0
            )
            targets[QUALITY_TARGET_PRESENT] = bool(present)
            self.add_n_batch_items(
                batch, OUTCOME_TARGETS, [targets] * len(episode), len(episode), episode
            )
        return batch
