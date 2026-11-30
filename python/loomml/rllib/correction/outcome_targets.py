"""Train priors and complete-episode targets for correction outcome heads."""

import json
import math
from enum import Enum, IntEnum

import numpy as np
from ray.rllib.connectors.connector_v2 import ConnectorV2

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

_VIOLATION_COUNT = 8


class _ViolationOrdinal(IntEnum):
    # Terminal info uses MappingObjectiveKinds.def order. Start facts use
    # the corresponding configuration spellings.
    UNROUTED_OBLIGATION = 0
    CAPACITY_OVERUSE = 1


def _count_targets(violations, overuse, unrouted, anchors):
    if anchors <= 0:
        raise ValueError("correction outcome targets require a positive anchor count")
    if len(violations) != _VIOLATION_COUNT:
        raise ValueError("correction outcome targets require all owner violation counts")
    other = sum(violations) - overuse - unrouted
    return {
        channel.value: (count / (count + anchors), float(count == 0))
        for channel, count in zip(COUNT_CHANNELS, (overuse, other, unrouted))
    }


def outcome_priors_from_manifest(manifest: CorrectionCorpusManifest):
    """Compute unweighted per-root means from the admitted Train start facts."""
    if manifest.split is not Split.TRAIN:
        raise ValueError("correction outcome priors require the Train manifest")
    rows = json.loads(manifest.canonical_bytes)["admitted"]
    if not rows:
        raise ValueError("correction outcome priors require admitted Train roots")
    overuse_key = _ViolationOrdinal.CAPACITY_OVERUSE.name.lower()
    unrouted_key = _ViolationOrdinal.UNROUTED_OBLIGATION.name.lower()
    targets = []
    for row in rows:
        counts = row["start_violation_counts"]
        targets.append(_count_targets(
            counts.values(), counts[overuse_key], counts[unrouted_key], row["anchor_count"]
        ))
    return {
        channel.value: tuple(
            math.fsum(target[channel.value][index] for target in targets) / len(targets)
            for index in range(2)
        )
        for channel in COUNT_CHANNELS
    }


class AddCorrectionOutcomeTargets(ConnectorV2):
    """Broadcast count pairs and presence-masked quality before learner batching."""

    def __call__(self, *, rl_module, batch, episodes, **kwargs):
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
            counts = terminal[VIOLATIONS]
            count_targets = _count_targets(
                counts,
                counts[_ViolationOrdinal.CAPACITY_OVERUSE],
                counts[_ViolationOrdinal.UNROUTED_OBLIGATION],
                anchors,
            )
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
