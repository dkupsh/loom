"""The Validation states shared by sampling seals and bundle export."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from loomml._core import correction as native
from loomml.env.correction import contract_observation
from loomml.train import _corpus_codec as codec


_PANEL_SIZE = 64


class CorrectionValidationPanelError(ValueError):
    """Validation cannot supply the required export panel."""


@dataclass(frozen=True, slots=True)
class _PanelState:
    root: bytes
    observation: dict
    anchor: int
    candidates: dict


def _observation_identity(observation):
    digest = sha256()
    for _, values in sorted(contract_observation(observation).items()):
        digest.update(values.nbytes.to_bytes(8, "big"))
        digest.update(values.tobytes())
    return digest.digest()


def _exchange_anchor(environment, root, observation):
    """Find an anchor with a supported occupied value that commits an Exchange."""
    bound = observation["node_bound"][observation["node_movable"] == 1]
    policy_observation = contract_observation(observation)
    for index in np.flatnonzero(bound == 1):
        anchor = int(index)
        candidates = native.candidate_set(policy_observation, anchor)
        occupied = candidates["context_state"] == native.ContextState.OCCUPIED.value
        for value in np.flatnonzero(occupied & candidates["supported"]):
            environment.reset(root)
            _, _, _, _, step = environment.step(anchor, int(value))
            if (step.resolution == native.Resolution.EXCHANGE
                    and step.outcome == native.ProbeOutcome.COMMITTED):
                return anchor, candidates
    return None


def validation_panel(directory, start_directory, manifest, view):
    payload = codec.decode_json(manifest.canonical_bytes)
    roots = sorted({codec.hex_digest(row["root_file_sha256"]) for row in payload["admitted"]})
    if len(roots) < _PANEL_SIZE:
        raise CorrectionValidationPanelError(
            f"Validation manifest admits {len(roots)} roots, export requires {_PANEL_SIZE} distinct states"
        )
    corpus = manifest.adopt(directory, start_directory)
    environment = native.Environment(
        view, corpus, native.Split.VALIDATION, native.EpisodeId(0, 0, 0, 0), view.identity,
    )
    panel, seen = [], set()
    exchange = False
    for root in roots:
        observation, _ = environment.reset(root)
        observation = {name: values.copy() for name, values in observation.items()}
        anchors = int(np.count_nonzero(observation["node_movable"] == 1))
        identity = _observation_identity(observation)
        if not anchors or identity in seen:
            continue
        seen.add(identity)

        witness = None if exchange else _exchange_anchor(environment, root, observation)
        if witness is not None:
            anchor, candidates = witness
            exchange = True
        elif len(panel) < _PANEL_SIZE:
            anchor = len(panel) % anchors
            candidates = native.candidate_set(contract_observation(observation), anchor)
        else:
            continue

        state = _PanelState(root, observation, anchor, candidates)
        if len(panel) == _PANEL_SIZE:
            panel[-1] = state
        else:
            panel.append(state)
        if len(panel) == _PANEL_SIZE and exchange:
            return panel
    if len(panel) < _PANEL_SIZE:
        raise CorrectionValidationPanelError(
            f"Validation has {len(panel)} distinct scorable starts, export requires {_PANEL_SIZE}"
        )
    raise CorrectionValidationPanelError(
        "Validation panel has no supported occupied value that commits an Exchange"
    )
