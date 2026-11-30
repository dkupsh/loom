"""Check the exact Train sampler and the rolling handoff gate."""

from fractions import Fraction
from math import inf, log
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parent)]

from correction_sampling_joint import expect_refusal, prepare_corpus
from loomml._core import correction as native
from loomml.env.correction import ENDING, HANDOFF, QUALITY_TARGET_PRESENT, ROOT_SHA256
from loomml.rllib.correction.curriculum import (
    CorrectionCurriculum,
    CurriculumBand,
    CurriculumCell,
    CurriculumStage,
)
from loomml.rllib.correction.curriculum_callbacks import (
    CorrectionCurriculumState,
    EPISODE_CURRICULUM_STAGE,
)
from loomml.rllib.correction.sampling import CorrectionCurriculumBinding, encode_sampling_identity
from loomml.train import _corpus_codec as codec
from loomml.train.corpus import CorrectionCorpus, CorrectionCorpusManifest, Split


def digest(index):
    return index.to_bytes(32, "big")


def row(index, *, anchors, nets=1, unplaced=1, violations=0, problem=None, source="Empty"):
    counts = dict.fromkeys(native.mapping_violation_keys(), 0)
    counts["CapacityOveruse"] = violations
    return {
        "root_file_sha256": digest(index).hex(),
        "problem": {"id": index if problem is None else problem},
        "source": source,
        "feasibility": "WitnessKnown",
        "anchor_count": anchors,
        "net_count": nets,
        "start_occupied_resident_occurrence_count": 1,
        "resident_occurrence_count": 2,
        "start_unplaced_count": unplaced,
        "start_violation_counts": counts,
    }


def curriculum_from_rows(manifest, rows):
    return CorrectionCurriculum(CorrectionCorpusManifest(
        Split.TRAIN, codec.canonical_bytes({**manifest, "admitted": rows})
    ))


class Draws:
    def __init__(self, *choices):
        self.choices = iter(choices)
        self.bounds = []

    def next_bounded(self, bound):
        self.bounds.append(bound)
        pick = next(self.choices)
        assert 0 <= pick < bound
        return pick


def check_distribution(manifest):
    lo, mid, hi = CurriculumBand
    empty, restart, _, assignment = codec.SOURCE_NAMES
    rows = [
        row(1, anchors=3, problem=1),
        row(2, anchors=3, problem=1),
        row(3, anchors=3, problem=2),
        row(4, anchors=3, source="Assignment"),
        *(row(i, anchors=4, unplaced=1, violations=1) for i in range(5, 9)),
        *(row(i, anchors=i - 4, unplaced=i - 4, source="RestartStart")
          for i in range(9, 13)),
    ]
    curriculum = curriculum_from_rows(manifest, rows[::-1])
    assert curriculum.support == tuple(digest(i) for i in range(1, 13))
    assert curriculum.geometry_cuts == (log(8) + 0.5, log(10) + 0.5)
    assert curriculum.burden_cuts == (Fraction(1, 2), Fraction(1))
    assert curriculum.root(digest(1)).cell == CurriculumCell(2, empty, lo, lo)
    assert curriculum.root(digest(4)).cell == CurriculumCell(2, assignment, lo, lo)
    assert curriculum.root(digest(5)).cell == CurriculumCell(2, empty, mid, mid)
    assert curriculum.root(digest(8)).cell == CurriculumCell(2, empty, mid, mid)
    assert curriculum.root(digest(9)).cell == CurriculumCell(3, restart, hi, hi)
    assert not curriculum.root(digest(1)).start_feasible
    size_2 = Fraction(7, 20)
    empty_mass = size_2 * Fraction(40, 65)
    for stage, low_fraction in zip(CurriculumStage, (
        Fraction(4, 5), Fraction(9, 25), Fraction(9, 34),
    ), strict=True):
        probabilities = curriculum.cell_probabilities(stage)
        assert probabilities == {
            CurriculumCell(2, empty, lo, lo): empty_mass * low_fraction,
            CurriculumCell(2, empty, mid, mid): empty_mass * (1 - low_fraction),
            CurriculumCell(2, assignment, lo, lo): size_2 * Fraction(25, 65),
            CurriculumCell(3, restart, hi, hi): 1 - size_2,
        }
        assert all(mass > 0 for mass in probabilities.values())
        assert sum(probabilities.values()) == 1

    draws = Draws(0, 0, 0, 0, 1)
    assert curriculum.draw(CurriculumStage.FOUNDATION, draws) == digest(2)
    assert draws.bounds == [20, 65, 4500, 2, 2]
    draws = Draws(0, 0, 0, 1, 0)
    assert curriculum.draw(CurriculumStage.FOUNDATION, draws) == digest(3)
    assert draws.bounds == [20, 65, 4500, 2, 1]
    # The same band-pair draw is in different cells after advancing.
    assert curriculum.draw(CurriculumStage.FOUNDATION, Draws(0, 0, 900, 0, 0)) == digest(1)
    assert curriculum.draw(CurriculumStage.EXPANSION, Draws(0, 0, 900, 0, 0)) == digest(5)

    tied = curriculum_from_rows(manifest, [
        row(9, anchors=6, nets=3, unplaced=2),
        row(1, anchors=4, nets=5, unplaced=1, violations=0),
    ])
    assert tied.root(digest(1)).cell.geometry_band is lo
    assert tied.root(digest(9)).cell.geometry_band is mid
    assert tied.geometry_cuts == (log(24) + 0.5, inf)
    singleton = curriculum_from_rows(manifest, [row(1, anchors=1)])
    assert singleton.root(digest(1)).cell.size_class == 0
    assert singleton.geometry_cuts == singleton.burden_cuts == (inf, inf)


def ending(index, *, stage=CurriculumStage.FOUNDATION, terminated=True, truncated=False,
           start=0, reason=native.Ending.STEP_LIMIT_REACHED, handoff=native.Handoff.FEASIBLE):
    return SimpleNamespace(
        is_terminated=terminated, is_truncated=truncated, t_started=start,
        custom_data={EPISODE_CURRICULUM_STAGE: stage},
        get_infos={0: {ROOT_SHA256: digest(index)},
                   -1: {ENDING: reason, HANDOFF: handoff, QUALITY_TARGET_PRESENT: True}}.__getitem__,
    )


def check_gate(manifest, binding):
    curriculum = curriculum_from_rows(manifest, [
        row(i, anchors=4, nets=i, unplaced=unplaced)
        for i, unplaced in enumerate((0, 1, 4, 2, 2, 2, 1, 4, 4), start=1)
    ])
    state = CorrectionCurriculumState(encode_sampling_identity(binding))
    published = []
    state.connect_stage_publisher(published.append)
    success = ending(2)
    failure = ending(2, handoff=native.Handoff.ROUTED)
    ineligible = [
        ending(1),  # A feasible start.
        ending(3),  # Burden above the current stage.
        ending(7),  # Geometry above the current stage.
        ending(2, terminated=False), ending(2, truncated=True), ending(2, start=1),
        ending(2, reason=None), ending(2, stage=CurriculumStage.EXPANSION),
    ]
    assert state.eligible_outcome(curriculum, ending(2, handoff=None)) is False
    state.observe(curriculum, ineligible * 401)
    assert state.window == ()
    state.advance_if_ready()
    assert state.stage is CurriculumStage.FOUNDATION

    state.observe(curriculum, [failure] * 60 + [success] * 339)
    state.advance_if_ready()
    assert len(state.window) == 399 and state.stage is CurriculumStage.FOUNDATION
    state.observe(curriculum, [failure])
    state.advance_if_ready()
    assert sum(state.window) == 339 and state.stage is CurriculumStage.FOUNDATION
    state.observe(curriculum, [success])
    assert sum(state.window) == 340 and state.stage is CurriculumStage.FOUNDATION
    state.advance_if_ready()
    assert state.stage is CurriculumStage.EXPANSION and state.window == ()

    expansion = ending(4, stage=CurriculumStage.EXPANSION)
    state.observe(curriculum, [success, expansion])
    assert state.window == (True,)
    saved = state.get_state()
    foreign = encode_sampling_identity(CorrectionCurriculumBinding(
        "00" * 32, binding.environment_fingerprint
    ))
    assert "differs from the running seal" in expect_refusal(
        lambda: state.set_state({**saved, "sampling_identity": foreign})
    )
    assert state.get_state() == saved
    state.observe(curriculum, [expansion] * 399)
    state.advance_if_ready()
    assert state.stage is CurriculumStage.HARD and state.window == ()
    assert published == list(CurriculumStage)
    state.observe(curriculum, [ending(7, stage=CurriculumStage.HARD)] * 401)
    state.advance_if_ready()
    assert state.stage is CurriculumStage.HARD and state.window == (True,) * 400


def main(fixture, directory):
    _, _, binding, _ = prepare_corpus(directory, fixture)
    manifest = CorrectionCorpus.open(directory).manifest(Split.TRAIN)
    payload = codec.decode_json(manifest.canonical_bytes)
    check_distribution(payload)
    check_gate(payload, binding)


if __name__ == "__main__":
    main(Path(sys.argv[2]), Path(sys.argv[3]))
