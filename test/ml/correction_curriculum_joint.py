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
    GeometryScore,
)
from loomml.rllib.correction.curriculum_callbacks import (
    CorrectionCurriculumState,
    EPISODE_CURRICULUM_STAGE,
    eligible_outcome,
)
from loomml.rllib.correction.cursors import _CursorStore
from loomml.rllib.correction.sampling import (
    CorrectionCurriculumBinding, encode_sampling_identity, seal_sampling,
)
from loomml.train import _corpus_codec as codec
from loomml.train.corpus import CorrectionCorpus, CorrectionCorpusManifest, Split


def digest(index):
    return index.to_bytes(32, "big")


def row(index, *, anchors, nets=1, unplaced=1, violations=0, problem=None,
        source="Empty", occupied=1, residents=2):
    counts = dict.fromkeys(native.mapping_violation_keys(), 0)
    counts["CapacityOveruse"] = violations
    return {
        "root_file_sha256": digest(index).hex(),
        "problem": {"id": index if problem is None else problem},
        "source": source,
        "feasibility": "WitnessKnown",
        "anchor_count": anchors,
        "net_count": nets,
        "start_occupied_resident_occurrence_count": occupied,
        "resident_occurrence_count": residents,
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
    assert curriculum.geometry_cuts == (GeometryScore(8, Fraction(1, 2)), GeometryScore(10, Fraction(1, 2)))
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
    assert tied.geometry_cuts == (GeometryScore(24, Fraction(1, 2)), inf)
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
    store = _CursorStore(0, 1)
    foundation, expansion, hard = CurriculumStage
    success = ending(2)
    failure = ending(2, handoff=native.Handoff.ROUTED)
    ineligible = [
        ending(1),  # A feasible start.
        ending(3),  # Burden above the current stage.
        ending(7),  # Geometry above the current stage.
        ending(2, terminated=False), ending(2, truncated=True), ending(2, start=1),
        ending(2, reason=None),
    ]
    assert eligible_outcome(curriculum, ending(2, handoff=None)) is False

    def observe(episodes):
        for episode in episodes:
            cursor, _ = store.reserve_with_stage(1)
            store.complete(1, cursor[-1], eligible_outcome(curriculum, episode))
        state = store.get_curriculum_state()
        return CurriculumStage(state["stage"]), state["window"]

    assert observe(ineligible * 401) == (foundation, [])
    stage, window = observe([failure] * 60 + [success] * 339)
    assert len(window) == 399 and stage is foundation
    stage, window = observe([failure])
    assert sum(window) == 339 and stage is foundation
    assert observe([success]) == (expansion, [])

    mid = ending(4, stage=expansion)
    stage, window = observe([mid])
    assert stage is expansion and window == [True]
    state = CorrectionCurriculumState(encode_sampling_identity(binding), 1)
    saved = {**state.get_state(), **store.get_curriculum_state()}
    state.set_state(saved)
    foreign = encode_sampling_identity(CorrectionCurriculumBinding(
        "00" * 32, binding.environment_fingerprint
    ))
    assert "differs from the running seal" in expect_refusal(
        lambda: state.set_state({**saved, "sampling_identity": foreign})
    )
    assert state.get_state() == saved
    assert observe([mid] * 399) == (hard, [])
    assert observe([ending(7, stage=hard)] * 401) == (hard, [True] * 400)


def check_two_runner_delivery():
    foundation, expansion, _ = CurriculumStage
    sequences = []
    for reverse in (False, True):
        store = _CursorStore(0, 2)
        for order, success in enumerate([True] * 339 + [False] * 59):
            index, slot = divmod(order, 2)
            cursor, stage = store.reserve_with_stage(slot + 1)
            assert stage is foundation and cursor == (0, slot + 1, 0, index)
            store.complete(slot + 1, index, success)

        def stage():
            return CurriculumStage(store.get_curriculum_state()["stage"])

        store.reserve_with_stage(1)
        store.reserve_with_stage(2)
        store.complete(1, 199, False)
        store.reserve_with_stage(1)
        sequence = [stage()]
        if reverse:
            store.complete(1, 200, False)
            pending = store.get_curriculum_state()
            assert pending["pending"] == [[400, int(foundation), False]]
            assert stage() is foundation
        store.complete(2, 199, True)
        sequence.append(stage())
        if not reverse:
            store.complete(1, 200, False)
        sequence.append(stage())
        assert store.get_curriculum_state()["window"] == []
        sequences.append(sequence)
    assert sequences == [[foundation, expansion, expansion]] * 2

    store = _CursorStore(0, 2)
    store.reserve_with_stage(1)
    store.reserve_with_stage(2)
    store.complete(2, 0, True)
    cursors, gate = store.get_checkpoint_snapshot()
    assert gate["window"] == []
    assert gate["pending"] == [[1, int(foundation), True]]
    restored = _CursorStore(0, 2)
    restored.set_curriculum_state(gate)
    restored.set_state(cursors)
    assert restored.reserve_with_stage(1) == ((0, 1, 0, 1), foundation)
    restored.complete(1, 0, True)
    assert restored.get_curriculum_state()["window"] == [True]
    assert restored.get_curriculum_state()["pending"] == []


def check_geometry_precision(manifest):
    low = row(9, anchors=100000, nets=0, occupied=2, residents=200001)
    high = row(1, anchors=100001, nets=0, occupied=0, residents=1)
    assert log(100000) + 2 / 200001 == log(100001)
    close = curriculum_from_rows(manifest, [high, low])
    assert close.root(digest(9)).cell.geometry_band is CurriculumBand.LOW
    assert close.root(digest(1)).cell.geometry_band is CurriculumBand.MID
    assert close.validation_cell(low).geometry_band is CurriculumBand.LOW
    assert close.validation_cell(high).geometry_band is CurriculumBand.MID


def check_manifest_facts(directory, config, binding):
    path = directory / "train.manifest.json"
    original = path.read_bytes()
    try:
        for key in (
            "anchor_count", "net_count", "start_unplaced_count",
            "start_occupied_resident_occurrence_count", "resident_occurrence_count",
            "start_violation_counts",
        ):
            payload = codec.decode_json(original)
            row = payload["admitted"][0]
            if key == "start_violation_counts":
                row[key]["CapacityOveruse"] += 1
            elif key == "resident_occurrence_count":
                row[key] = 0
            else:
                row[key] += 1
            path.write_bytes(codec.canonical_bytes(payload))
            changed = CorrectionCorpus.open(directory)
            forged = CorrectionCurriculumBinding(changed.digest, binding.environment_fingerprint)
            assert "verify_starts" in expect_refusal(
                lambda: seal_sampling(directory, config, forged)
            )
            assert "root facts disagree" in expect_refusal(
                lambda: changed.verify_starts(directory, workers=1)
            )
    finally:
        path.write_bytes(original)


def main(fixture, directory):
    config, _, binding, _ = prepare_corpus(directory, fixture)
    manifest = CorrectionCorpus.open(directory).manifest(Split.TRAIN)
    payload = codec.decode_json(manifest.canonical_bytes)
    check_distribution(payload)
    check_gate(payload, binding)
    check_two_runner_delivery()
    check_geometry_precision(payload)
    check_manifest_facts(directory, config, binding)


if __name__ == "__main__":
    main(Path(sys.argv[2]), Path(sys.argv[3]))
