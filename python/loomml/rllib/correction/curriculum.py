"""Train root identities and sampling tables for the correction curriculum."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from decimal import Context, Decimal
from enum import IntEnum
from fractions import Fraction
from functools import total_ordering
from itertools import accumulate
from math import inf
from statistics import median

from loomml._core import correction as native
from loomml.train import _corpus_codec as codec
from loomml.train.corpus import CorrectionCorpusManifest, Split


class CurriculumBand(IntEnum):
    LOW = 0
    MID = 1
    HIGH = 2


class CurriculumStage(IntEnum):
    FOUNDATION = 0
    EXPANSION = 1
    HARD = 2


# Integer weights retain the ratios in the specification exactly.
_SOURCE_MASS = dict(zip(codec.SOURCE_NAMES, (40, 15, 20, 25), strict=True))
_SOURCE_KIND = {name: kind for kind, name in codec.SOURCE_NAMES.items()}
_STAGE_MASS = {
    CurriculumStage.FOUNDATION: (60, 30, 10),
    CurriculumStage.EXPANSION: (30, 40, 30),
    CurriculumStage.HARD: (15, 25, 60),
}


@dataclass(frozen=True, slots=True)
class CurriculumCell:
    size_class: int
    source: native.RecipeKind
    geometry_band: CurriculumBand
    burden_band: CurriculumBand


@dataclass(frozen=True, slots=True)
class CurriculumRoot:
    cell: CurriculumCell
    start_feasible: bool


@total_ordering
@dataclass(frozen=True, slots=True)
class GeometryScore:
    """An exactly ordered natural logarithm plus a rational occupancy."""

    anchor_net_product: int
    occupancy: Fraction

    @classmethod
    def from_counts(cls, anchors, nets, occupied, residents):
        if anchors <= 0 or nets < 0 or not 0 <= occupied <= residents or residents == 0:
            raise ValueError("invalid correction geometry counts")
        return cls(anchors * (1 + nets), Fraction(occupied, residents))

    def __lt__(self, other):
        if not isinstance(other, GeometryScore):
            return NotImplemented
        left, right = self.anchor_net_product, other.anchor_net_product
        occupancy_difference = self.occupancy - other.occupancy
        if left == right:
            return occupancy_difference < 0
        if left < right and occupancy_difference <= 0:
            return True
        if left > right and occupancy_difference >= 0:
            return False

        # Decimal ln is correctly rounded. Widen each result by one unit
        # in its last place and refine until the difference has a known sign.
        # The log of a positive rational other than 1 cannot be rational.
        context = Context()
        while True:
            left_log, left_error = _log_bounds(left, context)
            right_log, right_error = _log_bounds(right, context)
            difference = left_log - right_log + occupancy_difference
            error = left_error + right_error
            if abs(difference) > error:
                return difference < 0
            context.prec *= 2


def _log_bounds(value, context):
    if value == 1:
        return Fraction(0), Fraction(0)
    rounded = context.ln(Decimal(value))
    return Fraction(rounded), Fraction(10) ** rounded.as_tuple().exponent


@dataclass(frozen=True, slots=True)
class _Start:
    digest: bytes
    problem: str
    source: native.RecipeKind
    anchors: int
    geometry: GeometryScore
    burden: Fraction

    @property
    def size_class(self):
        return (self.anchors - 1).bit_length()

    @classmethod
    def from_row(cls, row, violation_keys):
        anchors = _count(row, "anchor_count")
        nets = _count(row, "net_count")
        occupied = _count(row, "start_occupied_resident_occurrence_count")
        residents = _count(row, "resident_occurrence_count")
        unplaced = _count(row, "start_unplaced_count")
        violations = row.get("start_violation_counts")
        if not isinstance(violations, dict) or violations.keys() != violation_keys:
            raise ValueError("Train start violation counts must match the Mapping registry")
        geometry = GeometryScore.from_counts(anchors, nets, occupied, residents)
        if unplaced > anchors:
            raise ValueError("invalid Train root shape for correction curriculum")
        burden = Fraction(unplaced + sum(_count(violations, key) for key in violation_keys),
                          anchors)
        return cls(
            codec.hex_digest(row["root_file_sha256"]), codec.canonical_json(row["problem"]),
            _SOURCE_KIND[row["source"]], anchors, geometry, burden,
        )


def _count(row, key):
    count = row.get(key)
    if type(count) is not int or count < 0:
        raise ValueError(f"invalid Train root count {key}")
    return count


def _rank_bands(roots, axis):
    ordered = sorted((getattr(root, axis), root.digest) for root in roots)
    bands = {}
    first = {}
    for rank, (value, digest) in enumerate(ordered):
        band = CurriculumBand(len(CurriculumBand) * rank // len(ordered))
        bands[digest] = band
        first.setdefault(band, value)
    high = first.get(CurriculumBand.HIGH, inf)
    return bands, (first.get(CurriculumBand.MID, high), high)


class _Weighted:
    def __init__(self, items):
        self._values, weights = zip(*items)
        self._ends = tuple(accumulate(weights))

    def draw(self, stream):
        return self._values[bisect_right(self._ends, stream.next_bounded(self._ends[-1]))]

    def probabilities(self):
        starts = (0, *self._ends[:-1])
        for value, start, end in zip(self._values, starts, self._ends, strict=True):
            yield value, Fraction(end - start, self._ends[-1])


def _stage_table(classes, size_mass, band_mass):
    choices = []
    for size, sources in sorted(classes.items()):
        source_choices = []
        for source, nominal in _SOURCE_MASS.items():
            if source in sources:
                pairs = _Weighted(
                    (cell, band_mass[cell.geometry_band] * band_mass[cell.burden_band])
                    for cell in sources[source]
                )
                source_choices.append((pairs, nominal))
        choices.append((_Weighted(source_choices), size_mass[size]))
    return _Weighted(choices)


class CorrectionCurriculum:
    """The three stage distributions and root labels of one adopted Train manifest."""

    def __init__(self, manifest: CorrectionCorpusManifest):
        if not isinstance(manifest, CorrectionCorpusManifest) or manifest.split is not Split.TRAIN:
            raise ValueError("correction curriculum requires the Train manifest")
        violation_keys = set(native.mapping_violation_keys())
        starts = [_Start.from_row(row, violation_keys)
                  for row in codec.decode_json(manifest.canonical_bytes)["admitted"]]
        self.support = tuple(sorted(start.digest for start in starts))
        if not self.support or len(set(self.support)) != len(self.support):
            raise ValueError("correction curriculum requires distinct admitted Train roots")
        geometry, self.geometry_cuts = _rank_bands(starts, "geometry")
        burden, self.burden_cuts = _rank_bands(starts, "burden")
        roots, anchor_counts = {}, defaultdict(list)
        by_cell = defaultdict(lambda: defaultdict(list))
        for start in sorted(starts, key=lambda start: start.digest):
            cell = CurriculumCell(start.size_class, start.source,
                                  geometry[start.digest], burden[start.digest])
            roots[start.digest] = CurriculumRoot(cell, start.burden == 0)
            anchor_counts[cell.size_class].append(start.anchors)
            by_cell[cell][start.problem].append(start.digest)
        self._roots = roots
        self._problems = {
            cell: tuple(tuple(roots) for _, roots in sorted(problems.items()))
            for cell, problems in by_cell.items()
        }
        classes = defaultdict(lambda: defaultdict(list))
        for cell in self._problems:
            classes[cell.size_class][cell.source].append(cell)
        for sources in classes.values():
            for cells in sources.values():
                cells.sort(key=lambda cell: (cell.geometry_band, cell.burden_band))
        # Twice each median is integral, including classes with an even root count.
        size_mass = {size: int(2 * median(map(Fraction, counts)))
                     for size, counts in anchor_counts.items()}
        self._tables = {
            stage: _stage_table(classes, size_mass, mass)
            for stage, mass in _STAGE_MASS.items()
        }

    def root(self, digest: bytes) -> CurriculumRoot:
        """Return the diagnostics labels and actual start feasibility for a root."""
        return self._roots[digest]

    def validation_cell(self, row) -> CurriculumCell:
        """Use the Train cuts to label a Validation manifest row."""
        start = _Start.from_row(row, set(native.mapping_violation_keys()))
        return CurriculumCell(
            start.size_class, start.source,
            _band_for_cuts(start.geometry, self.geometry_cuts),
            _band_for_cuts(start.burden, self.burden_cuts),
        )

    def cell_probabilities(self, stage: CurriculumStage) -> dict[CurriculumCell, Fraction]:
        return {
            cell: p_size * p_source * p_pair
            for sources, p_size in self._tables[stage].probabilities()
            for pairs, p_source in sources.probabilities()
            for cell, p_pair in pairs.probabilities()
        }

    def draw(self, stage: CurriculumStage, stream):
        sources = self._tables[stage].draw(stream)
        pairs = sources.draw(stream)
        cell = pairs.draw(stream)
        problems = self._problems[cell]
        roots = problems[stream.next_bounded(len(problems))]
        return roots[stream.next_bounded(len(roots))]


def _band_for_cuts(value, cuts):
    for band, cut in zip(CurriculumBand, cuts):
        if cut == inf or value < cut:
            return band
    return CurriculumBand.HIGH
