"""The grouped embedding backward agrees with ATen, non-finite gradients included.

The reduction runs under Triton's CPU interpreter on CPU tensors, with ATen's
embedding backward as the reference. Finite table rows must lie within the
float32 summation bound of a float64 reference. Every infinite or NaN table
row must match ATen's exactly. The cases cross block, column and program
boundaries.
"""

import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(sys.argv[1]).resolve(strict=True)))

from loomml.rllib.correction import embedding_backward  # noqa: E402

ATEN = torch.ops.aten.embedding_dense_backward.default
INF = float("inf")
NAN = float("nan")
# A block's float32 product adds at most this many terms before the float64
# accumulation; one more unit covers the final rounding to float32.
UNITS = embedding_backward._BLOCK_ROWS + 1


def check(grad, indices, entries, programs, label):
    got = embedding_backward._reduce(grad, indices, entries, programs)
    again = embedding_backward._reduce(grad, indices, entries, programs)
    expected = ATEN(grad, indices, entries, -1, False)
    assert got.dtype == expected.dtype and got.shape == expected.shape, label
    assert torch.equal(got.isnan(), again.isnan()) and torch.equal(
        got.nan_to_num(), again.nan_to_num()
    ), f"{label}: not deterministic"
    for kind in (torch.isnan, torch.isposinf, torch.isneginf):
        assert torch.equal(kind(got), kind(expected)), f"{label}: {kind.__name__} differs"
    finite = expected.isfinite()
    clean = torch.where(grad.isfinite(), grad, 0.0).double()
    reference = torch.zeros(entries, grad.size(-1), dtype=torch.float64).index_add_(0, indices, clean)
    mass = torch.zeros_like(reference).index_add_(0, indices, clean.abs())
    error = (got.double() - reference).abs()
    bound = UNITS * torch.finfo(torch.float32).eps / 2 * mass
    assert (error[finite] <= bound[finite]).all(), f"{label}: finite rows outside the bound"
    unused = torch.ones(entries, dtype=torch.bool)
    unused[indices] = False
    assert (got[unused] == 0).all(), f"{label}: an unselected row is not zero"


def main():
    generator = torch.Generator().manual_seed(29)
    for entries, width, rows, programs in itertools.product(
        (1, 3, 16, 17, 64), (1, 65), (1, 64, 65, 200), (1, 3)
    ):
        indices = torch.randint(0, entries, (rows,), generator=generator)
        grad = torch.randn(rows, width, generator=generator)
        label = f"finite {entries}x{width} rows={rows} programs={programs}"
        check(grad, indices, entries, programs, label)
        for values in ((INF,), (NAN,), (-INF,), (INF, -INF), (INF, NAN)):
            bad = grad.clone()
            positions = torch.randint(0, rows, (len(values),), generator=generator)
            column = int(torch.randint(0, width, (1,), generator=generator))
            for position, value in zip(positions.tolist(), values):
                bad[position, column] = value
            check(bad, indices, entries, programs, f"{label} non-finite {values}")
    # Infinities of both signs into one table row, from different programs.
    grad = torch.zeros(130, 1)
    grad[0], grad[5], grad[129] = INF, 3.0, -INF
    check(grad, torch.zeros(130, dtype=torch.long), 2, 3, "opposite infinities across programs")
    # A block whose finite float32 product overflows to +inf, then -inf in a
    # later block: the infinities add to NaN.
    grad = torch.zeros(130, 1)
    grad[0], grad[1], grad[100] = 3e38, 3e38, -INF
    check(grad, torch.zeros(130, dtype=torch.long), 1, 1, "block overflow then opposite infinity")


main()
