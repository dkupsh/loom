"""Grouped CUDA embedding weight gradients for the compiled training backward.

The policy's embedding tables have at most a hundred rows, while each
backward reduces hundreds of thousands of node or arc gradients into them.
ATen sorts the indices and reduces sorted segments on every call. Here each
program instead reduces a contiguous run of rows into all table rows at once.
Each block of rows is a one-hot product in float32; the blocks of a program
and then the per-program partial sums are added in float64, in a fixed order,
so long runs do not accumulate float32 rounding. Infinite and NaN gradients
combine as in IEEE summation. The result is bitwise identical on the same
device model for a given row count, and needs no index preparation.
"""

from functools import cache

import torch
import triton
import triton.language as tl
from torch import Tensor

# The largest table the reduction serves. Its one-hot product grows with the
# table while ATen's sort does not: on an RTX 4090 the reduction is faster
# than ATen's for tables of up to 64 rows and slower for the 99-row operation
# table at 427k rows.
GROUPED_TABLE_ROWS = 64
# The fewest gradient rows the reduction serves. Below it ATen's segment
# reduction is faster: on an RTX 4090 it takes 6-20 us up to 692 rows, against
# a launch-bound 35-45 us here. From 8192 rows the reduction is at least as
# fast for every policy table shape.
GROUPED_MIN_ROWS = 8192
_BLOCK_ROWS = 64
_BLOCK_WIDTH = 64
# tl.dot's smallest M: tables of fewer rows are padded to it.
_DOT_MIN_ROWS = 16
# Programs per multiprocessor; more programs add partial sums to reduce.
_PROGRAMS_PER_SM = 4
_INFINITY = tl.constexpr(float("inf"))


@triton.jit
def _block(grad, indices, first, stop, width, columns, in_width, entries, BLOCK_ROWS: tl.constexpr):
    """One block of rows: the one-hot selection of table rows and the gradient values."""
    row = first + tl.arange(0, BLOCK_ROWS)
    live = row < stop
    index = tl.load(indices + row, mask=live, other=-1)
    values = tl.load(
        grad + row[:, None] * width + columns[None, :],
        mask=live[:, None] & in_width[None, :],
        other=0.0,
    )
    selected = (index[None, :] == entries[:, None]).to(tl.float32)
    return selected, values


@triton.jit
def _partial_sums(
    grad,
    indices,
    partials,
    rows,
    width,
    rows_per_program,
    ENTRIES: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
):
    program = tl.program_id(0)
    entries = tl.arange(0, ENTRIES)
    columns = tl.program_id(1) * BLOCK_WIDTH + tl.arange(0, BLOCK_WIDTH)
    in_width = columns < width
    start = program.to(tl.int64) * rows_per_program
    stop = tl.minimum(start + rows_per_program, rows)
    total = tl.zeros((ENTRIES, BLOCK_WIDTH), dtype=tl.float64)
    for first in range(start, stop, BLOCK_ROWS):
        selected, values = _block(grad, indices, first, stop, width, columns, in_width, entries, BLOCK_ROWS)
        total += tl.dot(selected, values, input_precision="ieee").to(tl.float64)
    # The product adds 0 x value for every other table row, so an infinite or
    # NaN gradient makes its column NaN in at least one table row (there are
    # always at least _DOT_MIN_ROWS). Only then is the run reduced again with
    # the non-finite values kept out of the product, and each table row takes
    # the IEEE sum of what it received: NaN for any NaN or for infinities of
    # both signs, otherwise the infinity, otherwise the finite sum.
    if tl.max((total != total).to(tl.int32)) > 0:
        total = tl.zeros((ENTRIES, BLOCK_WIDTH), dtype=tl.float64)
        nan = tl.zeros((ENTRIES, BLOCK_WIDTH), dtype=tl.float32)
        positive = tl.zeros((ENTRIES, BLOCK_WIDTH), dtype=tl.float32)
        negative = tl.zeros((ENTRIES, BLOCK_WIDTH), dtype=tl.float32)
        for first in range(start, stop, BLOCK_ROWS):
            selected, values = _block(grad, indices, first, stop, width, columns, in_width, entries, BLOCK_ROWS)
            is_nan = values != values
            infinite = ((values - values) != (values - values)) & ~is_nan
            finite = tl.where(is_nan | infinite, 0.0, values)
            total += tl.dot(selected, finite, input_precision="ieee").to(tl.float64)
            nan = tl.dot(selected, is_nan.to(tl.float32), nan, input_precision="ieee")
            positive = tl.dot(selected, (infinite & (values > 0)).to(tl.float32), positive, input_precision="ieee")
            negative = tl.dot(selected, (infinite & (values < 0)).to(tl.float32), negative, input_precision="ieee")
        infinity = tl.full((ENTRIES, BLOCK_WIDTH), _INFINITY, dtype=tl.float64)
        total = tl.where(positive > 0, infinity, tl.where(negative > 0, -infinity, total))
        total = tl.where((nan > 0) | ((positive > 0) & (negative > 0)), infinity - infinity, total)
    tl.store(
        partials + (program * ENTRIES + entries[:, None]) * width + columns[None, :],
        total,
        mask=in_width[None, :],
    )


def _reduce(grad: Tensor, indices: Tensor, num_weights: int, max_programs: int) -> Tensor:
    """Launch the reduction on the current device with at most this many programs."""
    width = grad.size(-1)
    grad = grad.reshape(-1, width).contiguous()
    indices = indices.reshape(-1).contiguous()
    rows = grad.size(0)
    programs = min(triton.cdiv(rows, _BLOCK_ROWS), max_programs)
    rows_per_program = triton.cdiv(triton.cdiv(rows, programs), _BLOCK_ROWS) * _BLOCK_ROWS
    programs = triton.cdiv(rows, rows_per_program)
    entries = max(_DOT_MIN_ROWS, triton.next_power_of_2(num_weights))
    partials = grad.new_empty((programs, entries, width), dtype=torch.float64)
    _partial_sums[(programs, triton.cdiv(width, _BLOCK_WIDTH))](
        grad,
        indices,
        partials,
        rows,
        width,
        rows_per_program,
        ENTRIES=entries,
        BLOCK_ROWS=_BLOCK_ROWS,
        BLOCK_WIDTH=_BLOCK_WIDTH,
    )
    return partials[:, :num_weights].sum(0).to(grad.dtype)


@cache
def _multiprocessors(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def grouped_embedding_backward(grad: Tensor, indices: Tensor, num_weights: int) -> Tensor:
    """The CUDA float32 embedding weight gradient without a padding row or frequency scaling.

    The gradient has at least one row and one column.
    """
    with torch.cuda.device(grad.device):
        return _reduce(grad, indices, num_weights, _PROGRAMS_PER_SM * _multiprocessors(grad.device.index))
