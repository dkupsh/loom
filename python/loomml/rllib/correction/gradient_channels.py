"""Priority projection of correction outcome gradients on the encoder."""

from itertools import combinations
from math import frexp

import numpy as np
import torch

from .outcome_targets import OutcomeChannel


_CHANNEL_BUDGETS = {
    OutcomeChannel.OVERUSE: 0.15,
    OutcomeChannel.OTHER: 0.03,
    OutcomeChannel.UNROUTED: 0.02,
    OutcomeChannel.QUALITY: 0.01,
}
OUTCOME_CHANNELS = tuple(_CHANNEL_BUDGETS)
_FLOAT64 = torch.finfo(torch.float64)
_PROJECTION_TOLERANCE = 16 * _FLOAT64.eps
# Nonzero mantissa products are at least 1/4 in magnitude. Keep terms
# whose exponent shift still guarantees a normal binary64 product.
_MIN_PRODUCT_SHIFT = frexp(_FLOAT64.tiny)[1] + 1


def _nnls_residual(factor, coordinates):
    """Find the minimum residual among the KKT-feasible active sets."""
    rows, columns = factor.shape
    best = None
    best_norm = np.inf
    # The empty set was checked before QR. The remaining sets have a fixed
    # order, with larger supports first to break rounded residual ties.
    for size in range(min(rows, columns), 0, -1):
        for subset in combinations(range(columns), size):
            basis, triangular = np.linalg.qr(factor[:, subset], mode="complete")
            diagonal = np.abs(triangular.diagonal())
            if diagonal.min() <= _PROJECTION_TOLERANCE * diagonal.max():
                continue
            rotated = basis.T @ coordinates
            dual = np.linalg.solve(triangular[:size], -rotated[:size])
            if (dual < -_PROJECTION_TOLERANCE * np.abs(dual).max()).any():
                continue
            # The orthogonal complement enforces complementary slackness
            # without adding two potentially large, opposing vectors.
            residual = basis[:, size:] @ rotated[size:]
            norm = np.hypot.reduce(rotated[size:], initial=0.0)
            if (factor.T @ residual < -_PROJECTION_TOLERANCE * norm).any():
                continue
            if norm < best_norm:
                best = residual
                best_norm = norm
    if best is None:
        raise ArithmeticError("no feasible active set for correction gradient projection")
    return best


def _in_scale(value, scale):
    return value / scale.masked_fill(scale == 0, 1)


def _scaled(vector):
    """Represent a vector in power-of-two units of its maximum magnitude."""
    maximum = vector.abs().amax()
    _, exponent = torch.frexp(maximum)
    scale = torch.ldexp(torch.ones_like(maximum), exponent - 1)
    scale = scale.masked_fill(maximum == 0, 0)
    return _in_scale(vector, scale), scale


def _vector_norm(vector):
    normalized, scale = _scaled(vector)
    return torch.linalg.vector_norm(normalized) * scale


def _project(raw, references):
    products = references.T @ raw
    if not (torch.isfinite(products).all() & (products < 0).any()):
        return raw

    # Zero references do not constrain the solution. Positive rescaling
    # leaves the other half-spaces unchanged and makes the tolerance relative.
    references = references[:, references.any(dim=0)]
    norms = torch.linalg.vector_norm(references, dim=0)
    unit = references / norms
    reflectors, tau = torch.geqrf(unit)
    coordinates = torch.ormqr(reflectors, tau, raw[:, None], transpose=True)
    size = tau.numel()
    reduced = torch.cat((reflectors[:size].triu(), coordinates[:size]), dim=1).cpu().numpy()
    residual = _nnls_residual(reduced[:, :-1], reduced[:, -1])
    coordinates[:size, 0] = torch.as_tensor(residual, device=raw.device)
    projected = torch.ormqr(reflectors, tau, coordinates).squeeze(1)
    # Clear inverse-rotation noise only where the correction rounds to
    # exactly the original component in working precision.
    canceled = (raw - projected == raw) & (raw != 0)
    cleaned = projected.masked_fill(canceled, 0)
    return torch.where((references.T @ cleaned >= 0).all(), cleaned, projected)


def _cap_scale(norm, limit, dtype):
    # Leave one rounding unit when scaling, since the result is stored in
    # the gradient dtype and may round up in either of the cap operations.
    return torch.where(norm > limit, (limit / norm) * (1 - torch.finfo(dtype).eps), 1)


def _norm(measurements, zero):
    if not measurements:
        return zero, zero
    norms, scales = (torch.stack(items) for items in zip(*measurements, strict=True))
    common = scales.max()
    return torch.linalg.vector_norm(norms * _in_scale(scales, common)), common


def _common_norms(left, right):
    left_norm, left_scale = left
    right_norm, right_scale = right
    common = torch.maximum(left_scale, right_scale)
    return left_norm * _in_scale(left_scale, common), right_norm * _in_scale(right_scale, common)


def _references(main, higher_channels, ref):
    return [
        main[ref],
        *(final[ref] for final in higher_channels if ref in final),
    ]


def _certifies_nonnegative_dots(vector, references):
    """Certify the signs of the exact dots of the stored binary operands."""
    operands = torch.stack([ref.reshape(-1).double() for ref in references], dim=1)
    mantissa, exponent = torch.frexp(operands)
    vector_mantissa, vector_exponent = torch.frexp(vector)
    products = mantissa * vector_mantissa[:, None]
    finite = torch.isfinite(products).all(dim=0)
    # Mantissa products preserve the signs of all nonzero terms. This
    # certifies disjoint support and other nonnegative sums, even at zero.
    no_opposition = (products >= 0).all(dim=0)
    error_factor = vector.numel() * _FLOAT64.eps
    if error_factor >= 0.25:
        return (finite & no_opposition).all()

    exponents = exponent + vector_exponent[:, None]
    # Exclude zero products when choosing a common exponent for each dot.
    exponents = exponents.masked_fill(products == 0, torch.iinfo(exponents.dtype).min // 2)
    shifts = exponents - exponents.amax(dim=0)
    terms = torch.ldexp(products, shifts.clamp_min(_MIN_PRODUCT_SHIFT))
    terms = terms.masked_fill(shifts < _MIN_PRODUCT_SHIFT, 0)
    dot = terms.sum(dim=0)
    # Four times n*eps bounds the rounding of products and both reductions,
    # even with sequential summation. Each omitted exact term has magnitude
    # below 2*tiny in these units. The absolute term also covers subnormal
    # rounding in the signed reduction.
    bound = (4 * error_factor) * terms.abs().sum(dim=0)
    bound = bound + 4 * vector.numel() * _FLOAT64.tiny
    return (finite & (no_opposition | (dot >= bound))).all()


def project_outcome_channels(main, raw_channels):
    """Return each final encoder contribution and its gradient diagnostics.

    All dictionaries are keyed by encoder parameter reference. The main
    gradient is already clipped by PPO. Absent main gradients have zero
    budget, regardless of whether an outcome has a gradient for that tensor.
    """
    final_channels = {}
    diagnostics = {}
    if not main:
        return final_channels, diagnostics

    main_vectors = {}
    main_norms = {}
    for ref, grad in main.items():
        vector, scale = _scaled(grad.reshape(-1).double())
        main_vectors[ref] = vector
        main_norms[ref] = torch.linalg.vector_norm(vector), scale
    zero = scale.new_zeros(())
    main_norm, main_scale = _norm(tuple(main_norms.values()), zero)
    final_vectors = {}

    for channel, budget in _CHANNEL_BUDGETS.items():
        raw = raw_channels[channel]
        per_tensor = {}
        per_tensor_norms = {}
        projected_norms = []
        raw_norms = []
        products = {}
        changed = 0
        for ref, gradient in raw.items():
            vector, scale = _scaled(gradient.reshape(-1).double())
            raw_norms.append((torch.linalg.vector_norm(vector), scale))
            if ref not in main:
                projected_norms.append(raw_norms[-1])
                continue
            directions = _references(main_vectors, final_vectors.values(), ref)
            directions = torch.stack(directions, dim=1)
            projected = _project(vector, directions)
            changed += projected is not vector
            projected_norm = _vector_norm(projected)
            projected_norms.append((projected_norm, scale))
            bound, bound_scale = main_norms[ref]
            bound = bound * budget
            norm, limit = _common_norms((projected_norm, scale), (bound, bound_scale))
            # Construct the capped vector in the main gradient's units. A
            # direct limit/raw ratio could underflow before multiplication.
            capped = _in_scale(projected, projected_norm) * bound
            capped = capped * (1 - torch.finfo(gradient.dtype).eps) * bound_scale
            stored = torch.where(norm > limit, capped, projected * scale).to(gradient.dtype)
            per_tensor[ref] = stored
            stored_vector, stored_scale = _scaled(stored.double())
            per_tensor_norms[ref] = torch.linalg.vector_norm(stored_vector), stored_scale
            products[ref] = torch.dot(vector, main_vectors[ref]), scale

        norm, limit = _common_norms(
            _norm(tuple(per_tensor_norms.values()), zero), (budget * main_norm, main_scale)
        )
        final = {}
        vectors = {}
        final_norms = []
        for ref, gradient in per_tensor.items():
            capped = (gradient.double() * _cap_scale(norm, limit, gradient.dtype)).to(gradient.dtype)
            # Test the stored result, including rounding from both caps.
            # A subnormal component can round above its tensor's budget.
            stored = capped.double()
            agrees = _certifies_nonnegative_dots(stored, _references(main, final_channels.values(), ref))
            vector, scale = _scaled(stored)
            tensor_norm = torch.linalg.vector_norm(vector)
            bound, bound_scale = main_norms[ref]
            measured, allowed = _common_norms((tensor_norm, scale), (budget * bound, bound_scale))
            valid = agrees & tensor_norm.isfinite() & (measured <= allowed)
            final[ref] = capped.masked_fill(~valid, 0).reshape(main[ref].shape)
            vectors[ref] = vector.masked_fill(~valid, 0)
            final_norms.append((tensor_norm.masked_fill(~valid, 0), scale.masked_fill(~valid, 0)))
        final_channels[channel] = final
        final_vectors[channel] = vectors

        raw_norm, raw_scale = _norm(raw_norms, zero)
        projected_norm, projected_scale = _norm(projected_norms, zero)
        capped_norm, capped_scale = _norm(final_norms, zero)
        product = sum(
            dot * _in_scale(scale, raw_scale) * _in_scale(main_norms[ref][1], main_scale)
            for ref, (dot, scale) in products.items()
        )
        denominator = raw_norm * main_norm
        diagnostics[channel] = {
            "raw_norm": raw_norm * raw_scale,
            "projected_norm": projected_norm * projected_scale,
            "capped_norm": capped_norm * capped_scale,
            "projected_tensors": changed,
            "raw_main_cosine": torch.where(denominator > 0, product / denominator, 0),
            "raw_main_cosine_defined": denominator > 0,
        }

    return final_channels, diagnostics
