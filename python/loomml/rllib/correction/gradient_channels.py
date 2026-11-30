"""Priority projection of correction outcome gradients on the encoder."""

from itertools import combinations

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
_PROJECTION_TOLERANCE = 16 * np.finfo(np.float64).eps


def _nnls_residual(factor, coordinates):
    """Solve NNLS on the reduced system and return its projected coordinates."""
    rows, columns = factor.shape
    best = coordinates
    raw_norm = np.linalg.norm(coordinates)
    best_norm = raw_norm
    # There are at most four references. An optimal conic combination can
    # always be represented by an independent subset of the columns.
    for size in range(1, min(rows, columns) + 1):
        for subset in combinations(range(columns), size):
            left, singular, right = np.linalg.svd(factor[:, subset])
            if singular[-1] <= _PROJECTION_TOLERANCE * singular[0]:
                continue
            rotated = left.T @ coordinates
            coefficients = -right.T @ (rotated[:size] / singular)
            if (coefficients < 0).any():
                continue
            residual = rotated[size:]
            norm = np.linalg.norm(residual)
            if norm < best_norm:
                best = left[:, size:] @ residual
                best_norm = norm
    # Clear roundoff in the projected coordinates before rounding to the
    # parameter dtype. The coordinates outside the QR factor are untouched.
    threshold = _PROJECTION_TOLERANCE * raw_norm
    return np.where(np.abs(best) <= threshold, 0.0, best)


def _project(raw, references):
    products = references.T @ raw
    if not (torch.isfinite(products).all() & (products < 0).any()):
        return raw

    # Positive rescaling of a reference leaves its half-space unchanged.
    # Solve on the small QR factor in double precision. Forming the Gram
    # matrix would square the condition number of nearly parallel columns.
    norms = torch.linalg.vector_norm(references, dim=0)
    unit = references / norms.masked_fill(norms == 0, 1)
    reflectors, tau = torch.geqrf(unit)
    coordinates = torch.ormqr(reflectors, tau, raw[:, None], transpose=True)
    size = tau.numel()
    reduced = torch.cat((reflectors[:size].triu(), coordinates[:size]), dim=1).cpu().numpy()
    residual = _nnls_residual(reduced[:, :-1], reduced[:, -1])
    coordinates[:size, 0] = torch.as_tensor(residual, device=raw.device)
    projected = torch.ormqr(reflectors, tau, coordinates).squeeze(1)
    # Inverse rotation can leave noise where the projection canceled the
    # input. Clear that noise before casting, as long as it preserves feasibility.
    canceled = projected.abs() <= _PROJECTION_TOLERANCE * raw.abs()
    cleaned = projected.masked_fill(canceled, 0)
    return torch.where((references.T @ cleaned >= 0).all(), cleaned, projected)


def _cap_scale(norm, limit, dtype):
    # Leave one rounding unit when scaling, since the result is stored in
    # the gradient dtype and may round up in either of the cap operations.
    return torch.where(norm > limit, (limit / norm) * (1 - torch.finfo(dtype).eps), 1)


def _norm(norms, zero):
    return torch.linalg.vector_norm(torch.stack(norms)) if norms else zero


def _references(main, higher_channels, ref):
    return [
        main[ref],
        *(final[ref].reshape(-1).double() for final in higher_channels if ref in final),
    ]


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

    main_vectors = {ref: grad.reshape(-1).double() for ref, grad in main.items()}
    main_norms = {ref: torch.linalg.vector_norm(grad) for ref, grad in main_vectors.items()}
    main_norm = torch.linalg.vector_norm(torch.stack(tuple(main_norms.values())))
    zero = main_norm.new_zeros(())

    for channel, budget in _CHANNEL_BUDGETS.items():
        raw = raw_channels[channel]
        per_tensor = {}
        projected_norms = []
        raw_norms = []
        products = []
        changed = 0
        for ref, gradient in raw.items():
            vector = gradient.reshape(-1).double()
            raw_norms.append(torch.linalg.vector_norm(vector))
            if ref not in main:
                projected_norms.append(raw_norms[-1])
                continue
            directions = _references(main_vectors, final_channels.values(), ref)
            directions = torch.stack(directions, dim=1)
            projected = _project(vector, directions)
            changed += projected is not vector
            projected_norm = torch.linalg.vector_norm(projected)
            projected_norms.append(projected_norm)
            products.append(torch.dot(vector, main_vectors[ref]))
            scale = _cap_scale(projected_norm, budget * main_norms[ref], gradient.dtype)
            per_tensor[ref] = (projected * scale).to(gradient.dtype)

        capped_norm = _norm([
            torch.linalg.vector_norm(gradient.double()) for gradient in per_tensor.values()
        ], zero)
        final = {}
        for ref, gradient in per_tensor.items():
            scale = _cap_scale(capped_norm, budget * main_norm, gradient.dtype)
            capped = (gradient.double() * scale).to(gradient.dtype)
            directions = _references(main_vectors, final_channels.values(), ref)
            # Test the stored result, including rounding from both caps.
            # A subnormal component can round above its tensor's budget.
            vector = capped.double()
            products_with_refs = torch.stack([torch.dot(d, vector) for d in directions])
            agrees = (products_with_refs.isfinite() & (products_with_refs >= 0)).all()
            norm = torch.linalg.vector_norm(vector)
            within_budget = norm.isfinite() & (norm <= budget * main_norms[ref])
            final[ref] = capped.masked_fill(~(agrees & within_budget), 0).reshape(main[ref].shape)
        final_channels[channel] = final

        raw_norm = _norm(raw_norms, zero)
        capped_norm = _norm([
            torch.linalg.vector_norm(gradient.double()) for gradient in final.values()
        ], zero)
        product = torch.stack(products).sum() if products else zero
        denominator = raw_norm * main_norm
        diagnostics[channel] = {
            "raw_norm": raw_norm,
            "projected_norm": _norm(projected_norms, zero),
            "capped_norm": capped_norm,
            "projected_tensors": changed,
            "raw_main_cosine": torch.where(denominator > 0, product / denominator, 0),
        }

    return final_channels, diagnostics
