"""Priority projection of correction outcome gradients on the encoder."""

import torch
from scipy.optimize import nnls

from .outcome_targets import OutcomeChannel


_CHANNEL_BUDGETS = {
    OutcomeChannel.OVERUSE: 0.15,
    OutcomeChannel.OTHER: 0.03,
    OutcomeChannel.UNROUTED: 0.02,
    OutcomeChannel.QUALITY: 0.01,
}
OUTCOME_CHANNELS = tuple(_CHANNEL_BUDGETS)


def _project(raw, references):
    products = references.T @ raw
    if not (torch.isfinite(products).all() & (products < 0).any()):
        return raw

    # Positive rescaling of a reference leaves its half-space unchanged.
    # Solve on the small QR factor in double precision. Forming the Gram
    # matrix would square the condition number of nearly parallel columns.
    norms = torch.linalg.vector_norm(references, dim=0)
    unit = references / norms.masked_fill(norms == 0, 1)
    q, r = torch.linalg.qr(unit)
    reduced = torch.column_stack((r, -(q.T @ raw))).cpu().numpy()
    coefficients, _ = nnls(reduced[:, :-1], reduced[:, -1])
    return raw + q @ (r @ torch.as_tensor(coefficients, device=raw.device))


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
