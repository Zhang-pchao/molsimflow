"""CV coverage sampling with explicit, nonzero inclusion probabilities."""

from __future__ import annotations

import numpy as np


def coverage_sample(
    cv: np.ndarray,
    budget: int,
    bounds: np.ndarray,
    seed: int = 42,
    outside_fraction: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Use FPS centers, then uniform sampling without replacement in strata.

    FPS chooses regions, not deterministic training records. Conditional on the
    candidate pool, each ring has known positive inclusion probability m_h/n_h.
    Call independently inside preassigned chronological dataset splits. The CV
    window is a priority region, never a hard support truncation.
    """
    cv = np.asarray(cv, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    if (
        cv.ndim != 2
        or bounds.shape != (cv.shape[1], 2)
        or not np.isfinite(cv).all()
        or not np.isfinite(bounds).all()
    ):
        raise ValueError("Invalid CV array/bounds")
    widths = np.diff(bounds, axis=1)[:, 0]
    if np.any(widths <= 0) or not 0 < outside_fraction < 1:
        raise ValueError("Invalid coverage scale/outside fraction")
    n = len(cv)
    if not isinstance(budget, (int, np.integer)) or budget < 2 or n < 1:
        raise ValueError("Need a positive pool and a budget of at least two")
    budget = min(budget, n)
    inside = np.all((cv > bounds[:, 0]) & (cv < bounds[:, 1]), axis=1)
    inner, outer = np.flatnonzero(inside), np.flatnonzero(~inside)
    outer_budget = (
        min(len(outer), budget - 1, max(1, int(np.ceil(budget * outside_fraction)))) if len(outer) else 0
    )
    if not len(inner):
        outer_budget = budget
    inner_budget = min(len(inner), budget - outer_budget)
    outer_budget = min(len(outer), budget - inner_budget)
    strata = []
    centers = []
    if inner_budget:
        scaled = (cv[inner] - bounds[:, 0]) / widths
        first = int(np.argmin(np.square(scaled - scaled.mean(axis=0)).sum(axis=1)))
        centers = [first]
        nearest = np.square(scaled - scaled[first]).sum(axis=1)
        for _ in range(1, min(max(1, inner_budget // 3), len(inner))):
            next_center = int(np.argmax(nearest))
            if nearest[next_center] < 1e-20:
                break
            centers.append(next_center)
            nearest = np.minimum(nearest, np.square(scaled - scaled[next_center]).sum(axis=1))
        distances = np.square(scaled[:, None] - scaled[centers][None]).sum(axis=2)
        assignment = distances.argmin(axis=1)
        strata = [inner[assignment == group] for group in range(len(centers))]
    quotas = np.zeros(len(strata), dtype=int)
    # Equal allocation until small strata saturate; every nonempty stratum gets a draw.
    for _ in range(inner_budget):
        available = [i for i, members in enumerate(strata) if quotas[i] < len(members)]
        target = min(available, key=lambda i: (quotas[i], i))
        quotas[target] += 1
    if len(outer):
        strata.append(outer)
        quotas = np.append(quotas, outer_budget)
    rng = np.random.default_rng(seed)
    selected, probabilities, receipts = [], [], []
    for members, quota in zip(strata, quotas):
        if quota < 1:
            raise ValueError("Budget leaves a stratum without support")
        chosen = rng.choice(members, int(quota), replace=False)
        selected.extend(chosen.tolist())
        probabilities.extend([float(quota / len(members))] * len(chosen))
        receipts.append(
            {
                "population": len(members),
                "draws": int(quota),
                "inclusion_probability": float(quota / len(members)),
            }
        )
    order = np.argsort(selected)
    report = {
        "method": "FPS strata + uniform sampling without replacement",
        "seed": seed,
        "candidate_rings": n,
        "selected_rings": len(selected),
        "bounds": bounds.tolist(),
        "outside_population": len(outer),
        "outside_selected": outer_budget,
        "strata": receipts,
        "fps_centers": cv[inner[np.array(centers, dtype=int)]].tolist() if centers else [],
    }
    return (
        np.asarray(selected, dtype=int)[order],
        np.asarray(probabilities)[order],
        report,
    )
