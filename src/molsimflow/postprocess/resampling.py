"""Explicit block resampling, fixed-control residuals and FDR adjustment."""

from __future__ import annotations
import math
from typing import NamedTuple

import numpy as np


class WeightConcentration(NamedTuple):
    """Support for a user-defined unit such as a whole path or a time block."""

    positive_count: int
    kish_ess: float
    max_share: float


def weight_concentration(weights: np.ndarray) -> WeightConcentration:
    """Summarize nonnegative masses without assuming independent samples.

    The Kish count is (sum w)**2 / sum(w**2). An empty or zero-mass
    selection has zero support and returns zero for all three fields.
    """
    if np.iscomplexobj(weights):
        raise ValueError("Weights must be real")
    values = np.asarray(weights, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values) & (values >= 0)):
        raise ValueError("Expected a vector of finite nonnegative weights")
    peak = float(values.max(initial=0.0))
    if not peak:
        return WeightConcentration(0, 0.0, 0.0)
    scaled = values / peak
    total = float(scaled.sum())
    count = int(np.count_nonzero(values))
    return WeightConcentration(count, total**2 / float(np.sum(scaled**2)), 1.0 / total)


def residualize(values: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """Fit finite rows to an intercept and supplied controls; preserve missing rows.

    Output has the original row order. At least parameters+2 finite rows are
    required. This operation does not infer a sampling or causal model.
    """
    y, x = np.asarray(values, float), np.asarray(controls, float)
    if y.ndim != 1 or x.ndim not in (1, 2) or len(x) != len(y):
        raise ValueError("Values and controls must have matching observation axes")
    matrix = np.column_stack([np.ones(len(y)), x])
    mask = np.isfinite(y) & np.all(np.isfinite(matrix), axis=1)
    result = np.full(len(y), np.nan)
    if mask.sum() >= matrix.shape[1] + 2:
        beta, *_ = np.linalg.lstsq(matrix[mask], y[mask], rcond=None)
        result[mask] = y[mask] - matrix[mask] @ beta
    return result


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Return one-based mean ranks for ties in an already selected vector."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("Expected a one-dimensional rank input")
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        average_rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = average_rank
        start = end
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Paired finite-row rank correlation with mean ranks for ties."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError("Rank correlation requires matching one-dimensional values")
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return math.nan
    rx, ry = average_ranks(x[valid]), average_ranks(y[valid])
    if np.std(rx) == 0 or np.std(ry) == 0:
        return math.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def block_bootstrap_partial_spearman(
    topology, outcome, controls, blocks, *, samples=2000, seed=None
):
    """Resample supplied blocks after fitting residuals once to the full data.

    This preserves the recorded fixed-residual bootstrap convention. All rows
    of a sampled block stay together and a repeated draw repeats the whole block.
    Caller-defined blocks must reflect the dependence/replica structure. A
    refitted-regression bootstrap is a distinct estimator.
    """
    x, y = np.asarray(topology, float), np.asarray(outcome, float)
    labels = np.asarray(blocks)
    if x.ndim != 1 or y.shape != x.shape or labels.shape != x.shape or not len(x):
        raise ValueError("Observations and block labels must have the same nonempty row axis")
    if labels.dtype.kind not in "iuUS" or (labels.dtype.kind in "US" and np.any(labels == "")):
        raise ValueError("Block IDs must be integer or nonempty string labels")
    if isinstance(samples, bool) or not isinstance(samples, (int, np.integer)) or samples < 1:
        raise ValueError("Bootstrap samples must be a positive integer")
    left, right = residualize(x, controls), residualize(y, controls)
    unique = np.unique(labels)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(labels == block) for block in chosen])
        value = spearman(left[indices], right[indices])
        if math.isfinite(value):
            values.append(value)
    low, high = np.quantile(values, [0.025, 0.975]) if values else (math.nan, math.nan)
    return {
        "samples": len(x),
        "blocks": len(unique),
        "partial_spearman": spearman(left, right),
        "block_bootstrap_ci025": float(low),
        "block_bootstrap_ci975": float(high),
        "bootstrap_valid": len(values),
    }


def bh_qvalues(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values in original hypothesis order."""
    values = np.asarray(pvalues, float)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("P-values must be a finite vector in [0, 1]")
    order = np.argsort(values, kind="stable")
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty(len(values))
    result[order] = np.minimum(1, adjusted)
    return result


def bootstrap_mean(
    values: np.ndarray, samples: int, rng: np.random.Generator
) -> tuple[float, float, float]:
    """Bootstrap the mean of caller-supplied observation units.

    Supply independent units or precomputed block means as required by the
    analysis. Each supplied value has equal weight. The caller owns missing
    data selection, block construction and the Generator state. Non-finite
    values propagate through the original calculation. Return mean and the
    2.5/97.5 percentile interval, preserving the historical TPCL API.
    """
    if not len(values):
        raise ValueError("cannot summarize an empty block series")
    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(np.mean(values)), float(low), float(high)
