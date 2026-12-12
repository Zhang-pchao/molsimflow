"""Analytic finite-P identity gate; full method validation remains separate."""

import numpy as np
import pytest

from molsimflow.postprocess.pimd.dataset import map_ring
from molsimflow.postprocess.pimd.sampling import coverage_sample


@pytest.mark.parametrize("beads", [1, 2, 4, 16])
def test_harmonic_relative_coordinate_conditional_force(beads):
    beta, mass, spring = 2.0, 0.7, 1.3
    # A translationally invariant pair has relative coordinate q and reduced mass.
    laplacian = (
        2 * np.eye(beads) - np.roll(np.eye(beads), 1, axis=0) - np.roll(np.eye(beads), -1, axis=0)
    )
    covariance = np.linalg.inv(
        beta / beads * (spring * np.eye(beads) + mass * (beads / beta) ** 2 * laplacian)
    )
    conditional_slope = spring * covariance[:, 0].mean() / covariance[0, 0]
    np.testing.assert_allclose(conditional_slope, 1 / (beta * covariance[0, 0]), rtol=1e-12)
    np.testing.assert_allclose(covariance.mean(), 1 / (beta * spring), rtol=1e-12)
    q = np.linspace(-0.3, 0.3, beads)
    x = np.zeros((beads, 2, 3))
    x[:, 1, 0] = q + 1
    f = np.zeros_like(x)
    f[:, 0, 0] = spring * q
    f[:, 1, 0] = -spring * q
    _, label = map_ring(x, f, np.eye(3) * 10, np.array([1.0, 2.0]))
    np.testing.assert_allclose(label[:, 0], [spring * q.mean(), -spring * q.mean()], atol=1e-14)


def test_selection_preserves_every_stratum_support():
    cv = np.column_stack([np.linspace(-2, 2, 100), np.linspace(-1, 10, 100)])
    idx, pi, receipt = coverage_sample(cv, 20, np.array([[-1.2, 1.2], [-0.3, 9.0]]))
    assert len(idx) == 20 and np.all(pi > 0)
    assert receipt["outside_selected"] > 0
    assert sum(s["draws"] / s["inclusion_probability"] for s in receipt["strata"]) == pytest.approx(
        100
    )
