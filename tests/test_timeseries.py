"""Sampling-contract tests for reusable time-series diagnostics."""

import numpy as np
import pytest
from molsimflow.postprocess.timeseries import (
    autocorrelation_fft,
    normalized_autocorrelation,
    positive_acf_time_ps,
    statistical_inefficiency,
    velocity_autocorrelation,
)


def test_fft_matches_overlap_normalized_direct_reference():
    values = np.random.default_rng(8).normal(size=251)
    np.testing.assert_allclose(
        autocorrelation_fft(values), normalized_autocorrelation(values, 250), atol=1e-13
    )


@pytest.mark.parametrize(
    "velocities",
    [
        np.tile([2, -3], (7, 1)),
        np.array([[1, -2], [2, 8], [-1, 0], [4, -3], [-2, 3]]),
        np.random.default_rng(7).normal(loc=[1, -2, 0], size=(17, 1500, 3))[:, ::-1],
    ],
    ids=["constant", "nonzero-mean", "strided-particles"],
)
def test_velocity_autocorrelation_matches_direct_dot_products(velocities):
    n = len(velocities)
    direct = np.array([
        sum(np.vdot(velocities[t], velocities[t + lag]) for t in range(n - lag)) / (n - lag)
        for lag in range(n)
    ])
    expected = direct / direct[0]
    np.testing.assert_allclose(velocity_autocorrelation(velocities), expected, atol=1e-13)
    np.testing.assert_allclose(
        velocity_autocorrelation(velocities, max_lag=np.int64(2)), expected[:3], atol=1e-13
    )
    np.testing.assert_array_equal(velocity_autocorrelation(velocities, max_lag=0), [1.0])


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_velocity_autocorrelation_extreme_scales(scale):
    values = scale * np.array([[1.0], [-2.0]])
    np.testing.assert_allclose(velocity_autocorrelation(values), [1.0, -0.8])


@pytest.mark.parametrize(
    "values",
    [
        [1, 2],
        [[1, 2]],
        np.empty((0, 3)),
        np.empty((2, 0, 3)),
        np.empty((2, 2, 0)),
        np.ones((2, 1, 1, 3)),
        np.zeros((3, 2)),
        [[1], [np.nan]],
        [[np.inf], [1]],
        [[1j], [2j]],
    ],
)
def test_invalid_velocity_inputs(values):
    with pytest.raises(ValueError):
        velocity_autocorrelation(values)


@pytest.mark.parametrize("lag", [-1, 3, 1.0, True, np.bool_(False)])
def test_invalid_velocity_lag(lag):
    with pytest.raises(ValueError, match="max_lag"):
        velocity_autocorrelation(np.ones((3, 2)), max_lag=lag)


def test_truncation_definitions_are_explicit():
    acf = np.array([1, 0.5, -0.1, 0.2, -0.1])
    assert statistical_inefficiency(acf) == 2
    assert statistical_inefficiency(acf, method="initial_positive_pair") == 2
    assert positive_acf_time_ps(acf, 0.1) == 0.1
    assert statistical_inefficiency([1, 0.5, -0.3], method="initial_positive_pair") == 1.4


def test_legacy_aliases_and_constant_missing_policies():
    from molsimflow.postprocess.constant_force_kinematics import normalized_autocorrelation as old

    assert old is normalized_autocorrelation
    np.testing.assert_array_equal(autocorrelation_fft([3, 3, 3]), [1, 0, 0])
    assert np.isnan(old([3, 3, 3], 2)[1:]).all()
    np.testing.assert_array_equal(old([1, np.nan, 2], 1), old([1, 2], 1))
    with pytest.raises(ValueError):
        autocorrelation_fft([1, np.nan, 2])


@pytest.mark.parametrize("values", [[], [1], [[1, 2]], [float("inf"), 1]])
def test_invalid_fft_inputs(values):
    with pytest.raises(ValueError):
        autocorrelation_fft(values)


def test_empirical_overlap_normalizes_unequal_counts_and_keeps_common_support():
    from molsimflow.postprocess.umbrella_wham import histogram_overlap

    assert histogram_overlap([0, 0, 1], [1, 1], [0, 0.5, 1]) == pytest.approx(1 / 3)
    assert histogram_overlap([0], [1], [0, 0.5, 1]) == 0
    with pytest.raises(ValueError):
        histogram_overlap([0], [2], [0, 1])
