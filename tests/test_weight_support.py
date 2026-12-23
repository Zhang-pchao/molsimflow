"""Weight diagnostics use user-selected sample units and paired coordinates."""
import csv

import numpy as np
import pytest

from molsimflow.postprocess import fes_analysis as fes
from molsimflow.postprocess.resampling import weight_concentration


def test_concentration_uses_the_supplied_unit():
    for scale in (1e-300, 1.0, 1e300):
        support = weight_concentration(np.array([1., 0., 3.]) * scale)
        assert support.positive_count == 2
        assert support.kish_ess == pytest.approx(1.6)
        assert support.max_share == pytest.approx(0.75)
    for zero in ([], [0., 0.]):
        assert weight_concentration(zero) == (0, 0., 0.)
    for bad in ([[1]], [-1], [np.nan], [np.inf], [1j]):
        with pytest.raises(ValueError):
            weight_concentration(bad)
    weights, ess = fes.reweight_weights(np.array([0., 1., 3.]), 310.)
    assert weight_concentration(weights).kish_ess == pytest.approx(ess)


def test_local_ess_matches_direct_paired_discrete_kernel():
    samples = np.array([[0, 2], [0, 2], [1, 0], [3, 1], [4, 4]])
    weights = np.array([3., 1., 8., 0., 1.])
    sigma = np.array([0.5, 1.1])
    grid = fes.gaussian_grid_ess(samples, weights, shape=(5, 6), sigma_bins=sigma, truncate=2)
    for cell in np.ndindex(grid.shape):
        d = samples - cell
        w = weights * np.exp(-0.5 * np.sum((d / sigma)**2, axis=1))
        w[np.any(np.abs(d) > [1, 2], axis=1)] = 0
        assert grid[cell] == pytest.approx(weight_concentration(w).kish_ess)
    assert grid[0, 5] == 0
    assert grid[4, 4] == pytest.approx(1)


def test_local_ess_retains_isolated_small_masses():
    result = fes.gaussian_grid_ess(
        [[0], [3], [3]], [1e300, 1e-300, 1e-300],
        shape=(4,), sigma_bins=(0.25,),
    )
    np.testing.assert_allclose(result, [1, 1, 2, 2], rtol=1e-12)
    result = fes.gaussian_grid_ess([[0]], [0.], shape=(1,), sigma_bins=(1.,))
    assert result[0] == 0


@pytest.mark.parametrize("changed", [
    dict(bin_indices=[[0.5]]), dict(bin_indices=[[-1]]), dict(bin_indices=[[2]]),
    dict(weights=[1, 2]), dict(weights=[-1]), dict(weights=[np.inf]),
    dict(shape=(0,)), dict(shape=(2.5,)), dict(sigma_bins=(0.,)), dict(sigma_bins=(1., 2.)),
    dict(truncate=np.nan), dict(weights=[1j]), dict(truncate=[2.]),
])
def test_local_ess_rejects_invalid_grids(changed):
    args = dict(bin_indices=[[0]], weights=[1.], shape=(2,), sigma_bins=(1.,))
    with pytest.raises(ValueError):
        fes.gaussian_grid_ess(**{**args, **changed})


def test_barrier_windows_are_explicit_and_old_defaults_survive(tmp_path):
    from molsimflow.cli import main

    data = tmp_path / "curve.dat"
    np.savetxt(data, [[0, 0, 0], [80, 3, 0], [240, 1, 0]])
    args = ["--curve", str(data), "sample", "group", "--output-dir"]
    for name, flags, expected in [
        ("legacy", [], ["all", "nucleation_s_lt_210", "dissolution_s_gt_50"]),
        ("full", ["--full-range"], ["all"]),
        ("custom", ["--barrier-window", "peak:0:100"], ["peak"]),
    ]:
        dest = tmp_path / name
        assert fes.main([*args, str(dest), *flags]) == 0
        alternative = tmp_path / (name + "-cli")
        assert main(["postprocess", "fes-barriers", *args, str(alternative), *flags]) == 0
        for table in dest.glob("*.csv"):
            assert table.read_bytes() == (alternative / table.name).read_bytes()
        with (dest / "fes_barrier_summary.csv").open() as f:
            assert [row["barrier_region"] for row in csv.DictReader(f)] == expected
    with pytest.raises(SystemExit):
        fes.get_args([*args, "out", "--full-range", "--barrier-window", "x:0:1"])
