# Checking support, dynamics and periodic neighbors

Use these Python functions on arrays prepared by your analysis. All examples
except the neighbor search require only NumPy. The [module catalog](module_catalog.md)
lists the full API.

## Does one sample or block dominate?

Supply finite nonnegative masses. Common rescaling has no effect. Select the
unit before calling the function. For a path estimator, use one mass per
complete path. For block support, sum the masses within each block first.

```python
import numpy as np
from molsimflow.postprocess.resampling import weight_concentration
from molsimflow.postprocess.fes_analysis import omit_block_free_energy

state = np.array([1., 0., 3.])
reference = np.array([2., 2., 2.])
support = weight_concentration(state)
assert support.positive_count == 2
assert np.isclose(support.kish_ess, 1.6)
assert np.isclose(support.max_share, 0.75)

# Each row is a matched time block. Here kBT is in the desired energy unit.
delta = omit_block_free_energy(state, reference, kbt=1.)
np.testing.assert_allclose(delta, -np.log([3/4, 1., 1/4]), atol=1e-12)
```

The Kish count is the squared sum divided by the sum of squares. Empty or
zero-mass selections return zero support. Correlation can further reduce
the information available. For omission, use **the same mass scale** for
both states. Separately normalizing each state destroys their population
ratio. Keep block order and restart boundaries aligned. Omit the same block
from each state and evaluate −kBT log(remaining state mass / remaining reference
mass). A missing state gives NaN. This checks sensitivity with fixed weights.
It provides no confidence interval and does not refit the bias.

## Where is a gridded estimate supported?

```python
from molsimflow.postprocess.fes_analysis import gaussian_grid_ess

ess = gaussian_grid_ess(
    [[0, 1], [0, 1], [3, 3]], [1., 1., 4.],
    shape=(4, 4), sigma_bins=(0.5, 0.5), truncate=2.,
)
assert abs(ess[0, 1] - 2.) < 1e-12
assert ess[0, 3] == 0.
```

Supply an integer bin per axis for each paired observation in array order.
Choose the physical edges, binning and out-of-range policy upstream. Each
sample contributes its weight times a discrete Gaussian. The denominator
sums the **squares of individual contributions**, including repeated bins.
Widths are in bins. The per-axis radius is `max(1, int(truncate * sigma + 0.5))`.
There is no wrapping or reflection. Zero denotes no positive support. This
diagnostic does not choose a mask or compute an unsmoothed histogram. For
bead-resolved observables use the [PIMD workflow](pimd_reweight.md) to
preserve within-path correlations.

## Which barrier window applies?

For a two-column curve with a CV and free energy, run

```bash
molsimflow postprocess fes-barriers --curve curve.dat sample group \
  --uncertainty-column -1 --full-range --output-dir barriers
```

The Python equivalent is `analyze_fes_barriers(..., windows=FULL_RANGE_WINDOWS)`
from `molsimflow.postprocess.fes_analysis`. To analyze selected regions,
replace `--full-range` with one or more `--barrier-window name:low:high`
options in CV units. Omitting both options retains the historical `all`,
`nucleation_s_lt_210` and `dissolution_s_gt_50` rows for compatibility.
Those last two ranges may have no meaning for your CV.

## Does velocity persist?

```python
from molsimflow.postprocess.timeseries import velocity_autocorrelation

v = [[1., 0.], [0., 1.], [-1., 0.]]
assert list(velocity_autocorrelation(v, max_lag=1).round(8)) == [1., 0.]
```

Supply equally spaced velocities with axes (time, component) or
(time, particle, component). Keep particle order fixed. The function averages
matched dot products over the available time origins at each lag and divides
by the zero-lag value. It preserves drift. Subtract any known streaming
velocity explicitly. Multiply lag indices by the sampling interval for time.
Use `autocorrelation_fft` for a centered scalar series.

## Which atoms form a connected drawing?

Install the [analysis extra](getting_started.md). Specify element-pair
cutoffs and coordinates in the same units.

```python
from molsimflow.plotting.structures import bond_components, find_bond_pairs

xyz = [[0.1, 0., 0.], [9.9, 0., 0.], [5., 5., 5.]]
pairs = find_bond_pairs(xyz, ["A", "B", "A"], {("A", "B"): 0.5},
                        lengths=[10., 10., 10.])
assert bond_components(3, pairs) == [(0, 1), (2,)]
```

Lengths enable a fully periodic orthorhombic box. Omit them for coordinates
already imaged as intended. The pair cutoff is strict. A smaller
`candidate_radius` can exclude valid neighbors. Components include isolated
atoms. Connectivity follows your rules and does not establish chemical bonds.
Choose display images before drawing lines that cross a boundary.
