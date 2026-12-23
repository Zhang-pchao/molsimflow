# Getting started

For the core package, follow the [wheel installation](../README.md#install).
On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in
PowerShell. Check which version and module path your interpreter uses.

```bash
python -c "import molsimflow as m; print(m.__version__, m.__file__)"
python -m pip check
molsimflow postprocess --help
```

For plotting or trajectory analysis, install the analysis extra from a tagged
source checkout in a fresh environment.

```bash
git clone --branch v0.5.0 --depth 1 https://github.com/Zhang-pchao/molsimflow.git
cd molsimflow
python -m pip install ".[analysis]"
```

Other extras include `structure` for ASE, `media` for image and video tools,
`deepmd-sketch` for model-data utilities and `dev` for local checks. Optional
[training data export](pimd_dataset.md) has separate requirements.

## Run a complete umbrella example

In an empty working directory, create two small PLUMED-style tables and
a manifest. This example uses reduced units with `kBT = 1`. Each row records
the time, coordinate and harmonic energy from its own window.

```python
import json
from pathlib import Path

windows = []
for name, center, values in [
    ("left", -0.5, [-1., 0., 0.5]),
    ("right", 0.5, [-0.5, 0., 1.]),
]:
    table = Path(name + ".colvar")
    with table.open("x", encoding="utf-8") as stream:
        print("#! FIELDS time q umb.bias", file=stream)
        for step, q in enumerate(values, start=1):
            print(step, q, (q - center)**2, file=stream)
    windows.append(dict(id=name, colvar=table.name, center=center, kappa=2.))

with Path("windows.json").open("x", encoding="utf-8") as stream:
    json.dump(dict(kbt=1., discard_time=0., cv_field="q", windows=windows), stream)
```

The example keeps steps 1 through 3 by explicitly setting `discard_time=0`.
The default cutoff of 10 would remove all six rows. Run the module from that
directory and choose a new output path on each run.

```bash
python -m molsimflow.postprocess.umbrella_wham windows.json \
  --output example-pmf --bin-width 0.5 --reference 0.25
```

Inspect `example-pmf/solver.json` for the two retained counts and residual,
`overlap.csv` for overlap between windows and `pmf.csv` for the profile.
Six synthetic rows only exercise the interface. On real data, verify units,
bias energies, window identity, equilibration and time correlation. The
[WHAM guide](umbrella_wham.md) also covers the explicit LAMMPS scalar
`fix ave/time` adapter and clock conversion.

## Choose the correct statistical unit

- **Fixed umbrellas** require known window potentials and common temperature.
  Supply the actual coordinate and bias fields. Check the retained time range.
- **PIMD reweighting** uses one weight per complete path. Keep two-dimensional
  coordinates paired in the same frame and, for bead observables, on the same
  bead. Specify the sampling bias separately from the target estimator.
  See the [contract and aliases](pimd_reweight.md) before preparing inputs.
- **Training datasets** have [loss coefficients](pimd_dataset.md) with a
  different purpose from equilibrium probabilities.

Use `molsimflow postprocess pimd-reweight --help` for the analysis entry point.
Record the version, source or wheel hash, input identities, units and analysis
settings with your results. Freeze reproductions by tag or commit.

## Check your analysis

See [diagnostics with small arrays](analysis_diagnostics.md) for weight
concentration, block sensitivity, explicit barrier windows, velocity
correlations and periodic neighbor groups.
