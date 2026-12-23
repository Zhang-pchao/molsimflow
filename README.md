# molsimflow

Prepare molecular structures, generate PLUMED inputs and analyze molecular
simulations from Python or the command line. The package includes trajectory
readers, fixed-window umbrella sampling, path-integral free energies, interfacial
observables and plotting tools.

## Install

Use Python 3.9 or newer in a fresh environment. The core requires NumPy.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install https://github.com/Zhang-pchao/molsimflow/releases/download/v0.5.0/molsimflow-0.5.0-py3-none-any.whl
molsimflow --help
```

See [getting started](docs/getting_started.md) for optional dependencies,
installation from source and a complete two-window calculation.

## Optional Codex skill

Ask Codex to `$skill-installer install https://github.com/Zhang-pchao/molsimflow/tree/v0.5.0/skills/molsimflow`.
Restart Codex and try `$molsimflow run the two-window example in a new directory`.
The [skill](skills/molsimflow/SKILL.md) guides setup and analysis. The Python
package is installed separately.

## Try it with synthetic data

Fit two overlapping harmonic umbrellas in reduced units. Each array holds
samples from one window. The normalized weights cover all six observations.

```python
import numpy as np
from molsimflow.postprocess.umbrella_wham import fit_harmonic_umbrellas

samples = [np.array([-1., 0., 0.5]), np.array([-0.5, 0., 1.])]
fit = fit_harmonic_umbrellas(samples, centers=[-0.5, 0.5], kappas=[2., 2.], kbt=1.)
assert fit.converged
print(fit.counts.tolist(), np.exp(fit.log_weights).sum().round(6))
```

Expected output is `[3, 3] 1.0`. This checks installation and normalization.
Assess sampling, overlap and uncertainty separately on real trajectories.

## Choose a workflow

| Task | Start here |
| --- | --- |
| Prepare structures or convert files | [Structure operations](docs/phase2_structure_api.md) · `molsimflow structure --help` |
| Generate PLUMED inputs | [PLUMED example](docs/nanobubble_plumed.md) · `molsimflow plumed --help` |
| Estimate a PMF from fixed umbrella windows | [WHAM for PLUMED or LAMMPS tables](docs/umbrella_wham.md) |
| Reweight complete ring-polymer paths | [PIMD free energies](docs/pimd_reweight.md) · [Path contraction](docs/path_contraction.md) |
| Check weight concentration, local support or block sensitivity | [Free-energy diagnostics](docs/analysis_diagnostics.md) |
| Measure velocity correlations or group periodic neighbors | [Dynamics and geometry](docs/analysis_diagnostics.md#does-velocity-persist) |
| Map force-matching records | [PIMD datasets](docs/pimd_dataset.md) |
| Analyze trajectories and interfaces | [Trajectory utilities](docs/shared_trajectory_utilities.md) · [Interfacial observables](docs/interfacial_architecture.md) |
| Plot tables or prepare video | `molsimflow plot --help` · [Media tools](docs/model_validation_trajectory_media.md) |

For new analyses, look up the [module catalog](docs/module_catalog.md) and
[reuse guide](docs/postprocess_reuse.md). Keep system choices, paths and run
outputs in the calling project.

[Releases](https://github.com/Zhang-pchao/molsimflow/releases) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)
