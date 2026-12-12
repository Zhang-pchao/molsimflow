---
name: molsimflow
description: Install molsimflow, run its first example, or choose and verify a molsimflow analysis command for the user's simulation data.
---

# molsimflow

- Check the selected interpreter with `python -c "import molsimflow as m; print(m.__version__, m.__file__)"`. For a new installation, use a fresh environment and the [release wheel](https://github.com/Zhang-pchao/molsimflow/releases/latest). Add extras only as needed.
- For a first run, follow the [two-window example](https://github.com/Zhang-pchao/molsimflow/blob/v0.4.1/docs/getting_started.md) in an empty directory. Check `solver.json` for convergence and counts `[3, 3]`.
- For real inputs, use the installed command's `--help` and matching release docs. Fixed umbrellas use `python -m molsimflow.postprocess.umbrella_wham`. Confirm table format, units and bias fields. For `molsimflow postprocess pimd-reweight`, distinguish sampling bias from estimator, weight each complete path once and preserve paired coordinates.
- Use a fresh output path. Report the version, command, outputs and diagnostic limits. Numerical convergence alone cannot establish equilibrium.
