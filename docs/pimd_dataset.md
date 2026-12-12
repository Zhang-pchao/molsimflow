# Complete-ring force-matching datasets

The command maps a sealed complete-ring archive to native DeePMD LMDB splits.
It uses the existing strict path reader and periodic path utilities, and delegates
LMDB serialization and validation to `nnpgen.dataset.lmdb`.
Install [nnpgen 0.3.0](https://github.com/Zhang-pchao/nnpgen/tree/v0.3.0) with its `lmdb` extra alongside molsimflow. No ML backend is
imported by the command; a DeePMD backend is needed only for training.

```bash
molsimflow postprocess pimd-dataset rings.json -o mapped
molsimflow postprocess pimd-dataset rings.json -o centroid --mapping centroid
```

Outputs are train.lmdb, validation.lmdb, test.lmdb, manifest.json and loss.json.
Existing output directories are refused. Publication is atomic after validation.

## Input contract

The JSON schema is `deepmd-pimd-rings`. A minimal contract is:
```json
{
  "schema": "deepmd-pimd-rings",
  "archive": {"path": "rings.npz", "sha256": "<archive SHA256>"},
  "type_map": ["H", "O"],
  "sampling": {
    "teacher_sha256": "<sampling export SHA256>", "beads": 16,
    "temperature_K": 300, "units": "eV-A",
    "translation_invariant": true, "com_constraint": "centroid-momentum"
  },
  "labels": {"kind": "cartesian-bo", "teacher_sha256": "<same export SHA256>"},
  "bias": {
    "mode": "fixed", "energy_convention": "physical-ring-total",
    "includes_all_removed_biases": true, "field_sha256": "<fixed field SHA256>"
  },
  "selection": {
    "beads": "all", "split_gap_steps": 20000,
    "admission_receipt": "external-audit.json"
  }
}
```
The admission receipt identifies an external scientific review; the converter
checks declared contracts and numerical consistency, not equilibration or the
truth of the external receipt. Keep source hashes and review conclusions with
the archive. A successful conversion does not qualify data for scientific use.

NPZ arrays:
| Array | Shape / meaning |
|---|---|
| positions, forces | (rings, P, N, 3), Angstrom and raw Cartesian BO eV/Angstrom |
| cells | (rings, 3, 3), fixed orthorhombic periodic cell |
| types, masses, ids | (N,), zero-based element index, nuclear mass, ordered IDs 1..N |
| steps, block_id | (rings,), chronological physical step and correlated block |
| split | (rings,), train / validation / test |
| bias_energy | (rings,), complete physical removed bias including walls, eV |
| selection_probability | (rings,), known positive inclusion probability |

Use `iter_pimd_path_frames` from `postprocess.pimd_path_io` for raw dumps.
Exhaust the iterator so unread tails are validated. Record explicit bead order,
atom identity and file hashes. Preserve all original beads, including when CVs
were evaluated on contracted coordinates. Relabel with the exact sampling
teacher; relabeling alone cannot change the sampled equilibrium ensemble.

## Mapping and weights

These are training loss coefficients. Do not feed them into a free-energy
estimator. FES uses one normalized probability weight per complete path.
Here a ring has one importance ratio and one inclusion correction, shared by
all P records in single-bead mode. Repeating a record does not add a new path.


The default takes all atoms of each bead slice. Centroid takes the consistently
unwrapped bead mean. Both use the full-ring arithmetic mean Cartesian BO force.
Spring, bias and normal-mode forces are not labels. Each output is translated
to its mass COM; only translation-invariant systems with no coordinate-fixing
constraint are admitted. Half-cell ambiguity, winding paths and tilted/variable
cells fail. Centroid momentum removal is permitted, external potentials are not.

For a single fixed field, log weight = B/(kBT) - log(selection probability).
An unbiased source requires zero bias. Adaptive and unresolved multiple-field
sources fail. Normalize once to mean one over each split. Never subtract
OPES rct, normalize by minibatch, or combine weighted resampling and weighted
loss without correcting the sampling probability.

`postprocess.pimd.sampling.coverage_sample` chooses FPS region centers and
draws uniformly without replacement within each stratum. Its receipt gives
inclusion probability draws/population. The priority CV box is not a hard
support cutoff: outside candidates receive a nonzero sampling allocation.
Call it separately after assigning chronological splits. All beads of a ring
and all members of a time block stay together. Ring-weight ESS excludes time
correlation; P beads are not P independent samples.

## Training boundary

The LMDB stores force-only records and positive linear atom_pref weights.
loss.json selects force-only MSE with ordinary unweighted force and
energy/virial terms disabled. Uniform fixed-N/P sampling is assumed.
No physical energy label is synthesized. Check the backend's missing-label
flags before training. Type-map reordering remains the native reader's job.

Analytic harmonic tests validate mean-force identities at P=1,2,4,16.
Loader/loss tests are optional when DeePMD is unavailable; an actual backend
receipt is required for an integration claim. None of these checks establish
four-state coverage, quantum FES convergence, DPA4C representability, or a
valid ensemble mixture.

## Multiple fixed fields

Use `bias.mode = "fixed-mixture"` only after the consuming analysis issues an
ADMITTED `pimd-fixed-mixture` normalization receipt. The receipt is hash-sealed
and identifies every field, teacher, temperature, bead count, full-pool sample
count, solver convergence and connected overlap. Physical equilibration and
uncertainty remain independent requirements; solver convergence is insufficient.

The receipt's `weights_archive` contains `steps`, integer `source_id`,
`split` and `log_weights` from the full pool before coverage selection.
The selected ring archive adds `source_id` and `pool_index`. Every selected
identity and split must match the pool. Physical steps may repeat across
sources; within each source they are strictly increasing. A correlated
(source_id, block_id) group never crosses splits.

Each split must retain the pool's source proportions before selection.
Otherwise recompute normalization for that proposal; using global mixture
weights for a changed mixture is rejected. The mapper applies inverse
selection probability exactly once, then a common normalization per split.
It never independently normalizes each trajectory and concatenates them.

The shared normalization pool is part of data preparation, so these LMDB
validation/test splits are not a blind independent FES reference. Maintain a
separate reference/holdout for scientific model assessment.

## OPES STATE convention

STATE files do not identify their Gaussian cutoff convention. Pin
`kernel_shape="force-shifted"` when reproducing a runtime with force-shifted
OPES kernels, and validate against native bias values. The evaluator retains
`"value-shifted"` as its historical default for compatibility.
