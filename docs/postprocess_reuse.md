# Reusing project postprocessing in the package

Start with [the module catalog](module_catalog.md), the owning architecture
notes and existing tests. Compare units, atom/frame identity, boundary flags,
sample weights, time selection and output schemas before selecting an owner.

A project script can combine several reusable operations. Extract the smallest
coherent operation with explicit inputs and a documented scientific contract.
Keep campaign selection, scheduler control, site paths, input/model identities,
material labels and scientific interpretation in the consuming project.

## Intake record

Keep the following record with the consuming project or private engineering
work. Link a public issue only when its content is suitable for disclosure.

| Item | Evidence to record |
| --- | --- |
| Source | Host, exact script and input identities, checksum, active writer |
| Existing owner | Matching library APIs and the semantic difference to address |
| Public API | Parameters, shapes, units, time/boundary conventions, errors and outputs |
| Compatibility | Existing callers and their defaults, schemas and rendering hooks |
| Qualification | Small synthetic regression and frozen project-input replay |
| Migration | Thin project caller, exact package commit, import origin and rollback |

Prioritize repeated numerical kernels, parsers and identity/alignment checks.
Separate numerical outputs from rendering. Extend an existing owner when its
contract fits. Promote code into a shared layer after independent domains
actually reuse it. Preserve different strictness and scientific conventions
through explicit adapters.

## Example ownership

LAMMPS scalar table parsing lives in `io.lammps_table`. The umbrella adapter in
`postprocess.umbrella_wham.load_window` adds harmonic-bias, time-selection,
clock/energy-conversion and sample-count checks. The existing constant-force
reader delegates to the same raw parser. The numerical WHAM solver accepts
arrays and remains usable with other explicitly prepared fixed-bias inputs.

A consuming umbrella campaign supplies completed windows, actual centers and
spring constants, atom/Hamiltonian identity and restart lineage. Its adapter can
write a portable manifest and invoke the existing module command. The public
manifest needs the physical inputs required for the selected analysis.

## Integration and retirement

Use a short-lived feature branch from current `devel`. Qualify the intended diff
and merge it into `devel`. A qualified release advances `main`. Keep one writer
per shared feature and record an exact-commit handoff when changing hosts.

After project parity passes, reduce the private caller to configuration and
composition. Preserve accepted outputs and the previous runtime entrypoint.
Retire a branch after its history and working changes are accounted for. Remove
a worktree only after its source consumers and untracked/ignored contents have
been checked. A frozen path can stay detached at its recorded commit while its
completed branch name is retired.

Revisit the intake during future feature work and release reviews. Keep changing
candidate lists and project-specific evidence in engineering records so this
page stays short and reusable.

## Supplied observation units for mean bootstrap

`postprocess.resampling.bootstrap_mean(values, samples, rng)` resamples the
supplied units with equal weight and returns their mean and percentile interval.
Supply independent observations or already constructed block means according to
the analysis. Construct blocks and select missing values explicitly in the
consumer. Unequal-length block means receive equal weight, which differs from
resampling rows or weighting blocks by length. The legacy
`tpcl_renewal_rewiring.bootstrap_mean` import re-exports the same implementation
and retains Generator state progression and non-finite propagation.

## Sampled approach and patch fate

interfacial_contact_events.sampled_approach_visits brackets distance-defined
visits using explicit admission/departure cutoffs and a saved-interval
departure span. It keeps left/right censoring and resets across native gaps
and caller-supplied segment changes. Front-facing geometry and prior-contact
eligibility remain caller decisions.

sampled_patch_fate evaluates competing fixed-patch occupancy consolidation
and complete-empty return with distinct onset and confirmation indices.
The caller supplies all spans in native saved intervals, the occupancy
threshold and empty-sample limit. Baseline qualification includes entry.
Incomplete baseline support returns None. Incomplete follow-up is censored
unless an earlier outcome was confirmed. Return wins a confirmation tie.
Weights producing roundoff within 1e-12 of [0, 1] are clipped to that range.
These sampled events require explicit opportunity denominators and do not
establish continuous residence, microscopic flux, or independent repeats.

## Explicit cohorts and legacy study adapters

General algorithms should receive geometry, material identities, frame gates,
thresholds and labels explicitly. Physical constants and documented overridable
domain defaults are different from hidden study selections. Preserve existing
scientific defaults in compatibility adapters until a separately qualified
migration replaces them; do not reinterpret accepted output during cleanup.

For ion-observer sensitivity tables, use
nanobubble_ion_admission_sensitivity.summarize_sources(sources, output,
expected_frames=..., regions=..., reference_region=...).
sources maps each caller-chosen case name to threshold/source-directory pairs.
It requires accepted source summaries and the existing ion-observer TSV schema;
it does not choose cases from directory names or assume a fixed frame count.
The ratio column is ion_density_over_reference, and summary.json records
reference_region. The older summarize(baseline, sensitivity, output) and its
CLI retain their original study cohort, frame gate, columns and JSON keys.

nanobubble_ion_mediation_plot.render(review, output, config=MediationPlotConfig(...))
accepts explicit case_order, ion_pairs, labels, two ion regions, a reference
region and titles. The flow panel still reads the documented front/rear velocity
columns from LOCAL-FLOW-AND-TOPOLOGY.tsv; ion selections come from
FIXED-GRID-ION-WATER.tsv. Omitting config retains the original study plot.
These are Python APIs; the legacy command-line routes retain their defaults.

## Explicit analysis settings

- For a new cell, pass `--box-lengths-A LX LY LZ` to both dual-interface
  ion commands. Supply three positive finite orthorhombic lengths in angstrom.
  Omission keeps the historical study cell. No cell is inferred from an ion subset.
- The TPCL force-step analyzer accepts `--contact-quantile` in [0, 1].
  The default 0.80 includes ties and keeps the original contract. Overrides
  are recorded. The kinematic event selector remains separate.
- `tpcl_observable_qualification.qualify_detector` accepts an ordered
  `case_ids` sequence for the injected-signal experiment. The complete
  study report still requires its original paired cohort.
- Set `write_study_report` to JSON false in a Stage C contract to produce
  numerical tables without the historical mechanism narrative or figure.
  The existing input tables, geometric labels and support rules still apply.
- `nanobubble_edge_events` accepts a `case_colors` object keyed by case ID.
  Palette choices affect plots only. Preserve study choices in the caller.
- For [complete-ring training data](pimd_dataset.md), keep force labels,
  loss coefficients and train/validation/test splits outside the FES pipeline.

## Study-specific reporting

For new systems, use the numerical APIs in the
[interfacial guide](interfacial_architecture.md) and supply the case selection,
geometry and time support in the caller. The historical figure assemblers in
`dual_interface_ion_access`, `dual_interface_charge_field`, `charge_retention`
and `coupled_expulsion` expect specific case labels or geometric conventions.
Their figure directories can also determine shared manifest and report paths
two levels above the figures. Use a dedicated study directory. Keep the
per-case settings with any precomputed summaries, including the bootstrap
duration and radius selection.
