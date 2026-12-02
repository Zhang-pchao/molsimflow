"""Summarize liquid-cell admission thresholds without changing hypotheses."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from collections.abc import Mapping, Sequence

from molsimflow.postprocess.constant_force_oxygen import write_output_hashes, write_tsv
from molsimflow.postprocess.nanobubble_ion_mediation_review import read_tsv, weighted_mean


def _summarize_sources(
    sources: Mapping[str, Mapping[int, Path]],
    output: Path,
    *,
    expected_frames: int | None = None,
    regions: Sequence[str] = ("front", "rear", "far_wall"),
    reference_region: str = "far_wall",
    legacy_schema: bool = False,
) -> dict:
    """Compare explicit case/threshold sources without choosing a study cohort.

    Each source uses the existing ion-observer tables and accepted summary.
    expected_frames is an optional caller admission gate, not an inferred clock.
    The density and exposure-weighted turnover definitions are unchanged.
    """
    if output.exists():
        raise FileExistsError(output)
    if not sources or any(not isinstance(name, str) or not name or not runs
                          for name, runs in sources.items()):
        raise ValueError("provide named cases with at least one threshold source")
    if (expected_frames is not None and
        (isinstance(expected_frames, bool) or not isinstance(expected_frames, int)
         or expected_frames < 1)):
        raise ValueError("expected_frames must be a positive integer")
    regions = tuple(regions)
    if (not regions or any(not isinstance(x, str) or not x for x in regions)
            or len(set(regions)) != len(regions) or reference_region not in regions):
        raise ValueError("regions must be unique and contain the reference region")
    rows = []
    for branch, runs in sources.items():
        if any(isinstance(t, bool) or not isinstance(t, int) or t < 1 for t in runs):
            raise ValueError("thresholds must be positive integers")
        for threshold, source in sorted(runs.items()):
            source = Path(source)
            status = json.loads((source / "summary.json").read_text())
            count = status.get("frames")
            if (status.get("status") != "PASS"
                    or isinstance(count, bool) or not isinstance(count, int) or count < 1
                    or (expected_frames is not None and count != expected_frames)
                    or status.get("liquid_cell_criterion") != threshold):
                raise ValueError(f"Unaccepted admission source: {source}")
            species_names = status["species"]
            if (not species_names or any(not isinstance(x, str) or not x for x in species_names)
                    or len(set(species_names)) != len(species_names)):
                raise ValueError("species must be nonempty and unique")
            frames = read_tsv(source / "ion_accessible_volume.tsv")
            intervals = read_tsv(source / "fixed_grid_renewal.tsv")
            for species in status["species"]:
                for region in regions:
                    sub = [r for r in frames if r["region"] == region and r["species"] == species]
                    ion_count = sum(int(r["ion_count"]) for r in sub)
                    volume = sum(float(r["accessible_volume_A3"]) for r in sub)
                    near = [r for r in intervals if r["region"] == region and r["species"] == species]
                    exposed, n_exposed = weighted_mean(
                        [r for r in near if r["ion_present_at_start"] == "1"],
                        "mean_oxygen_turnover", "stable_liquid_cells")
                    unexposed, n_unexposed = weighted_mean(
                        [r for r in near if r["ion_present_at_start"] == "0"],
                        "mean_oxygen_turnover", "stable_liquid_cells")
                    rows.append({
                        "branch": branch, "minimum_liquid_oxygen": threshold,
                        "region": region, "species": species,
                        "ion_count": ion_count, "accessible_volume_A3": volume,
                        "ion_density_A3_inv": ion_count / volume if volume else math.nan,
                        "exposed_cell_intervals": n_exposed,
                        "unexposed_cell_intervals": n_unexposed,
                        "turnover_exposed_minus_unexposed": exposed - unexposed,
                    })
    by_key = {(r["branch"], r["minimum_liquid_oxygen"], r["species"], r["region"]): r for r in rows}
    for row in rows:
        far = by_key[(row["branch"], row["minimum_liquid_oxygen"], row["species"], reference_region)]
        row["ion_density_over_far_wall" if legacy_schema else "ion_density_over_reference"] = (
            row["ion_density_A3_inv"] / far["ion_density_A3_inv"]
            if far["ion_density_A3_inv"] > 0 else math.nan
        )
    output.mkdir(parents=True)
    write_tsv(output / "LIQUID-ADMISSION-SENSITIVITY.tsv", rows, tuple(rows[0]))
    summary = {"status": "PASS", "branches": len(sources),
               "thresholds": sorted({t for runs in sources.values() for t in runs}),
               "regions": list(regions), "rows": len(rows),
               "sensitivity_not_independent_replication": True}
    if not legacy_schema:
        summary["reference_region"] = reference_region
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    write_output_hashes(output)
    return summary


def summarize_sources(
    sources: Mapping[str, Mapping[int, Path]],
    output: Path,
    *,
    expected_frames: int | None = None,
    regions: Sequence[str] = ("front", "rear", "far_wall"),
    reference_region: str = "far_wall",
) -> dict:
    """Compare explicit cases and thresholds using the ion-observer table schema.

    Use ion_density_over_reference for ratios to the selected reference region.
    No case cohort, frame count or threshold set is inferred from directory names.
    """
    return _summarize_sources(sources, Path(output), expected_frames=expected_frames,
                              regions=regions, reference_region=reference_region)


def summarize(baseline: Path, sensitivity: Path, output: Path) -> dict:
    """Compatibility adapter for the original two-condition admission study.

    New consumers should call summarize_sources with explicit source identities.
    """
    sources = {
        branch: {threshold: (baseline / branch if threshold == 2 else
                            sensitivity / f"{branch}__min{threshold}")
                 for threshold in (1, 2, 3)}
        for branch in ("hcl_63pairs__waterO_f8e-6_y", "naoh_ph13p4__waterO_f8e-6_y")
    }
    return _summarize_sources(sources, output, expected_frames=381, legacy_schema=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--sensitivity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.baseline, args.sensitivity, args.output), sort_keys=True))
