"""Synthetic contracts for explicit ion-observer cohort adapters."""
import csv
import json

import matplotlib.pyplot as plt
import pytest

from molsimflow.postprocess import nanobubble_ion_admission_sensitivity as admission
from molsimflow.postprocess.nanobubble_ion_mediation_plot import MediationPlotConfig, render


def _table(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _source(path, threshold, *, frames=7, regions=("edge", "bulk")):
    path.mkdir(parents=True)
    (path / "summary.json").write_text(json.dumps({
        "status": "PASS", "frames": frames, "liquid_cell_criterion": threshold,
        "species": ["X"],
    }))
    _table(path / "ion_accessible_volume.tsv", [
        {"species": "X", "region": region, "ion_count": n + 1,
         "accessible_volume_A3": 10} for n, region in enumerate(regions)
    ])
    _table(path / "fixed_grid_renewal.tsv", [
        {"species": "X", "region": region, "ion_present_at_start": present,
         "mean_oxygen_turnover": value, "stable_liquid_cells": weight}
        for region in regions
        for present, value, weight in ((1, 0.8, 3), (1, 0.4, 1), (0, 0.2, 2))
    ])
    return path


def test_explicit_sources_keep_cohort_thresholds_and_reference(tmp_path):
    sources = {
        "arbitrary-A": {4: _source(tmp_path / "a4", 4), 7: _source(tmp_path / "a7", 7)},
        "arbitrary-B": {7: _source(tmp_path / "b7", 7)},
    }
    out = tmp_path / "summary"
    summary = admission.summarize_sources(
        sources, out, expected_frames=7, regions=("edge", "bulk"), reference_region="bulk")
    assert summary["branches"] == 2
    assert summary["thresholds"] == [4, 7]
    assert summary["rows"] == 6
    assert summary["reference_region"] == "bulk"
    rows = admission.read_tsv(out / "LIQUID-ADMISSION-SENSITIVITY.tsv")
    assert {r["branch"] for r in rows} == set(sources)
    for row in rows:
        assert float(row["turnover_exposed_minus_unexposed"]) == pytest.approx(0.5)
        assert int(row["exposed_cell_intervals"]) == 4
        assert float(row["ion_density_over_reference"]) == pytest.approx(
            0.5 if row["region"] == "edge" else 1)
        assert "ion_density_over_far_wall" not in row
    with pytest.raises(FileExistsError):
        admission.summarize_sources(sources, out)


@pytest.mark.parametrize("field,value", [
    ("frames", 8), ("frames", True), ("status", "FAIL"),
    ("liquid_cell_criterion", 3), ("species", []), ("species", ["X", "X"]),
])
def test_rejects_unaccepted_source_before_publication(tmp_path, field, value):
    source = _source(tmp_path / "source", 4)
    status = json.loads((source / "summary.json").read_text())
    status[field] = value
    (source / "summary.json").write_text(json.dumps(status))
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        admission.summarize_sources(
            {"case": {4: source}}, out, expected_frames=7,
            regions=("edge", "bulk"), reference_region="bulk")
    assert not out.exists()


@pytest.mark.parametrize("options", [
    {"expected_frames": 0}, {"expected_frames": True},
    {"regions": ("edge", "edge")}, {"reference_region": "missing"},
])
def test_rejects_invalid_selection(tmp_path, options):
    with pytest.raises(ValueError):
        admission.summarize_sources({"case": {4: tmp_path}}, tmp_path / "out", **options)


def test_legacy_admission_adapter_keeps_schema_and_frame_gate(tmp_path):
    baseline, sensitivity = tmp_path / "base", tmp_path / "sensitivity"
    for case in ("hcl_63pairs__waterO_f8e-6_y", "naoh_ph13p4__waterO_f8e-6_y"):
        for threshold in (1, 2, 3):
            source = baseline / case if threshold == 2 else sensitivity / f"{case}__min{threshold}"
            _source(source, threshold, frames=381, regions=("front", "rear", "far_wall"))
    out = tmp_path / "out"
    summary = admission.summarize(baseline, sensitivity, out)
    assert summary == {
        "status": "PASS", "branches": 2, "thresholds": [1, 2, 3],
        "regions": ["front", "rear", "far_wall"], "rows": 18,
        "sensitivity_not_independent_replication": True,
    }
    rows = admission.read_tsv(out / "LIQUID-ADMISSION-SENSITIVITY.tsv")
    assert "ion_density_over_far_wall" in rows[0]
    assert "ion_density_over_reference" not in rows[0]


def _review(path, cases, pairs, regions):
    path.mkdir()
    _table(path / "LOCAL-FLOW-AND-TOPOLOGY.tsv", [
        {"label": case, "bubble_velocity_mps": n + 1,
         "front_water_velocity_mps": n + 2, "rear_water_velocity_mps": n + 3}
        for n, case in enumerate(cases)
    ])
    _table(path / "FIXED-GRID-ION-WATER.tsv", [
        {"label": case, "species": species, "region": region,
         "ion_density_A3_inv": n + 1, "exposed_minus_unexposed_turnover": 0.25}
        for case, species in pairs for n, region in enumerate(regions)
    ])
    return path


def test_plot_explicit_selection_without_original_cohort(tmp_path, monkeypatch):
    config = MediationPlotConfig(
        case_order=("case-A", "case-B", "case-C"),
        ion_pairs=(("case-A", "X"), ("case-C", "Y")),
        regions=("left", "right"), reference_region="bulk", title="Synthetic inputs")
    review = _review(tmp_path / "review", config.case_order, config.ion_pairs,
                     ("left", "right", "bulk"))
    observed = {}
    from matplotlib.figure import Figure
    original = Figure.savefig

    def save(fig, path, **kwargs):
        observed["bars"] = [len(ax.patches) for ax in fig.axes]
        observed["ratios"] = [p.get_height() for p in fig.axes[1].patches]
        observed["ylabel"] = fig.axes[1].get_ylabel()
        observed["labels"] = [t.get_text() for t in fig.axes[0].get_xticklabels()]
        return original(fig, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    out = tmp_path / "result.png"
    figures_before = plt.get_fignums()
    render(review, out, config=config)
    assert observed["bars"] == [9, 4, 4]
    assert observed["ratios"] == pytest.approx([1 / 3, 1 / 3, 2 / 3, 2 / 3])
    assert observed["labels"] == list(config.case_order)
    assert observed["ylabel"] == "Ion density / bulk density"
    assert out.read_bytes().startswith(b"\x89PNG")
    assert plt.get_fignums() == figures_before


def test_missing_plot_identity_does_not_publish_or_leak_figure(tmp_path):
    config = MediationPlotConfig(case_order=("absent",), ion_pairs=(("case-A", "X"),))
    review = _review(tmp_path / "review", ("case-A",), config.ion_pairs,
                     ("front", "rear", "far_wall"))
    figures_before = plt.get_fignums()
    with pytest.raises(ValueError, match="missing"):
        render(review, tmp_path / "result.png", config=config)
    assert not (tmp_path / "result.png").exists()
    assert plt.get_fignums() == figures_before
