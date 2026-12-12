"""Compatibility checks for explicit analysis parameters and legacy adapters."""

import json

import numpy as np
import pytest

from molsimflow.postprocess import (
    constant_force_stage_a as stage_a,
    constant_force_stage_c_synthesis as stage_c,
    dual_interface_ion as ion,
    dual_interface_ion3d as cloud,
    tpcl_force_step_analysis as force,
    tpcl_observable_qualification as detector,
)
from molsimflow.postprocess.resampling import average_ranks, spearman


def test_ion_cell_compatibility_and_override(monkeypatch):
    args = ["analyze-case", "--case-manifest", "cases.csv", "--output-root", "out"]
    legacy = (113.65520574, 75.6507936, 220.39056371)
    for module in (ion, cloud):
        parser = module.build_parser()
        assert tuple(parser.parse_args(args).box_lengths_A) == legacy
        values = parser.parse_args(args + ["--box-lengths-A", "10", "12", "14"])
        assert tuple(values.box_lengths_A) == (10, 12, 14)
    captured = []
    monkeypatch.setattr(ion, "read_case_manifest", lambda *a: type("Case", (), {"case_label": "a"}))
    monkeypatch.setattr(ion, "analyze_case", lambda *a: captured.append(a[-1]) or {})
    ion.main(args)
    ion.main(args + ["--box-lengths-A", "10", "12", "14"])
    assert captured[0] == ion.IonConfig()
    assert captured[1].box_lengths_A == (10, 12, 14)
    np.testing.assert_array_equal(
        ion.minimum_image(np.array([9, 11, 13]), captured[1].box_lengths_A), [-1, -1, -1]
    )


@pytest.mark.parametrize("bad", [(1, 2), (1, 2, 0), (1, 2, np.inf), (1, np.nan, 3)])
def test_invalid_ion_cell(bad):
    with pytest.raises(ValueError, match="Box"):
        ion.IonConfig(box_lengths_A=bad).validate()


def test_contact_selection_and_ties(tmp_path):
    r = np.array([1., 2., 3., 4., 4., 6.])
    np.testing.assert_array_equal(force.radial_contact_mask(r), r >= np.quantile(r, 0.8))
    np.testing.assert_array_equal(force.radial_contact_mask(r, 0.4), r >= 3)
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="quantile"):
        force.analyze_package(tmp_path, output, contact_quantile=np.nan)
    assert not output.exists()


def test_detector_cohort_routes_and_validation(monkeypatch, tmp_path):
    seen = []

    def read(path):
        seen.append(path.name)
        return []

    monkeypatch.setattr(detector, "_read_tsv", read)
    monkeypatch.setattr(detector, "build_detector_trace", lambda *a, **kw: [])
    monkeypatch.setattr(detector, "select_kinematic_events",
                        lambda trace: ([], [], {"event_threshold_A_per_ps": 1.0}))
    trials, envelope = detector.qualify_detector(tmp_path, case_ids=("sample",))
    assert seen == ["sample__f0_shared.tsv"]
    assert trials and envelope and all(row["case_id"] == "sample" for row in trials + envelope)
    with pytest.raises(ValueError):
        detector.qualify_detector(tmp_path, case_ids=("sample", "sample"))


def test_stage_c_report_setting_is_explicit(tmp_path):
    path = tmp_path / "contract.json"
    path.write_text(json.dumps({"schema_version": 1, "write_study_report": "false"}))
    with pytest.raises(ValueError, match="write_study_report"):
        stage_c.run_contract(path, tmp_path / "out")


def test_ranks_preserve_support_and_ties():
    x = np.array([1, 2, 2, 4, 5, np.nan])
    y = np.array([2, 2, 1, 4, 3, 6])
    np.testing.assert_array_equal(average_ranks(x[:5]), [1, 2.5, 2.5, 4, 5])
    assert stage_a._spearman(x, y) == (spearman(x, y), 5)
    assert np.isnan(stage_a._spearman(x[:3], y[:3])[0])
    assert np.isfinite(spearman(x[:3], y[:3]))
