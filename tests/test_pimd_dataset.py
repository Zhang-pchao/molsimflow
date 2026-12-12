"""Complete-ring mapping, native LMDB and real pt_expt weighted-loss tests."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest


from molsimflow.cli import build_parser, main
from molsimflow.postprocess.pimd.dataset import (
    FORCE_LOSS,
    load_admitted_rings,
    map_dataset,
    map_ring,
    normalized_weights,
    sha256,
    validate_dataset,
)
from molsimflow.postprocess.pimd.sampling import coverage_sample


def require_writer():
    pytest.importorskip("nnpgen.dataset.lmdb")
    pytest.importorskip("msgpack")
    pytest.importorskip("lmdb")


class TestPimdMap(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        # Six blocks, chronological train/validation/test with explicit gaps.
        rng = np.random.default_rng(7)
        positions = rng.normal(scale=0.02, size=(12, 4, 2, 3))
        positions[:, :, 1, 0] += 1
        forces = -positions.copy()
        forces -= forces.mean(axis=2, keepdims=True)
        self.arrays = {
            "positions": positions,
            "forces": forces,
            "cells": np.tile(np.eye(3) * 10, (12, 1, 1)),
            "types": np.array([0, 1]),
            "masses": np.array([1.0, 2.0]),
            "ids": np.array([1, 2]),
            "steps": np.array([0, 10, 20, 30, 60, 70, 80, 90, 120, 130, 140, 150]),
            "selection_probability": np.ones(12),
            "bias_energy": np.linspace(-0.02, 0.03, 12),
            "split": np.repeat(["train", "validation", "test"], 4),
            "block_id": np.repeat(np.arange(6), 2),
        }
        self.manifest = {
            "schema": "deepmd-pimd-rings",
            "archive": {"path": "rings.npz"},
            "type_map": ["H", "O"],
            "sampling": {
                "teacher_sha256": "a" * 64,
                "beads": 4,
                "temperature_K": 300.0,
                "units": "eV-A",
                "translation_invariant": True,
                "com_constraint": "centroid-momentum",
            },
            "labels": {"kind": "cartesian-bo", "teacher_sha256": "a" * 64},
            "bias": {
                "mode": "fixed",
                "energy_convention": "physical-ring-total",
                "includes_all_removed_biases": True,
                "field_sha256": "b" * 64,
            },
            "selection": {
                "beads": "all",
                "admission_receipt": "analytic fixture",
                "split_gap_steps": 30,
            },
        }
        self.save()

    def tearDown(self):
        self.temporary.cleanup()

    def save(self):
        np.savez(self.root / "rings.npz", **self.arrays)
        self.manifest["archive"]["sha256"] = sha256(self.root / "rings.npz")
        (self.root / "rings.json").write_text(json.dumps(self.manifest))

    def make_mixture(self):
        original = copy.deepcopy(self.arrays)
        for key in (
            "positions",
            "forces",
            "cells",
            "steps",
            "bias_energy",
            "selection_probability",
            "split",
            "block_id",
        ):
            self.arrays[key] = np.concatenate([original[key], original[key]])
        self.arrays["source_id"] = np.repeat(np.arange(2), 12)
        self.arrays["pool_index"] = np.arange(24)
        # Different source normalizations must survive into the same split.
        self.target_logw = np.log(np.arange(1, 25, dtype=float))
        np.savez(
            self.root / "pool.npz",
            steps=self.arrays["steps"],
            source_id=self.arrays["source_id"],
            split=self.arrays["split"],
            log_weights=self.target_logw,
        )
        fields = [{"source_id": 0, "sha256": "b" * 64}, {"source_id": 1, "sha256": "c" * 64}]
        self.receipt = {
            "schema": "pimd-fixed-mixture",
            "status": "ADMITTED",
            "method": "unbinned-wham",
            "converged": True,
            "connected_overlap": True,
            "sampling": self.manifest["sampling"],
            "fields": fields,
            "sample_counts": [12, 12],
            "energy_convention": "physical-ring-total",
            "includes_all_removed_biases": True,
            "selection_correction_included": False,
            "weights_archive": {"path": "pool.npz", "sha256": sha256(self.root / "pool.npz")},
        }
        self.manifest["bias"].update(mode="fixed-mixture", fields=fields)
        self.seal_mixture()

    def seal_mixture(self):
        receipt_path = self.root / "normalization.json"
        receipt_path.write_text(json.dumps(self.receipt))
        self.manifest["bias"]["normalization"] = {
            "path": receipt_path.name,
            "sha256": sha256(receipt_path),
        }
        self.save()

    def test_mixture_preserves_cross_field_weights_and_source_identity(self):
        require_writer()
        self.make_mixture()
        self.arrays["selection_probability"][0] = 0.5
        self.save()
        report = map_dataset(self.root / "rings.json", self.root / "mixture")
        records = report["splits"]["train"]["records"][::4]
        ids = np.flatnonzero(self.arrays["split"] == "train")
        expected = np.exp(self.target_logw[ids]) / self.arrays["selection_probability"][ids]
        np.testing.assert_allclose([row["weight"] for row in records], expected / expected.mean())
        self.assertEqual([row["source_id"] for row in records], [0] * 4 + [1] * 4)
        # Duplicate physical steps across different trajectories are legitimate.
        self.assertEqual(records[0]["step"], records[4]["step"])

    def test_mixture_requires_physical_and_numerical_admission(self):
        self.make_mixture()
        for key, bad in [
            ("status", "NOT_ADMITTED"),
            ("converged", False),
            ("connected_overlap", False),
            ("selection_correction_included", True),
        ]:
            good = self.receipt[key]
            self.receipt[key] = bad
            self.seal_mixture()
            with self.assertRaises(ValueError):
                load_admitted_rings(self.root / "rings.json")
            self.receipt[key] = good
        self.seal_mixture()
        (self.root / "normalization.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_admitted_rings(self.root / "rings.json")

    def test_mixture_rejects_pool_mismatch_and_duplicate_rings(self):
        self.make_mixture()
        self.arrays["pool_index"][1] = 0
        self.save()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_admitted_rings(self.root / "rings.json")
        self.arrays["pool_index"][1] = 1
        self.arrays["source_id"][0] = 1
        self.save()
        with self.assertRaisesRegex(ValueError, "source_id differs"):
            load_admitted_rings(self.root / "rings.json")

    def test_mixture_rejects_cross_split_leakage_and_changed_proportions(self):
        self.make_mixture()
        self.arrays["split"][0] = "test"
        self.save()
        with self.assertRaisesRegex(ValueError, "split differs"):
            load_admitted_rings(self.root / "rings.json")
        self.arrays["split"][0] = "train"
        pool = {
            "steps": self.arrays["steps"],
            "source_id": self.arrays["source_id"],
            "split": self.arrays["split"].copy(),
            "log_weights": self.target_logw,
        }
        pool["split"][0] = "test"
        np.savez(self.root / "pool.npz", **pool)
        self.receipt["weights_archive"]["sha256"] = sha256(self.root / "pool.npz")
        self.seal_mixture()
        with self.assertRaisesRegex(ValueError, "mixture proportions"):
            load_admitted_rings(self.root / "rings.json")

    def test_complete_mapping_and_native_loss_gradient(self):
        require_writer()
        torch = pytest.importorskip("torch")
        pytest.importorskip("deepmd")
        from deepmd.pt_expt.loss.ener import EnergyLoss
        from deepmd.pt_expt.utils.lmdb_dataset import LmdbDataSystem

        report = map_dataset(self.root / "rings.json", self.root / "mapped")
        self.assertEqual(report["splits"]["train"]["frames"], 16)
        data = LmdbDataSystem(
            str(self.root / "mapped/train.lmdb"),
            ["O", "H"],
            batch_size=4,
            seed=9,
            num_workers=0,
        )
        parameters = dict(FORCE_LOSS)
        parameters.pop("type")
        loss = EnergyLoss(starter_learning_rate=1.0, **parameters)
        data.add_data_requirements(loss.label_requirement)
        batch = data.get_batch()
        self.assertEqual(float(batch["find_force"]), 1.0)
        self.assertEqual(float(batch["find_atom_pref"]), 1.0)
        self.assertNotIn("energy", batch)
        target = torch.tensor(batch["force"], dtype=torch.float64).reshape(4, 2, 3)
        weight = torch.tensor(batch["atom_pref"], dtype=torch.float64).reshape_as(target)
        parameter = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
        prediction = target + parameter * torch.ones_like(target)
        model = {
            "energy": torch.zeros((4, 1), dtype=torch.float64),
            "force": prediction,
        }
        labels = {
            "force": target,
            "atom_pref": weight,
            "find_force": 1.0,
            "find_atom_pref": 1.0,
        }
        actual, _ = loss.call(1.0, 2, model, labels)
        actual.backward()
        expected = float(torch.mean(weight)) * 0.3**2
        self.assertAlmostEqual(float(actual.detach()), expected, places=12)
        self.assertAlmostEqual(
            float(parameter.grad), 2 * 0.3 * float(torch.mean(weight)), places=12
        )
        self.assertTrue(np.array_equal(np.sort(batch["atype"][0]), [0, 1]))
        data._reader.close()

    def test_centroid_label_and_p1(self):
        for p in (1, 4):
            x = self.arrays["positions"][0, :p]
            f = self.arrays["forces"][0, :p]
            sb, a = map_ring(x, f, np.eye(3) * 10, np.array([1.0, 2.0]))
            ct, b = map_ring(x, f, np.eye(3) * 10, np.array([1.0, 2.0]), "centroid")
            np.testing.assert_allclose(a, b)
            np.testing.assert_allclose(sb.mean(axis=0), ct[0], atol=1e-15)
            np.testing.assert_allclose(np.einsum("bni,n->bi", sb, [1.0, 2.0]), 0, atol=1e-14)


    def test_centroid_count(self):
        require_writer()
        report = map_dataset(self.root / "rings.json", self.root / "centroid", "centroid")
        self.assertEqual(report["splits"]["train"]["frames"], 4)

    def test_periodic_and_global_translation_invariance(self):
        x, f = self.arrays["positions"][0], self.arrays["forces"][0]
        base, _ = map_ring(x, f, np.eye(3) * 10, np.array([1.0, 2.0]))
        wrapped = np.mod(x + np.array([8.0, 9.0, 3.0]), 10)
        result, _ = map_ring(wrapped, f, np.eye(3) * 10, np.array([1.0, 2.0]))
        # Different images of different atoms are equivalent in periodic MD.
        np.testing.assert_allclose(
            (result - base) / 10 - np.rint((result - base) / 10), 0, atol=1e-14
        )

    def test_bias_normalization_is_linear_and_gauge_invariant(self):
        logw = np.array([0.0, np.log(2), np.log(3)])
        a, ess = normalized_weights(logw)
        b, _ = normalized_weights(logw + 800)
        np.testing.assert_allclose(a, [0.5, 1.0, 1.5])
        np.testing.assert_allclose(a, b)
        self.assertAlmostEqual(ess, 36 / 14)

    def test_reject_bad_provenance_and_fields(self):
        for section, key, value in [
            ("sampling", "beads", 5),
            ("sampling", "units", "kJ/mol"),
            ("sampling", "com_constraint", "all-bead-fixed"),
            ("labels", "teacher_sha256", "c" * 64),
            ("labels", "kind", "total-force"),
            ("bias", "mode", "adaptive"),
            ("bias", "mode", "multistate"),
            ("bias", "energy_convention", "raw-replicated"),
            ("bias", "includes_all_removed_biases", False),
            ("selection", "beads", "random-nonuniform"),
        ]:
            with self.subTest(section=section, key=key, value=value):
                changed = copy.deepcopy(self.manifest)
                changed[section][key] = value
                (self.root / "bad.json").write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    load_admitted_rings(self.root / "bad.json")

    def test_reject_leakage_and_missing_weights(self):
        original = self.arrays["block_id"].copy()
        self.arrays["block_id"][:] = 0
        self.save()
        with self.assertRaisesRegex(ValueError, "crosses"):
            load_admitted_rings(self.root / "rings.json")
        self.arrays["block_id"] = original
        self.arrays.pop("bias_energy")
        self.save()
        with self.assertRaisesRegex(ValueError, "Missing"):
            load_admitted_rings(self.root / "rings.json")

    def test_reject_partial_ring_nan_winding(self):
        self.arrays["forces"][0, 0, 0, 0] = np.nan
        self.save()
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            load_admitted_rings(self.root / "rings.json")
        x = np.array([[[0.0, 0.0, 0.0]], [[4.0, 0.0, 0.0]], [[8.0, 0.0, 0.0]]])
        with self.assertRaisesRegex(ValueError, "winding"):
            map_ring(x, np.zeros_like(x), np.eye(3) * 10, np.ones(1))

    def test_coverage_sample_and_inclusion_correction(self):
        cv = np.column_stack([np.linspace(-1.3, 1.3, 100), np.linspace(0, 8, 100)])
        indices, pi, receipt = coverage_sample(cv, 20, np.array([[-1.2, 1.2], [-0.3, 9]]))
        self.assertEqual(len(set(indices)), 20)
        self.assertGreater(receipt["outside_selected"], 0)
        self.assertTrue(np.all((pi > 0) & (pi <= 1)))
        # Every stratum's expected inverse-probability total equals its population.
        for item in receipt["strata"]:
            self.assertAlmostEqual(
                item["draws"] / item["inclusion_probability"], item["population"]
            )
        self.arrays["selection_probability"][0] = 0.5
        self.save()
        require_writer()
        report = map_dataset(self.root / "rings.json", self.root / "sampled")
        w = np.array([r["weight"] for r in report["splits"]["train"]["records"]])[::4]
        beta = 1 / (8.617333262145e-5 * 300)
        expected = (
            np.exp(beta * self.arrays["bias_energy"][:4]) / self.arrays["selection_probability"][:4]
        )
        np.testing.assert_allclose(w, expected / expected.mean())

    def test_cli_and_no_overwrite(self):
        require_writer()
        args = build_parser().parse_args(
            [
                "postprocess",
                "pimd-dataset",
                str(self.root / "rings.json"),
                "-o",
                str(self.root / "cli"),
            ]
        )
        self.assertEqual(args.mapping, "single-bead")
        main(
            [
                "postprocess",
                "pimd-dataset",
                str(self.root / "rings.json"),
                "-o",
                str(self.root / "cli"),
            ]
        )
        validate_dataset(self.root / "cli")
        with self.assertRaisesRegex(ValueError, "already exists"):
            map_dataset(self.root / "rings.json", self.root / "cli")

    def test_centroid_cli_uses_one_record_per_ring(self):
        require_writer()
        main(
            [
                "postprocess",
                "pimd-dataset",
                str(self.root / "rings.json"),
                "-o",
                str(self.root / "cli-centroid"),
                "--mapping",
                "centroid",
            ]
        )
        report = validate_dataset(self.root / "cli-centroid")
        self.assertEqual(report["mapping"], "centroid")
        self.assertEqual(report["splits"]["train"]["frames"], 4)

    def test_tampered_dataset_fails_before_training(self):
        require_writer()
        map_dataset(self.root / "rings.json", self.root / "mapped")
        path = self.root / "mapped/train.lmdb/data.mdb"
        with path.open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "hash"):
            validate_dataset(self.root / "mapped")


if __name__ == "__main__":
    unittest.main()

    def test_unsigned_steps_cannot_wrap(self):
        self.arrays["steps"] = self.arrays["steps"].astype(np.uint64)
        self.arrays["steps"][-1] = 0
        self.save()
        with pytest.raises(ValueError, match="unordered"):
            load_admitted_rings(self.root / "rings.json")

    def test_corrupt_loss_and_missing_split(self):
        require_writer()
        output = self.root / "mapped"
        report = map_dataset(self.root / "rings.json", output)
        (output / "loss.json").write_text("{}")
        with pytest.raises(ValueError, match="loss"):
            validate_dataset(output)
        (output / "loss.json").write_text(json.dumps(report["loss"]))
        del report["splits"]["test"]
        (output / "manifest.json").write_text(json.dumps(report))
        with pytest.raises(ValueError, match="split"):
            validate_dataset(output)

    def test_selection_correction_is_once_per_ring(self):
        self.arrays["selection_probability"][0] = 0.25
        self.save()
        _, arrays = load_admitted_rings(self.root / "rings.json")
        weights, ess = normalized_weights(
            arrays["target_log_weight"][:4] - np.log(arrays["selection_probability"][:4])
        )
        assert np.mean(weights) == pytest.approx(1)
        assert 1 <= ess <= 4
        assert weights[0] / weights[1] == pytest.approx(
            4 * np.exp(np.diff(arrays["target_log_weight"][:2])[0] * -1)
        )


def test_coverage_keeps_both_strata_at_extreme_allocation():
    idx, pi, _ = coverage_sample(np.arange(5)[:, None], 2, np.array([[0, 2]]),
                                 outside_fraction=0.99)
    assert 1 in idx
    np.testing.assert_allclose(sorted(pi), [0.25, 1])
