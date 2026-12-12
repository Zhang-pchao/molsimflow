"""Admitted complete-ring force matching to native DeePMD LMDB.

This module performs no PIMD dynamics or electronic force evaluation. Its
manifest seals a full-ring archive with separately verified Cartesian BO
forces, physical bias energies and time-group splits. Adaptive and unresolved
multi-field ensembles are rejected rather than assigned guessed weights.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from molsimflow.io.hashes import sha256_file as sha256
from molsimflow.postprocess.quantum_path import unwrap_compact_path

from .units import KB_EV_PER_K
from .weights import normalized_log_weights

KB_EV = KB_EV_PER_K
SPLITS = ("train", "validation", "test")
FORCE_LOSS = {
    "type": "ener",
    "loss_func": "mse",
    "f_use_norm": False,
    "use_default_pf": False,
    "start_pref_e": 0.0,
    "limit_pref_e": 0.0,
    "start_pref_f": 0.0,
    "limit_pref_f": 0.0,
    "start_pref_v": 0.0,
    "limit_pref_v": 0.0,
    "start_pref_pf": 1.0,
    "limit_pref_pf": 1.0,
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def lift_ring(positions: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Lift a zero-winding ring into one consistent periodic image.

    Only orthorhombic cells are admitted initially. Reject ambiguous half-cell
    links and winding paths. Molecular connectivity is not used: every atom
    retains its identity, including transferring protons.
    """
    _require(np.allclose(cell, np.diag(np.diag(cell))), "Only orthorhombic cells admitted")
    lengths = np.diag(cell)
    _require(np.all(lengths > 0), "Cell lengths must be positive")
    links = np.roll(positions, -1, axis=0) - positions
    fractional = links / lengths
    nearest = fractional - np.rint(fractional)
    _require(np.all(np.abs(nearest) < 0.5 - 1e-8), "Ambiguous half-cell ring link")
    _require(np.allclose(nearest.sum(axis=0), 0, atol=1e-8), "Nonzero ring winding")
    lifted = unwrap_compact_path(positions, lengths)
    return lifted


def map_ring(
    positions: np.ndarray,
    forces: np.ndarray,
    cell: np.ndarray,
    masses: np.ndarray,
    mapping: str = "single-bead",
) -> tuple[np.ndarray, np.ndarray]:
    """Return translation-gauged inputs and the full-ring mean BO force."""
    _require(mapping in ("single-bead", "centroid"), "Unknown coordinate mapping")
    positions, forces, cell, masses = map(np.asarray, (positions, forces, cell, masses))
    _require(positions.ndim == 3 and positions.shape[-1] == 3 and positions.size > 0
             and positions.shape == forces.shape and cell.shape == (3, 3)
             and masses.shape == (positions.shape[1],), "Incomplete ring or force labels")
    _require(all(np.isfinite(x).all() for x in (positions, forces, cell, masses))
             and np.all(masses > 0), "Invalid ring values")
    lifted = lift_ring(positions, cell)
    coordinates = lifted if mapping == "single-bead" else lifted.mean(axis=0, keepdims=True)
    center = np.einsum("bni,n->bi", coordinates, masses) / masses.sum()
    coordinates = coordinates - center[:, None, :]
    return coordinates, forces.mean(axis=0)


def normalized_weights(log_weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Normalize once for an entire split, never separately per minibatch."""
    weights = np.exp(normalized_log_weights(log_weights))
    _require(np.all(weights > 0), "Importance weight underflow; insufficient overlap")
    weights /= weights.mean()
    # atom_pref is loaded in the backend force precision; do not silently lose it.
    _require(np.all(weights.astype(np.float32) > 0), "Weights underflow float32")
    ess = float(weights.sum() ** 2 / np.square(weights).sum())
    return weights, ess


def _mixture_weights(path: Path, manifest: dict, arrays: dict) -> np.ndarray:
    """Read hash-sealed full-pool weights, validating selected source identities.

    Numerical normalization and physical ensemble admission are independent.
    The consuming analysis owns equilibration, overlap and uncertainty gates;
    a converged solver alone cannot issue an ADMITTED receipt.
    """
    bias = manifest["bias"]
    descriptor = bias["normalization"]
    receipt_path = path.parent / descriptor["path"]
    _require(sha256(receipt_path) == descriptor["sha256"], "Normalization receipt hash mismatch")
    receipt = json.loads(receipt_path.read_text())
    _require(receipt["schema"] == "pimd-fixed-mixture", "Unknown normalization schema")
    _require(receipt["status"] == "ADMITTED", "Mixture ensemble is not admitted")
    _require(
        receipt["method"] == "unbinned-wham"
        and receipt["converged"] is True
        and receipt["connected_overlap"] is True,
        "Mixture requires converged normalization and connected overlap",
    )
    for key in ("teacher_sha256", "temperature_K", "beads"):
        _require(receipt["sampling"][key] == manifest["sampling"][key], f"Mixture {key} mismatch")
    _require(receipt["fields"] == bias["fields"], "Mixture field identities mismatch")
    fields = receipt["fields"]
    _require(len(fields) >= 2, "A mixture requires at least two fields")
    _require(
        [field["source_id"] for field in fields] == list(range(len(fields)))
        and all(len(field["sha256"]) == 64 for field in fields),
        "Invalid ordered mixture field identities",
    )
    _require(
        receipt["energy_convention"] == "physical-ring-total"
        and receipt["includes_all_removed_biases"] is True
        and receipt["selection_correction_included"] is False,
        "Unadmitted mixture energy/selection convention",
    )
    archive = receipt_path.parent / receipt["weights_archive"]["path"]
    _require(
        sha256(archive) == receipt["weights_archive"]["sha256"],
        "Normalization pool hash mismatch",
    )
    with np.load(archive, allow_pickle=False) as stored:
        pool = {key: stored[key] for key in ("steps", "source_id", "log_weights", "split")}
    n = len(pool["steps"])
    _require(
        all(value.shape == (n,) for value in pool.values())
        and all(np.isfinite(pool[key]).all() for key in ("steps", "source_id", "log_weights")),
        "Invalid normalization pool",
    )
    _require(
        np.issubdtype(pool["source_id"].dtype, np.integer)
        and set(pool["source_id"]) == set(range(len(fields))),
        "Normalization pool source identities mismatch",
    )
    _require(
        [int(np.sum(pool["source_id"] == i)) for i in range(len(fields))]
        == receipt["sample_counts"],
        "Normalization sample counts mismatch",
    )
    _require(set(pool["split"]) == set(SPLITS), "Unknown or missing pool split")
    counts = np.asarray(receipt["sample_counts"], dtype=float)
    for split in SPLITS:
        split_counts = np.array(
            [
                np.sum((pool["source_id"] == i) & (pool["split"] == split))
                for i in range(len(fields))
            ]
        )
        fraction = split_counts / counts
        _require(
            np.all(fraction > 0) and np.allclose(fraction, fraction[0], rtol=1e-12, atol=0),
            "Dataset split changes mixture proportions; recompute split-specific normalization",
        )
    for i in range(len(fields)):
        source_steps = pool["steps"][pool["source_id"] == i]
        _require(
            np.all(source_steps[1:] > source_steps[:-1]),
            "Normalization pool has duplicate or unordered source steps",
        )
    index = arrays["pool_index"]
    _require(
        np.issubdtype(index.dtype, np.integer)
        and np.all((index >= 0) & (index < n))
        and len(np.unique(index)) == len(index),
        "Invalid or duplicate normalization pool indices",
    )
    for key in ("steps", "source_id", "split"):
        _require(
            np.array_equal(arrays[key], pool[key][index]),
            f"Selected {key} differs from normalization pool",
        )
    return pool["log_weights"][index]


def load_admitted_rings(
    manifest_path: str | Path,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Validate provenance, shapes, field identity and complete-ring splitting."""
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text())
    _require(manifest.get("schema") == "deepmd-pimd-rings", "Unknown ring manifest schema")
    archive = path.parent / manifest["archive"]["path"]
    _require(sha256(archive) == manifest["archive"]["sha256"], "Ring archive hash mismatch")
    sampling, labels, bias = (manifest[k] for k in ("sampling", "labels", "bias"))
    _require(sampling["units"] == "eV-A", "Expected eV and Angstrom units")
    _require(
        np.isfinite(sampling["temperature_K"]) and sampling["temperature_K"] > 0,
        "Temperature must be positive",
    )
    _require(
        sampling["translation_invariant"] is True,
        "External position dependence unsupported",
    )
    _require(
        sampling["com_constraint"] in ("none", "centroid-momentum"),
        "Unadmitted coordinate/COM constraint",
    )
    _require(labels["kind"] == "cartesian-bo", "Labels must exclude spring and bias forces")
    _require(
        labels["teacher_sha256"] == sampling["teacher_sha256"],
        "Teacher identity mismatch",
    )
    _require(len(labels["teacher_sha256"]) == 64, "Teacher SHA256 required")
    _require(
        bias["mode"] in ("unbiased", "fixed", "fixed-mixture"),
        "Adaptive/multiple fields require separate admission",
    )
    _require(
        bias["energy_convention"] == "physical-ring-total",
        "Unadmitted bias/P normalization",
    )
    _require(
        bias["includes_all_removed_biases"] is True,
        "Bias must include every removed wall",
    )
    if bias["mode"] != "fixed-mixture":
        _require(len(bias["field_sha256"]) == 64, "One immutable field identity required")
    _require(manifest["selection"]["beads"] == "all", "Nonuniform bead selection unsupported")
    _require(
        bool(manifest["selection"]["admission_receipt"]),
        "Sampling admission receipt required",
    )
    _require(
        len(set(manifest["type_map"])) == len(manifest["type_map"]),
        "Duplicate element types",
    )
    with np.load(archive, allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    required = {
        "positions",
        "forces",
        "cells",
        "types",
        "masses",
        "ids",
        "steps",
        "bias_energy",
        "selection_probability",
        "split",
        "block_id",
    }
    if bias["mode"] == "fixed-mixture":
        required.update(("source_id", "pool_index"))
    _require(required <= arrays.keys(), "Missing complete-ring arrays")
    r = arrays["positions"]
    _require(
        r.ndim == 4 and r.shape[-1] == 3,
        "Positions must have shape [frame,bead,atom,3]",
    )
    nf, beads, atoms, _ = r.shape
    _require(
        nf > 0 and beads == sampling["beads"] and beads > 0 and atoms > 0,
        "Incomplete or invalid bead count",
    )
    shapes = {
        "forces": r.shape,
        "cells": (nf, 3, 3),
        "types": (atoms,),
        "masses": (atoms,),
        "ids": (atoms,),
        "steps": (nf,),
        "bias_energy": (nf,),
        "selection_probability": (nf,),
        "split": (nf,),
        "block_id": (nf,),
    }
    if bias["mode"] == "fixed-mixture":
        shapes.update(source_id=(nf,), pool_index=(nf,))
    for key, shape in shapes.items():
        _require(arrays[key].shape == shape, f"Invalid {key} shape; expected {shape}")
    for key in ("ids", "steps", "block_id", "source_id", "pool_index"):
        if key in required:
            _require(np.issubdtype(arrays[key].dtype, np.integer), f"Invalid integer {key}")
    for key in required - {"split"}:
        _require(np.isfinite(arrays[key]).all(), f"Non-finite {key}")
    _require(
        np.array_equal(arrays["ids"], np.arange(1, atoms + 1)),
        "Atom IDs must be complete and ordered",
    )
    _require(np.issubdtype(arrays["types"].dtype, np.integer), "Types must be integers")
    _require(
        np.all((arrays["types"] >= 0) & (arrays["types"] < len(manifest["type_map"]))),
        "Invalid atom type",
    )
    _require(np.all(arrays["masses"] > 0), "Invalid nuclear masses")
    if bias["mode"] == "fixed-mixture":
        arrays["target_log_weight"] = _mixture_weights(path, manifest, arrays)
    else:
        arrays["source_id"] = np.zeros(nf, dtype=np.int64)
        beta = 1 / (KB_EV * sampling["temperature_K"])
        arrays["target_log_weight"] = beta * arrays["bias_energy"]
    _require(
        np.allclose(arrays["cells"], arrays["cells"][0]),
        "Variable-cell ensembles not admitted",
    )
    _require(
        set(arrays["split"]) == set(SPLITS),
        "Require nonempty train/validation/test groups",
    )
    gap = manifest["selection"]["split_gap_steps"]
    _require(gap > 0, "A positive time gap is required")
    for source in np.unique(arrays["source_id"]):
        selected = arrays["source_id"] == source
        steps = arrays["steps"][selected]
        splits = arrays["split"][selected]
        blocks = arrays["block_id"][selected]
        _require(np.all(steps[1:] > steps[:-1]), "Duplicate or unordered ring steps within source")
        for block in np.unique(blocks):
            _require(
                len(set(splits[blocks == block])) == 1,
                "A correlated block crosses dataset splits",
            )
        present = [name for name in SPLITS if name in splits]
        for left, right in zip(present, present[1:]):
            _require(
                int(steps[splits == right].min()) - int(steps[splits == left].max()) >= gap,
                "Splits are not chronological or lack the admitted gap",
            )
    # This tests the translational-invariance contract without changing labels.
    _require(
        np.all((arrays["selection_probability"] > 0) & (arrays["selection_probability"] <= 1)),
        "Invalid selection probability",
    )
    net_force = np.linalg.norm(arrays["forces"].sum(axis=2), axis=-1)
    _require(
        float(net_force.max()) <= 5e-3,
        "Nonzero total BO force; translation gauge invalid",
    )
    if bias["mode"] == "unbiased":
        _require(np.all(arrays["bias_energy"] == 0), "Unbiased source contains bias energy")
    for index in range(nf):
        lift_ring(r[index], arrays["cells"][index])
    return manifest, arrays


def _write_split(
    path: Path,
    manifest: dict,
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    weights: np.ndarray,
    mapping: str,
) -> list[dict]:
    try:
        from nnpgen.dataset.lmdb import write_force_lmdb
    except ImportError as exc:
        raise ImportError("Force-only export requires nnpgen 0.3.0+ with its lmdb extra") from exc

    beads = arrays["positions"].shape[1] if mapping == "single-bead" else 1
    records = []

    def frames() -> Iterator[dict[str, np.ndarray]]:
        for ring_index, weight in zip(indices, weights):
            coordinates, label = map_ring(
                arrays["positions"][ring_index],
                arrays["forces"][ring_index],
                arrays["cells"][ring_index],
                arrays["masses"],
                mapping,
            )
            for bead, coord in enumerate(coordinates):
                records.append(
                    {
                        "ring": int(ring_index),
                        "source_id": int(arrays["source_id"][ring_index]),
                        "step": int(arrays["steps"][ring_index]),
                        "bead": bead if mapping == "single-bead" else None,
                        "block": int(arrays["block_id"][ring_index]),
                        "weight": float(weight),
                    }
                )
                yield {
                    "atom_types": arrays["types"],
                    "cells": arrays["cells"][ring_index],
                    "coords": coord,
                    "forces": label,
                    "atom_pref": np.full((len(arrays["types"]), 1), weight),
                }

    write_force_lmdb(
        frames(), path, manifest["type_map"], len(indices) * beads, len(arrays["types"])
    )
    return records


def map_dataset(
    manifest_path: str | Path, output: str | Path, mapping: str = "single-bead"
) -> dict:
    """Atomically create native LMDB splits plus a traceable mapping manifest."""
    _require(mapping in ("single-bead", "centroid"), "Unknown mapping")
    manifest, arrays = load_admitted_rings(manifest_path)
    _require(not Path(output).is_symlink(), "Output must not be a symlink")
    output = Path(output).resolve()
    _require(not output.exists(), "Output already exists; refusing to overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    report = {
        "schema": "deepmd-pimd-mapped",
        "mapping": mapping,
        "source_manifest_sha256": sha256(Path(manifest_path)),
        "source": manifest,
        "coordinate_gauge": "per-sample mass COM",
        "force_label": "arithmetic mean of full-ring Cartesian BO forces",
        "loss": FORCE_LOSS,
        "splits": {},
    }
    try:
        for split in SPLITS:
            indices = np.flatnonzero(arrays["split"] == split)
            logw = arrays["target_log_weight"][indices] - np.log(
                arrays["selection_probability"][indices]
            )
            weights, ess = normalized_weights(logw)
            records = _write_split(
                temporary / f"{split}.lmdb", manifest, arrays, indices, weights, mapping
            )
            report["splits"][split] = {
                "rings": len(indices),
                "frames": len(records),
                "ring_weight_ess": ess,
                "ess_note": "Weight ESS only; temporal correlation is separate",
                "log_weight_range": [float(logw.min()), float(logw.max())],
                "records": records,
                "data_sha256": sha256(temporary / f"{split}.lmdb/data.mdb"),
            }
        (temporary / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        (temporary / "loss.json").write_text(json.dumps(FORCE_LOSS, indent=2) + "\n")
        validate_dataset(temporary)
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return report


def validate_dataset(path: str | Path) -> dict:
    """Check sealed mapped files through nnpgen's existing LMDB validator."""
    from nnpgen.dataset.lmdb import validate_lmdb

    path = Path(path)
    report = json.loads((path / "manifest.json").read_text())
    _require(report["schema"] == "deepmd-pimd-mapped", "Unknown mapped schema")
    _require(set(report["splits"]) == set(SPLITS), "Missing or unknown mapped split")
    _require(report["loss"] == json.loads((path / "loss.json").read_text()) == FORCE_LOSS,
             "Invalid force loss specification")
    for split, info in report["splits"].items():
        database = path / f"{split}.lmdb"
        _require(sha256(database / "data.mdb") == info["data_sha256"], "Mapped LMDB hash mismatch")
        result = validate_lmdb(database, full=True)
        _require(result["valid"], "; ".join(result["errors"]))
        _require(result["frames"] == info["frames"] == len(info["records"]), "Mapped frame count mismatch")
    return report
