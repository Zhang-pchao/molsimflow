"""Plot descriptive ion-water diagnostics from explicit table selections."""

from __future__ import annotations

import argparse
from pathlib import Path
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from molsimflow.postprocess.nanobubble_ion_mediation_review import read_tsv


@dataclass(frozen=True)
class MediationPlotConfig:
    """Explicit case/species selection and labels for the existing table schema."""

    case_order: tuple[str, ...]
    ion_pairs: tuple[tuple[str, str], ...]
    case_labels: tuple[str, ...] | None = None
    ion_labels: tuple[str, ...] | None = None
    regions: tuple[str, str] = ("front", "rear")
    reference_region: str = "far_wall"
    title: str = "Descriptive ion-water diagnostics"
    flow_title: str = "A  Local flow"


def _legacy_config() -> MediationPlotConfig:
    """Retain the original publication adapter without imposing it on new data."""
    return MediationPlotConfig(
        case_order=("hcl_63pairs__waterO_f8e-6_x", "hcl_63pairs__waterO_f8e-6_y",
                    "naoh_ph13p4__waterO_f8e-6_x", "naoh_ph13p4__waterO_f8e-6_y"),
        case_labels=("HCl-X", "HCl-Y", "NaOH-X", "NaOH-Y"),
        ion_pairs=(("hcl_63pairs__waterO_f8e-6_y", "H3O_plus_candidate"),
                   ("hcl_63pairs__waterO_f8e-6_y", "Cl_minus"),
                   ("naoh_ph13p4__waterO_f8e-6_y", "OH_minus_candidate"),
                   ("naoh_ph13p4__waterO_f8e-6_y", "Na_plus")),
        ion_labels=("HCl / H$_3$O$^+$", "HCl / Cl$^-$", "NaOH / OH$^-$", "NaOH / Na$^+$"),
        title="CH$_3$ nanobubble: 0.2–4 ns, 10 ps observers; single trajectory per condition",
        flow_title="A  Local flow is heterogeneous",
    )


def render(review: Path, output: Path, *, config: MediationPlotConfig | None = None) -> None:
    """Render explicit selections; omit config only for the legacy study profile."""
    if output.exists():
        raise FileExistsError(output)
    flow = read_tsv(review / "LOCAL-FLOW-AND-TOPOLOGY.tsv")
    ions = read_tsv(review / "FIXED-GRID-ION-WATER.tsv")
    config = _legacy_config() if config is None else config
    order, y_cases = config.case_order, config.ion_pairs
    labels = config.case_labels if config.case_labels is not None else order
    y_labels = (config.ion_labels if config.ion_labels is not None else
                tuple(f"{case} / {species}" for case, species in y_cases))
    if (not order or len(set(order)) != len(order) or len(labels) != len(order)
            or not y_cases or any(len(pair) != 2 for pair in y_cases)
            or len(set(y_cases)) != len(y_cases) or len(y_labels) != len(y_cases)
            or len(config.regions) != 2 or len(set(config.regions)) != 2
            or config.reference_region in config.regions):
        raise ValueError("invalid case, species, region or label selection")
    index = {row["label"]: row for row in flow}
    lookup = {(row["label"], row["species"], row["region"]): row for row in ions}
    if len(index) != len(flow) or len(lookup) != len(ions):
        raise ValueError("duplicate flow or ion table identities")
    required_ions = {(case, species, region) for case, species in y_cases
                    for region in (*config.regions, config.reference_region)}
    if any(case not in index for case in order) or not required_ions <= lookup.keys():
        raise ValueError("selected case/species/region is missing from the input tables")
    # Validate numeric cells before allocating a figure or creating output.
    for case in order:
        for field in ("bubble_velocity_mps", "front_water_velocity_mps", "rear_water_velocity_mps"):
            float(index[case][field])
    for key in required_ions:
        float(lookup[key]["ion_density_A3_inv"])
        if key[2] in config.regions:
            float(lookup[key]["exposed_minus_unexposed_turnover"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    x = np.arange(len(order))
    width = 0.24
    for offset, field, name, color in (
        (-width, "bubble_velocity_mps", "bubble", "#243b53"),
        (0, "front_water_velocity_mps", "front water", "#1f9d8a"),
        (width, "rear_water_velocity_mps", "rear water", "#d58337"),
    ):
        axes[0].bar(x + offset, [float(index[item][field]) for item in order],
                    width, label=name, color=color)
    axes[0].axhline(0, color="#333", linewidth=0.7)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Mean velocity (m s$^{-1}$)")
    axes[0].set_title(config.flow_title)
    axes[0].legend(frameon=False, fontsize=8)
    for region, offset, color in ((config.regions[0], -0.17, "#1f9d8a"), (config.regions[1], 0.17, "#d58337")):
        ratios = []
        for case, sp in y_cases:
            near = float(lookup[(case, sp, region)]["ion_density_A3_inv"])
            far = float(lookup[(case, sp, config.reference_region)]["ion_density_A3_inv"])
            ratios.append(near / far if far > 0 else np.nan)
        axes[1].bar(np.arange(len(y_cases)) + offset, ratios, 0.32, color=color, label=region)
    axes[1].axhline(1, color="#333", linestyle="--", linewidth=0.8)
    axes[1].set_xticks(range(len(y_cases)), y_labels, rotation=30, ha="right")
    reference_label = "far-wall" if config.reference_region == "far_wall" else config.reference_region
    axes[1].set_ylabel(f"Ion density / {reference_label} density")
    axes[1].set_title("B  Liquid-accessible edge")
    axes[1].legend(frameon=False, fontsize=8)
    for region, offset, color in ((config.regions[0], -0.17, "#1f9d8a"), (config.regions[1], 0.17, "#d58337")):
        effect = [float(lookup[(case, sp, region)]["exposed_minus_unexposed_turnover"])
                  for case, sp in y_cases]
        axes[2].bar(np.arange(len(y_cases)) + offset, effect, 0.32, color=color, label=region)
    axes[2].axhline(0, color="#333", linewidth=0.8)
    axes[2].set_xticks(range(len(y_cases)), y_labels, rotation=30, ha="right")
    axes[2].set_ylabel("Exposed minus unexposed turnover")
    axes[2].set_title("C  Sampled oxygen renewal")
    fig.suptitle(config.title, fontsize=12)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(output, dpi=220)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.review, args.output)
