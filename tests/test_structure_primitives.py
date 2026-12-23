"""Projection, explicit neighbor scope and rendered primitive checks."""

import numpy as np
import pytest
from molsimflow.plotting.structures import (
    bond_components,
    project_coordinates,
    find_bond_pairs,
    draw_atoms,
    draw_bonds,
)


def test_projection_and_explicit_candidate_scope():
    xy, depth = project_coordinates([[1, 2, 3]], [[1, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(xy, [[1, 2]])
    np.testing.assert_array_equal(depth, [3])
    xyz = [[0, 0, 0], [2.1, 0, 0]]
    assert find_bond_pairs(xyz, ["Si", "C"], {("Si", "C"): 2.2}) == [(0, 1)]
    assert find_bond_pairs(xyz, ["Si", "C"], {("Si", "C"): 2.2}, candidate_radius=2.05) == []
    assert find_bond_pairs(xyz, ["C", "Si"], {("Si", "C"): 2.2}) == [(0, 1)]


def test_periodic_bond_images_strict_cutoff_and_candidate_cap():
    lengths = [10, 8, 6]
    xyz = np.array([
        [-19.875, 16, -12],
        [29.875, -8, 6],
        [0.125, 7.5, 12],
        [10.125, 0, -0.25],
    ])
    labels = ["A", "B", "B", "B"]
    rules = {("B", "A"): 0.5, ("B", "B"): 0.625}
    assert find_bond_pairs(xyz, labels, rules) == []
    # Pair (0, 2) is exactly at its cutoff and within the larger search radius.
    assert find_bond_pairs(xyz, labels, rules, lengths=lengths) == [
        (0, 1), (0, 3), (1, 2), (1, 3), (2, 3)
    ]
    assert find_bond_pairs(xyz, labels, rules, lengths=lengths, candidate_radius=0.25) == [
        (0, 1), (0, 3)
    ]
    assert find_bond_pairs(xyz, labels, rules, lengths=lengths, candidate_radius=0.2) == []
    assert find_bond_pairs(xyz, labels, rules, lengths=None) == []


def test_periodic_roundoff_at_upper_face():
    xyz = [[-1e-20, 0, 0], [0, 0, 0]]
    assert find_bond_pairs(xyz, ["A", "A"], {("A", "A"): 0.1}, lengths=[1, 1, 1]) == [(0, 1)]


@pytest.mark.parametrize(
    "lengths", [1, [2, 3], np.eye(3), [1, 0, 1], [-1, 1, 1], [1, np.inf, 1], [1, 1, np.nan]]
)
def test_invalid_bond_lengths(lengths):
    with pytest.raises(ValueError, match="lengths"):
        find_bond_pairs([[0, 0, 0]], ["A"], {("A", "A"): 1}, lengths=lengths)


def test_bond_components_include_isolates_and_ignore_edge_order():
    pairs = [(5, 2), (4, 3), (3, 0), (2, 5), (4, 0)]
    expected = [(0, 3, 4), (1,), (2, 5), (6,)]
    assert bond_components(7, reversed(pairs)) == expected
    assert bond_components(np.int64(7), np.asarray(pairs)) == expected
    assert bond_components(2, []) == [(0,), (1,)]
    assert bond_components(0, []) == []


@pytest.mark.parametrize("count", [-1, 2.5, True])
def test_invalid_bond_atom_count(count):
    with pytest.raises(ValueError, match="atom_count"):
        bond_components(count, [])


@pytest.mark.parametrize("pair", [(-1, 1), (0, 2), (1, 1), (0.0, 1), (0, True), (1,), (0, 1, 2)])
def test_invalid_bond_indices(pair):
    with pytest.raises(ValueError, match="indices"):
        bond_components(2, [pair])


def test_draw_primitives_and_styles(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(3, 2))
    ax.set(xlim=(-1, 2), ylim=(-1, 1), aspect="equal")
    xyz = [[0, 0], [1, 0]]
    atom = draw_atoms(
        ax,
        xyz,
        ["O", "H"],
        radii={"O": 0.3, "H": 0.15},
        colors={"O": "red", "H": "white"},
        depth=[1, 0],
    )
    bond = draw_bonds(ax, xyz, [[0, 1]], color="gray")
    assert len(atom.get_offsets()) == 2 and len(bond.get_segments()) == 1
    path = tmp_path / "structure.png"
    fig.savefig(path)
    assert path.stat().st_size > 100
    with pytest.raises(ValueError, match="Missing"):
        draw_atoms(ax, xyz, ["O", "H"], radii={"O": 0.3}, colors={"O": "red"})
    plt.close(fig)
