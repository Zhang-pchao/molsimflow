"""Parameterized structure projection and drawing primitives."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike


def project_coordinates(coordinates, basis, *, origin=(0.0, 0.0, 0.0)):
    """Return XY projection and signed cross-basis depth for a caller's view."""
    xyz, view, center = (
        np.asarray(coordinates, float),
        np.asarray(basis, float),
        np.asarray(origin, float),
    )
    if xyz.ndim != 2 or xyz.shape[1] != 3 or view.shape != (2, 3) or center.shape != (3,):
        raise ValueError("N-by-3 coordinates, two view vectors and a 3D origin are required")
    if (
        not all(np.isfinite(a).all() for a in (xyz, view, center))
        or np.linalg.norm(np.cross(*view)) == 0
    ):
        raise ValueError("Finite coordinates and nonparallel view vectors are required")
    shifted = xyz - center
    return shifted @ view.T, shifted @ np.cross(*view)


def find_bond_pairs(
    coordinates: ArrayLike,
    elements: ArrayLike,
    cutoffs: Mapping[tuple[str, str], float],
    *,
    candidate_radius: float | None = None,
    lengths: ArrayLike | None = None,
) -> list[tuple[int, int]]:
    """Return ordered index pairs under explicit unordered element-pair cutoffs.

    The candidate search defaults to the largest pair cutoff. A supplied radius
    explicitly caps that search and can reproduce a historical chart's scope.
    The final distance test is strict (< cutoff). Three orthorhombic box lengths
    enable periodicity on every axis. Otherwise use the supplied images as-is.
    This is a drawing neighbor rule.
    """
    from scipy.spatial import cKDTree
    from molsimflow.io.lammps_dump import minimum_image_vectors

    xyz, labels = np.asarray(coordinates, float), np.asarray(elements)
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or labels.shape != (len(xyz),)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Finite N-by-3 coordinates and matching element labels are required")
    box = None
    if lengths is not None:
        box = np.asarray(lengths)
        if box.shape != (3,) or box.dtype.kind not in "iuf":
            raise ValueError("Expected three real orthorhombic box lengths")
        box = box.astype(float, copy=False)
        if not np.isfinite(box).all() or np.any(box <= 0):
            raise ValueError("Box lengths must be finite and positive")
        xyz = xyz % box
        xyz[xyz == box] = 0.0  # Tiny negative coordinates can round up to the upper face.
    rules = {}
    for pair, distance in cutoffs.items():
        if len(pair) != 2 or not np.isfinite(distance) or distance <= 0:
            raise ValueError("Element pairs require finite positive distance cutoffs")
        key = tuple(sorted(pair))
        if key in rules and rules[key] != distance:
            raise ValueError("Conflicting unordered pair cutoffs")
        rules[key] = float(distance)
    if not rules or not len(xyz):
        return []
    radius = max(rules.values()) if candidate_radius is None else float(candidate_radius)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Candidate radius must be finite and positive")
    pairs = []
    for left, right in sorted(cKDTree(xyz, boxsize=box).query_pairs(radius)):
        cutoff = rules.get(tuple(sorted((labels[left], labels[right]))))
        if cutoff is None:
            continue
        delta = xyz[left] - xyz[right]
        if box is not None:
            delta = minimum_image_vectors(delta, box)
        if np.linalg.norm(delta) < cutoff:
            pairs.append((left, right))
    return pairs


def bond_components(atom_count: int, pairs: Iterable[tuple[int, int]]) -> list[tuple[int, ...]]:
    """Group zero-based atoms by explicit undirected bonds, including singletons.

    Members are sorted and groups follow their smallest index. Repeated or
    reversed pairs have no effect.
    """
    if isinstance(atom_count, bool) or not isinstance(atom_count, Integral) or atom_count < 0:
        raise ValueError("atom_count must be a nonnegative integer")
    parent = list(range(atom_count))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for pair in pairs:
        try:
            left, right = pair
        except (TypeError, ValueError) as error:
            raise ValueError("Each bond must contain two atom indices") from error
        if any(
            isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < atom_count
            for i in (left, right)
        ) or left == right:
            raise ValueError("Bond indices must be distinct integers in range")
        parent[root(int(right))] = root(int(left))

    groups: dict[int, list[int]] = {}
    for index in range(atom_count):
        groups.setdefault(root(index), []).append(index)
    return [tuple(group) for group in groups.values()]


def draw_atoms(
    ax,
    coordinates,
    elements,
    *,
    radii,
    colors,
    depth=None,
    edge_color="black",
    linewidth=0.15,
    alpha=1.0,
    zorder=3,
):
    """Draw caller-styled atoms with radii in projected coordinate units.

    Scatter diameters scale with the axes' physical width. Supply an equal
    aspect view for isotropic structure geometry. Styles and fonts belong to
    the caller. Returns the collection for legends or later manipulation.
    """
    xy, labels = np.asarray(coordinates, float), np.asarray(elements)
    if xy.ndim != 2 or xy.shape[1] != 2 or labels.shape != (len(xy),) or not np.isfinite(xy).all():
        raise ValueError("Finite N-by-2 projection and matching elements are required")
    try:
        radius = np.asarray([radii[str(label)] for label in labels], float)
        palette = [colors[str(label)] for label in labels]
    except KeyError as error:
        raise ValueError(f"Missing explicit atom style for {error.args[0]}") from error
    if not np.isfinite(radius).all() or np.any(radius <= 0):
        raise ValueError("Atom radii must be finite and positive")
    order = np.arange(len(xy))
    if depth is not None:
        depth = np.asarray(depth, float)
        if depth.shape != (len(xy),) or not np.isfinite(depth).all():
            raise ValueError("Finite depth must match atom count")
        order = np.argsort(depth, kind="stable")
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    if span <= 0:
        raise ValueError("An increasing projected x range is required")
    scale = ax.get_position().width * ax.get_figure().get_figwidth() * 72 / span
    return ax.scatter(
        xy[order, 0],
        xy[order, 1],
        s=(2 * radius[order] * scale) ** 2,
        c=[palette[index] for index in order],
        edgecolors=edge_color,
        linewidths=linewidth,
        alpha=alpha,
        zorder=zorder,
    )


def draw_bonds(ax, coordinates, pairs, *, color, linewidth=0.6, alpha=1.0, zorder=2):
    """Draw caller-selected index pairs in an already projected structure."""
    from matplotlib.collections import LineCollection

    xy, indices = np.asarray(coordinates, float), np.asarray(pairs)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Finite N-by-2 projected coordinates are required")
    if not indices.size:
        return None
    if indices.ndim != 2 or indices.shape[1] != 2 or indices.dtype.kind not in "iu":
        raise ValueError("Bond pairs must be a two-column integer array")
    if np.any(indices < 0) or np.any(indices >= len(xy)):
        raise ValueError("Bond indices are outside the coordinate array")
    collection = LineCollection(
        xy[indices], colors=color, linewidths=linewidth, alpha=alpha, zorder=zorder
    )
    ax.add_collection(collection)
    return collection
