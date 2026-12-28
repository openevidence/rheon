"""Independent positions on the empirical support and cell occupancy."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .geometry import EPS, blocks, dense, project
from .tables import argsort, host, norms, numbered, on_device, take


def site_index(scores, width):
    """Assign observations whose numerical position is the same to one site.

    Allow the backward error of two coordinate transforms. The radial sort
    excludes pairs whose arithmetic intervals provably cannot overlap.
    Compress exact copies before forming near pairs, not after.
    """
    n, d = scores.shape
    if d == 0:
        return np.zeros(n, dtype=np.int64)
    radius = np.sqrt(norms(scores))
    tolerance = 2 * max(n, width) * EPS * radius.max()
    order = argsort(radius, device="cuda" if on_device(scores) else "cpu")
    adjacent = np.diff(radius[order]) <= tolerance
    idx = order[np.r_[adjacent, False] | np.r_[False, adjacent]]
    rows = host(take(scores, idx))
    # Before constructing the multidimensional tree, remove isolated
    # points in one coordinate at a time. A pair within the search
    # ball is within the radius on every axis. The closer adjacent
    # value in sorted order is at least as close there. Compare the
    # squared gaps as in the tree so even underflow cannot hide a pair.
    # Keep the initial radial order: it chooses representatives for
    # exact repeats. A pass with no saving leaves the rest to the tree.
    limit = tolerance * tolerance
    for j in range(d):
        if not len(idx):
            return np.arange(n, dtype=np.int64)
        value = rows[:, j]
        by = np.argsort(value)
        gap = np.diff(value[by])
        with np.errstate(under="ignore"):
            close = gap * gap <= limit
        keep = np.empty(len(idx), dtype=bool)
        keep[by] = np.r_[close, False] | np.r_[False, close]
        if keep.all():
            break
        idx, rows = idx[keep], rows[keep]
    labels = np.arange(n)
    if len(idx):
        unique, first, group = np.unique(rows, axis=0, return_index=True,
                                          return_inverse=True)
        pairs = cKDTree(unique).query_pairs(tolerance, output_type="ndarray")
        representatives = idx[first]
        if len(pairs):
            size = (len(unique), len(unique))
            edges = sparse.csr_matrix((np.ones(len(pairs)), tuple(pairs.T)), shape=size)
            count, tie = sparse.csgraph.connected_components(edges, directed=False)
            smallest = np.full(count, n)
            np.minimum.at(smallest, tie, representatives)
            representatives = smallest[tie]
        labels[idx] = representatives[group.ravel()]
    return numbered(labels)[1]


def _means(x, index, count):
    n, d = x.shape
    means = np.empty((len(count), d))
    for sl in blocks(d, n, item_bytes=np.dtype(np.longdouble).itemsize):
        part = np.zeros_like(means[:, sl], dtype=np.longdouble)
        np.add.at(part, index, dense(x[:, sl]))
        means[:, sl] = part / count[:, None]
    return means


def _representatives(index, size):
    representatives = np.full(size, len(index))
    np.minimum.at(representatives, index, np.arange(len(index)))
    return representatives


def locations(x, population, *, device="cpu"):
    """One geometric measurement per distinguishable observed position.

    The original empirical distribution, including visit multiplicities,
    remains available for density calibration and directional evidence.
    Each observation contributes to the mean of its geometric site.
    """
    n, d = x.shape
    sites = site_index(population.scores, d)
    count = np.bincount(sites)
    m = len(count)
    if m == n:
        return population, None, None
    index = population.inverse_rows(sites)
    return project(_means(x, index, count), visits=count, device=device), index, _representatives(index, m)
