"""Independent positions on the empirical support and cell occupancy."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .geometry import EPS, Projection, blocks, dense, project, squared_norm


def site_index(scores, width):
    """Assign observations whose numerical position is the same to one site.

    Allow the backward error of two coordinate transforms. The radial sort
    excludes pairs whose arithmetic intervals provably cannot overlap.
    Compress exact copies before forming near pairs, not after.
    """
    n, d = scores.shape
    if d == 0:
        return np.zeros(n, dtype=np.int64)
    radius = np.sqrt(squared_norm(scores))
    tolerance = 2 * max(n, width) * EPS * radius.max()
    order = np.argsort(radius, kind="stable")
    adjacent = np.diff(radius[order]) <= tolerance
    idx = order[np.r_[adjacent, False] | np.r_[False, adjacent]]
    # Before constructing the multidimensional tree, remove isolated
    # points in one coordinate at a time. A pair within the search
    # ball is within the radius on every axis. The closer adjacent
    # value in sorted order is at least as close there. Compare the
    # squared gaps as in the tree so even underflow cannot hide a pair.
    # Keep the initial radial order: it chooses representatives for
    # exact repeats. A pass with no saving leaves the rest to the tree.
    limit = tolerance * tolerance
    for column in scores.T:
        if not len(idx):
            return np.arange(n, dtype=np.int64)
        value = column[idx]
        by = np.argsort(value)
        gap = np.diff(value[by])
        with np.errstate(under="ignore"):
            close = gap * gap <= limit
        keep = np.empty(len(idx), dtype=bool)
        keep[by] = np.r_[close, False] | np.r_[False, close]
        if keep.all():
            break
        idx = idx[keep]
    labels = np.arange(n)
    if len(idx):
        unique, first, group = np.unique(scores[idx], axis=0, return_index=True,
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
    return np.unique(labels, return_inverse=True)[1]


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


def kinetic_sites(p, index, representatives):
    """Restrict the kinetic problem to the image of the observation map.

    Distinct measured positions can agree after removing noise dimensions.
    Use the original map for prediction; only the kinetic state space has
    changed. Its residual coordinates are conditional means over the sites
    of the measurement, not extra directions for the graph.
    """
    group = site_index(p.metric(), len(p.center))
    count = np.bincount(group)
    if len(count) == len(group):
        return p, index, representatives
    membership = p.inverse_rows(group)
    if index is not None:
        membership = membership[index]
    scores = _means(p.scores, group, count)
    identity = np.arange(len(count))
    image = Projection(p.center, p.mantissa, p.axes, p.values, scores, identity,
                       p.noise, p.excess, p.exponent, len(p.order))
    return image, membership, _representatives(membership, len(count))
