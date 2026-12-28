"""Register a frame on the measured point set, up to genuine isometries."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.linalg import polar, schur
from scipy.sparse.csgraph import connected_components

from .tables import argsort


def _refine(labels, coordinate, radius, device="cpu"):
    order = argsort(coordinate, labels, device=device)
    start = (np.diff(labels[order]) != 0) | (np.diff(coordinate[order]) > 2 * radius)
    new = np.empty_like(labels)
    new[order] = np.cumsum(np.r_[False, start])
    return new, order


def _compare(left, right, radius):
    diff = (left - right).ravel()
    separate = np.abs(diff) > 2 * radius
    return np.sign(diff[separate.argmax()]) if np.any(separate) else 0


def _union(orbit, a, b):
    # A weighted congruence gives a new permutation of the points. Take
    # the orbit closure together with the previously known permutations.
    n = len(orbit)
    link = sparse.csr_matrix((np.ones(len(a)), (orbit[a], orbit[b])), shape=(n, n))
    return connected_components(link, directed=False)[1][orbit]


class _Witnesses:
    """Verified permutations, with a fast proposal for reflective symmetries."""

    def __init__(self, x, radius):
        self.x = x
        self.radius = radius
        self.pairs = []
        # Sorting by any fixed linear form gives a possible correspondence.
        # No property of that probe is taken as evidence of equality.
        self.probe = np.sin(np.arange(1, x.shape[1]+1, dtype=float))
        self.key = x @ self.probe
        self.order = np.argsort(self.key, kind="stable")

    def reflection(self, a, b, labels):
        delta = self.x[a] - self.x[b]
        delta /= np.linalg.norm(delta)
        shift = 2 * (self.x @ delta)
        left = self.order
        right = np.argsort(self.key - shift * (self.probe @ delta), kind="stable")
        if left[np.argmax(right == a)] != b:
            return False
        if not np.array_equal(labels[left], labels[right]):
            return False
        match = self.x[left] - self.x[right] + shift[right, None] * delta
        if np.linalg.norm(match, axis=1).max() > 2 * self.radius:
            return False
        self.pairs.append((left, right))
        return True


def _register(x, labels, radius, rank, witnesses):
    """Lexicographic orthogonal flags rooted at maximum residual probes."""
    n = len(x)
    length = np.linalg.norm(x, axis=1)
    possible = length >= length.max() - 2 * radius
    possible &= labels == labels[possible].max()
    tested = np.zeros(n, bool)
    orbit = np.arange(n)
    profile = None
    generators = witnesses.pairs
    seen = 0
    tail = None
    while np.any(possible):
        # Restrict known isometries to the stabilizer of this flag. The
        # completed subtrees discover permutations for their ancestors,
        # and for future descendants fixing the same coordinates.
        if seen < len(generators):
            pairs = [(a, b) for a, b in generators[seen:]
                     if np.array_equal(labels[a], labels[b])]
            seen = len(generators)
            if pairs:
                left, right = zip(*pairs)
                orbit = _union(orbit, np.concatenate(left), np.concatenate(right))
                known = np.bincount(orbit[tested], minlength=n) > 0
                possible &= ~known[orbit]
                if not np.any(possible):
                    break
        i = possible.argmax()
        if possible.sum() > 1:
            candidates = np.flatnonzero(possible & (orbit != orbit[i]))
            if len(candidates):
                # A chain, rather than a star, preserves the permutations
                # of an unchosen suffix when the first vertex is fixed.
                pivot = i if tail is None else tail
                distance = np.linalg.norm(x[candidates] - x[pivot], axis=1)
                closest = candidates[distance.argmin()]
                if witnesses.reflection(pivot, closest, labels):
                    possible &= orbit != orbit[closest]
                    tail = closest
                    continue
        tail = None
        possible[i] = False
        tested[i] = True
        direction = x[i] / length[i]
        column = x @ direction
        child, order = _refine(labels, column, radius)
        if profile is not None and _compare(column[order], profile[0], radius) < 0:
            continue
        if rank > 1:
            rest = x - column[:, None] * direction
            order, rest_profile = _register(rest, child, radius, rank - 1, witnesses)
            candidate = np.vstack([column[order], rest_profile])
        else:
            candidate = column[None, order]
        comparison = 1 if profile is None else _compare(candidate, profile, radius)
        if comparison > 0:
            best = order
            profile = candidate
        elif comparison == 0:
            generators.append((best, order))
    return best, profile


def _radius(x):
    unit = max(x.shape) * np.finfo(float).eps
    return unit * np.linalg.norm(x, axis=1).max() / (1 - unit)


def _commuting_basis(columns, generators, labels):
    """Project spectral flags onto the measured permutation symmetries.

    A signal projector commutes with every data isometry. Very close
    frequencies can amplify the arithmetic error in a spectral projector.
    Label the same invariant spaces with unit separations, enforcing their
    symmetry before recovering the projectors. No eigenvalue is changed.
    """
    n, d = columns.shape
    if not generators or labels[-1] == labels[0]:
        return None
    # A permutation of the rows effects an orthogonal change of coordinates.
    sizes = np.linalg.norm(columns, axis=0)
    coordinates = columns / sizes
    # Average the two fits Y R = P Y and Y R.T = P.T Y before
    # orthogonalization. The same coefficient weighs their off-block
    # residuals with s_i^2 and s_j^2, respectively. True symmetries
    # couple only equal singular values and are left unchanged.
    weight = 2 * np.outer(sizes, sizes) / (sizes[:, None]**2 + sizes**2)

    def action(a, b):
        return weight * (coordinates[a].T @ coordinates[b])

    unit = max(n, d) * np.finfo(float).eps
    gamma = unit / (1 - unit)
    marker = np.diag(labels.astype(float))
    # A marker of unit spectral gap resolves a projector to gamma
    # when its absolute residual reaches gamma (not gamma times the
    # number, or labels, of unrelated subspaces).
    scale = gamma
    difference = labels[:, None] - labels
    if all(np.linalg.norm(action(a, b) * difference) <= scale
           for a, b in generators):
        return None
    operators = [polar(action(a, b))[0]
                 for a, b in generators]

    def error(h):
        return max(np.linalg.norm(h @ q - q @ h) for q in operators)

    mismatch = error(marker)
    if mismatch <= scale:
        return None
    projections = []
    for q in operators:
        t, u = schur(q, output="complex")
        values = t.diagonal()
        close = abs(values[:, None] - values) <= 2 * gamma
        group = connected_components(sparse.csr_matrix(close), directed=False)[1]
        keep = group[:, None] == group
        projections.append((u, keep))
    while mismatch > scale:
        h = marker
        for u, keep in projections:
            # The commutant of a normal operator consists exactly of its
            # diagonal blocks in a unitary eigenbasis.
            blocks = (u.T.conj() @ h @ u) * keep
            h = (u @ blocks @ u.T.conj()).real
        h = (h + h.T) / 2
        updated = error(h)
        if not updated < mismatch:
            break
        mismatch = updated
        marker = h
    return np.linalg.eigh(marker)[1]


def _flag_order(x, labels, radius, rank, witnesses):
    """Follow forced pivots only while no competing profile must be kept."""
    while True:
        length = np.linalg.norm(x, axis=1)
        possible = length >= length.max() - 2 * radius
        possible &= labels == labels[possible].max()
        if np.count_nonzero(possible) != 1:
            # From this point an alternative may need any coordinate of
            # the profile. Keep the full comparison, including symmetries.
            return _register(x, labels, radius, rank, witnesses)[0]
        i = possible.argmax()
        direction = x[i] / length[i]
        column = x @ direction
        labels, order = _refine(labels, column, radius)
        # A refinement sorts by old label first. Once every label is
        # distinct the order cannot change, every later pivot is unique
        # and no permutation can appear in the unvisited subtree.
        if rank == 1 or labels.max() == len(x) - 1:
            return order
        x = x - column[:, None] * direction
        rank -= 1


def registered_order(x, visits, spaces):
    """A row order invariant up to actual symmetries of the observations.

    Project on a maximum-leverage point and repeat on the orthogonal
    complement, using the projected coordinates to distinguish rows.
    At a tie, compare the sorted profiles of the possible flags. Equal
    complete profiles are orthogonally congruent, so any choice within
    such a class gives the same set of registered coordinates.
    """
    radius = _radius(x)
    # An exact repeated site has one pivot orbit. Its whole multiplicity
    # is part of the measured geometry, never a reason to branch again.
    y, inverse = np.unique(x, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    distance = np.linalg.norm(y, axis=1)

    def register(counts):
        labels, order = _refine(counts, distance, radius)
        group = _Witnesses(y, radius)
        if labels.max() < len(y) - 1:
            order = _flag_order(y, labels, radius, x.shape[1], group)
        return order, group.pairs

    # The covariance measures each row of x once. External visit marks
    # restrict the order, not the symmetries obeyed by this covariance.
    counts = np.bincount(inverse)
    order, pairs = register(counts)
    basis = _commuting_basis(y * np.sqrt(counts[:, None]), pairs, spaces)
    if visits is not None:
        marked = np.bincount(inverse, weights=visits).astype(np.int64)
        order, _ = register(marked)
    index = np.empty_like(order)
    index[order] = np.arange(len(order))
    return np.argsort(index[inverse], kind="stable"), basis


def pivot_basis(x, order, scale, condition):
    """Complete pivoting in one eigenspace, using a registered row order."""
    y = x[order]
    radius = _radius(scale) * (1 + condition)
    frame = np.empty((y.shape[1], y.shape[1]))
    for j in range(len(frame)):
        length = np.linalg.norm(y, axis=1)
        peak = length.max()
        # Relative width in units of the largest remaining leverage.
        # Reciprocal comparison excludes a zero pivot even in a poorly
        # resolved subspace.
        index = np.argmax(length * (1 + 2 * radius / peak) >= peak)
        direction = y[index] / length[index]
        frame[:, j] = direction
        y -= (y @ direction)[:, None] * direction
    return frame
