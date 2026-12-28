"""Kinetic dimension of a reversible observation graph."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .device import action, share
from .geometry import EPS, blocks, squared_norm
from .graph import lifetime
from .spectral import SMALL, spectrum


def _residuals(h, values, vectors, gamma, scale):
    """One Euclidean error and one relative maximum per column."""
    n, m = vectors.shape
    residual, size, positive = np.empty(m), np.empty(m), abs(h)
    for sl in blocks(m, n):
        u = vectors[:, sl]
        rhs = u * values[sl]
        err = abs(h @ u - rhs)
        err += gamma[:, None] * (positive @ abs(u) + abs(rhs))
        residual[sl] = np.sqrt(squared_norm(err.T))
        size[sl] = (abs(u) / scale[:, None]).max(axis=0)
    return residual, size


def _subspace_errors(h, values, vectors, degree, rank, *, known=None):
    """A posteriori error envelopes for observable harmonic blocks.

    Assume ordered coverage to the first unused eigenvalue as checked in
    the spectral solver. Each residual includes the row-wise floating
    point error of multiplying the transfer by the Ritz vector. For true
    eigenpair (x, lambda), Ritz pair (u, e) and residual r = H u - e u,
        (lambda - e) x.T u = x.T r.
    Use this identity for each resolved direction. For the complement,
    bound its largest Rayleigh quotient by Ky Fan's trace inequality on
    the resolved span plus one orthogonal vector. Lift to Markov units
    only after estimating the row errors. These are arithmetic ambiguity
    estimates, not confidence intervals for a population spectrum.
    """
    n, m = vectors.shape
    scale = np.sqrt(degree / degree.sum())
    if known is None:
        row = (np.diff(h.indptr) + 2) * EPS
        known = _residuals(h, values, vectors, row / (1 - row), scale)
    residual, size = known
    keep = m if m == n else m - 1
    complement = values[-1] + residual.sum()
    leakage = np.linalg.norm(residual[:keep])
    worst = 1 / scale.min()
    # For each block the first three coefficients bound the absolute
    # row error by min(direct/sqrt(pi), projected + tail/sqrt(pi)).
    # The last column retains the maximum relative radius.
    bounds = np.zeros((rank, 4))
    for subset in _frequencies(values[:rank], n):
        start, stop = subset[0], subset[-1]
        error = np.linalg.norm(residual[subset])
        distance = np.maximum(values - values[start], values[stop] - values)
        distance[subset] = np.inf
        sep = np.min(distance - residual)
        sine = error / sep if sep > error else 1.0
        cosine = np.sqrt(1 - sine * sine)
        tilt = sine**2 / (1 + cosine)
        denom = distance[:keep] - error
        mixing = np.divide(residual[:keep], denom, out=np.ones(keep),
                           where=denom > 0)
        np.minimum(mixing, 1.0, out=mixing)
        resolved = size[:keep] @ mixing
        tail = 0.0
        if keep < n:
            remaining = values[stop] - error - complement
            # Split the true block X = U A + Y, U.T Y = 0, where U
            # contains all kept Ritz vectors. For Q = I - U U.T,
            # Y Lambda - Q H Q Y = Q R A, R = H U - U Theta. Bound
            # ||R A|| both by ||R||_F and by the residual of this
            # block plus each outside residual times ||A[j, :]||.
            # The latter vanishes quadratically for distant modes.
            coupling = min(leakage, error + residual[:keep] @ mixing)
            tail = coupling / remaining if remaining > coupling else 1.0
        observed = size[start] if len(subset) == 1 else np.max(np.sqrt(squared_norm(vectors[:, subset])) / scale)
        direct = np.sqrt(2) * sine
        projected = tilt * observed + resolved
        relative = min(worst * direct, projected + worst * tail) / observed
        bounds[subset] = direct, projected, tail, relative
    return bounds


def _frequencies(values, n):
    """Return whole spectral blocks, omitting the stationary coordinate."""
    places = np.arange(1, len(values))
    if len(places):
        cuts = np.flatnonzero(-np.diff(values[1:]) > n * EPS) + 1
        yield from np.split(places, cuts)


@dataclass
class Harmonics:
    values: np.ndarray
    vectors: np.ndarray
    degree: np.ndarray
    time: float
    modes: int
    bounds: np.ndarray

    @property
    def relative_error(self):
        """Largest relative ambiguity per harmonic, over every cell."""
        return self.bounds[:, -1]

    @property
    def rank(self):
        return len(self.values)

    @property
    def right(self):
        """Markov eigenfunctions normalized in stationary probability."""
        return self.vectors / np.sqrt(self.degree[:, None] / self.degree.sum())

    def frequencies(self):
        """Ranges of harmonics with numerically indistinguishable rates."""
        for subset in _frequencies(self.values, len(self.degree)):
            yield subset, self.relative_error[subset[0]]

    @cached_property
    def places(self):
        """The ends of the slow modes as arrays of cells: where a simple one is largest and where it is smallest, and where a repeated eigenspace is. That one
        does not single out an axis: its row norm is invariant under a change of basis, and if it is constant there is no end.

        Every cell that may be the extreme one, within the error of the mode, is taken. Two of them are at the same place if all slow modes together say so, whose
        values there have more in common than not (a correlation above one half), or if other such cells link them: so no order of the cells decides.
        """
        scale = np.sqrt(self.degree / self.degree.sum())

        def parted(cells):
            here, left, out = self.vectors[cells] / scale[cells, None], np.arange(len(cells)), []
            here /= np.sqrt(squared_norm(here))[:, None]
            while len(left):
                place, new, left = [], left[:1], left[1:]
                while len(new):
                    place.append(new)
                    near = np.zeros(len(left), dtype=bool)
                    for sl in blocks(len(new), len(left)):
                        near |= (here[left] @ here[new[sl]].T > 0.5 + np.sqrt(EPS)).any(axis=1)
                    new, left = left[near], left[~near]
                out.append(np.sort(cells[np.concatenate(place)]))
            return out

        def extreme(subset):
            simple = len(subset) == 1
            j = subset[0]
            u = (self.vectors[:, j] if simple else
                 np.sqrt(squared_norm(self.vectors[:, subset]))) / scale
            direct, projected, tail, _ = self.bounds[j]
            error = np.minimum(direct / scale, projected + tail / scale)
            lower, upper = u - error, u + error
            top, bottom = lower.max(), upper.min()
            if not top > bottom:
                return []                                       # it may be a constant
            return parted(np.flatnonzero(upper >= top)) + (parted(np.flatnonzero(lower <= bottom)) if simple else [])
        found = share(extreme, list(_frequencies(self.values, len(scale))))
        return [np.array(cells) for cells in sorted({tuple(cells) for ends in found for cells in ends})]

    @property
    def poles(self):
        """All cells at these places."""
        return np.unique(np.concatenate(self.places)) if self.places else np.empty(0, dtype=np.int64)


def harmonics(h, degree, time=None, *, exact=False) -> Harmonics:
    """The slow harmonics: those that take as long to fade as a walker lives, or longer. `time` is the number of steps in a life, one lifetime if none is given.

    A whole repeated eigenspace is kept or left out. Numerical block sizes never impose a ceiling on the number of slow states.
    """
    n = len(degree)
    time = lifetime(n) if time is None else time
    count = n if exact or n <= SMALL else int(np.ceil(np.log(n)))
    known = None if exact else getattr(h, "harmonics", lambda count: None)(count)
    if known is None:
        h = h.symmetric if hasattr(h, "symmetric") else h
        # The ends of a mode are its extreme cells, and their neighbors differ little: here the vectors themselves matter.
        inspect = spectrum(h, product=action(h), residual=0.0)
    while True:
        values, vectors, *errors = inspect(count) if known is None else known
        # A state at the limit is slow, whichever way it is rounded.
        rank = max(1, int(np.sum(time * (1 - values) <= 1 + time * n * EPS)))
        while rank < len(values) and values[rank - 1] - values[rank] <= n * EPS:
            rank += 1
        if rank < len(values) or len(values) == n:
            break
        del vectors
        count *= 2
        if known is not None:
            known = h.harmonics(count)
            if known is None:
                return harmonics(h.symmetric, degree, time)
    e = values[:rank].copy()
    u = vectors[:, :rank].copy()
    # For a connected graph the first mode is known exactly. Keep its
    # sign fixed, which also fixes the barycentric coordinate convention.
    u[:, 0] = np.sqrt(degree / degree.sum())
    e[0] = 1.0
    error = _subspace_errors(h, values, vectors, degree, rank, known=errors or None)
    return Harmonics(e, u, degree, time, len(values), error)
