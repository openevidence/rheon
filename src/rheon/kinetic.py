"""Kinetic dimension of a reversible observation graph."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .device import DeviceCSR, action, upload
from .geometry import EPS, blocks, squared_norm
from .graph import lifetime
from .spectral import spectrum
from .walk import counted, heat, probes


def _residuals(h, values, vectors, gamma, scale, product):
    """One Euclidean error and one relative maximum per column."""
    n, m = vectors.shape
    residual = np.empty(m)
    size = np.empty(m)
    if (product is not None and isinstance(product.csr, DeviceCSR) and
            product.matrix is h and h.has_canonical_format):
        from ._cosine import _workspace

        matrix = product.csr
        cp = matrix.cp
        try:
            with _workspace(cp):
                row, weight = upload(cp, gamma), upload(cp, scale)[:, None]
                for sl in blocks(m, n):
                    err, x = matrix.residual(vectors[:, sl], values[sl], row)
                    residual[sl] = np.sqrt(squared_norm(err.get().T))
                    cp.abs(x, out=x)
                    x /= weight
                    size[sl] = x.max(axis=0).get()
                    del err, x
            return residual, size
        except cp.cuda.memory.OutOfMemoryError:
            pass
    if isinstance(h, DeviceCSR):
        h = h.host()
    positive = abs(h)
    for sl in blocks(m, n):
        u = vectors[:, sl]
        rhs = u * values[sl]
        err = abs(h @ u - rhs)
        err += gamma[:, None] * (positive @ abs(u) + abs(rhs))
        residual[sl] = np.sqrt(squared_norm(err.T))
        size[sl] = (abs(u) / scale[:, None]).max(axis=0)
    return residual, size


def _subspace_errors(h, values, vectors, degree, rank, *, product=None):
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
    row = (np.diff(h.indptr) + 2) * EPS
    gamma = row / (1 - row)
    residual, size = _residuals(h, values, vectors, gamma, scale, product)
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
        observed = np.max(np.sqrt(squared_norm(vectors[:, subset])) / scale)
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
    lower: float
    upper: float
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

    @property
    def poles(self):
        """Extrema of simple axes and leverage of repeated eigenspaces.

        A multiple eigenspace does not single out an axis. Its row norm
        is invariant under a change of basis. A constant norm has no pole.
        """
        scale = np.sqrt(self.degree / self.degree.sum())
        extreme = np.zeros(len(self.degree), bool)
        for subset in _frequencies(self.values, len(scale)):
            simple = len(subset) == 1
            j = subset[0]
            u = (self.vectors[:, j] if simple else
                 np.sqrt(squared_norm(self.vectors[:, subset]))) / scale
            direct, projected, tail, _ = self.bounds[j]
            error = np.minimum(direct / scale, projected + tail / scale)
            lower, upper = u - error, u + error
            # Common intersection: a constant signal cannot be ruled
            # out. Otherwise keep *every* possible maximum (and for an
            # axis, minimum), using the stationary mass of each cell.
            top, bottom = lower.max(), upper.min()
            if top > bottom:
                extreme |= upper >= top
                if simple:
                    extreme |= lower <= bottom
        return np.flatnonzero(extreme)


def harmonics(h, degree, time=None, *, exact=False, device='cpu') -> Harmonics:
    """Recover as many slow harmonics as predicted by the full heat trace.

    The trace equals the expected total number of particles back at their
    origin when one starts at each state. Round to the nearest integer and
    retain a whole repeated eigenspace at a tie. Numerical block sizes never
    impose a ceiling on the number of resolved states. `time` is the number
    of steps in a life, one lifetime if none is given.

    The trace over the harmonics that are not resolved comes from random
    vectors after half of that time. Its bounds hold together with
    probability 1 - 1 / n.
    """
    n = h.shape[0]
    time = lifetime(n) if time is None else time
    count = n if exact else int(np.ceil(np.log(n)))
    precision = EPS * n
    product = action(h, device)
    inspect = spectrum(h, device=device, product=product)
    sample = None
    while True:
        values, vectors = inspect(count)
        weights = np.exp(time * (values - 1))
        lo = hi = float(weights.sum())
        if len(values) < n:
            if sample is None:
                sample = probes(n, count)
                left = squared_norm(heat(product, sample, time / 2).T)
            rest = np.maximum(0.0, left - weights @ (vectors.T @ sample)**2).mean()
            lo, hi = (float(lo + x) for x in counted(rest, weights[-1] * np.log(2 * n) / sample.shape[1]))
        lo_rank = max(1, int(np.rint(lo)))
        hi_rank = max(1, int(np.rint(hi)))
        rank = lo_rank
        sufficient = hi_rank == lo_rank and rank < len(values)
        if not sufficient and hi_rank == lo_rank + 1 and hi_rank < len(values):
            # When the true heat trace sits near a half-integer, stop once the
            # remaining trace bracket is tighter than the contested mode's weight.
            boundary_weight = float(np.exp(time * (values[hi_rank - 1] - 1.0)))
            if hi - lo <= boundary_weight:
                rank = max(1, int(np.rint(0.5 * (lo + hi))))
                sufficient = rank < len(values)
        if sufficient:
            # Resolve exact symmetries into a complete subspace, not a cut
            # across basis vectors with the same relaxation time.
            rank = int(np.sum(values >= values[rank - 1] - precision))
            sufficient = rank < len(values)
        if sufficient or len(values) == n:
            break
        del vectors
        count *= 2
    e = values[:rank].copy()
    u = vectors[:, :rank].copy()
    # For a connected graph the first mode is known exactly. Keep its
    # sign fixed, which also fixes the barycentric coordinate convention.
    u[:, 0] = np.sqrt(degree / degree.sum())
    e[0] = 1.0
    error = _subspace_errors(h, values, vectors, degree, rank, product=product)
    return Harmonics(e, u, degree, time, lo, hi, len(values), error)
