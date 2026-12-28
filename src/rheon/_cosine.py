"""Canonical coordinates for two tall rank-cosine matrices.

For C = cos(phase * order) in either chart, centering and whitening
with its Gram matrix gives another orthonormal basis of the same
columns. The SVD of the cross product fixes the paired bases, just
as for the original two tall SVDs. Keep the two phases and the small
maps only, not the two tall matrices. Use the original factorization
when rank, the inverse boundary or the paired directions are in doubt.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from .device import upload, workspace
from .geometry import EPS, midrank
from .tables import _run


PANEL = 1 << 16                 # cells whose cosines are made at a time


def _cosines(cp, phase, d):
    """The cosines of 1 .. d times every phase in a table, and a last column of ones."""
    (n, columns), out = phase.shape, cp.empty((len(phase), phase.shape[1] * d + 1), np.float64)
    _run("cosines", out.size, phase, out, np.int64(n), np.int32(columns), np.int32(d))
    return out


def _moments(cp, phase, d):
    from ._walks import additions, cross

    n, p = len(phase), 2*d + 1
    result = np.zeros((p, p))
    with workspace(cp):
        source = upload(cp, phase)
        for j in range(0, n, PANEL):
            x = _cosines(cp, source[j:j+PANEL], d)
            result += cross(cp, x, x)
    # Every entry of the raw matrix is bounded by one. Include a
    # correctly rounded product and the error of both device cosines.
    unit = (additions(min(n, PANEL), p, p) + -(-n // PANEL) + 1 + 2*2) * EPS
    error = p * n * unit / (1 - unit)
    return (result + result.T) / 2, error


@dataclass
class Coordinates:
    phase: np.ndarray
    maps: tuple
    paired: np.ndarray
    cp: object

    def charts(self):
        """The paired columns of one chart after those of the other on the device, some at a time."""
        from ._walks import combine, panels

        cp, n = self.cp, len(self.phase)
        for j, transform in enumerate(self.maps):
            phase = upload(cp, self.phase[:, j:j+1])
            for sl in panels(transform.shape[1]):
                out = cp.empty((n, sl.stop - sl.start), np.float64)
                for i in range(0, n, PANEL):
                    combine(cp, _cosines(cp, phase[i:i+PANEL], len(transform) - 1), transform[:, sl], out[i:i+PANEL])
                yield out
                del out

    def panels(self):
        """The same on the host."""
        with workspace(self.cp):
            return [table.get() for table in self.charts()]


def _maps(gram, n, d, floor, error):
    # Symmetric spectral error in the centered Gram matrix. A raw
    # rank-one mean correction has norm at most 2*d*n; allow both
    # errors in the column sums and the two rounding operations.
    mean = gram[:-1, -1] / n
    scatter = gram[:-1, :-1] - n * np.outer(mean, mean)
    unit = (4 * error / (n * (2*d+1)) + (2*d+2) * EPS)
    if unit >= 1:
        return None
    delta = n * (2*d + 1) * unit / (1 - unit)
    a, b = scatter[:d, :d], scatter[d:, d:]
    for matrix in (a, b):
        eig = np.linalg.eigvalsh(matrix)
        if eig[0] - delta <= (n * EPS)**2 * (eig[-1] + delta):
            return None
    # Full rank in both original charts. Only small matrices remain.
    x, y = (solve_triangular(np.linalg.cholesky(w).T, np.eye(d)) for w in (a, b))
    l, s, r = np.linalg.svd(y.T @ scatter[d:, :d] @ x, full_matrices=False)
    left, right = x @ r.T, y @ l
    maps = np.zeros((2*d + 1, 2*d))
    maps[:d, :d] = left
    maps[d:2*d, d:] = right
    maps[-1] = -mean @ maps[:-1]
    # Check the actual whitening and the diagonal cross product. If
    # this Gram defect is eta, either chart has singular values between
    # sqrt(1-eta) and sqrt(1+eta). Polar normalization perturbs the
    # paired singular values by at most 2*eta/(1-eta) in total.
    target = np.eye(2*d)
    target[:d, d:] = target[d:, :d] = np.diag(s)
    z = maps.T @ gram @ maps
    size = 2 * (2*d + 1) * EPS
    eta = (np.linalg.norm(z - target) + np.linalg.norm(maps)**2 *
           (error + np.linalg.norm(gram) * size / (1 - size)))
    if not eta < 1:
        return None
    margin = 2 * eta / (1 - eta)
    if (np.any(abs(s - floor) <= margin) or
            np.any(-np.diff(s[s > floor]) <= 2 * margin)):
        return None
    return (np.vstack((left, maps[-1, :d])), np.vstack((right, maps[-1, d:]))), s


def factor(cp, energy, d, uncertainty, floor):
    """The paired coordinates, or None to request the original SVD."""
    n = len(energy[0])
    if not all(np.ptp(z) for z in energy):
        return None
    phase = np.column_stack([(midrank(z, uncertainty, device="cuda") - .5) * (np.pi / n) for z in energy])
    try:
        gram, error = _moments(cp, phase, d)
        fitted = _maps(gram, n, d, floor, error)
    except (np.linalg.LinAlgError, cp.cuda.memory.OutOfMemoryError):
        return None
    if fitted is None:
        return None
    maps, values = fitted
    return Coordinates(phase, maps, values, cp)
