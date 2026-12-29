"""Certified greedy coverings and parallel ranks of ordered values."""
from __future__ import annotations

import numpy as np

from .device import cuda_array, program, upload, workspace
from .geometry import EPS
from .tables import PIECE, columns, host, on_device, scaled, take


def kernels():
    return program("_ordered.cu", PIECE=PIECE)


def _traverse(cp, y, square, size, gap):
    n, d = y.shape
    x, norms = columns(y), upload(cp, square)
    m = (n+255)//256
    peaks = cp.empty((m, 3), cp.float64)
    dist = cp.empty(n, cp.float64)
    pick, run = upload(cp, np.full(size+1, square.argmax()), np.int32), kernels()
    fail = cp.zeros(1, cp.int32)
    shape = np.int32(n), np.int32(d), np.float64(-np.inf)
    compare = np.int32(m), np.float64(gap), np.float64(-np.inf)
    for t in range(size):
        run('improve', (m,), 256, x, norms, dist, pick, peaks, np.int32(t), *shape)
        run('choose', (1,), 256, peaks, pick, fail, np.int32(t), *compare)
    return None if fail.get()[0] else pick.get()


def landmarks(y, square, size, device):
    """Greedy landmarks and the covering radius, or None if a choice is in doubt.

    The host norms are common to both products. With M an upper bound on
    the true squared norms, each dot product has error at most gamma_d M.
    Multiplication by two is exact. Allow for the final subtraction on
    quantities bounded by 4 M, and for rounding of the bounds themselves.
    The minimum over landmarks preserves this absolute error. Hence the
    top two distances must be separated by more than twice the possible
    difference between device and host before accepting the next site.
    """
    cp = cuda_array(device)
    if (cp is None or y.dtype != np.float64 or not 0 < size < len(y)
            or not y.shape[1] or y.size >= 1 << 31):
        return None
    # Inflate the measured maximum also for error in the norms. At the
    # bottom of the range allow a subnormal error unit per operation;
    # leave three exponent bits for the sums and their differences.
    info = np.finfo(float)
    biggest = max(float(square.max()), info.tiny / EPS)
    if not biggest <= info.max / 8:
        return None
    u = (y.shape[1] + 5) * EPS
    gap = 8 * u * biggest / (1 - 2 * u)
    try:
        with workspace(cp):
            order = _traverse(cp, y, square, size, gap)
    except cp.cuda.memory.OutOfMemoryError:
        return None
    if order is None:
        return None
    # The last extra choice identifies the farthest site. Recompute its
    # distance with the original full matvec for each possible nearest
    # landmark, so even the bits of the radius are those of the host.
    j = order[-1]
    pick = order[:-1].astype(np.int64)
    values = square[j] + square[pick] - 2 * (host(take(y, pick)) @ host(take(y, order[-1:]))[0])
    if not on_device(y):
        near = pick[values <= values.min() + gap]
        values = np.array([square[j] + square[i] - 2 * (y @ y[i])[j] for i in near])
    return pick, float(np.sqrt(max(values.min(), 0.0)))


def _ranks(cp, x, uncertainty=None):
    """The rank of every entry of x among all, as `geometry.midrank`, on the device; None if the comparisons could leave the range of a double."""
    n, values = len(x), cp.sort(x)
    largest = float(np.max([abs(float(values[i].get())) for i in (0, n - 1)]))     # nan if there is any
    if uncertainty is None:
        uncertainty = n * EPS / (1 - n * EPS) * largest
    tol, grid, close = np.float64(2 * uncertainty), ((n+127)//128,), cp.zeros(1, cp.int32)
    if not largest <= np.finfo(float).max - tol:
        return None
    kernels()('close', grid, 128, values, close, np.int32(n), tol)
    out = cp.empty(n, cp.float64)
    kernels()('rank_rows', grid, 128, x, values, out, np.int32(n), tol, np.int32(close.get()[0]))
    return out


def midrank(x, uncertainty, device):
    """Count strictly below and through each rounded endpoint without moving row IDs."""
    cp = cuda_array(device)
    if (cp is None or x.dtype != np.float64 or x.ndim != 1 or not 0 < len(x) < 1 << 31
            or not np.isscalar(uncertainty) or np.asarray(uncertainty).dtype != np.float64
            or not 0 <= uncertainty <= np.finfo(float).max / 2):
        return None
    try:
        with workspace(cp):
            out = _ranks(cp, upload(cp, x), uncertainty)
            return None if out is None else out.get()
    except cp.cuda.memory.OutOfMemoryError:
        return None


def responses(x, direction):
    """The correlation of a direction with the ranks of the cells along every column of a table on the device."""
    cp, (n, d), found = cuda_array("cuda"), x.shape, np.zeros(x.shape[1])
    with workspace(cp):
        direction, parts = upload(cp, direction), cp.empty(((n + PIECE - 1) // PIECE, 3), cp.float64)
        for j in range(d):
            rank = _ranks(cp, scaled(x, columns=np.array([j])).reshape(n))
            if rank is None:
                return None
            kernels()('correlate', ((len(parts)+127)//128,), 128, rank, direction, parts, np.int32(n), np.float64((n + 1) / 2))
            # Both are taken from their means; the direction has mean zero.
            total, square, product = parts.get().sum(axis=0)
            length = np.sqrt(max(0.0, square - total**2 / n))
            found[j] = product / length if length else 0.0
    return found
