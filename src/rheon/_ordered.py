"""Certified greedy coverings and parallel ranks of ordered values."""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from ._cosine import _workspace
from .device import cuda_array, upload
from .geometry import EPS


@lru_cache(None)
def _module():
    import cupy as cp

    code = files(__package__).joinpath('_ordered.cu').read_text(encoding='utf-8')
    return cp.RawModule(code=code, options=('--std=c++17', '--fmad=false'))


def _traverse(cp, y, square, size, gap):
    n, d = y.shape
    x, norms = upload(cp, y.T), upload(cp, square)
    m = (n+255)//256
    peaks = cp.empty((m, 3), cp.float64)
    dist = cp.empty(n, cp.float64)
    pick = cp.empty(size+1, cp.int32)
    pick[0] = int(square.argmax())
    fail = cp.zeros(1, cp.int32)
    improve, choose = (_module().get_function(s) for s in ('improve', 'choose'))
    shape = np.int32(n), np.int32(d), np.float64(-np.inf)
    compare = np.int32(m), np.float64(gap), np.float64(-np.inf)
    for t in range(size):
        improve((m,), (256,), (x, norms, dist, pick, peaks, np.int32(t), *shape))
        choose((1,), (256,), (peaks, pick, fail, np.int32(t), *compare))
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
        with _workspace(cp):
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
    values = square[j] + square[pick] - 2 * (y[pick] @ y[j])
    near = pick[values <= values.min() + gap]
    cover = min(square[j] + square[i] - 2 * (y @ y[i])[j] for i in near)
    return pick, float(np.sqrt(max(cover, 0.0)))


def midrank(x, uncertainty, device):
    """Count strictly below and through each rounded endpoint without moving row IDs."""
    cp = cuda_array(device)
    if (cp is None or x.dtype != np.float64 or x.ndim != 1 or not 0 < len(x) < 1 << 31
            or not np.isscalar(uncertainty) or np.asarray(uncertainty).dtype != np.float64
            or not 0 <= uncertainty <= np.finfo(float).max / 2):
        return None
    tol = np.float64(2 * uncertainty)
    try:
        with _workspace(cp):
            rows = upload(cp, x)
            values = cp.sort(rows)
            known = values.get()
            if not np.maximum(abs(known[0]), abs(known[-1])) <= np.finfo(float).max - tol:
                return None
            overlap = np.int32(not np.all(np.diff(known) > tol))
            out = cp.empty(len(x), cp.float64)
            _module().get_function('rank_rows')(((len(x)+127)//128,), (128,), (rows, values, out, np.int32(len(x)), tol, overlap))
            return out.get()
    except cp.cuda.memory.OutOfMemoryError:
        return None
