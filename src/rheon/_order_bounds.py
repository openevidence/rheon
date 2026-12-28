"""Bound the weight of the fitted centers before computing memberships.

A successful bound proves that even the largest possible weight rounds to
zero. Otherwise compute the original fit, including both starting points.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
import math

import numpy as np
from scipy.spatial.distance import pdist

from .conditional import _scale, condition
from .device import cores, cuda_array, share, upload
from .geometry import EPS, rows_per_block, squared_norm


def _block_cost(x, k):
    """Lower bound on the sum of squared residuals from any k centers.

    For b sites, let A = P diag(1'P)^(-1) P' for any row probabilities
    P (ignore empty columns). A is stochastic and 0 <= A <= I in the
    semidefinite order. Thus h = tr A <= k and the off-diagonal sum of
    squares is at most h - h^2/b. The weights 2 A_ij/(b-h) for i<j sum
    to one and have squared norm at most 1/q = 2k / (b (b-k)).

    At the optimal centers the residual sum is (b-h)/2 times the weighted
    average squared pair distance. For any pivot the weighted shortfall
    from it is at most the norm of the positive shortfalls divided by
    sqrt(q). Use the q-th distance so this difference is nonnegative.
    """
    b = len(x)
    dist = pdist(x, "sqeuclidean")
    q = b * (b - k) / (2 * k)
    j = math.ceil(q) - 1
    dist.partition(j)
    pivot = dist[j]
    below = dist[:j]
    below -= pivot
    return (b - k) / 2 * (pivot - math.sqrt(np.einsum("i,i->", below, below) / q))


@lru_cache(None)
def _within():
    import cupy as cp

    source = files(__package__).joinpath("_within.cu").read_text(encoding="utf-8")
    module = cp.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
    return tuple(module.get_function(name) for name in ("within", "histogram", "select_byte", "shortfall"))


def _slabs(x, blocks):
    """Pack successive sites of the same cyclic block into one row."""
    n, d = x.shape
    width, longer = divmod(n, blocks)
    for start, stop, b in ((0, longer, width + 1), (longer, blocks, width)):
        pairs = b * (b - 1) // 2
        step = rows_per_block(pairs + b * d)
        for i in range(start, stop, step):
            j = min(i + step, stop)
            rows = i + np.arange(j-i)[:, None] + blocks * np.arange(b)
            yield x[rows]


def _distances(cp, rows):
    width, d = rows.shape[1:]
    pairs = width * (width - 1) // 2
    out = cp.empty((len(rows), pairs), cp.float64)
    _within()[0]((len(rows), (pairs + 255) // 256), (256,), (upload(cp, rows), out, *map(np.int64, (pairs, width, d))))
    return out


def _shortfalls(cp, distances, rank):
    """The rank-th distance per row and all its positive shortfalls."""
    n, length = distances.shape
    # One counter per byte value. Up to one warp's worth of distances
    # per thread keeps histograms a small fraction of the input.
    tile = 256 * 32
    pieces = (length + tile - 1) // tile
    keys = cp.empty(n, cp.uint64)
    remaining = cp.empty(n, cp.int32)
    sums = cp.empty((n, pieces), cp.float64)
    counts = cp.empty((n, pieces, 256), cp.int32)
    _, histogram, select, shortfall = _within()
    for shift in range(56, -1, -8):
        histogram((n, pieces), (256,), (distances, keys, counts, np.int32(length), np.int32(shift)))
        select((n,), (256,), (keys, remaining, counts, np.int32(pieces), np.int32(rank), np.int32(shift)))
    shortfall((n, pieces), (256,), (distances, keys, sums, np.int32(length)))
    return keys.get().view(np.float64), sums.get().sum(axis=1)


def _row_costs(cp, distances, b, k):
    q = b * (b - k) / (2 * k)
    pivot, norm2 = _shortfalls(cp, distances, math.ceil(q))
    return (b - k) / 2 * (pivot - np.sqrt(norm2 / q))


def _costs(cp, x, blocks, k):
    pool = cp.cuda.MemoryPool()
    try:
        with cp.cuda.using_allocator(pool.malloc):
            for rows in _slabs(x, blocks):
                yield from _row_costs(cp, _distances(cp, rows), rows.shape[1], k)
                del rows
    finally:
        pool.free_all_blocks()


def _trace(x, k, *, device="cpu"):
    """Give each block its own centers: the total can only decrease."""
    n, d = x.shape
    workers = min(cores(), max(1, (n * k * 8) >> 20), rows_per_block(k * d))
    # Any partition is valid. Logarithmically many sites per center make
    # the lost fraction k/b vanish at near-linear cost, subject to memory.
    width = min(k * (n - 1).bit_length(), math.isqrt(2 * rows_per_block(workers)))
    blocks = (n + width - 1) // width
    if n // blocks <= k:
        return 0.0

    if n > rows_per_block(d):
        cp = cuda_array(device)
        if cp is not None:
            try:
                return math.fsum(_costs(cp, x, blocks, k)) / n
            except cp.cuda.memory.OutOfMemoryError:
                pass

    def cost(j):
        return _block_cost(x[j::blocks], k)

    return math.fsum(share(cost, range(blocks), workers)) / n


def _density_ceiling(gap, d, length, longest):
    """Upper bound on conditional._log_density for all larger gaps.

    Write a and b for outer bounds on all polygamma arguments. Their
    paired differences sum to area. Integrating between each pair, use
    1/x <= trigamma(x) <= (1 + 1/x)/x and the corresponding bounds
    1/x^2 and (1 + 2/x)/x^2 on its negative derivative. This bounds the
    mean above and the gamma shape on both sides, even at width two.
    """
    a = (length - d + 1) / 2
    b = longest / 2 + 1
    area = (d - 1) * (d + 2) / 4
    mean = area / (a * d) * (1 + 1 / a)
    low = area * (a / b)**2 / (1 + 2 / a)
    high = area * ((b / a) * (1 + 1 / a))**2
    # Apply Stirling's lower bound on Gamma only on the decreasing tail
    # of the envelope, including the Jacobian for the geometric mean.
    if gap <= mean or low * (gap - mean) <= mean * gap:
        return math.inf
    z = gap / mean
    return .5 * math.log(high / (2 * math.pi)) - math.log(gap) + gap - low * (z - 1 - math.log(z))


def _ceiling(x, k, features, *, device="cpu"):
    """Upper log density when all axes contribute to the shape statistic."""
    n, d = x.shape
    peak = squared_norm(x).max()
    # Allow for rounding in the distances, moments and scatter reductions.
    scale = (n * (d + k) + d * d) * EPS
    if scale >= 1:
        return math.inf
    error = scale * peak / (1 - scale)
    trace = _trace(x, k, device=device) - error
    if trace <= 0:
        return math.inf
    # Each residual diagonal is at most its raw second moment. Scale the
    # scatter down to this lower trace (same AM/GM), apply Hadamard, and
    # maximize the product by filling all diagonals up to a common level
    # or their own upper bounds, whichever comes first.
    v = np.sort(squared_norm(x.T) / n) + error
    tail = np.r_[0., np.cumsum(v[:-1])]
    height = np.max((trace - tail) / np.arange(d, 0, -1))
    gap = math.log(trace / d) - np.log(np.minimum(v, height)).mean()
    # The determinant correction is nonnegative. Squared distances to
    # convex combinations are at most four times the peak, so the trace
    # variance is at most that bound times the total residual.
    gap -= 2 * (peak + error) / (n * trace)
    # R = I - A: tr(R)^2 / tr(R^2) lies between tr(R) >= n-k and n.
    return _density_ceiling(gap, d, max(n - k, features), max(n, features))


def for_order(projection, *, device):
    """Omit fitting only if the order comparison cannot use its result."""
    x = projection.scores
    n, d = x.shape
    if 2 <= d < n:
        features = len(projection.center)
        k = 1 + _scale(projection.values, n, features)[0]
        # Half of the least positive double, evaluated in log space.
        underflow = math.log(np.finfo(float).tiny) + math.log(EPS / 2)
        if 1 < k <= n - d and _ceiling(x, k, features, device=device) < underflow:
            return None
    return condition(projection, device=device)
