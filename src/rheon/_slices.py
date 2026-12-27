"""Integer counts for density slices, on complete batches of planned passes.

This module never tests a dip. It returns exactly the two integer counts
in the two volumes of each slice at the pass and at its first peak, or no
answer. Then the caller still has access to the original ballots.

Means and scatter are sums of whole numbers, on the host too: they are
the same in every order. The unit is a power of two, found from the
radius of the ball; next to a power of two it is in doubt.

Numerical enclosure (binary64):

* For up to 2**24 sites and 128 coordinates, gamma_j = j*u/(1-j*u)
  is less than j*EPS (j*u < 1/2), with u = EPS/2. The squared distances use the
  same rounded subtractions. Enclose two reductions of at most 2*d
  operations each, the division defining the ball, and both endpoints
  of a comparison by (8*d+32)*EPS. At the smallest distances include
  an absolute term of that size times the smallest normal. Recheck all
  memberships.
* Measure the remaining distances in units of twice the radius so that
  each displacement has norm < 1. Keep a square root of exponent range
  on both sides for intermediate squares. The sums behind a mean are
  the same, so mu = 4*EPS bounds the difference of two means (division
  and unit conversion). With e = (2*d+4)*EPS for one feature reduction,
  the difference of two side separations is bounded by delta = 2*mu+4*EPS
  as a vector, and by delta+6*e as a length (two norms, length <= 2).
* Unit vectors differ by at most twice the vector error divided by a
  lower bound on length, plus two norm and division errors per vector.
  An offset has norm <= 2 and each axis has norm <= 2. A projection
  therefore differs by at most 2*mu + 3*angle + 16*e (change of origin,
  change of axis, two rounded dots of magnitude sum <= 4, including
  subtractions). Add the full ulp of the segment offset for sorting.
  Order statistics are 1-Lipschitz in the max norm: bound both ends of
  every eligible interval and prove its winning margin and membership.
* A transverse square is a squared norm minus a squared projection.
  Bound changes of the two factors of each square by 8*mu + 10*proj
  (twice the bounds 2 and 4 on offset and projection, with room for
  subtraction). Include 64*e for the two squared norms, products,
  differences and radius multiplications on both sides. A minimum
  preserves a uniform error bound. So does a mean, up to one unit of
  rounding for each term that is added in turn, on 128 threads here and
  in pairs of runs on the host. Compare only disjoint intervals. Where a
  way crosses is a mean of whole numbers over cells whose distances are
  surely below or above such a mean: the same on both sides.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from .device import upload
from .geometry import EPS


@lru_cache(None)
def _module():
    import cupy as cp

    code = files(__package__).joinpath('_slices.cu').read_text(encoding='utf-8')
    return cp.RawModule(code=code, options=('--std=c++17', '--fmad=false'))


def _balls(cp, source, labels, sites, end, points, peaks, limits, same):
    """Propose three ranges per pass: its own cells, other cells and peak cells."""
    run = _module().get_function
    m, d = points.shape
    size, n = len(sites), source.shape[1]
    dist = cp.empty(size, cp.float64)
    key = cp.empty(size, cp.uint64)
    group = cp.empty(size, cp.int32)
    bits = (3*m-1).bit_length()
    # Share the candidate range of each pair of ballots among teams
    # of 256 threads. Only the high bits enter the proposed sort.
    teams = min(65535, max(1, (size+256*m-1)//(256*m)))
    run('keys')((2*m, teams), (256,), (
        source, labels, sites, upload(cp, end, np.int32), points, peaks, limits,
        dist, key, np.int32(n), np.int32(d), np.int32(bits), group))
    order = cp.argsort(key).astype(cp.int64, copy=False)
    del key
    begin = cp.empty(3*m+1, cp.int32)
    tags, ids = cp.empty_like(group), cp.empty_like(group)
    squared = cp.empty_like(dist)
    run('segments')(((3*m+128)//128,), (128,), (
        group, order, begin, np.int32(3*m), np.int32(size)))
    run('arrange')(((size+255)//256,), (256,), (
        sites, dist, order, ids, squared, group, tags, np.int32(size)))
    del dist, order, group
    failed = cp.zeros(m, cp.int32)
    radius = cp.empty(m, cp.float64)
    bounds = cp.zeros((m, 6), cp.int32)
    run('radius')((m,), (256,), (
        begin, limits, squared, radius, bounds, failed, np.float64(same),
        np.float64((8*d+32)*EPS), np.float64(np.finfo(float).tiny)))
    return ids, tags, bounds, radius, failed


def _principal(cp, source, ids, ranges, peaks, squared, skip):
    """The first principal axis of the cells in every ball around a peak, as on the host."""
    from .gaps import SQUARE_BITS, _unit, principal

    m, d = peaks.shape
    run = _module().get_function
    total = cp.zeros((m, d+1, d+1), cp.int64)
    longest = min(1 << 17, int((ranges[:, 5]-ranges[:, 4]).max(initial=0)))
    z = cp.empty((longest, d+1), cp.float64)
    for q in np.flatnonzero(~skip).tolist():
        lo, hi = ranges[q, 4:].tolist()
        for a in range(lo, hi, longest):
            rows = z[:min(longest, hi-a)]
            run('rows')(((rows.size+127)//128,), (128,), (
                source, ids[a:], peaks[q], np.float64(_unit(squared[q], SQUARE_BITS)), rows, *map(np.int32, (source.shape[1], d, rows.size))))
            part = cp.dot(rows.T, rows)
            run('accumulate')(((part.size+127)//128,), (128,), (part, total[q], np.int64(part.size)))
    total, axes = total.get(), np.zeros((m, d))
    for q in np.flatnonzero(~skip).tolist():
        axes[q] = principal(total[q, :d, :d], total[q, :d, d], int(total[q, d, d]))
    return axes


def measure(cp, x, source, labels, sites, end, points, peaks, limits, same, small, k):
    """Measure every planned slice; a negative first count means it is absent."""
    from .gaps import _unit, mean_bits

    run = _module().get_function
    m, d = points.shape
    size, n = len(sites), len(x)
    ids, tags, bounds, radius, failed = _balls(cp, source, labels, sites, end, points, peaks, limits, same)
    skip = failed.get() != 0
    squared = np.where(skip, 1.0, radius.get())
    part = np.frexp(np.sqrt(squared))[0]
    skip |= np.minimum(part - 0.5, 1 - part) < (8*d+32)*EPS
    failed, unit = upload(cp, skip, np.int32), upload(cp, _unit(squared, mean_bits(n)))
    directions = upload(cp, _principal(cp, source, ids, bounds.get(), peaks, squared, skip))
    shape = np.int32(n), np.int32(d)
    left, axis = cp.empty_like(directions), cp.empty_like(directions)
    info = cp.empty((m, 4), cp.float64)
    run('means')((m, d), (128,), (
        source, ids, bounds, labels, limits, points, radius, unit, failed, left, axis, *shape))
    run('direction')(((m+127)//128,), (128,), (
        radius, directions, failed, axis, info, np.int32(m), np.int32(d)))
    position = cp.empty(size, cp.float64)
    key = cp.empty_like(position)
    run('project')(((size+127)//128,), (128,), (
        source, ids, tags, bounds, points, peaks, left, axis, directions, info,
        position, key, failed, *shape, np.int32(size)))
    order = cp.argsort(key).astype(cp.int64, copy=False)
    del key, tags
    levels = (int(small.max())//k).bit_length()+1  # 0, k, 2k, 4k, ...
    slots = m*levels
    step = np.int32(k), np.int32(levels)
    chosen = cp.empty(slots, cp.int32)
    edge = cp.empty((slots, 2), cp.float64)
    run('slots')((slots,), (128,), (bounds, info, position, order, failed, chosen, edge, *step))
    center = cp.empty((slots, 2, d), cp.float64)
    run('centers')(((slots*d+3)//4,), (128,), (
        source, ids, bounds, points, peaks, info, position, order, chosen, edge,
        unit, failed, center, *shape, *step, np.float64(same), np.int32(slots*d)))
    far, mean, place = cp.empty(size, cp.float64), cp.empty(slots, cp.float64), cp.empty((slots, d), cp.float64)
    run('away')((slots,), (128,), (source, ids, bounds, points, info, axis, order, chosen, failed, far, mean, *shape, *step))
    run('crossings')(((slots*d+3)//4,), (128,), (
        source, ids, bounds, points, info, order, chosen, far, mean, unit, place, *shape, *step, np.int32(slots*d)))
    data = cp.empty((m, levels, 4), cp.int32)
    run('volumes')((slots,), (128,), (
        source, ids, bounds, points, peaks, info, left, axis, directions, position, order,
        chosen, edge, center, place, failed, data, *shape, *step, np.float64(same)))
    result = data.get()
    result[failed.get() != 0] = -1
    # At the pass and at the peak, up to other pieces and as wide as its own, for every slice.
    return result.reshape(m, levels, 2, 2).transpose(0, 2, 3, 1)
