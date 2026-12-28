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
  rounding for each term that is added in turn, by every thread here and
  in pairs of runs on the host. Compare only disjoint intervals. Where a
  way crosses is a mean of whole numbers over cells whose distances are
  surely below or above such a mean: the same on both sides.
"""
from __future__ import annotations

import numpy as np

from .device import program, share, upload
from .geometry import EPS

THREADS, WORK = 128, 1024       # of a block, and how many cells it takes


def kernels():
    return program("_slices.cu")


def dealt(cp, sizes):
    """Share out the cells of balls of these sizes to blocks. The ball of every block, and for the device also its number in the ball and how many there are."""
    count = -(-sizes // WORK)
    ball = np.repeat(np.arange(len(sizes)), count)
    number = np.arange(len(ball)) - np.repeat(np.cumsum(count) - count, count)
    return ball, upload(cp, np.column_stack((ball, number, count[ball])), np.int32)


def _balls(cp, table, labels, sites, end, points, peaks, limits, same):
    """Propose three ranges per pass: its own cells, other cells and peak cells."""
    run = kernels()
    m, d = points.shape
    size = len(sites)
    dist = cp.empty(size, cp.float64)
    key = cp.empty(size, cp.uint64)
    group = cp.empty(size, cp.int32)
    bits = (3*m-1).bit_length()
    # Only the high bits enter the proposed sort.
    ball, job = dealt(cp, np.diff(np.r_[0, end]))
    run('keys', (len(ball),), THREADS, job, table, labels, sites, upload(cp, end, np.int32), points, peaks, limits, dist, key, np.int32(d), np.int32(bits), group)
    order = cp.argsort(key)
    del key
    begin = cp.empty(3*m+1, cp.int32)
    tags, ids = cp.empty_like(group), cp.empty_like(group)
    squared = cp.empty_like(dist)
    run('segments', ((3*m+128)//128,), 128, group, order, begin, np.int32(3*m), np.int32(size))
    run('arrange', ((size+255)//256,), 256, sites, dist, order, ids, squared, group, tags, np.int32(size))
    del dist, order, group
    failed = cp.zeros(m, cp.int32)
    radius = cp.empty(m, cp.float64)
    bounds = cp.zeros((m, 6), cp.int32)
    run('radius', (m,), 256, begin, limits, squared, radius, bounds, failed, np.float64(same), np.float64((8*d+32)*EPS), np.float64(np.finfo(float).tiny))
    return ids, tags, bounds, radius, failed


def _principal(total, bad):
    """The first principal axis of the cells in every ball around a peak, as on the host."""
    from .gaps import principal

    m, d = len(total), int(np.sqrt(2*total.shape[1])) - 1
    a, b = np.triu_indices(d+1)
    axes, live = np.zeros((m, d)), np.flatnonzero(~bad)

    def part(sl):
        square = np.empty((sl.stop-sl.start, d+1, d+1), np.int64)
        square[:, a, b] = square[:, b, a] = total[live[sl]]
        axes[live[sl]] = principal(square[:, :d, :d], square[:, :d, d], square[:, d, d])
    share(part, [slice(i, min(i+16, len(live))) for i in range(0, len(live), 16)])
    return axes


def _directions(left, right, radius, principal, bad):
    """Every line in units of twice the radius: its first middle, its axis, its length and what the projections and the squares across it can be off."""
    m, d = left.shape
    scale = 0.5 / np.sqrt(radius)
    left, axis = left * scale[:, None], (right - left) * scale[:, None]
    length, e = np.sqrt(np.sum(axis**2, axis=1)), (2*d+4)*EPS
    mu = 4*EPS
    delta = 2*mu + 4*EPS
    guard = delta + 6*e
    bad |= ~(np.sum(principal**2, axis=1) <= 4) | ~(length > guard)
    length = np.where(bad, 1.0, length)
    angle = 2*delta / (length - guard) + 4*e
    along = 2*mu + 3*angle + 16*e
    # Account also for adding a segment offset to the temporary sorting keys.
    return left, axis / length[:, None], np.column_stack((scale, length, along + 8*np.arange(1, m+1)*EPS, 8*mu + 10*along + 64*e))


def measure(cp, table, labels, sites, end, points, peaks, limits, same, small, k):
    """Measure every planned slice; a negative first count means it is absent."""
    from .gaps import SQUARE_BITS, _unit, mean_bits

    m, d = points.shape
    size, wide, run = len(sites), np.int32(d), kernels()
    ids, tags, bounds, radius, failed = _balls(cp, table, labels, sites, end, points, peaks, limits, same)
    bad = failed.get() != 0
    squared = np.where(bad, 1.0, radius.get())
    part = np.frexp(np.sqrt(squared))[0]
    bad |= np.minimum(part - 0.5, 1 - part) < (8*d+32)*EPS
    window, unit = bounds.get(), _unit(squared, mean_bits(len(table)))
    own, next_, high = np.where(bad[:, None], 0, window[:, 1::2] - window[:, ::2]).T
    there, both = upload(cp, unit), dealt(cp, own)

    # The middles of both sides, and the scatter around the peak: sums of whole numbers.
    total, pairs = cp.zeros((m, 2, d+1), cp.int64), (d+1)*(d+2)//2
    scatter, (ball, job) = cp.zeros((m, pairs), cp.int64), dealt(cp, high)
    if len(ball):
        run('halves', (len(both[0]),), THREADS, both[1], table, ids, bounds, labels, limits, points, there, total, wide)
        run('scatter', (len(ball), (pairs+THREADS-1)//THREADS), THREADS, job, table, ids, bounds, peaks, upload(cp, _unit(squared, SQUARE_BITS)), scatter, wide,
            np.int32(pairs))
    total = total.get()
    bad |= np.any(total[:, :, d] == 0, axis=1)
    middle = total[:, :, :d] / (np.maximum(total[:, :, d:], 1) * unit[:, None, None])
    principal = _principal(scatter.get(), bad)
    left, axis, info = _directions(middle[:, 0], middle[:, 1], squared, principal, bad)
    failed = upload(cp, bad, np.int32)
    first, along, direction, scales = (upload(cp, a) for a in (left, axis, principal, info))
    position, key = cp.empty(size, cp.float64), cp.empty(size, cp.float64)
    run('project', ((size+127)//128,), 128, table, ids, tags, bounds, points, peaks, first, along, direction, scales, position, key, failed, wide, np.int32(size))
    order = cp.argsort(key)
    del key, tags
    levels = (int(small.max())//k).bit_length()+1  # 0, k, 2k, 4k, ...
    slots, step = m*levels, (wide, np.int32(k), np.int32(levels))
    chosen, edge = cp.empty(slots, cp.int32), cp.empty((slots, 2), cp.float64)
    run('slots', (slots,), THREADS, bounds, scales, position, order, failed, chosen, edge, *step[1:])
    absent = chosen.get() < 0
    of, inside = np.repeat(np.arange(m), levels), np.where(absent, 0, np.tile(np.r_[0, k << np.arange(levels-1)], m))

    def go(name, work, *args, more=()):
        if len(work[0]):
            run(name, (len(work[0]),), THREADS, work[1], table, ids, bounds, points, peaks, *args, *more)

    def rounding(work, row):
        """How far a sum over a ball can be off that its blocks made, if no number is larger than one."""
        return (WORK/THREADS + np.bincount(work[0], minlength=row) + 64)*EPS

    # The middle of every slice and that of the cells at the peak that lie as near to it.
    cells, volume = dealt(cp, inside), dealt(cp, np.where(absent, 0, np.maximum(inside, high[of])))
    total = cp.zeros((slots, 2, d+1), cp.int64)
    go('centers', volume, scales, position, order, chosen, edge, there, failed, total, *step, more=(np.float64(same),))
    total = total.get()
    count = np.column_stack((inside, total[:, 1, d]))
    bad[of[(count[:, 1] == 0) & ~absent]] = True
    center = total[:, :, :d] / (np.maximum(count, 1)[:, :, None] * unit[of, None, None]) * info[of, 0, None, None]
    center[::levels, 0] = left                          # a slice without cells has that of the first side
    center = upload(cp, center)

    # Where a way would cross it. A slice without cells is crossed at the pass itself.
    far, part = cp.empty(size, cp.float64), cp.empty(len(cells[0]), cp.float64)
    go('away', cells, along, scales, order, chosen, far, part, *step)
    mean, total = np.bincount(cells[0], part.get(), slots) / np.maximum(inside, 1), cp.zeros((slots, d+1), cp.int64)
    go('crossings', cells, order, chosen, far, upload(cp, mean), upload(cp, 2*info[of, 3] + rounding(cells, slots)), there, failed, total, *step)
    total = total.get()
    place = upload(cp, total[:, :d] / (np.maximum(total[:, d:], 1) * unit[of, None]) * info[of, :1])

    # How far the cells of both sides are from the line on average, how far those of other pieces at least, and how many are nearer than that.
    part = cp.empty(len(both[0]), cp.float64)
    go('widths', both, first, along, scales, part, wide)
    width = np.bincount(both[0], part.get(), m) / np.maximum(own, 1)
    width = upload(cp, width), upload(cp, 2*info[:, 3] + rounding(both, m))
    beyond, data, limit = dealt(cp, np.where(absent, 0, next_[of])), cp.zeros((slots, 4), cp.int32), np.full(slots, np.inf)
    part = cp.empty(len(beyond[0]), cp.float64)
    go('others', beyond, along, scales, position, edge, center, place, *width, failed, data, part, wide, step[2])
    np.minimum.at(limit, beyond[0], part.get())
    go('volumes', volume, along, direction, scales, position, order, chosen, edge, center, place, *width, upload(cp, limit * same), failed, data, *step,
       more=(np.float64(same),))
    data = data.get()
    data[:, 2:] -= 1                                    # but for the peak itself
    data[absent | (bad | (failed.get() != 0))[of]] = -1
    # At the pass and at the peak, up to other pieces and as wide as its own, for every slice.
    return data.reshape(m, levels, 2, 2).transpose(0, 2, 3, 1)
