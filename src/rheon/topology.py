"""Closed loops of cells around an empty middle.

A loop counts when its hole is no accident of sampling, a closed curve leads around it, and no gap parts this ring.

Hole. In samples from any density the loops made by chance follow one law (Bobrowski and Skraba, Sci. Rep. 13, 12274, 2023): with r = death / birth in
the Rips filtration, log log r minus its mean over the sample is Gumbel distributed. This gives a p-value without a simulated null. A sample with
hardly any chance loops borrows one from the plane, whose mean is the largest of all dimensions.
Curve. A closed curve is fitted along the crest of the loop, and the scatter of the cells around it is measured. The loop exists from the scale of its
birth on, so no longer stretch of the curve may be empty.
Gap. Separate groups around an empty middle are no loop. There must be no gap between the cells along the curve that sampling and scatter cannot explain,
neither in the ring as a whole nor, if it runs through several groups, between them.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist
from scipy.special import gammaincinv, logsumexp

from .device import CACHE_BYTES, cores, pieces, share
from .gaps import gap, groups, resolution
from .geometry import blocks, squared_norm
from .tables import argsort, column, host, norms, on_device, scaled, take

LEVEL = 0.01                # accepted rate of false loops per data set
PLANE = -2.13               # mean of log log(death / birth) over the loops of a uniform sample in the plane
SAMPLE = 512                # cells in the distance matrix of the filtration (memory and time); twice as many if these leave a hole undecided
GRID = 512                  # steps of a fitted curve
TERMS = 9                   # terms of the Taylor series between them (rounding error)


def _sites(scores, weights):
    """Unique posterior coordinates, first occurrence and inverse mapping."""
    cols = np.flatnonzero(weights > 0)
    w = weights[cols]
    # A strict first column already gives the full lexicographic order.
    key = column(scores, cols[0]) * w[0]
    order = argsort(key, device="cuda" if on_device(scores) else "cpu")
    if scores.dtype != np.float64 or w.dtype != np.float64 or not np.all(np.diff(key[order]) > 0):
        return np.unique(host(scores)[:, cols] * w, axis=0, return_index=True, return_inverse=True)
    if on_device(scores):
        y = take(scaled(scores, w, columns=cols), order)
    else:
        y = np.empty((len(scores), len(cols)))
        for sl in blocks(len(y), len(cols)):
            y[sl] = scores[order[sl, None], cols] * w
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(y))
    return y, order, inverse


def _landmarks(y, size, device="cpu"):
    """At most `size` cells that cover the data evenly whatever its density, and the largest distance of any cell from them.

    Each next one is the cell farthest from those already chosen.
    """
    if len(y) <= size:
        return np.arange(len(y)), 0.0
    square = norms(y)
    if device == "cuda":
        from ._ordered import landmarks

        result = landmarks(y, square, size, device)
        if result is not None:
            return result
    y = host(y)
    pick, far = [int(np.argmax(square))], np.full(len(y), np.inf)
    use_parallel = len(y) * y.shape[1] * 8 >= 16 * CACHE_BYTES and cores() > 1
    parts = pieces(*y.shape) if use_parallel else None
    while True:
        new = pick[-1]
        y_new, s_new = y[new], square[new]
        if parts is not None:
            def _upd(sl):
                d_sl = square[sl] + s_new - 2.0 * (y[sl] @ y_new)
                f_sl = far[sl]
                np.minimum(f_sl, d_sl, out=f_sl)
                if sl.start <= new < sl.stop:
                    f_sl[new - sl.start] = -np.inf
                idx = int(np.argmax(f_sl))
                return float(f_sl[idx]), sl.start + idx
            best_val, best_idx = max(share(_upd, parts), key=lambda pair: (pair[0], -pair[1]))
            if len(pick) == size:
                return np.array(pick), float(np.sqrt(max(best_val, 0.0)))
            pick.append(best_idx)
        else:
            np.minimum(far, square + s_new - 2 * (y @ y_new), out=far)
            far[new] = -np.inf
            if len(pick) == size:
                return np.array(pick), float(np.sqrt(max(far.max(), 0.0)))
            pick.append(int(np.argmax(far)))


def _holes(d, cover):
    """Birth, death and bits of evidence of the loops whose hole would appear by chance in fewer than LEVEL of all samples, strongest first; and whether
    any more of them may be real.

    The law has scale 1 for a random sample. Landmarks are spread more regularly, which can only narrow it, so their scale is read from their loops. No
    cell is farther than `cover` from its landmark, and moving every cell to its landmark changes no distance by more than twice that. So a hole among the
    landmarks that lives longer than 2 `cover` is a hole of all cells; a shorter one may be filled by cells that are no landmarks.
    """
    from ripser import ripser
    pairs = ripser(d, distance_matrix=True, maxdim=1)["dgms"][1]
    pairs = pairs[np.isfinite(pairs[:, 1]) & (pairs[:, 1] > pairs[:, 0])]
    n = len(pairs)
    if not n:
        return [], False
    x = np.log(np.log(pairs[:, 1] / np.maximum(pairs[:, 0], np.finfo(float).tiny)))
    # Leave-one-out planar Gumbel null over all n intervals (zero trimming), clamping the
    # location estimate above at the universal planar bound PLANE = -2.13 so multiple genuine
    # loops cannot push the null location above a flat plane and cancel one another.
    mean_raw = (PLANE + x.sum() - x) / n
    mean = np.minimum(PLANE, mean_raw)
    square = (PLANE**2 + np.pi**2 / 6 + x @ x - x * x) / n
    scale = np.minimum(1.0, np.sqrt(np.maximum(0.0, 6.0 * (square - mean_raw**2))) / np.pi) if cover else 1.0
    bits = (np.exp((x - mean) / scale - np.euler_gamma) - np.log(n)) / np.log(2)
    evident, real = bits >= -np.log2(LEVEL), pairs[:, 1] - pairs[:, 0] > 2 * cover
    holes = [(float(pairs[t, 0]), float(pairs[t, 1]), float(bits[t])) for t in np.argsort(-bits, kind="stable") if evident[t] and real[t]]
    return holes, bool(np.any(evident & ~real))


def _looks(y, device):
    """Landmarks, the distances between them, and how far any cell is from them; then those of twice as many."""
    for size in (SAMPLE, 2 * SAMPLE):
        pick, cover = _landmarks(y, size, device)
        near = host(take(y, pick))
        yield pick, cdist(near, near), cover


def _room(d, cover):
    """Whether any hole among these landmarks could live long enough to be a hole of all cells. The shortest edge comes before the first of them, and once one
    landmark reaches all others none is left."""
    return d.max(axis=1).min() - np.min(d, where=~np.eye(len(d), dtype=bool), initial=np.inf) > 2 * cover


def _ring(d, birth):
    """The cells of the loop closed by the edge of this length: the cheapest way back, by squared length, through edges that are not longer."""
    off = np.abs(d - birth)
    np.fill_diagonal(off, np.inf)
    i, j = np.unravel_index(np.argmin(off), off.shape)
    a = np.where(d <= d[i, j] * (1 + 1e-6), d * d, 0.0)
    a[i, j] = a[j, i] = 0.0
    back = dijkstra(csr_matrix(a), directed=False, indices=i, return_predecessors=True)[1]
    path = [int(j)]
    while path[-1] != i:
        if back[path[-1]] < 0:
            return None
        path.append(int(back[path[-1]]))
    return np.array(path) if len(path) > 3 else None


def _closest(y, points):
    """Index of the closest point for every cell."""
    index, half = np.empty(len(y), dtype=np.int64), squared_norm(points) / 2
    for sl in blocks(len(y), len(points)):
        index[sl] = np.argmin(half - y[sl] @ points.T, axis=1)
    return index


def _power(series, u):
    """Values of the power series in the rows of `series` at u."""
    out = series[:, -1]
    for c in series.T[-2::-1]:
        out = out * u + c
    return out


class _Curve:
    """Closed curve given by a Fourier series. Positions on it are exact: around each of GRID points the curve is its Taylor series."""

    def __init__(self, middle, wave, cosine, sine):
        order = np.arange(TERMS)
        scale = np.cumprod(np.maximum(order, 1.0))
        turn = 2 * np.pi * np.outer(np.arange(GRID) / GRID, wave)
        a, b, self.part = np.cos(turn), np.sin(turn), np.empty((TERMS, GRID, len(middle)))
        for r in order:
            rate = (2 * np.pi * wave[:, None])**r / scale[r]
            self.part[r] = a @ (cosine * rate) + b @ (sine * rate)
            a, b = -b, a                                        # a derivative turns every wave by a quarter
        self.part[0] += middle
        # Squared distance from the grid point, and squared speed, as power series.
        self.chord, self.pace = np.zeros((GRID, 2 * TERMS - 1)), np.zeros((GRID, 2 * TERMS - 3))
        term = self.part.transpose(1, 0, 2)
        product = term @ term.transpose(0, 2, 1)
        for r in order[1:]:
            self.chord[:, r + order[1:]] += product[:, r, 1:]
            self.pace[:, r + order[1:] - 2] += r * order[1:] * product[:, r, 1:]
        # Length along the curve: the integral of the speed, from its own Fourier series.
        k = np.arange(GRID // 2 + 1)
        speed = np.fft.rfft(np.linalg.norm(self.part[1], axis=1))
        self.length = float(speed[0].real) / GRID
        start = np.fft.irfft(np.r_[0.0, speed[1:] / (2j * np.pi * k[1:])], GRID)
        self.way = np.stack([np.arange(GRID) / GRID + (start - start[0]) / self.length]
                            + [np.fft.irfft(speed * (2j * np.pi * k)**r, GRID) / self.length / scale[r] / (r + 1) for r in order[:-1]], axis=1)

    def along(self, y):
        """Where on the curve the point closest to each cell lies, as a share of its length; the squared distance to it; and how much area, relative to a
        straight curve, a step of the curve covers at the cell: less than one inside a bend and more outside."""
        share, squared, area = np.empty(len(y)), np.empty(len(y)), np.ones(len(y))
        for sl in blocks(len(y), GRID):
            z = y[sl]
            k = _closest(z, self.part[0])
            # Half the squared distance between a cell and the curve near its grid point.
            series, off = self.chord[k] / 2, z - self.part[0, k]
            if len(z) < GRID * TERMS:
                series[:, :TERMS] -= (self.part[:, k].transpose(1, 0, 2) @ off[:, :, None])[:, :, 0]
            else:
                by = np.argsort(k, kind="stable")
                for cells in np.split(by, np.flatnonzero(np.diff(k[by])) + 1):
                    series[cells, :TERMS] -= off[cells] @ self.part[:, k[cells[0]]].T
            series[:, 0] = squared_norm(off) / 2
            slope = series[:, 1:] * np.arange(1, series.shape[1])
            bend = slope[:, 1:] * np.arange(1, slope.shape[1])
            u, new, best, live = np.zeros(len(z)), np.zeros(len(z)), np.full(len(z), np.inf), np.arange(len(z))
            while len(live):
                # Newton's method for the smallest distance; a cell leaves when it comes no closer to it.
                pull = _power(slope[live], new[live])
                closer = np.abs(pull) < best[live]
                live, pull = live[closer], pull[closer]
                u[live], best[live] = new[live], np.abs(pull)
                curved = _power(bend[live], u[live])
                pace_v = _power(self.pace[k[live]], u[live])
                safe_p = pace_v > np.abs(curved) / np.finfo(float).max
                area[sl.start + live] = np.divide(curved, pace_v, out=np.full_like(curved, np.inf), where=safe_p)
                step = np.where(curved > 0, pull / np.where(curved > 0, curved, 1.0), np.sign(pull))
                new[live] = np.clip(u[live] - step, -1 / GRID, 1 / GRID)
            share[sl], squared[sl] = _power(self.way[k], u) % 1.0, np.maximum(2 * _power(series, u), 0.0)
        return share, squared, area


def _along(y, corner):
    """Share of the length of a closed polygon at which each cell sits, and the squared distance to it."""
    side = np.roll(corner, -1, axis=0) - corner
    square = np.maximum(squared_norm(side), np.finfo(float).tiny)
    start = np.r_[0.0, np.cumsum(np.sqrt(square))]
    index = _closest(y, corner)
    squared, at = squared_norm(y - corner[index]), start[index]
    for k in ((index - 1) % len(corner), index):
        # The two sides that meet in the closest corner.
        part = np.clip(np.einsum("ij,ij->i", y - corner[k], side[k]) / square[k], 0.0, 1.0)
        off = squared_norm(y - corner[k] - part[:, None] * side[k])
        closer = off < squared
        at[closer] = (start[k] + part * np.sqrt(square[k]))[closer]
        squared[closer] = off[closer]
    return at / start[-1] % 1.0, squared


def _scatter(share, squared, tube, dims):
    """Variance per dimension across a ring in its typical cross-section, from the cells within `tube` of the curve.

    Half of the cells lie closer to the curve than the median of the chi-square distribution says. Every GRID step of the curve has one vote, so that a
    dense population beside the ring does not decide.
    """
    near = np.flatnonzero(squared <= tube * tube)
    near = near[np.argsort(squared[near], kind="stable")]
    step = (share[near] * GRID).astype(np.int64)
    vote = np.cumsum(1 / np.bincount(step)[step])
    half = squared[near[np.searchsorted(vote, vote[-1] / 2)]] if len(near) else np.inf
    return float(min(half / max(2 * gammaincinv(dims / 2, 0.5), np.finfo(float).tiny), tube * tube))


def _spline(u, z, vote, dims, waves, blur):
    """Periodic smoothing spline through the points z at the phases u: across an empty stretch it bends as little as it can.

    The phases are blurred by the scatter along the curve (standard deviation `blur`), which wipes out short waves. The stiffness maximizes the likelihood
    of points spread along a curve of its length, with scatter in `dims` dimensions across it, all splines averaged: a longer curve has the same points at
    lower density. None if the scatter wipes out every wave.
    """
    wave = np.arange(1, waves + 1)
    size = np.exp(-2 * (np.pi * blur * wave)**2) / wave**2

    def basis(u, order=0):
        turn, rate = 2 * np.pi * np.outer(u, wave) + order * np.pi / 2, (2 * np.pi * wave)**order * size
        return np.hstack([np.cos(turn) * rate, np.sin(turn) * rate])
    m, b = vote.sum(), basis(u)
    mean, middle, half = vote @ b / m, vote @ z / m, np.sqrt(vote)[:, None]
    z = half * (z - middle)
    left, root, right = np.linalg.svd(half * (b - mean), full_matrices=False)
    keep = root > root[0] * len(u) * np.finfo(float).eps
    if not keep.any():
        return None
    root, right, c = root[keep], right[keep], left[:, keep].T @ z
    power = root**2
    # One column for every stiffness that is tried.
    weight = root[:, None] / (power[:, None] + power)
    speed = basis(np.arange(GRID) / GRID, 1) @ right.T
    length = np.sqrt(sum((speed @ (weight * v[:, None]))**2 for v in c.T)).mean(axis=0)
    # The residual is a difference of sums of squares: below their rounding error it is zero.
    total = float(np.sum(z * z))
    rest = np.maximum(total - squared_norm(c) @ (weight * root[:, None]), m * np.finfo(float).eps * total)
    cost = m * np.log(length) + m * dims / 2 * np.log(rest) + (dims + 1) / 2 * np.log1p(power[:, None] / power).sum(axis=0)
    chosen = right.T @ (weight[:, [np.argmin(cost)]] * c)
    return _Curve(middle - mean @ chosen, wave, *(np.split(chosen, 2) * size[:, None]))


def _crest(y, corner, birth, tube, dims, noise):
    """Closed principal curve of a ring and the variance per dimension across it; None if there is none.

    It starts from the cheapest way around, `corner`, which runs along the inner edge of the ring. A cell of the ring lies off the curve by the length of an
    edge and by the scatter across it: their mean squares add, which gives the reach of a fit. Every GRID step of the curve has one vote: the mean of its
    cells. The curve is moved until it rests. The loop exists from the scale of its birth on, so no longer stretch of the curve may be without cells.
    Where a branch goes on beyond the ring the curve follows it: a mere meeting of branches is stretched until it tears.
    """
    # The curve begins at the corner farthest from the middle, whichever edge closed the loop.
    corner = np.roll(corner, -int(np.argmax(squared_norm(corner - corner.mean(axis=0)))), axis=0)
    length = np.linalg.norm(np.roll(corner, -1, axis=0) - corner, axis=1).sum()
    (share, squared), area = _along(y, corner), np.ones(len(y))
    scatter = max(noise, _scatter(share, squared, tube, dims))
    seen, shift = [], (np.arange(GRID) + GRID / 2) % GRID - GRID / 2

    def around(kernel, field):
        """Sums over the steps around every one."""
        return np.fft.irfft((np.fft.rfft(field.T) * np.conj(np.fft.rfft(kernel))), GRID).T
    # A curve that is not at rest moves by one step a round at least: after GRID rounds it would have been all the way round.
    for _ in range(GRID):
        reach = birth * birth + scatter * dims
        near = np.flatnonzero(squared < 2 * reach)
        # A cell counts for the two steps next to it, and half as much at the distance that is usual for a ring's cells, so that nothing jumps when the
        # curve moves a little. At the offset x, in units of the radius of a bend, a step covers the area 1 - x. With the weight 1 + x its cells count
        # 1 - x^2, the same on both sides: cells spread evenly never move the curve.
        low = np.floor(share[near] * GRID - 0.5)
        part = share[near] * GRID - 0.5 - low
        weight = (1 - squared[near] / (2 * reach)) * np.maximum(2 - np.maximum(area[near], 0.0), 0.0)
        total, mean, vote = np.zeros(GRID), np.zeros((GRID, y.shape[1] + 1)), np.zeros(GRID)
        for step, w in ((low, 1 - part), (low + 1, part)):
            # Phases are taken relative to the step, so that the two ends of the circle do not mix.
            offset, step = (share[near] * GRID - 0.5 - step) / GRID, step.astype(np.int64) % GRID
            total += np.bincount(step, w * weight, GRID)
            vote += np.bincount(step, w, GRID)
            mean += np.stack([np.bincount(step, w * weight * v, GRID) for v in (offset, *y[near].T)], axis=1)
        full = np.flatnonzero(total > 0)
        if len(full) < 4:
            return None
        # Along the curve the place of a cell is known to one scatter. A step takes its own cells and, with the weight of an average step, those within that
        # distance: the tip of a branch, which has many cells, keeps its place, and the top of a narrow bump, which has few, is filled in by its flanks.
        blur = np.sqrt(scatter) / length
        window = np.exp(-shift**2 / 2 / ((blur * GRID)**2 + 1 / 12))
        window /= window.sum()
        mean += around(window, mean)
        mean[:, 0] += around(window * shift, total) / GRID
        mean = mean[full] / (total + around(window, total))[full, None]
        # Every cell has one vote. Where they are dense, the cells within one scatter share as many votes as there are steps.
        vote = vote / np.maximum(around(window, vote), 1.0)
        curve = _spline((full + 0.5) / GRID + mean[:, 0], mean[:, 1:], vote[full], dims, min(len(corner), GRID) // 2, blur)
        if curve is None:
            return None
        share, squared, area = curve.along(y)
        scatter, length = max(noise, _scatter(share, squared, tube, dims)), curve.length
        reach = birth * birth + scatter * dims
        at = np.sort(share[squared < reach])
        # Between the ends of an edge the curve may bend: it is given one of its GRID steps at either end.
        if len(at) < 4 or np.max(np.diff(np.r_[at, at[0] + 1])) > birth / length + 2 / GRID:
            return None
        # The curve rests, or goes in circles between a few shapes that explain the cells equally well, when it is back where it has already been.
        if any(squared_norm(curve.part[0] - there).max() <= (length / GRID)**2 for there in seen):
            break
        seen.append(curve.part[0])
    # The curve must still lead once around the hole, as the way that it started from does.
    place = curve.along(corner)[0]
    turns = np.sum((np.roll(place, -1) - place + 0.5) % 1.0 - 0.5)
    return (curve, scatter, share, at, squared, reach) if round(abs(turns)) == 1 else None


def _parted(place, label, at, blur):
    """Whether a gap parts a ring. `place` and `label` hold place and group of its corners in their order, `at` the places of all its cells, which scatter
    carries as far as `blur` along it.

    Several gaps look like a density that jumps, and each is then explained by the others. So if the ring runs through several groups, every stretch from
    where one is densest to where the next is densest is asked for a gap, with its own cells alone. A gap cannot begin there, but it can at the median cell
    of two populations that were taken for one group. One stretch is as likely as another to show a gap: the mean of the odds decides.
    """
    steps = resolution(GRID, (blur, len(at)))
    count = np.bincount((at * steps).astype(np.int64) % steps, minlength=steps)
    if np.sum((np.roll(place, -1) - place + 0.5) % 1.0 - 0.5) < 0:
        place, label = place[::-1], label[::-1]
    new = np.flatnonzero(label != np.roll(label, 1))                                    # here another group begins, halfway from the corner before
    if len(new) < 2:
        return gap(count, blur * steps) > 0
    border = (place[new] - ((place[new] - place[new - 1] + 0.5) % 1.0 - 0.5) / 2) % 1.0
    # Nothing along the ring is finer than the scatter of the cells.
    away = (np.arange(steps) + steps / 2) % steps - steps / 2
    dense = np.fft.irfft(np.fft.rfft(count) * np.fft.rfft(np.exp(-away**2 / 2 / ((blur * steps)**2 + 1 / 12))), steps)
    step = (np.arange(steps) + 0.5) / steps
    middle = [step[np.argmax(np.where((step - a) % 1.0 < (b - a) % 1.0, dense, -np.inf))] for a, b in zip(border, np.roll(border, -1))]
    odds = [gap(count, blur * steps, (step - a) % 1.0 < (b - a) % 1.0) for a, b in zip(middle, np.roll(middle, -1))]
    return logsumexp(odds) > np.log(len(odds))


def detect_cycles(projection, *, tree=None, device="cpu", return_weight: bool = False, rings: list | None = None):
    """Number of closed loops, and the phase on the most evident one of every cell in a group that holds a loop (nan elsewhere).

    `tree` holds the groups of the cells, if they are known. When ``return_weight=True``, also
    returns the continuous loop-tube membership weight in ``[0, 1]`` derived from each cell's
    squared orthogonal distance to the certified loop spline relative to its tube radius ``reach``.
    `rings` takes the phases of all cells on every one of the loops (nan elsewhere).
    """
    n, w = len(projection.order), projection.reliability
    none = (0, np.full(n, np.nan), np.zeros(n, dtype=np.float64)) if return_weight else (0, np.full(n, np.nan))
    w = w[w > 0]
    if len(w) < 2:
        return none
    # Posterior mean positions: here the noise in each coordinate is known and smallest.
    y, first, copy = _sites(projection.scores, projection.reliability)
    m = len(y)
    if m < 4:
        return none
    looks = _looks(y, device)
    pick, d, cover = next(looks)
    if not _room(d, cover):
        # Cells without a middle fill all space between them, and then this is all there is to do.
        more = next(looks)
        if not _room(*more[1:]):
            return none
        looks = iter([more])
    holes, unsure = _holes(d, cover)
    if unsure:
        pick, d, cover = next(looks)
        holes, _ = _holes(d, cover)
    # Noise along the ring blurs a gap; across the ring it has this many dimensions of the same size, where it can be measured if it is not known.
    top = w.max()**2
    dims, noise = w @ w / top - 1, projection.noise * top
    if holes and tree is None:
        tree = groups(projection, device=device)
    if not holes:
        return none
    group, y = tree.likely(), host(y)

    def closed(hole):
        """The ring around a hole, if there is one: which groups it runs through, and the place, the distance from it and the reach of every cell on it."""
        birth, death, _ = hole
        path = _ring(d, birth)
        # Halfway to the middle of the hole the ring ends.
        fit = None if path is None else _crest(y, y[pick[path]], birth, max(birth, death / 2), dims, noise)
        if fit is None:
            return None
        curve, scatter, along, at, squared, reach = fit
        around = group[first[pick[path]]]
        return None if _parted(along[pick[path]], around, at, np.sqrt(scatter) / curve.length) else (around, along, squared, reach)
    count, phase, loop_w, through = 0, None, None, np.zeros(n, dtype=bool)
    for ring in share(closed, holes):
        if ring is None:
            continue
        around, along, squared, reach = ring
        through |= np.isin(group, around)
        count += 1
        if rings is not None:
            row = copy.reshape(-1)
            rings.append(np.where(np.isin(group, around) & (squared[row] <= reach), 2 * np.pi * along[row], np.nan))
        if reach > 0.0:
            lw_k = np.where(squared <= reach, 1.0, np.exp(-0.5 * (squared - reach) / reach))
        else:
            lw_k = np.ones_like(squared, dtype=np.float64)
        loop_w = lw_k if loop_w is None else np.maximum(loop_w, lw_k)
        if phase is None:
            phase = 2 * np.pi * along
    if not count:
        return none
    flat_copy = copy.reshape(-1)
    ph_out = np.where(through, phase[flat_copy], np.nan)
    if return_weight:
        lw_out = np.where(through, loop_w[flat_copy], 0.0)
        return count, ph_out, lw_out
    return count, ph_out
