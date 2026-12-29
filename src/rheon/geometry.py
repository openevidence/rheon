"""Centered, scale-free coordinates and their posterior noise model."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse

from . import _level
from .frame import pivot_basis, registered_order
from .tables import host, norms, on_device, peaks, products, scaled, sums, take


# Size of one temporary dense matrix, not a statistical sample size.
BLOCK_BYTES = 64 * 1024**2
MANY = 4096                         # cells: to find the nearest others of more than these again and again takes a large part of the time of a fit
EPS = np.finfo(np.float64).eps
SAME = 1 - float(np.sqrt(EPS))      # distances whose squares differ by less than this factor are equal but for rounding


def rows_per_block(columns: int, *, item_bytes: int = 8) -> int:
    return max(1, BLOCK_BYTES // (max(1, columns) * item_bytes))


def blocks(n: int, width: int, *, item_bytes: int = 8):
    step = rows_per_block(width, item_bytes=item_bytes)
    for start in range(0, n, step):
        yield slice(start, min(n, start + step))


def squared_norm(x: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", x, x)


def observations(x):
    """Check dimensions without requesting a full array from a backed matrix."""
    if sparse.issparse(x):
        if len(x.shape) != 2 or x.shape[0] == 0:
            raise ValueError("Expected a nonempty 2D array X of real observations")
        if getattr(x, "format", None) != "csr":
            x = x.tocsr()
        if x.dtype != np.float64:
            x = x.astype(np.float64, copy=False)
        if x.nnz and not np.isfinite(x.data).all():
            raise ValueError("Nonfinite observations are not supported")
        return x
    if not hasattr(x, "shape") or not hasattr(x, "dtype"):
        x = np.asarray(x)
    if len(x.shape) != 2 or x.shape[0] == 0 or x.dtype.kind not in "buif":
        raise ValueError("Expected a nonempty 2D array X of real observations")
    return x


def dense(x) -> np.ndarray:
    if sparse.issparse(x):
        x = x.toarray()
    out = np.asarray(x, dtype=np.float64, order="C")
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite observations are not supported")
    return out


def _canonical_axes(scores, axes: np.ndarray, values: np.ndarray, precision: float, visits):
    """Resolve each covariance multiplicity using a common observation flag, and turn every axis to the side of the cell farthest out."""
    unresolved = []
    breaks = np.flatnonzero(np.diff(values) < -precision) + 1
    for group in np.split(np.arange(len(values)), breaks):
        if len(group) < 2:
            continue
        lo, hi = group[0], group[-1]
        above = values[lo-1] - values[lo] if lo else np.inf
        below = values[hi] - (values[hi+1] if hi+1 < len(values) else 0.0)
        separation = min(above, below)
        unresolved.append((group, values[0] / separation))
        values[group] = np.mean(values[group])
    noise = float(np.median(values[2:])) if len(values) > 2 else 0.0
    # Fewer than two resolved axes define no pair of channels.
    if unresolved and values[1] > noise:
        spaces = np.arange(len(values))
        for tied, _ in unresolved:
            spaces[tied] = tied[0]
        known = host(scores)
        order, basis = registered_order(known, visits, spaces)
        turn = np.eye(len(values)) if basis is None else basis
        for tied, condition in unresolved:
            turn[:, tied] = turn[:, tied] @ pivot_basis(known @ turn[:, tied], order, known, condition)
        axes[:] = axes @ turn
        scores = products(scores, turn)
    sign = np.sign(peaks(scores)[0])
    axes *= sign
    return scaled(scores, sign, own=True)


@dataclass
class Projection:
    """Training coordinates in canonical row order, plus the feature map."""

    center: np.ndarray
    mantissa: float
    axes: np.ndarray
    values: np.ndarray
    scores: np.ndarray
    order: np.ndarray
    noise: float
    excess: np.ndarray | None = None
    exponent: int = 0
    measured_sites: int | None = None
    center_lo: np.ndarray | None = None

    @property
    def scale(self):
        """Rms length in observation units, even if not a normal double."""
        return np.ldexp(np.longdouble(self.mantissa), self.exponent)

    def standardize(self, x):
        return _scaled(dense(x), self.center, self.scale, self.center_lo)

    @property
    def reliability(self):
        excess = self.values - self.noise if self.excess is None else self.excess
        return np.maximum(0.0, excess) / self.values

    @property
    def concentration(self):
        """Resolved fraction of the squared mean displacement estimate.

        For a fixed Gaussian localization covariance S and n observations,
        the estimated trace has variance 2 tr(S²)/(n-1). Subtract the
        localization contribution to the squared mean, with the positive
        part giving the projection onto nonnegative power. This is a
        conditional reliability estimate, not a posterior probability.
        """
        variance = np.minimum(self.noise, self.values)
        power = (self.values @ self.reliability)**2
        if not power:
            return 0.0
        n = self.measured_sites if self.measured_sites is not None else len(self.order)
        error = 2 * (variance @ variance) / (n - 1)
        return max(0.0, 1.0 - error / power)

    def metric(self, scores=None):
        """Coordinates whose covariance is the positive excess over noise."""
        if scores is None:
            scores = self.scores
        # The zero-signal limit uses direct measurement distances,
        # not an all-pairs identification through an empty map.
        if not self.concentration:
            return scores
        w = self.reliability
        valid = np.flatnonzero(w > 0)
        return scaled(scores, np.sqrt(w[valid]), columns=valid)

    def resolved(self):
        """Coordinates shrunk by the O(d)-invariant Marchenko-Pastur left cell-score overlap (Gavish and Donoho)."""
        v, sigma2 = self.values, float(self.noise)
        if sigma2 <= 0.0 or not len(v) or not self.concentration:
            return self.metric()
        n = max(float(self.measured_sites if self.measured_sites is not None else len(self.order)), 1.0)
        is_tall = len(v) < int(round(n)) - 1
        if is_tall:
            gamma = float(len(v)) / n
        else:
            # Self-consistent Marchenko-Pastur bulk dispersion: Var(v_bulk) / Mean(v_bulk)^2 = gamma = n / d_amb.
            # Depends strictly on eigenvalues v (100% O(d)-rotation, zero-padding, and k-fold copy invariant).
            gamma = 1.0
            for _ in range(8):
                vb = v[v <= sigma2 * (1.0 + np.sqrt(gamma)) ** 2]
                if len(vb) < 4:
                    break
                mb = float(np.mean(vb))
                if mb <= 0.0:
                    break
                gamma = float(np.clip(float(np.var(vb)) / max(mb * mb, 1e-30), 1e-6, 1.0))
        above = v > sigma2 * (1.0 + np.sqrt(gamma)) ** 2
        if not np.any(above):
            return self.metric()
        va = v[above]
        b = va - sigma2 * (1.0 + gamma)
        ell = 0.5 * (b + np.sqrt(np.maximum(b * b - 4.0 * gamma * sigma2 * sigma2, 0.0)))
        ratio = sigma2 / np.maximum(ell, float(np.finfo(np.float64).tiny))
        # Left (cell-score) singular-vector overlap: long side (1.0) when d <= n, short side (gamma) when d > n.
        cell_ratio = (1.0 if is_tall else gamma) * ratio
        c_left2 = np.maximum(0.0, 1.0 - gamma * ratio * ratio) / (1.0 + cell_ratio)
        w_mmse = (ell / va) * c_left2
        pos = w_mmse > 0.0
        return scaled(self.scores, np.sqrt(w_mmse[pos]), columns=np.flatnonzero(above)[pos]) if np.any(pos) else self.metric()

    def transform(self, x):
        return self.standardize(x) @ self.axes

    def stored(self):
        """The same with all numbers on the host."""
        return replace(self, scores=host(self.scores))

    def inverse_rows(self, v: np.ndarray) -> np.ndarray:
        out = np.empty_like(v)
        out[self.order] = v
        return out


def _scaled(x, center, scale, center_lo=None):
    # Centering before rescaling avoids throwing away variation in a
    # small feature paired with a large but constant background.
    panel = x.astype(np.longdouble)
    panel -= center
    if center_lo is not None:
        panel -= center_lo
    panel /= scale
    return panel.astype(float)


def _ordered(x, ids):
    if isinstance(x, np.ndarray) or sparse.issparse(x):
        return dense(x[ids])
    # Read a whole slab sequentially whenever possible; backed stores
    # can require monotone indices for noncontiguous rows.
    if len(ids) == x.shape[0]:
        return dense(x[:])[ids]
    perm = np.argsort(ids, kind="stable")
    return dense(x[ids[perm]])[np.argsort(perm, kind="stable")]


def _spectrum(core, n, d):
    """Resolve singular values on the small triangular core."""
    from scipy.linalg import svd

    try:
        u, s, vt = svd(core, full_matrices=False, lapack_driver="gesdd")
    except np.linalg.LinAlgError:
        u, s, vt = svd(core, full_matrices=False, lapack_driver="gesvd")
    variance = s * s / n
    precision = max(n, d) * EPS * variance[0]
    keep = variance > precision
    return u, variance, vt, precision, keep


def _reduction(x, center, scale, order, center_lo=None):
    """Reduce the longer side by Householder QR without squaring condition.

    For each panel A=Q R, only R enters the parent factor. On the dual
    path the measured axes are left singular vectors, so retain the thin
    Q factors and apply their product to the final core eigenframe.
    """

    n, d = x.shape
    dual = d > n
    width = min(n, d)
    height = max(width, rows_per_block(width))

    def panel(sl):
        if dual:
            raw = dense(x[:, sl])[order]
            return _scaled(raw, center[sl], scale, None if center_lo is None else center_lo[sl]).T
        return _scaled(_ordered(x, order[sl]), center, scale, center_lo)

    def factor(start, end):
        if end - start <= height:
            a = panel(slice(start, end))
            children = None
        else:
            mid = (start + end) // 2
            top, left = factor(start, mid)
            bottom, right = factor(mid, end)
            a = np.vstack((top, bottom))
            children = (left, right, len(top))
        if not dual:
            return np.linalg.qr(a, mode="r"), None
        q, r = np.linalg.qr(a, mode="reduced")
        return r, (q, children)

    def lift(node, basis, start):
        q, children = node
        values = q @ basis
        if children is None:
            axes[start:start + len(values)] = values
            return start + len(values)
        left, right, length = children
        split = lift(left, values[:length], start)
        return lift(right, values[length:], split)

    try:
        # Independent Householder panels. Budget a slab for the source,
        # its extended-precision copy and QR work. A tree bounds memory
        # when all triangular factors together do not fit in one slab.
        unit = 2 * np.dtype(float).itemsize + np.dtype(np.longdouble).itemsize
        slab = max(width, rows_per_block(width, item_bytes=unit))
        pieces = (n + slab - 1) // slab
        if dual or pieces == 1 or pieces * width > slab:
            core, tree = factor(0, max(n, d))
        else:
            panels = (slice(i, min(i + slab, n)) for i in range(0, n, slab))
            parts = _slices(x, panels, lambda sl: np.linalg.qr(panel(sl), mode="r"))
            core = np.linalg.qr(np.vstack(parts), mode="r")
    finally:
        # A recursive closure references itself. Otherwise factor keeps
        # panel and the entire input alive until cyclic collection.
        del factor
    u, variance, vt, precision, keep = _spectrum(core, n, d)
    try:
        if dual:
            axes = np.empty((d, keep.sum()))
            lift(tree, u[:, keep], 0)
        else:
            axes = vt[keep].T.copy()
    finally:
        del lift  # Likewise for the returned axes.
    return variance[keep], axes, precision


def _slices(x, splits, work):
    """Apply independent complete slabs, yielding results in the original order.

    Limit concurrent workspace by balancing the number of live slabs
    against the number of waves of work. Do not ask a compressed or
    backed matrix to support concurrent reads. No reduction is split.
    """
    from math import isqrt
    from .device import share

    jobs = list(splits)
    if type(x) is not np.ndarray or len(jobs) < 2 or np.geterrcall() is not None:
        return list(map(work, jobs))
    return share(work, jobs, 1 + isqrt(len(jobs) - 1))


def tail_level(values, n):
    """The median variance of the axes beyond the first two, each counted by how well n observations resolve it."""
    tail = values[2:]
    if not len(tail):
        return 0.0
    mass = tail / (tail + tail.sum() / n)
    positions = np.cumsum(mass) - mass / 2
    target = mass.sum() / 2
    hi = int(positions.searchsorted(target))
    if not hi:
        return tail[0]
    fraction = (target - positions[hi-1]) / (positions[hi] - positions[hi-1])
    return tail[hi-1] + fraction * (tail[hi] - tail[hi-1])


def _beside(x, columns, other, k, weight, error, rows, device):
    """What is left of the variance along these columns once the k nearest others in the table `other` have told where a cell is. Only `rows` are asked, if
    they are given."""
    from .device import action
    from .graph import nearest

    weight = weight if rows is None else weight[rows] / weight[rows].sum()
    left = _level.beside(x, columns, other, k, weight, error, rows) if on_device(x) else None
    if left is not None:
        return left
    x, other = host(x)[:, columns], host(other)
    if rows is None:
        own, (near, squared) = x, nearest(other, k, device=device)
    else:
        own, (near, squared) = x[rows], nearest(other, k + 1, other[rows], device=device)
        others = near != rows[:, None]          # a cell finds itself, but for more copies along these axes than it asks for
        others[:, -1] &= others.sum(axis=1) <= k
        near, squared = near[others].reshape(-1, k), squared[others].reshape(-1, k)
    # Distances within rounding of each other are equal. Where all are, they tell nothing.
    told = np.maximum(0.0, squared[:, -1:] - squared - error)
    told /= np.maximum(told.sum(axis=1, keepdims=True), np.finfo(float).tiny)
    around = action(sparse.csr_matrix((told.ravel(), near.ravel(), np.arange(0, near.size + 1, k)), shape=(len(own), len(x)))) @ x
    return np.einsum("i,ik,ik->k", weight, own, own - around)


def unexplained(scores, noise=0.0, weight=None, *, rows=None, device="cpu"):
    """What is left of the variance along every axis once the nearest other cells along the other half of the axes have told where a cell is.

    The noise of a cell along one axis has nothing to do with its noise along the axes of the other half, by which its neighbors are found, nor with theirs. So
    the mean product of its place and that of its neighbors is no more than the variance of the signal, and what is left is no less than that of the noise. An
    axis counts for how near two cells are as far as it holds more than `noise`. A neighbor counts the less the farther it is, and the last one not at all: so
    it does not matter which of several at the same distance that is. If there are copies of a cell each is one row, and `weight` holds how many of all cells it
    stands for. If `rows` are given only these cells are asked, but all others can be their neighbors.
    """
    from .device import share

    n, d = scores.shape
    weight = np.full(n, 1.0 / n) if weight is None else weight
    left = sums(scores, scores, weight=weight)
    if n < 3 or d < 2:
        return left
    k = min(n - 1, int(np.ceil(np.log2(n))) + 1)
    sure = np.sqrt(np.maximum(0.0, left - noise) / np.maximum(left, np.finfo(float).tiny))

    def half(j):
        own, told = np.arange(j, d, 2), np.flatnonzero(sure[1 - j::2]) * 2 + 1 - j
        if len(told):
            other = scaled(scores, sure[told], columns=told)
            left[own] = _beside(scores, own, other, k, weight, 8 * (d + 2) * EPS * np.max(norms(other)), rows, device)
    share(half, (0, 1), 1 if on_device(scores) else None)
    return left


def noise_level(projection, visits=None, weight=None, *, device="cpu"):
    """The variance of the noise along an axis: that is all there is along most axes beyond the first two. Of as many clusters as there are axes no axis is
    noise, but along each of them the neighbors tell the cluster.

    Which cells are near is told by the axes that hold more than noise. Of d principal axes of nothing but noise the smallest has (1 - sqrt(d / n))^2 times its
    variance and the largest (1 + sqrt(d / n))^2 times (Marchenko and Pastur). So the level that is sought is needed to find it. Iteration starts from zero
    noise across every dataset size and settles to a fixed point within sampling precision. It is found
    again as long as it moves on by more than chance: n cells tell a variance to the share sqrt(2 / n) of it. If some cells stand for more than others, n is
    the number of equal ones that tell as much (Kish).

    It takes long to find the nearest others of many cells again and again. So some of them find a first level, from which all cells settle to their own.
    """
    from .support import _chart

    v, rows = projection.values, len(projection.scores)
    if not len(v):
        return 0.0
    n = rows if weight is None else 1.0 / (weight @ weight)
    # Of axes with nearly the same variance rounding decides which is which. So they are turned as for the evidence, before the halves are told apart.
    turned = _chart(replace(projection, noise=0.0, excess=v), visits).scores
    edge = np.sqrt(len(v) / n)

    def moved(found, some=None):
        left = np.sort(np.maximum(unexplained(turned, found * (1 + edge)**2, weight, rows=some, device=device)[2:], 0.0))[::-1]
        return float(tail_level(np.r_[v[:2], left], n)) if left.any() else 0.0

    def settled(found, close, some=None):
        last = None
        while True:
            now = moved(found, some)
            step, rate = now - found, 0.0
            if last is not None and found != last[0]:
                rate = (now - last[1]) / (found - last[0])
            if abs(step) <= close * found or last is not None and step * (last[1] - last[0]) < 0:
                return now
            # On to where this rate leads, if that is anywhere.
            nxt = now + (step * rate / (1 - rate) if 0 < rate < 1 else 0.0)
            last, found = (found, now), float(np.clip(nxt, 0.0, float(v.max())))

    chance = np.sqrt(2 / n)
    if rows <= MANY:
        return settled(0.0, chance)
    some = np.arange(rows // MANY, rows, rows // (MANY // 2))
    return settled(settled(0.0, np.sqrt(2 / len(some)), some), chance)


class _Cells:
    """All cells of a table: their center, their radial order, the scale, and their coordinates along any axes. `_project.Cells` is the same on the device."""

    def __init__(self, x):
        n, d = x.shape
        unit = np.dtype(np.longdouble).itemsize
        # A fixed reduction order makes the mean independent of the order
        # in which visits collapse to sites. Centering on an observed value
        # also makes a constant feature exactly zero before any squares.
        center_full = np.empty(d, dtype=np.longdouble)

        def center_panel(sl):
            columns = np.sort(dense(x[:, sl]), axis=0).astype(np.longdouble)
            offset = columns[n // 2].copy()
            columns -= offset
            center_full[sl] = offset + columns.mean(axis=0)

        _slices(x, blocks(d, n, item_bytes=unit), center_panel)
        center = center_full.astype(float)
        center_lo = (center_full - center.astype(np.longdouble)).astype(float)
        radii = np.empty(n, dtype=np.longdouble)

        def radius_panel(sl):
            centered = dense(x[sl]).astype(np.longdouble)
            centered -= center
            centered -= center_lo
            radii[sl] = squared_norm(centered)

        _slices(x, blocks(n, d, item_bytes=unit), radius_panel)
        self.x, self.center, self.center_lo, self.order = x, center, center_lo, np.argsort(radii, kind="stable")
        self.size, self.power = np.frexp(np.sqrt(np.mean(radii[self.order])))
        self.scale = np.ldexp(np.longdouble(float(self.size)), self.power)
        if not np.isfinite(self.scale):
            raise ValueError("Observation values exceed the floating point range")
        self.copies = self._arrange(radii[self.order])

    def _arrange(self, radii):
        """Put cells with the same radius in the order of their coordinates. How many copies of every cell there are: none for all but the first of them."""
        copies, same = np.ones(len(radii), dtype=np.int64), radii[1:] == radii[:-1]
        at = np.flatnonzero(np.r_[same, False] | np.r_[False, same])
        if len(at):
            rows = _ordered(self.x, self.order[at])
            by = np.lexsort((*rows.T[::-1], radii[at]))
            self.order[at], rows = self.order[at[by]], rows[by]
            first = np.flatnonzero(np.r_[True, (radii[at[1:]] != radii[at[:-1]]) | np.any(rows[1:] != rows[:-1], axis=1)])
            copies[at] = 0
            copies[at[first]] = np.diff(np.r_[first, len(at)])
        return copies

    def reduced(self):
        """The variances along the principal axes, the axes, and what of a variance is rounding."""
        return _reduction(self.x, self.center, self.scale, self.order, self.center_lo)

    def turned(self, axes, *, record=True):
        """The coordinates of all cells along these axes, and the sums of their squares."""
        x, order, center, center_lo, scale = self.x, self.order, self.center, self.center_lo, self.scale
        n, d = x.shape
        scores = np.empty((n, axes.shape[1])) if record else None

        def quotient(sl):
            # Materialize the high part only once, for both the row scores
            # and the unrounded Rayleigh quotients. An isolated axis changes
            # at most its sign under registration, leaving its square intact.
            raw = _ordered(x, order[sl]).astype(np.longdouble)
            raw -= center
            raw -= center_lo
            raw /= scale
            hi = raw.astype(float)
            raw -= hi
            lo = raw.astype(float)
            del raw
            high = np.matmul(hi, axes, out=scores[sl] if record else None)
            z = high.astype(np.longdouble)
            z += lo @ axes
            z *= z
            return z.sum(axis=0)

        power = np.zeros(axes.shape[1], dtype=np.longdouble)
        for part in _slices(x, list(blocks(n, d, item_bytes=2 * np.dtype(np.longdouble).itemsize)), quotient):
            power += part
        if record:
            # A copy has the same coordinates to the last bit, wherever in a block of rows it is multiplied.
            for i in np.flatnonzero(self.copies > 1):
                scores[i:i + self.copies[i]] = _scaled(_ordered(x, order[i:i + 1]), center, scale, center_lo) @ axes
        return scores, power


def project(x, *, visits=None, device="cpu") -> Projection:
    """Centered coordinates from all rows and all measured features."""
    from ._project import Cells

    x = observations(x)
    n, d = x.shape
    cells = Cells.of(x, device) or _Cells(host(x))
    order, mantissa, exponent = cells.order, float(cells.size), int(cells.power)
    if not cells.scale:
        return Projection(cells.center, 1.0, np.empty((d, 0)), np.empty(0), np.empty((n, 0)), order, 0.0, center_lo=cells.center_lo)
    values, axes, precision = cells.reduced()
    scores, power = cells.turned(axes)
    scores = _canonical_axes(scores, axes, values, precision, None if visits is None else visits[order])
    # Recompute the quotients after a rotation within a multiple eigenspace.
    if np.any(np.diff(values) == 0):
        power = cells.turned(axes, record=False)[1]
    center, center_lo, copies = cells.center, cells.center_lo, cells.copies
    del cells
    refined = power / (np.sum(axes.astype(np.longdouble) * axes, axis=0) * n)
    groups = np.flatnonzero(np.diff(values)) + 1
    for group in np.split(np.arange(len(values)), groups):
        refined[group] = np.mean(refined[group])
    # Copies of a cell have its noise as well. They are no neighbors that tell its place.
    one = np.flatnonzero(copies)
    p = Projection(center, mantissa, axes, refined.astype(float), scores, order, 0.0, None, exponent, len(one), center_lo)
    noise = noise_level(p if copies.all() else replace(p, scores=take(scores, one), order=order[one]), None if visits is None else visits[order][one],
                        None if copies.all() else copies[one] / n, device=device)
    return replace(p, noise=noise, excess=(refined - noise).astype(float))


def ranks(values, uncertainty):
    """Rank of each of these sorted values: one more than the number surely below it, and half of every other that rounding cannot tell from it.

    Every value is compared with the others themselves. A chain of close values does not make its two ends equal, however many cells there are.
    """
    if np.all(np.diff(values) > 2 * uncertainty):
        return np.arange(1.0, len(values) + 1)
    below = np.searchsorted(values, values - 2 * uncertainty, side="left")
    within = np.searchsorted(values, values + 2 * uncertainty, side="right")
    return (below + within + 1) / 2


def midrank(x, uncertainty=None, *, device="cpu"):
    """Empirical ranks for comparisons up to one full reduction error."""
    if uncertainty is None:
        gamma = len(x) * EPS / (1 - len(x) * EPS)
        uncertainty = gamma * np.max(abs(x))
    if device == "cuda":
        from . import _ordered

        result = _ordered.midrank(np.asarray(x), uncertainty, device)
        if result is not None:
            return result
    order = np.argsort(x, kind="stable")
    rank = np.empty(len(x))
    rank[order] = ranks(np.asarray(x)[order], uncertainty)
    return rank
