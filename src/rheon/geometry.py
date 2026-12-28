"""Centered, scale-free coordinates and their posterior noise model."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse

from .frame import pivot_basis, registered_order


# Size of one temporary dense matrix, not a statistical sample size.
BLOCK_BYTES = 64 * 1024**2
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


def _canonical_axes(scores: np.ndarray, axes: np.ndarray, values: np.ndarray,
                    precision: float, visits):
    """Resolve each covariance multiplicity using a common observation flag."""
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
        order, basis = registered_order(scores, visits, spaces)
        if basis is not None:
            axes[:] = axes @ basis
            scores[:] = scores @ basis
        for tied, condition in unresolved:
            rotation = pivot_basis(scores[:, tied], order, scores, condition)
            axes[:, tied] = axes[:, tied] @ rotation
            scores[:, tied] = scores[:, tied] @ rotation
    if len(values):
        def peaks(sl):
            return np.argmax(np.abs(scores[sl]), axis=0) + sl.start

        panels = list(blocks(len(scores), len(values)))
        cols = np.arange(len(values))
        if len(panels) * len(values) <= rows_per_block(1):
            index = np.stack(_slices(scores, panels, peaks))
            pick = np.argmax(np.abs(scores[index, cols]), axis=0)
            anchor = index[pick, cols]
        else:
            anchor = np.empty(len(values), dtype=np.intp)
            for sl in blocks(len(values), len(scores)):
                anchor[sl] = np.argmax(np.abs(scores[:, sl]), axis=0)
        sign = np.sign(scores[anchor, cols])
        axes *= sign
        scores *= sign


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

    @property
    def scale(self):
        """Rms length in observation units, even if not a normal double."""
        return np.ldexp(np.longdouble(self.mantissa), self.exponent)

    def standardize(self, x):
        return _scaled(dense(x), self.center, self.scale)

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
        valid = w > 0
        return scores[:, valid] * np.sqrt(w[valid])

    def transform(self, x):
        return self.standardize(x) @ self.axes

    def inverse_rows(self, v: np.ndarray) -> np.ndarray:
        out = np.empty_like(v)
        out[self.order] = v
        return out


def _scaled(x, center, scale):
    # Centering before rescaling avoids throwing away variation in a
    # small feature paired with a large but constant background.
    panel = x.astype(np.longdouble)
    panel -= center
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


def _reduction(x, center, scale, order):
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
            return _scaled(raw, center[sl], scale).T
        return _scaled(_ordered(x, order[sl]), center, scale)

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


def unexplained(scores, noise=0.0, share=None, *, device="cpu"):
    """What is left of the variance along every axis once the nearest other cells along the other half of the axes have told where a cell is.

    The noise of a cell along one axis has nothing to do with its noise along the axes of the other half, by which its neighbors are found, nor with theirs. So
    the mean product of its place and that of its neighbors is no more than the variance of the signal, and what is left is no less than that of the noise. An
    axis counts for how near two cells are as far as it holds more than `noise`. A neighbor counts the less the farther it is, and the last one not at all: so
    it does not matter which of several at the same distance that is. If there are copies of a cell each is one row, and `share` holds how many of all cells it
    stands for.
    """
    from .device import action
    from .graph import nearest

    n, d = scores.shape
    share = np.full(n, 1.0 / n) if share is None else share
    left = np.einsum("i,ij,ij->j", share, scores, scores)
    if n < 3 or d < 2:
        return left
    k = min(n - 1, int(np.ceil(np.log2(n))) + 1)
    sure = np.sqrt(np.maximum(0.0, left - (noise or 0.0)) / np.maximum(left, np.finfo(float).tiny))
    for j in (0, 1):
        own = scores[:, j::2]
        told = np.flatnonzero(sure[1 - j::2]) * 2 + 1 - j
        if not len(told):
            continue
        other = scores[:, told] * sure[told]
        near, squared = nearest(other, k, device=device)
        # Distances within rounding of each other are equal. Where all are, they tell nothing.
        error = 8 * (d + 2) * EPS * np.max(squared_norm(other))
        weight = np.maximum(0.0, squared[:, -1:] - squared - error)
        weight /= np.maximum(weight.sum(axis=1, keepdims=True), np.finfo(float).tiny)
        around = action(sparse.csr_matrix((weight.ravel(), near.ravel(), np.arange(0, n * k + 1, k)), shape=(n, n)), device) @ own
        left[j::2] = np.einsum("i,ik,ik->k", share, own, own - around)
    return left


def noise_level(projection, visits=None, share=None, *, device="cpu"):
    """The variance of the noise along an axis: that is all there is along most axes beyond the first two. Of as many clusters as there are axes no axis is
    noise, but along each of them the neighbors tell the cluster.

    Which cells are near is told by the axes that hold more than noise. Of d principal axes of nothing but noise the smallest has (1 - sqrt(d / n))^2 times its
    variance and the largest (1 + sqrt(d / n))^2 times (Marchenko and Pastur). The fixed-point iteration begins from zero noise for every dataset size and
    iterates until the noise level changes by less than the sqrt(2 / n_eff) sampling precision (using Kish effective unique-site count for exact copy invariance).
    """
    from .support import _chart

    v = projection.values
    if not len(v):
        return 0.0
    # Effective unique-site count (Kish n_eff) is strictly invariant under k-fold duplication of X.
    if share is None:
        n_eff = float(len(projection.scores))
    else:
        s_arr = np.asarray(share, dtype=np.float64)
        n_eff = 1.0 / max(float(s_arr @ s_arr), np.finfo(float).tiny)
    n_int = max(1, int(round(n_eff)))
    # Of axes with nearly the same variance rounding decides which is which. So they are turned as for the evidence, before the halves are told apart.
    turned = _chart(replace(projection, noise=0.0, excess=v), visits).scores
    edge = np.sqrt(len(v) / n_eff)

    def level(noise=0.0):
        left = np.sort(np.maximum(unexplained(turned, noise, share, device=device)[2:], 0.0))[::-1]
        return float(tail_level(np.r_[v[:2], left], n_int)) if left.any() else 0.0

    # Single unified zero-noise starting iterate across all sample sizes (zero size-threshold cliffs).
    found, step = 0.0, 0.0
    while True:
        before, found = found, level(found * (1 + edge)**2)
        if abs(found - before) <= np.sqrt(2 / n_eff) * before or (found - before) * step < 0:
            return found
        step = found - before


def project(x, *, visits=None, device="cpu") -> Projection:
    """Centered coordinates from all rows and all measured features."""
    x = observations(x)
    n, d = x.shape
    unit = np.dtype(np.longdouble).itemsize
    # A fixed reduction order makes the mean independent of the order
    # in which visits collapse to sites. Centering on an observed value
    # also makes a constant feature exactly zero before any squares.
    center = np.empty(d)

    def center_panel(sl):
        columns = np.sort(dense(x[:, sl]), axis=0).astype(np.longdouble)
        offset = columns[n // 2].copy()
        columns -= offset
        center[sl] = offset + columns.mean(axis=0)

    _slices(x, blocks(d, n, item_bytes=unit), center_panel)
    radii = np.empty(n, dtype=np.longdouble)

    def radius_panel(sl):
        centered = dense(x[sl]).astype(np.longdouble)
        centered -= center
        radii[sl] = squared_norm(centered)

    _slices(x, blocks(n, d, item_bytes=unit), radius_panel)
    order = np.argsort(radii, kind="stable")
    size, power = np.frexp(np.sqrt(np.mean(radii[order])))
    scale = np.ldexp(np.longdouble(float(size)), power)
    if not np.isfinite(scale):
        raise ValueError("Observation values exceed the floating point range")
    if scale == 0:
        return Projection(center, 1.0, np.empty((d, 0)), np.empty(0),
                          np.empty((n, 0)), order, 0.0)
    values, axes, precision = _reduction(x, center, scale, order)
    scores = np.empty((n, len(values)))

    def quotient(sl, record=True):
        # Materialize the high part only once, for both the row scores
        # and the unrounded Rayleigh quotients. An isolated axis changes
        # at most its sign under registration, leaving its square intact.
        raw = _ordered(x, order[sl]).astype(np.longdouble)
        raw -= center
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

    panels = list(blocks(n, d, item_bytes=2 * unit))
    sums = _slices(x, panels, quotient)
    # Enforce bit-for-bit identical scores for bit-for-bit identical rows regardless of BLAS SIMD blocking.
    copies = np.ones(n, dtype=np.int64)     # of every cell; none for all but the first of them
    if n > 1 and len(values):
        ord_rad = radii[order]
        ties = np.flatnonzero(ord_rad[1:] == ord_rad[:-1])
        if len(ties):
            splits = np.flatnonzero(np.diff(ties) > 1) + 1
            for run in np.split(ties, splits):
                lo, hi = int(run[0]), int(run[-1]) + 2
                rows_ord = order[lo:hi]
                sub_x = dense(_ordered(x, rows_ord))
                _, inv_u = np.unique(sub_x, axis=0, return_inverse=True)
                lex = np.argsort(inv_u, kind="stable")
                order[lo:hi] = rows_ord[lex]
                sub_x = sub_x[lex]
                scores[lo:hi] = scores[lo:hi][lex]
                inv_u = inv_u[lex]
                counts_u = np.bincount(inv_u)
                for uid in np.flatnonzero(counts_u > 1):
                    members = np.flatnonzero(inv_u == uid)
                    rep_row = _scaled(sub_x[members[0]:members[0] + 1], center, scale)
                    scores[lo + members] = rep_row @ axes
                    copies[lo + members] = 0
                    copies[lo + members[0]] = len(members)
    _canonical_axes(scores, axes, values, precision, None if visits is None else visits[order])

    # Recompute the quotients after a rotation within a multiple
    # eigenspace. Retain the exactly pooled public scores above.
    if np.any(np.diff(values) == 0):
        sums = _slices(x, panels, lambda sl: quotient(sl, record=False))
    numerator = np.zeros(len(values), dtype=np.longdouble)
    for part in sums:
        numerator += part
    denominator = np.sum(axes.astype(np.longdouble) * axes, axis=0)
    refined = numerator / (denominator * n)
    groups = np.flatnonzero(np.diff(values)) + 1
    for group in np.split(np.arange(len(values)), groups):
        refined[group] = np.mean(refined[group])
    # Copies of a cell have its noise as well. They are no neighbors that tell its place.
    one = slice(None) if copies.all() else np.flatnonzero(copies)
    p = Projection(center, float(size), axes, refined.astype(float), scores, order, 0.0, None, int(power))
    noise = noise_level(replace(p, scores=scores[one]), None if visits is None else visits[order][one],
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
