"""Certification that a trajectory is common to orthogonal views.

In each view walkers move over the shared observation index. From every cell one walker leaves in each of the two views, and what their end points have in
common measures the order that both coordinate blocks share. What a single common exposure signal explains is taken off, and so is what two views share
that only have the same centers.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cache, partial

import numpy as np

from ._order_bounds import for_order
from .conditional import Pieces
from .device import cuda_array, share
from ._cosine import Coordinates, factor
from .gaps import averaged, groups, together
from .geometry import EPS, Projection, blocks, midrank, project, rows_per_block, squared_norm
from .graph import lifetime, tract_size
from .spectral import SMALL
from .walk import Carried, ChebyshevRest, Modes, Rest, View, Walk, _ChebyshevTraceBasis, probes


@dataclass(frozen=True)
class Support:
    """Evidence for an order in bits: the largest of any cell, and in `evidence` that of every cell. A cell with less than one bit is static.

    The other numbers describe the comparison of the largest group looked at: `common` is the share of what the walkers of both views carry to the end of
    their lives that they have in common, `effective_rank` the number of motions it is spread over, `nuisance_share` the part of the overlap that exposure
    explains, `modes` the modes resolved. `groups` counts the groups that are more likely apart than not.
    """

    bits: float
    lower: float
    upper: float
    modes: int
    common: float
    exposure_reliability: float
    nuisance_share: float = 0.0
    effective_rank: float = 0.0
    groups: int = 1
    evidence: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def active(self) -> bool:
        return bool(self.lower >= 1.0)


@dataclass
class Instruments:
    left: np.ndarray | None
    right: np.ndarray | None
    inverse: np.ndarray
    baseline: float
    reliability: float
    ambiguity: float
    energy_error: float = 0.0
    table: Coordinates | None = None
    told: float = 1.0

    @property
    def contrasts(self):
        if self.table is not None:
            return np.column_stack(tuple(self.table.panels()))
        return np.column_stack((self.left, self.right))

    def contraction(self, a, b, product):
        """What exposure explains of the overlap of two walks, and how much the modes left out may change that."""
        size = len(self.inverse)
        left, right = slice(0, size), slice(size, 2 * size)

        def carried(walk):
            """Every contrast in the kept modes at the end of the walk, less its part in a walk without a direction; its length, and that of what is left out."""
            onto, flat = walk.modes.onto, walk.flat / walk.room
            part = walk.weights[:, None] * onto
            length = np.einsum("ij,ij->j", part, walk.modes.gram @ part - 2 * flat * onto) + flat**2
            return part, flat, np.sqrt(np.maximum(0.0, length)), np.sqrt(walk.modes.stray.bounds(2 * walk.half)[2]) + walk.more_trace[2] / walk.room

        (x, f, wide, off), (y, g, long, out) = carried(a), carried(b)
        paired = self.table.paired if self.table is not None else np.einsum("ij,ij->j", self.left, self.right)
        both = f * g * paired
        value = radius = 0.0
        for one, other in ((left, right), (right, left)):
            value += np.einsum("ij,ij->j", x[:, one], product @ y[:, other]) + both
            value -= g * np.einsum("ij,ij->j", x[:, one], a.modes.onto[:, other]) + f * np.einsum("ij,ij->j", b.modes.onto[:, one], y[:, other])
            radius += off[one] * (long[other] + out[other]) + wide[one] * out[other]
        return float(self.inverse @ value) / 2, float(self.inverse @ radius) / 2

    def contracted_twice(self, a, b):
        """What exposure on one side and on the other explains of it together, and how much the modes left out may change that."""
        size = len(self.inverse)
        left, right = slice(0, size), slice(size, 2 * size)
        paired = self.table.paired if self.table is not None else np.einsum("ij,ij->j", self.left, self.right)

        def inside(walk):
            onto, rest = walk.modes.onto, np.sqrt(walk.modes.stray.bounds(walk.half)[2])
            return (walk.weights[:, None] * onto[:, right]).T @ onto[:, left] - np.diag(walk.flat / walk.room * paired), np.outer(rest[right], rest[left])

        (x, f), (y, g) = inside(a), inside(b)
        both = np.outer(self.inverse, self.inverse)
        return float(np.sum(both * x * y.T)), float(np.sum(both * (np.abs(x) * g.T + f * np.abs(y.T) + f * g.T)))

    def split(self, a, b, product, overlap):
        """The part of an overlap that exposure explains, and what is left if it is taken out of both walks, each for the three bounds of the overlap.

        Let Q project on exposure through its two readings. Of the overlap tr(AB) it explains tr(QAB) = x tr(AB), and tr((1 - Q) A (1 - Q) B) is left: the
        share 1 - 2 x + y with tr(QAQB) = y tr(AB). For a single motion that is (1 - x)^2, but 1 - x if exposure is one of several motions. A Q that knows
        nothing is on average a multiple of the identity, `baseline`: only what it does beyond that counts.
        """
        if not len(self.inverse):
            return [(0.0, 1.0)] * 3
        (once, r), (twice, t), chance = self.contraction(a, b, product), self.contracted_twice(a, b), self.baseline
        found = []
        # Where there may be no overlap all of it may be exposure, but the best guess is that nothing needs to be explained.
        for o, sign, none in zip(overlap, (1, 0, -1), ((1.0, 0.0), (0.0, 1.0), (0.0, 1.0))):
            if o > 0:
                x, y = (once + sign * r) / o, (twice - sign * t) / o
                share = float(np.clip((x - chance) / (1 - chance), 0, 1))
                none = share, max(0.0, 1 - 2 * share + float(np.clip((y - 2 * chance * x + chance**2) / (1 - chance)**2, 0, share)))
            found.append(none)
        return found


def _ambiguity(scores, values, noise, whole=None):
    """How surely the cells lie on a sphere in the directions where only noise is left.

    On a sphere ||x||^2 = a + b'x, as it is for binary counts, and that alone ties the radius in one view to the radius in the other: a single motion that
    both share may then be no more than exposure. Project out the linear part and compare what varies in the squared radius to the variance 2 sum(v_j^2) of
    Gaussian noise. The squared deficit is a continuous measure, not a p-value.

    So few cells that no direction is left always lie on a sphere, which tells nothing. For a group in larger data `whole` then tells how surely all cells do,
    since they are measured alike. Else it may be so.
    """
    n, d = scores.shape
    variance = np.minimum(values, noise)
    if not variance.any():
        return 0.0
    # Having fitted the mean, covariance spectrum and affine radius,
    # n-1-d residual directions remain. Conditional on that spectrum,
    # fourth and sixth moments of an orthogonal frame give the exact
    # finite-sample trace floor below.
    if n - 1 <= d:
        return 1.0 if whole is None else whole()
    spread = variance @ variance - variance.sum()**2 / (n + 1)
    floor = 2 * n * (n - 1 - d) / (n + 3) * spread
    energy = squared_norm(scores)
    energy -= energy.mean()
    center = (energy @ scores) / (2 * n * values)
    energy -= scores @ (2 * center)
    deficit = max(0.0, 1.0 - float(energy @ energy) / floor)**2
    return float(deficit / (1.0 + (variance @ (center * center)) / (values.sum() * variance.sum())))


def _contrasts(energy, dimension, uncertainty, *, use_torch=False):
    """Cosine modes of the empirical quantile, quotienting tied ranks."""
    n = len(energy)
    if not np.ptp(energy):
        return np.empty((n, 0))
    phase = (midrank(energy, uncertainty) - 0.5) * (np.pi / n)
    if use_torch:
        import torch

        with torch.no_grad():
            ph_g = torch.as_tensor(np.ascontiguousarray(phase), dtype=torch.float64, device="cuda")
            ks = torch.arange(1, dimension + 1, dtype=torch.float64, device="cuda")
            x_g = torch.cos(ph_g[:, None] * ks[None, :])
            x_g.sub_(x_g.mean(dim=0, keepdim=True))
            # Tall-skinny SVD via GPU QR (O(n d^2)) + tiny (d x d) SVD -> 200x faster than CPU SVD, exact FP64!
            q_g, r_g = torch.linalg.qr(x_g, mode="reduced")
            u_r, s_g, _ = torch.linalg.svd(r_g, full_matrices=False)
            s_np = s_g.cpu().numpy()
            keep = s_np > n * EPS * s_np[0]
            if not keep.any():
                return np.empty((n, 0))
            keep_g = torch.as_tensor(np.flatnonzero(keep), dtype=torch.long, device="cuda")
            return (q_g @ u_r[:, keep_g]).cpu().numpy()
    x = np.cos(np.outer(phase, np.arange(1, dimension + 1)))
    x -= x.mean(axis=0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, s > n * EPS * s[0]]


def _told(place, energy, uncertainty):
    """The share of the exposure that the place on an axis tells.

    Both energies measure the exposure, with errors that are independent. So their covariance is its variance, and what their means over the tracts along
    the axis have in common, beyond what they have by chance, is the part that goes with the place. If the noise is the same everywhere both are nothing but
    error, and so is a part of it. So either is shrunk by its own error (James and Stein): n cells give two unit vectors that have nothing in common a
    product of variance 1 / n. Where no noise is left to be seen, nothing speaks against an exposure.
    """
    if not all(np.ptp(e) for e in energy):
        return 1.0
    n = len(place)
    by, start = np.argsort(place, kind="stable"), np.arange(0, n, tract_size(n))
    first, second = (_direction(midrank(e, uncertainty))[by] for e in energy)
    whole, tracts = float(first @ second), len(start)
    ordered = np.asarray(place, dtype=np.float64)[by]
    tol = (n * EPS / (1 - n * EPS)) * float(np.max(np.abs(ordered))) if n else 0.0
    first_t, second_t = first, second
    if n > 1 and np.any(np.diff(ordered) <= tol):
        cuts = np.flatnonzero(np.diff(ordered) > tol) + 1
        starts = np.r_[0, cuts]
        lens = np.diff(np.r_[starts, n])
        if np.any(lens > 1):
            first_t = np.repeat(np.add.reduceat(first, starts) / lens, lens)
            second_t = np.repeat(np.add.reduceat(second, starts) / lens, lens)
    apart = float(np.add.reduceat(first_t, start) @ (np.add.reduceat(second_t, start) / np.diff(np.r_[start, n])))
    apart = (apart * (n - 1) - whole * (tracts - 1)) / max(n - tracts, 1)
    if min(whole, apart) <= 0:
        return 0.0
    return apart / max(whole, apart) * max(0.0, 1 - (tracts - 1) / (n * apart)**2) * max(0.0, 1 - 1 / (n * whole**2))


def _instruments(scores, values, noise, k, *, cp=None, device="cpu", whole=None):
    """Paired energy instruments from the two coordinate parities.

    Under isotropic Gaussian noise, coordinates beyond the leading pair have
    expected weighted squared-energy variance 2 sum a_j^2 where a_j = min(1,
    noise/v_j)^2. Subtract this expectation from the observed variance.
    The remaining share of variance estimates exposure reliability. `whole`
    is for groups too small to tell whether they lie on a sphere.
    """
    n = len(scores)
    base = np.maximum(values, noise)
    weights = np.minimum(1.0, noise / values)**2 / base
    weights[:2] = 0.0
    a = weights * values
    power = scores**2
    power *= weights
    energy = [power[:, j::2].sum(axis=1) for j in (0, 1)]
    total = sum(energy)
    spread = float(total.var())
    r = max(0.0, 1.0 - 2.0 * (a @ a) / spread) if spread else 0.0
    # One independent contrast per diffusive width sqrt(t) in tract units.
    dimension = int(np.ceil(k / np.sqrt(lifetime(n))))
    # Propagate a one-reduction error through the standardized quadratic
    # energy before assigning ranks.
    unit = max(scores.shape) * EPS
    gamma = unit / (1 - unit)
    radius = gamma * np.sqrt(squared_norm(scores).max())
    relative = 1.0 / base
    if noise:
        relative += 2 * (values >= noise) * (relative + 1.0 / noise)
    relative *= gamma * values.max()
    error = (gamma * total.max() + (power @ relative).max()
             + 2 * radius * np.sqrt((power @ weights).max())
             + radius**2 * weights.max())
    del power
    # Permuting orthonormal centered contrasts gives variance 1/(n-1)
    # per entry, hence dimension/(n-1) per column of the cross product.
    floor = np.sqrt(dimension / (n - 1))
    table = None
    if cp is not None and n > rows_per_block(dimension):
        table = factor(cp, energy, dimension, error, floor)
    if table is None:
        use_torch = False
        if cp is None and device == "cuda" and n > rows_per_block(dimension):
            try:
                import torch

                use_torch = bool(torch.cuda.is_available())
            except ImportError:
                use_torch = False
        u, v = (_contrasts(z, dimension, error, use_torch=use_torch) for z in energy)
        if use_torch and u.shape[1] and v.shape[1]:
            import torch

            with torch.no_grad():
                u_g = torch.as_tensor(np.ascontiguousarray(u), dtype=torch.float64, device="cuda")
                v_g = torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float64, device="cuda")
                cross = (v_g.T @ u_g).cpu().numpy()
                left, s, right = np.linalg.svd(cross, full_matrices=False)
                first = (u_g @ torch.as_tensor(np.ascontiguousarray(right.T), dtype=torch.float64, device="cuda")).cpu().numpy()
                second = (v_g @ torch.as_tensor(np.ascontiguousarray(left), dtype=torch.float64, device="cuda")).cpu().numpy()
                del u_g, v_g
        else:
            left, s, right = np.linalg.svd(v.T @ u, full_matrices=False)
            first, second = u @ right.T, v @ left
    else:
        first = second = None
        s = table.paired
    inverse = np.where(s > floor, s / (s * s + floor * floor), 0.0)
    baseline = float((s * inverse).sum() / (n - 1))
    return Instruments(first, second, inverse, baseline, r, _ambiguity(scores, values, noise, whole), error, table, _told(scores[:, 0], energy, error)), total


def _bits(common, rank):
    """What `rank` motions tell if both walks have this share in common."""
    return np.inf if common >= 1 else float(-0.5 * rank * np.log1p(-max(0.0, common)) / np.log(2))


def _overlap(a, b, product, crossing):
    """What two walks share beyond chance: at least, best guess and at most; and the last two for the part that the modes left out have in it.

    `product` holds the products of the kept modes, and `crossing` what the modes left out in one view have of those kept in the other. What is left out in
    both views can only add to that: the largest weight in one times the trace of the other, and no more than the product of the norms. By chance alone two
    walks overlap as if one had no direction.
    """
    seen = float(a.weights @ product**2 @ b.weights)
    least, guess, most = (float(b.weights @ x + a.weights @ y) for x, y in zip(crossing[0].bounds(a.half), crossing[1].bounds(b.half)))
    most += min(a.error * b.error, a.top * b.more_trace[2], b.top * a.more_trace[2])
    chance = [(a.flat + x) * (b.flat + y) / a.room for x, y in zip(a.more_trace, b.more_trace)]
    return (seen + least - chance[2], seen + guess - chance[1], seen + most - chance[0]), (guess, most)


def _alignment(a, b, overlap):
    """Cosine between two walks and the number of motions in them, for the same three bounds."""
    found = []
    for bound, dot in zip((2, 1, 0), overlap):
        scale, rank = 1.0, 1.0
        for walk in (a, b):
            # The norm is largest with the most power and the least of it flat.
            scale *= walk.norm(bound, 2 - bound)
            rank *= (walk.trace + walk.more_trace[2 - bound]) / walk.norm(bound) if walk.norm(bound) else 0.0
        found.append((min(1.0, dot / scale) if scale else float(bound == 0 and dot > 0), min(a.room, rank)))
    return found


def _leading(a, b, product, guess, more):
    """The share of the overlap that the single motion with the largest part of it holds, for the same three bounds in reverse. Of the overlap the modes left
    out hold `more` at most."""
    product = np.sqrt(a.weights)[:, None] * product * np.sqrt(b.weights)
    total = squared_norm(product).sum()
    if not total:
        return float(more > 0), 0.0, 0.0
    top = min(np.linalg.svd(product, compute_uv=False)[0]**2, total)
    return (top + more) / (total + more), top / (total + guess), top / (total + more)


def _compare(modes, lives, instrument, weight, centers, product):
    """What the end points of two walkers from the same cell, one in each view, have in common.

    For a single motion the squared correlation of the end points is O^2 (e_a e_b)^T, O the product of the two modes and e^(T/2) what is left of each: the
    cosine of the two walks times the square of how much of the slowest motion survives in both. If exposure explains the share x of the correlation O, which
    includes the leading motion as far as it may be exposure, then (1 - x)^2 of its square is left.
    """
    a, b = (Walk.of(m, life) for m, life in zip(modes, lives))
    overlap, unseen = _overlap(a, b, product, [m.crossing for m in modes])
    leading = _leading(a, b, product, *unseen) if instrument.ambiguity else (0.0,) * 3
    share, remains = zip(*((1 - (1 - x) * (1 - instrument.ambiguity * y), left * (1 - instrument.ambiguity * y)**2)
                           for (x, left), y in zip(instrument.split(a, b, product, overlap), leading)))

    def evidence(a, b, overlap, tops):
        """Bits, common share and number of motions: at least, best guess and at most."""
        found = []
        for left, top, (cosine, rank) in zip(remains, tops, _alignment(a, b, overlap)):
            common = weight * top**2 * left * cosine
            found.append((_bits(common, rank), common, rank))
        return found

    found = evidence(a, b, overlap, (a.slowest * b.slowest,) * 3)
    _, common, rank = found[1]
    bits = [b for b, _, _ in found]
    if centers is not None and centers.weight:
        first, second = centers.within(a), centers.within(b)
        overlap, _ = _overlap(first, second, product - modes[0].shadow.T @ modes[1].shadow, [m.inside for m in modes])
        top = first.slowest * second.slowest
        tops = top, top, (first.slowest + first.top) * (second.slowest + second.top)
        bits = [centers.average(x, y) for x, (y, _, _) in zip(bits, evidence(first, second, overlap, tops))]
    return Support(bits[1], bits[0], bits[2], min(len(a.weights), len(b.weights)), max(0.0, common), instrument.reliability, share[1], rank)


def _direction(x):
    x -= x.mean()
    length = np.linalg.norm(x)
    return x / length if length else x


def _responses(scores, energy, uncertainty, *, device="cpu"):
    """The correlation of the exposure with the place on every axis, both by rank."""
    target = _direction(midrank(energy, uncertainty, device=device))

    def axis(column):
        return float(np.sum(target * _direction(midrank(column, device=device))))

    return np.array(share(axis, scores.T, 1 if device == "cuda" else None))


def _response(response, power, r, n):
    """Rank-one response to exposure measured through noisy energy."""
    bias = 1.0 / (n - 1)
    fraction = (power @ (response**2 - bias)) / power.max()
    return float(np.clip(fraction * r / (r * r + 2 * bias), 0, 1))


def _bounded_weights(energy: np.ndarray, w_n: np.ndarray, n_eff: float) -> np.ndarray:
    """Smooth zero-trimming fourth-order bounded-influence weights over all n sites.

    Uses the upper tail quantile at mass k_log / n_eff (k_log = log2(n_eff)) with scale
    S = 2 * k_log * q_tail, giving single-outlier worst-case influence on E[E^2] bounded by
    (S^2 / 2) / n_eff = O((log n_eff)^2 / n_eff) -> 0 while leaving continuous heavy tails
    and >= log2(n_eff)-cell populations unclipped. Exact k-fold copy-invariant via Kish n_eff.
    """
    n_rows = len(energy)
    if n_rows <= 3 or n_eff <= 2.0:
        return w_n
    n_scale = max(n_eff, float(n_rows))
    k_log = float(np.log2(n_scale))
    q_tail = max(0.5, 1.0 - k_log / n_scale)
    ord_e = np.argsort(energy, kind="mergesort")
    cs_e = np.cumsum(w_n[ord_e])
    s_bulk = float(energy[ord_e[min(int(np.searchsorted(cs_e, q_tail * cs_e[-1])), n_rows - 1)]])
    if s_bulk > 0.0:
        scale = 2.0 * k_log * s_bulk
        w_c = w_n / (1.0 + (energy / scale) ** 4)
        w_sum = float(w_c.sum())
        if w_sum > 0.0:
            return w_c / w_sum
    return w_n


def _posterior_view(projection, cols, exposure, visits=None):
    """Shrink row energy toward its expectation with uncertainty in scale. Also tell that energy, the share of rows that fill the view, and the largest gain."""
    w = projection.reliability[cols]
    z = projection.scores[:, cols] * w
    variances = projection.values[cols] * (w * w)
    power = variances.sum()
    energy = squared_norm(z)
    # Smooth bounded-influence Cauchy total-leverage weighting over all n sites (zero trimming,
    # zero constants, exact k-fold copy invariance via Kish n_eff): c_i = w_i / (1 + (E_i / (n_eff * med))^3)
    # makes the influence function c_i * E_i^2 strictly bounded as E_i -> inf without dropping any cell.
    n_rows = len(energy)
    w_raw = np.ones(n_rows, dtype=np.float64) if visits is None else np.asarray(visits, dtype=np.float64)
    w_tot = float(w_raw.sum())
    w_n = (w_raw / w_tot) if w_tot > 0.0 else np.full(n_rows, 1.0 / max(n_rows, 1))
    n_eff = 1.0 / max(float(w_n @ w_n), np.finfo(float).tiny)
    w_c = _bounded_weights(energy, w_n, n_eff)
    p_occ = float(w_c @ energy)
    e2_occ = float(w_c @ (energy * energy))
    scale_occ = p_occ / max(power, np.finfo(float).tiny)
    normal = (power * scale_occ)**2 + 2 * (variances @ variances) * (scale_occ**2)
    occupied = min(1.0, normal / max(e2_occ, np.finfo(float).tiny))
    uncertainty = projection.noise * w.sum()
    conditional = (1 - exposure) * power + exposure * energy
    gain = np.sqrt((power + uncertainty) / (conditional + uncertainty))
    z *= gain[:, None]
    z -= z.mean(axis=0)
    return z, energy, occupied, float(gain.max())


def _packet_weights(values, power, tau, j):
    return np.exp(-(1 / tau) * (values - values[j])**2 / (8 * power[j] * power))


def _frequencies(projection, residual):
    n = len(projection.order)
    w = projection.reliability
    if residual:
        w = 1.0 - w
    power = projection.values * (w + (1 - w) / n)
    tau = n**2 / ((n + 1) * (n - 1)**3)
    return power, tau


def _same_packets(projection):
    """Whether the two frequency maps have identical coefficients."""
    a, tau = _frequencies(projection, False)
    b, _ = _frequencies(projection, True)
    v = projection.values
    return all(np.array_equal(_packet_weights(v, a, tau, j), _packet_weights(v, b, tau, j))
               for j in range(len(v)))


def _packet_bounds(scores, values, power, tau):
    """Squared length before projection, an upper bound on every residual length squared."""
    n, d = scores.shape
    squares = None
    for sl in blocks(d, n):
        weights = np.stack([_packet_weights(values, power, tau, j) for j in range(sl.start, sl.stop)])
        # A packet only containing its own frequency needs no matrix of
        # all squared scores. The self weight is exactly exp(0) = 1.
        if np.count_nonzero(weights) == len(weights) and np.all(np.diag(weights[:, sl]) == 1.):
            for j, w in enumerate(weights, sl.start):
                yield w, np.square(scores[:, j])
        else:
            if squares is None:
                squares = scores * scores
            upper = (weights * weights) @ squares.T
            yield from zip(weights, upper)


def _packet_winner(scores, weight, basis, upper, radius):
    """Return a pivot only if no other row can reach the original tie interval.

    Squaring the tie test at a peak of length L gives a threshold (L² / (L + 2r))².
    It increases with L, so even one projected row gives a lower bound on it.
    """
    i = upper.argmax()
    a = scores[i] * weight
    z = basis @ a
    trial = a @ a - z @ z
    # Bound both evaluations using |z|² <= |a|² ||basis||_F². Count a
    # product of squares (d+2), two weighted dot products followed by
    # a norm and subtraction (2d+j+4), the reduction over the basis,
    # and both forms of the tie test (six rounded operations each).
    j, d = basis.shape
    unit = ((d + 2) + (2*d + j + 4) + basis.size + 2*6) * EPS
    margin = 2 * unit / (1 - unit) * upper[i] * (1 + np.sum(basis * basis))
    lower = trial - margin
    if lower > 0:
        threshold = (lower / (np.sqrt(lower) + 2 * radius))**2
        if np.count_nonzero(upper >= threshold - margin) == 1:
            return i
    return None


def _packet_keys(x, visits):
    """The first labels of the registered order, before any orthogonal flag.

    If a single coordinate distinguishes the sites, the unique rows in
    registration are precisely x in that coordinate's order. Later flags
    refine these labels but never put one label before a smaller one.
    Return one common label when distinct sites have not been proved.
    """
    from .frame import _radius, _refine

    n, d = x.shape
    order = np.argsort(x[:, 0])
    if np.any(np.diff(x[order, 0]) == 0):
        return np.zeros(n, dtype=np.int64)
    distance = np.empty(n)
    for sl in blocks(n, d):
        ix = order[sl]
        distance[ix] = np.linalg.norm(x[ix], axis=1)
    counts = np.ones(n, dtype=np.int64) if visits is None else np.asarray(visits, dtype=float).astype(np.int64)
    # For contiguous x the same row norm supplies the global radius;
    # no second matrix of coordinate squares is needed.
    if x.flags.c_contiguous:
        unit = max(x.shape) * np.finfo(float).eps
        radius = unit * distance.max() / (1 - unit)
    else:
        radius = _radius(x)
    return _refine(counts, distance, radius)[0]


def _separate(v, power, tau):
    return all(np.count_nonzero(_packet_weights(v, power, tau, j)) == 1 for j in range(len(v)))


def _diagonal_chart(projection, visits, scale, gamma, power, tau):
    """If every packet is one axis, registration fixes signs only.

    Both extremes of a column determine whether the tie mechanism
    matters. Resolve an ambiguous sign with precisely the same radial
    class and registered order as on overlapping packets.
    """
    from .frame import registered_order

    n, d = projection.scores.shape
    v = projection.values
    if not d or not _separate(v, power, tau):
        return None
    scores = projection.scores / scale
    positive, negative = scores.max(0), -scores.min(0)
    peak = np.maximum(positive, negative)
    radius = gamma * np.sqrt(n) * (1 + np.sqrt(n)) * scale[0] / scale
    sign = np.where(positive >= negative, 1.0, -1.0)
    competing = np.minimum(positive, negative) * (1 + 2 * radius / peak) >= peak
    keys = None
    for j in np.flatnonzero(competing):
        if keys is None:
            keys = _packet_keys(projection.scores, visits)
        length = np.abs(scores[:, j])
        rows = np.flatnonzero(length * (1 + 2 * radius[j] / peak[j]) >= peak[j])
        first = rows[keys[rows] == keys[rows].min()]
        if len(first) > 1:
            order, _ = registered_order(projection.scores, visits, np.zeros(d, dtype=int))
            keys[order] = np.arange(n)
        sign[j] = np.sign(float(scores[rows[keys[rows].argmin()], j]))
    scores *= scale * sign
    return replace(projection, scores=scores)


def _chart(projection, visits, *, residual=False):
    """Resolve frequency packets by one-observation angular uncertainty."""
    from .frame import registered_order

    x, v = projection.scores, projection.values
    n, d = x.shape
    s = np.sqrt(v)
    ray = np.empty((d, d))
    keys = None
    unit = max(n, d, len(projection.center)) * EPS
    gamma = unit / (1 - unit)
    power, tau = _frequencies(projection, residual)
    simple = _diagonal_chart(projection, visits, s, gamma, power, tau)
    if simple is not None:
        return simple
    scores = x / s
    for j, (weight, upper) in enumerate(_packet_bounds(scores, v, power, tau)):
        basis = ray[:j]
        radius = gamma * np.sqrt(n) * (1 + np.sqrt(n)) * s[0] / s[j]
        i = _packet_winner(scores, weight, basis, upper, radius)
        if i is None:
            active = np.flatnonzero(weight)
            test = scores[:, active] * weight[active]
            squared = squared_norm(test)
            if j:
                part = basis[:, active]
                if np.any(part):
                    proj = test @ part.T
                    squared -= squared_norm(proj)
            length = np.sqrt(np.maximum(0.0, squared))
            peak = length.max()
            hit = length * (1 + 2 * radius / peak) >= peak
            if np.count_nonzero(hit) == 1:
                i = hit.argmax()
            else:
                if keys is None:
                    keys = _packet_keys(x, visits)
                rows = np.flatnonzero(hit)
                first = keys[rows] == keys[rows].min(initial=n)
                if np.count_nonzero(first) == 1:
                    i = rows[first.argmax()]
                else:
                    order, _ = registered_order(x, visits, np.zeros(d, dtype=int))
                    keys[order] = np.arange(n)
                    i = order[hit[order].argmax()]
        a = scores[i] * weight
        a -= basis.T @ (basis @ a)
        a -= basis.T @ (basis @ a)
        ray[j] = a / np.linalg.norm(a)
    change = scores @ ray.T
    change *= s
    return replace(projection, scores=change)


def _weighted_midranks_1d(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact multiplicity-weighted average ranks in O(n log n), identical to expanding by integer weights."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ws = weights[order]
    edges = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1], True])
    cum = np.r_[0.0, np.cumsum(ws)]
    ranks = np.empty(len(xs), dtype=np.float64)
    for lo, hi in zip(edges[:-1], edges[1:]):
        # Average rank of positions [cum[lo], cum[hi]) is 0.5 * (cum[lo] + cum[hi] - 1)
        ranks[order[lo:hi]] = 0.5 * (cum[lo] + cum[hi] - 1.0)
    return ranks


def _evidence_observations(projection: Projection, visits=None, *, device="cpu", whole=None):
    x = projection.scores
    n, dim = x.shape
    if n < 3 or dim < 2 or not projection.concentration:
        return None
    v = projection.values
    signal = projection.concentration * (v * projection.reliability**2)
    index = np.arange(dim)
    parts = [np.flatnonzero((index % 2 == j) & (signal > 0)) for j in (0, 1)]
    if any(not len(cols) for cols in parts):
        return None
    residual = _chart(projection, visits, residual=True)
    instruments, energy = _instruments(residual.scores, v, projection.noise, tract_size(n), cp=cuda_array(device), device=device, whole=whole)
    if _same_packets(projection):
        projection = residual
    else:
        del residual
        projection = _chart(projection, visits)
    x = projection.scores
    exposure = _response(_responses(x, energy, instruments.energy_error, device=device), signal, instruments.reliability, n)
    observations, energies, occupied, gain = zip(*(_posterior_view(projection, cols, exposure, visits=visits) for cols in parts))
    unit = max(n, len(projection.center)) * EPS
    radius = unit / (1 - unit) * np.sqrt(np.max(squared_norm(x)))
    mapped_errors = tuple(radius * g for g in gain)
    # An exposure moves all cells along one line, and it changes their noise with their place on it. As far as both are so, it may be all there is: one view
    # holds the signal alone (one less the sine of twice the angle between a displacement and either view), and the first axis tells the exposure.
    held = [np.sqrt(max(0.0, v[cols] @ projection.reliability[cols])) for cols in parts]
    alone = 1 - 2 * held[0] * held[1] / (held[0]**2 + held[1]**2)
    # If the same few cells lie far out in both views, these agree on that, whatever the order of all others is. A factor A of mean one that the energies of
    # both views share makes their mean product and either mean square E[A^2] times as large. So the least of these three tells how much of that there is.
    # Smooth bounded-influence cross-view leverage (apart) plus Darmois-Skitovich weighted
    # cross-view radial independence factor (1 - max(0, Spearman_w(E_0, E_1))^2) over all n sites.
    e0, e1 = energies[0], energies[1]
    w_raw = np.ones(n, dtype=np.float64) if visits is None else np.asarray(visits, dtype=np.float64)
    w_tot = float(w_raw.sum())
    w_n = (w_raw / w_tot) if w_tot > 0.0 else np.full(n, 1.0 / max(n, 1))
    n_eff = 1.0 / max(float(w_n @ w_n), np.finfo(float).tiny)
    w_ap = _bounded_weights(e0 + e1, w_n, n_eff)
    apart = float((w_ap @ e0) * (w_ap @ e1) / max(float(w_ap @ (e0 * e1)), np.finfo(float).tiny))
    if n > 2 and w_tot > 0.0:
        r0 = _weighted_midranks_1d(e0, w_raw)
        r1 = _weighted_midranks_1d(e1, w_raw)
        r0 = r0 - float(w_n @ r0)
        r1 = r1 - float(w_n @ r1)
        denom_r = float(np.sqrt(float(w_n @ (r0 * r0)) * float(w_n @ (r1 * r1))))
        rho_e = max(0.0, float((w_n @ (r0 * r1)) / denom_r)) if denom_r > 0.0 else 0.0
    else:
        rho_e = 0.0
    radial_indep = max(0.0, 1.0 - rho_e * rho_e)
    weight = projection.concentration * (1 - alone * instruments.told) * np.sqrt(np.sqrt(np.prod(occupied)) * min(1.0, apart)) * radial_indep
    return observations, instruments, float(weight), mapped_errors


def _evidence_inputs(projection: Projection, device, visits=None):
    prepared = _evidence_observations(projection, visits=visits, device=device)
    if prepared is None:
        return None
    observations, instruments, weight, mapped_errors = prepared
    return [View.of(y, device, me) for y, me in zip(observations, mapped_errors)], instruments, weight


def certify(projection: Projection, *, device="cpu", exact=False, visits=None, tree=None):
    """Evidence for an order at every cell of one data set. `tree` holds its groups, if they are known."""
    return certify_together([(projection, visits, groups(projection, device=device) if tree is None else tree)], device=device, exact=exact)[0]


def certify_together(parts, *, device="cpu", exact=False):
    """Evidence for an order at every cell of several components: the agreement of the two views of its group, averaged over all doubt about the groups and
    weighed against all other groups.

    Every group is compared in its own coordinates. An order in one makes no order of the others, nor do they hide it. A part is a projection, the number of
    cells at each of its places (None if there is one at each), and the tree of its groups.
    """
    trees = [tree for _, _, tree in parts]
    forest = together(trees)
    counts = [np.ones(len(tree.label)) if visits is None else visits for _, visits, tree in parts]
    leaf_mass = np.bincount(forest.label, np.concatenate(counts), minlength=forest.leaves).astype(np.float64)
    if len(trees) == 1:
        share = leaf_mass / leaf_mass.sum()
    else:
        total_mass = float(leaf_mass.sum())
        share = np.empty_like(leaf_mass)
        off = 0
        n_comp = len(trees)
        for t in trees:
            sl = slice(off, off + t.leaves)
            cm = float(leaf_mass[sl].sum())
            comp_w = 0.5 * (cm / total_mass) + 0.5 / n_comp
            share[sl] = comp_w * (leaf_mass[sl] / cm) if cm > 0.0 else 0.0
            off += t.leaves
    # The part and the node there of every node of the forest: first the pieces of all parts, then the groups joined from them.
    where = [(i, v) for i, t in enumerate(trees) for v in range(t.leaves)] + [(i, v) for i, t in enumerate(trees) for v in range(t.leaves, len(t.size))]
    seen, held, allowed = {}, {}, max(sum(len(tree.label) for tree in trees), 10_000)**1.5

    @cache
    def sphere(i):
        """How surely all cells of a part lie on a sphere."""
        p = parts[i][0]
        return _ambiguity(p.scores, p.values, p.noise)

    def refine(v):
        i, node = where[v]
        if (i, node) not in seen:
            projection, visits, tree = parts[i]
            label = tree.label
            if tree.size[node] < len(label):
                cells = tree.cells(node)
                visits = None if visits is None else visits[cells]
                projection = project(projection.scores[cells], visits=visits, device=device)
                visits = None if visits is None else visits[projection.order]
                label = label[cells][projection.order]
            seen[i, node] = _Comparison(projection, device, exact, visits=visits, whole=partial(sphere, i), pieces=None if node < tree.leaves else label)
        # The groups looked at last keep their graphs, as long as these take no more memory than those of all cells together, or of 10,000.
        held.pop((i, node), None)
        held[i, node] = seen[i, node].n**1.5
        while sum(held.values()) > allowed and len(held) > 1:
            oldest = next(iter(held))
            seen[oldest].views, seen[oldest].neighbors = None, [None, None]
            del held[oldest]
        s = seen[i, node].refine()
        # The bits of n cells vary by more than 1 / sqrt(n) from sample to sample: closer than that they need not be known.
        known = seen[i, node].done or s.upper - s.lower <= 1.0 / np.sqrt(forest.size[v])
        if known:
            seen[i, node].views, seen[i, node].neighbors = None, [None, None]
            held.pop((i, node), None)
        return (s.bits, s.bits, s.bits) if known else (s.lower, s.upper, s.bits)

    lower, upper, bits = averaged(forest, share, refine)
    # Bounds that leave a piece undecided count against it.
    bits = np.where((lower >= 1) | (upper < 1), bits, lower)
    found, first = [], 0
    for i, tree in enumerate(trees):
        own = slice(first, first + tree.leaves)
        first += tree.leaves
        best = own.start + int(np.argmax(bits[own]))
        nodes = [v for j, v in seen if j == i]
        largest = seen[i, max(nodes, key=lambda v: tree.size[v])].support if nodes else Support(0.0, 0.0, 0.0, 0, 0.0, 0.0)
        found.append(replace(largest, bits=float(bits[best]), lower=float(lower[best]), upper=float(upper[best]), groups=int(tree.likely().max(initial=0)) + 1,
                             evidence=bits[own][tree.label]))
    return found


class _Comparison:
    """What the walkers of two views have in common, resolved with twice as many modes at every call.

    The other modes are not resolved. What they add is read from vectors that the walks carry along: the kept modes of the other view, the contrasts of
    exposure and the centers, which tell their part in these exactly, and half as many random vectors as there are modes at first, which tell their number.
    All bounds that rest on the random ones hold together with probability 1 - 1 / n. The centers of a group that was joined from others are these, `pieces`.
    """

    def __init__(self, projection, device, exact=False, visits=None, whole=None, pieces=None):
        self.device, self.n = device, len(projection.order)
        self.probes = int(np.ceil(tract_size(self.n) / np.sqrt(lifetime(self.n))))
        self.count = self.n if exact or self.n <= SMALL else 2 * self.probes
        self.support = Support(0.0, 0.0, 0.0, 0, 0.0, 0.0)
        self.carried = None
        self.prepared = self.views = self.first = self.centers = None
        self.neighbors = [None, None]

        def observe():
            self.prepared = _evidence_observations(projection, visits=visits, device=device, whole=whole)
            if self.prepared is not None and device == "cpu":
                self.first = self.count, self._look(self.count)

        def center():
            found = for_order(projection, device=device) if pieces is None else Pieces.of(pieces)
            self.centers = found if found is not None and found.weight else None
        # On the host the first modes of both views and the centers are looked for at the same time, unless the steps are so short that threads wait for each
        # other longer than they work.
        share(lambda job: job(), (observe, center), None if device == "cpu" and self.n >= 2048 else 1)
        self.done = self.prepared is None

    def _others(self):
        """The exposure contrasts followed by the centers, a panel at a time."""
        instruments = self.prepared[1]
        if instruments.table is None:
            contrasts = instruments.contrasts
            yield contrasts if self.centers is None else np.column_stack((contrasts, self.centers.basis))
        else:
            yield from instruments.table.panels()
            if self.centers is not None:
                yield self.centers.basis

    def _sample(self, modes):
        """Let both walks carry the random vectors to the end of a walker's life, and all others to the resolution that decides how long it is.

        What a vector x has left after half a life is x'P^p x for p = life / 2, which takes a quarter of a life.
        """
        z, self.carried = probes(self.n, self.probes), []
        for m in modes:
            sample, seen = Carried(m.view, z), m.products(z)
            self.carried.append((*self._trace(m, sample, seen), []))

    def _trace(self, m, sample, seen):
        steps = 0
        while True:
            steps += 1
            moments = sample.go(steps)
            m.rest = self._rest(m, moments, seen)
            (_, life, _), decisive = m.life()
            if 4 * steps >= life:
                break
        return min(steps, int(np.ceil(decisive / 2))), moments

    def _rest(self, m, moments, seen):
        """The sums over all modes left out. The moments of both views are asked for."""
        doubt = np.log(self.n * 2.0 * (len(moments) - 1))
        return Rest.sampled(m.unseen(moments, seen).mean(axis=1), m.values[-1], self.probes, doubt)

    def _complete(self, modes, whole):
        """What the walk of each view does with the kept modes of the other one, the contrasts and the centers."""
        product, size = modes[0].columns.T @ modes[1].columns, 2 * len(self.prepared[1].inverse)
        first = not whole and self.carried is None
        if first:
            self._sample(modes)
        # Share each contrast panel across both views before releasing it.
        blocks = [[], []]
        for others in self._others():
            for i, m in enumerate(modes):
                blocks[i].append(m.columns.T @ others)
                if first:
                    steps, _, history = self.carried[i]
                    history.append(m.view.carry(others, steps))
        if first:
            self.carried = [(steps, moments, np.column_stack(history)) for steps, moments, history in self.carried]
        for m, pieces in zip(modes, blocks):
            onto = np.column_stack(pieces)
            m.onto, m.shadow = onto[:, :size], onto[:, size:].T
        if whole:
            for m, other in zip(modes, modes[::-1]):
                m.rest, m.crossing, m.stray, m.taken = Rest.nothing(), Rest.nothing(len(other.values)), Rest.nothing(size), Rest.nothing(len(m.shadow))
                m.inside = m.crossing
            return product
        if not first:
            z = probes(self.n, self.probes)
            for m, (_, moments, _) in zip(modes, self.carried):
                m.rest = Rest.nothing() if (len(m.values) > 0 and m.values[-1] <= 0.0) else self._rest(m, moments, m.products(z))
        for m, other, shared, (steps, _, moments) in zip(modes, modes[::-1], (product, product.T), self.carried):
            self._stray(m, moments)
            crossing = m.view.carry(other.columns, steps)
            inside = None
            if self.centers is not None:
                columns = other.columns - self.centers.basis @ other.shadow
                inside = m.view.carry(columns, steps)
            self._cross(m, other, shared, crossing, inside)
        return product

    def _stray(self, m, moments):
        size = m.onto.shape[1]
        known = m.unseen(moments, np.column_stack((m.onto, m.shadow.T)))
        m.stray = Rest(known[:, :size], m.values[-1])
        m.taken = Rest(known[:, size:], m.values[-1])

    @staticmethod
    def _cross(m, other, shared, crossing, inside):
        m.crossing = Rest(m.unseen(crossing, shared), m.values[-1])
        if inside is not None:
            m.inside = Rest(m.unseen(inside, shared - m.shadow.T @ other.shadow), m.values[-1])

    def _look(self, count):
        """So many modes of either view."""
        observations, _, _, errors = self.prepared
        self.views = [None, None] if self.views is None else self.views

        def look(i):
            if self.views[i] is None:
                self.views[i] = View.of(observations[i], self.device, errors[i])
            return Modes(self.views[i], *self.views[i].spectrum(count))
        return share(look, (0, 1), None if self.device == "cpu" else 1)

    def _resolved(self, count):
        # Once a mode matrix spans more than one working tile, keep
        # only one graph and one active basis on the device at a time.
        if self.views is None and count < self.n and self.n > rows_per_block(count):
            cp = cuda_array(self.device)
            if cp is not None:
                from ._resident import paired

                found = paired(cp, self, count)
                if found is not None:
                    modes, product, self.carried = found
                    return modes, product
        modes = self.first[1] if self.first is not None and self.first[0] == count else self._look(count)
        self.first = None
        exhausted = (count >= self.n - 1) or all(len(m.values) > 0 and m.values[-1] <= 0.0 for m in modes)
        product = self._complete(modes, exhausted)
        if not exhausted and self.n > 1024 and count > self.probes and self.n * (2 * self.probes) * 8 <= 64 * 1024 * 1024:
            deg_cap = min(count, 160)
            for m in modes:
                if not m.rest.top or len(m.values) >= m.n - 1:
                    continue
                v = m.view
                deg = np.diff(v.operator.indptr).astype(np.float64)
                if float(deg @ deg) > float(self.n) * float(count * count):
                    continue
                if not hasattr(v, "_cheb_basis"):
                    v._cheb_basis = _ChebyshevTraceBasis(v, self.probes)
                m.rest = ChebyshevRest(v._cheb_basis, m, deg_cap)
        return modes, product

    def refine(self) -> Support:
        if not self.done:
            _, instruments, weight, _ = self.prepared
            # Dense full decomposition is faster only at small n (<= 512); above that keep sparse Krylov iterative.
            count = self.n if (self.n <= 512 and 8 * self.count > self.n) else min(self.count, self.n - 1)
            modes, product = self._resolved(count)
            exhausted = (count >= self.n - 1) or all(len(m.values) > 0 and m.values[-1] <= 0.0 for m in modes)
            # The longer the walk, the less is left of what both views share.
            shortest, guess, longest = zip(*(m.life()[0] for m in modes))
            ends = {lives: _compare(modes, lives, instruments, weight, self.centers, product) for lives in {shortest, guess, longest}}
            self.support = replace(ends[guess], lower=min(e.lower for e in ends.values()), upper=max(e.upper for e in ends.values()))
            self.done, self.count = exhausted, 2 * count
        return self.support
