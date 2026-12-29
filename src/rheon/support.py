"""Certification that a trajectory is common to orthogonal views.

In each view walkers move over the shared observation index. From every cell one walker leaves in each of the two views, and what their end points have in
common measures the order that both coordinate blocks share. What a single common exposure signal explains is taken off, and so is what two views share
that only have the same centers.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cache, cached_property, partial

import numpy as np

from ._order_bounds import for_order
from .conditional import Pieces
from .device import cuda_array, share
from ._cosine import Coordinates, factor
from .gaps import averaged, groups, together
from .geometry import EPS, Projection, midrank, project
from .graph import lifetime, tract_size
from .spectral import LARGE, SMALL
from .tables import above, argsort, column, host, norms, on_device, peaks, products, scaled, squares, sums, take
from .walk import Carried, Modes, Rest, View, Walk, probes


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

    @cached_property
    def paired(self):
        """How far every contrast and its partner are the same."""
        return self.table.paired if self.table is not None else np.einsum("ij,ij->j", self.left, self.right)

    def contraction(self, a, b, product):
        """What exposure explains of the overlap of two walks, and what exposure on one side and on the other explains of it together."""
        size = len(self.inverse)
        left, right = slice(0, size), slice(size, 2 * size)
        # Every contrast in the kept modes at the end of a walk, less its part in a walk without a direction.
        (x, own, f), (y, other, g) = ((walk.weights[:, None] * walk.modes.onto, walk.modes.onto, walk.flat / walk.room) for walk in (a, b))
        moved, value = product @ y, 2 * f * g * self.paired
        for one, two in ((left, right), (right, left)):
            value = value + np.sum(x[:, one] * (moved[:, two] - g * own[:, two]), axis=0) - f * np.sum(other[:, one] * y[:, two], axis=0)
        within = [(part[:, right].T @ onto[:, left] - np.diag(h * self.paired)) for part, onto, h in ((x, own, f), (y, other, g))]
        return float(self.inverse @ value) / 2, float(self.inverse @ (within[0] * within[1].T) @ self.inverse)

    def split(self, a, b, product, overlap):
        """The part of an overlap that exposure explains, and what is left if it is taken out of both walks.

        Let Q project on exposure through its two readings. Of the overlap tr(AB) it explains tr(QAB) = x tr(AB), and tr((1 - Q) A (1 - Q) B) is left: the
        share 1 - 2 x + y with tr(QAQB) = y tr(AB). For a single motion that is (1 - x)^2, but 1 - x if exposure is one of several motions. A Q that knows
        nothing is on average a multiple of the identity, `baseline`: only what it does beyond that counts.
        """
        if not len(self.inverse) or overlap <= 0:
            return 0.0, 1.0
        chance = self.baseline
        x, y = (value / overlap for value in self.contraction(a, b, product))
        share = float(np.clip((x - chance) / (1 - chance), 0, 1))
        return share, max(0.0, 1 - 2 * share + float(np.clip((y - 2 * chance * x + chance**2) / (1 - chance)**2, 0, share)))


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
    energy = norms(scores)
    energy -= energy.mean()
    center = sums(scores, weight=energy) / (2 * n * values)
    energy -= products(scores, 2 * center)
    deficit = max(0.0, 1.0 - float(energy @ energy) / floor)**2
    return float(deficit / (1.0 + (variance @ (center * center)) / (values.sum() * variance.sum())))


def _contrasts(energy, dimension, uncertainty):
    """Cosine modes of the empirical quantile, quotienting tied ranks."""
    n = len(energy)
    if not np.ptp(energy):
        return np.empty((n, 0))
    phase = (midrank(energy, uncertainty) - 0.5) * (np.pi / n)
    x = np.cos(np.outer(phase, np.arange(1, dimension + 1)))
    x -= x.mean(axis=0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, s > n * EPS * s[0]]


def _told(place, energy, uncertainty, *, device="cpu"):
    """The share of the exposure that the place on an axis tells.

    Both energies measure the exposure, with errors that are independent. So their covariance is its variance, and what their means over the tracts along
    the axis have in common, beyond what they have by chance, is the part that goes with the place. If the noise is the same everywhere both are nothing but
    error, and so is a part of it. So either is shrunk by its own error (James and Stein): n cells give two unit vectors that have nothing in common a
    product of variance 1 / n. Where no noise is left to be seen, nothing speaks against an exposure.
    """
    if not all(np.ptp(e) for e in energy):
        return 1.0
    n = len(place)
    by, start = argsort(place, device=device), np.arange(0, n, tract_size(n))
    first, second = (_direction(midrank(e, uncertainty, device=device))[by] for e in energy)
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
    # One independent contrast per diffusive width sqrt(t) in tract units.
    dimension = int(np.ceil(k / np.sqrt(lifetime(n))))
    # Propagate a one-reduction error through the standardized quadratic
    # energy before assigning ranks.
    unit = max(scores.shape) * EPS
    gamma = unit / (1 - unit)
    relative = 1.0 / base
    if noise:
        relative += 2 * (values >= noise) * (relative + 1.0 / noise)
    relative *= gamma * values.max()
    even = np.arange(len(values)) % 2 == 0
    first, second, off, twice, square = host(squares(scores, np.column_stack((weights * even, weights * ~even, weights * relative, weights**2, np.ones_like(weights))))).T
    energy = [first.copy(), second.copy()]
    total = sum(energy)
    spread = float(total.var())
    r = max(0.0, 1.0 - 2.0 * (a @ a) / spread) if spread else 0.0
    radius = gamma * np.sqrt(square.max())
    error = gamma * total.max() + off.max() + 2 * radius * np.sqrt(twice.max()) + radius**2 * weights.max()
    del first, second, off, twice
    # Permuting orthonormal centered contrasts gives variance 1/(n-1)
    # per entry, hence dimension/(n-1) per column of the cross product.
    floor = np.sqrt(dimension / (n - 1))
    table = None
    if cp is not None:
        table = factor(cp, energy, dimension, error, floor)
    if table is None:
        u, v = (_contrasts(z, dimension, error) for z in energy)
        left, s, right = np.linalg.svd(v.T @ u, full_matrices=False)
        first, second = u @ right.T, v @ left
    else:
        first = second = None
        s = table.paired
    inverse = np.where(s > floor, s / (s * s + floor * floor), 0.0)
    baseline = float((s * inverse).sum() / (n - 1))
    return Instruments(first, second, inverse, baseline, r, _ambiguity(scores, values, noise, whole), error, table, _told(column(scores, 0), energy, error, device=device)), total


def _bits(common, rank):
    """What `rank` motions tell if both walks have this share in common."""
    return np.inf if common >= 1 else float(-0.5 * rank * np.log1p(-max(0.0, common)) / np.log(2))


def _overlap(a, b, product, crossing, by_chance):
    """What two walks share beyond chance, and what the modes left out have in that.

    `product` holds the products of the kept modes, and `crossing` which modes of the other view were carried, what the modes left out here have of them, and
    the unseen norm of those that were not carried. By chance alone two walks overlap as if one had no direction. What was not carried, and what is left out in
    both views, is taken to share `by_chance` times that.
    """
    rest = by_chance * a.rest * b.rest / a.room
    for walk, other, (carried, cols, missed) in ((a, b, crossing[0]), (b, a, crossing[1])):
        rest += float(other.weights[cols] @ carried.at(walk.half)) if len(cols) else 0.0
        if missed:
            rest += by_chance * missed * walk.rest / max(1.0, walk.room - len(walk.weights))
    return float(a.weights @ product**2 @ b.weights) + rest - a.flat * b.flat / a.room, rest


def _leading(a, b, product, rest, top=None):
    """The share of the overlap that the single motion with the largest part of it holds. The modes left out have `rest` of it."""
    if top is None:
        top = float(np.linalg.svd(np.sqrt(a.weights)[:, None] * product * np.sqrt(b.weights), compute_uv=False)[0]**2) if product.size else 0.0
    total = float(a.weights @ product**2 @ b.weights) + rest
    return min(1.0, top / total) if total > 0 else 0.0


def _compare(a, b, instrument, weight, centers, product, by_chance=1.0, tops=None):
    """What the end points of two walkers from the same cell, one in each view, have in common.

    For a single motion the squared correlation of the end points is O^2 (e_a e_b)^T, O the product of the two modes and e^(T/2) what is left of each: the
    cosine of the two walks times the square of how much of the slowest motion survives in both. If exposure explains the share x of the correlation O, which
    includes the leading motion as far as it may be exposure, then (1 - x)^2 of its square is left.
    """
    modes = a.modes, b.modes
    overlap, rest = _overlap(a, b, product, [m.crossing for m in modes], by_chance)
    share, left = instrument.split(a, b, product, overlap)
    if instrument.ambiguity:
        key = (a.half, b.half)
        if tops is not None and key not in tops:
            tops[key] = float(np.linalg.svd(np.sqrt(a.weights)[:, None] * product * np.sqrt(b.weights), compute_uv=False)[0]**2) if product.size else 0.0
        motion = instrument.ambiguity * _leading(a, b, product, rest, None if tops is None else tops[key])
        share, left = 1 - (1 - share) * (1 - motion), left * (1 - motion)**2

    def evidence(a, b, overlap):
        """Bits, common share and number of motions."""
        length, size = a.norm * b.norm, float(np.sqrt(a.power * b.power))
        common = weight * (a.slowest * b.slowest)**2 * left * min(1.0, overlap / length) if length else 0.0
        rank = min(a.room, a.trace * b.trace / size) if size else 0.0
        return _bits(common, rank), common, rank

    bits, common, rank = evidence(a, b, overlap)
    if centers is not None and centers.weight:
        first, second = centers.within(a), centers.within(b)
        overlap, _ = _overlap(first, second, product - modes[0].shadow.T @ modes[1].shadow, [m.inside for m in modes], by_chance)
        bits = centers.average(bits, evidence(first, second, overlap)[0])
    return Support(bits, bits, bits, min(len(a.weights), len(b.weights)), max(0.0, common), instrument.reliability, share, rank)


def _direction(x):
    x -= x.mean()
    length = np.linalg.norm(x)
    return x / length if length else x


def _responses(scores, energy, uncertainty, *, device="cpu"):
    """The correlation of the exposure with the place on every axis, both by rank."""
    target = _direction(midrank(energy, uncertainty, device=device))
    if on_device(scores):
        from ._ordered import responses

        out = responses(scores, target)
        if out is not None:
            return out
        scores = host(scores)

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

    Uses the upper tail quantile at mass k_log / n_rows (k_log = log2(n_rows)) with scale
    S = 2 * k_log * q_tail, giving single-outlier worst-case influence on E[E^2] bounded by
    O((log n)^2 / n) -> 0 while leaving continuous heavy tails and >= log2(n)-cell populations
    unclipped. Strictly invariant under k-fold duplication of X.
    """
    n_rows = len(energy)
    if n_rows <= 3 or n_eff <= 2.0:
        return w_n
    n_scale = float(n_rows)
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
    z = scaled(projection.scores, w, columns=cols)
    variances = projection.values[cols] * (w * w)
    power = variances.sum()
    energy = norms(z)
    # Smooth zero-trimming fourth-order bounded-influence weighting over all n sites:
    # c_i = w_i / (1 + (E_i / (2 * log2(n_rows) * q_tail))**4) keeps single-outlier influence
    # vanishing as O((log n)^2 / n) while preserving exact k-fold copy invariance.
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
    z = scaled(z, rows=gain, own=True)
    return scaled(z, less=sums(z) / len(z), own=True), energy, occupied, float(gain.max())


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


def _packet_winner(row, weight, basis, most, count, radius):
    """Whether no other row can reach the original tie interval of this one, that with the largest upper bound on the squared length of its packet, `most`.

    Squaring the tie test at a peak of length L gives a threshold (L² / (L + 2r))².
    It increases with L, so even one projected row gives a lower bound on it. `count` tells how many rows may have at least a squared length.
    """
    a = row * weight
    z = basis @ a
    trial = a @ a - z @ z
    # Bound both evaluations using |z|² <= |a|² ||basis||_F². Count a
    # product of squares (d+2), two weighted dot products followed by
    # a norm and subtraction (2d+j+4), the reduction over the basis,
    # and both forms of the tie test (six rounded operations each).
    j, d = basis.shape
    unit = ((d + 2) + (2*d + j + 4) + basis.size + 2*6) * EPS
    margin = 2 * unit / (1 - unit) * most * (1 + np.sum(basis * basis))
    lower = trial - margin
    return lower > 0 and count((lower / (np.sqrt(lower) + 2 * radius))**2 - margin) == 1


def _packet_keys(x, visits):
    """The first labels of the registered order, before any orthogonal flag.

    If a single coordinate distinguishes the sites, the unique rows in
    registration are precisely x in that coordinate's order. Later flags
    refine these labels but never put one label before a smaller one.
    Return one common label when distinct sites have not been proved.
    """
    from .frame import _refine

    first, device = column(x, 0), "cuda" if on_device(x) else "cpu"
    if np.any(np.diff(first[argsort(first, device=device)]) == 0):
        return np.zeros(len(x), dtype=np.int64)
    distance, unit = np.sqrt(norms(x)), max(x.shape) * np.finfo(float).eps
    counts = np.ones(len(x), dtype=np.int64) if visits is None else np.asarray(visits, dtype=float).astype(np.int64)
    return _refine(counts, distance, unit * distance.max() / (1 - unit), device=device)[0]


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
    scores = scaled(projection.scores, 1 / scale)
    positive, negative = peaks(scores, 1)[0], -peaks(scores, -1)[0]
    peak = np.maximum(positive, negative)
    radius = gamma * np.sqrt(n) * (1 + np.sqrt(n)) * scale[0] / scale
    sign = np.where(positive >= negative, 1.0, -1.0)
    competing = np.minimum(positive, negative) * (1 + 2 * radius / peak) >= peak
    keys = None
    for j in np.flatnonzero(competing):
        if keys is None:
            keys = _packet_keys(projection.scores, visits)
        place = column(scores, j)
        rows = np.flatnonzero(np.abs(place) * (1 + 2 * radius[j] / peak[j]) >= peak[j])
        first = rows[keys[rows] == keys[rows].min()]
        if len(first) > 1:
            order, _ = registered_order(host(projection.scores), visits, np.zeros(d, dtype=int))
            keys[order] = np.arange(n)
        sign[j] = np.sign(float(place[rows[keys[rows].argmin()]]))
    return replace(projection, scores=scaled(scores, scale * sign, own=True))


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
    scores = scaled(x, 1 / s)
    weights = np.stack([_packet_weights(v, power, tau, j) for j in range(d)])
    # The squared length of every packet before projection bounds that of what is left of it.
    upper = squares(scores, (weights * weights).T)
    most, winner = peaks(upper, 1)
    known = host(take(scores, winner))
    for j, (weight, i) in enumerate(zip(weights, winner.tolist())):
        basis, a = ray[:j], known[j]
        radius = gamma * np.sqrt(n) * (1 + np.sqrt(n)) * s[0] / s[j]
        if not _packet_winner(a, weight, basis, most[j], lambda level: above(upper, np.where(np.arange(d) == j, level, np.inf))[j], radius):
            active = np.flatnonzero(weight)
            test, part = scaled(scores, weight[active], columns=active), basis[:, active]
            squared = norms(test)
            if np.any(part):
                squared -= norms(products(test, part.T))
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
                    order, _ = registered_order(host(x), visits, np.zeros(d, dtype=int))
                    keys[order] = np.arange(n)
                    i = order[hit[order].argmax()]
            a = host(take(scores, np.array([i])))[0]
        a = a * weight
        a -= basis.T @ (basis @ a)
        a -= basis.T @ (basis @ a)
        ray[j] = a / np.linalg.norm(a)
    return replace(projection, scores=products(scores, ray.T * s))


def _weighted_midranks_1d(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact multiplicity-weighted average ranks in O(n log n), identical to expanding by integer weights."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ws = weights[order]
    edges = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1], True])
    cum = np.r_[0.0, np.cumsum(ws)]
    ranks = np.empty(len(xs), dtype=np.float64)
    for lo, hi in zip(edges[:-1], edges[1:]):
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
    radius = unit / (1 - unit) * np.sqrt(np.max(norms(x)))
    mapped_errors = tuple(radius * g for g in gain)
    # An exposure moves all cells along one line, and it changes their noise with their place on it. As far as both are so, it may be all there is: one view
    # holds the signal alone (one less the sine of twice the angle between a displacement and either view), and the first axis tells the exposure.
    held = [np.sqrt(max(0.0, v[cols] @ projection.reliability[cols])) for cols in parts]
    alone = 1 - 2 * held[0] * held[1] / (held[0]**2 + held[1]**2)
    # If the same few cells lie far out in both views, these agree on that, whatever the order of all others is. A factor A of mean one that the energies of
    # both views share makes their mean product and either mean square E[A^2] times as large. So the least of these three tells how much of that there is.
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


def certify(projection: Projection, *, device="cpu", exact=False, visits=None, tree=None):
    """Evidence for an order at every cell of one data set. `tree` holds its groups, if they are known."""
    return certify_together([(projection, visits, groups(projection, device=device, visits=visits) if tree is None else tree)], device=device, exact=exact)[0]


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
    entropies = [tree.entropy for tree in trees]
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
                projection = project(take(projection.scores, cells), visits=visits, device=device)
                visits = None if visits is None else visits[projection.order]
                label = label[cells][projection.order]
            seen[i, node] = _Comparison(projection, device, exact, visits=visits, whole=partial(sphere, i), pieces=None if node < tree.leaves else (label, entropies[i][node]))
        # The groups looked at last keep their graphs, as long as these take no more memory than those of all cells together, or of 10,000.
        held.pop((i, node), None)
        held[i, node] = seen[i, node].n**1.5
        while sum(held.values()) > allowed and len(held) > 1:
            oldest = next(iter(held))
            seen[oldest].forget()
            del held[oldest]
        s = seen[i, node].refine()
        known = seen[i, node].done or s.upper - s.lower <= forest.close[v]
        if known:
            seen[i, node].forget()
            held.pop((i, node), None)
        return (s.bits, s.bits, s.bits) if known else (s.lower, s.upper, s.bits)

    def time(v):
        """How long it takes to look at a group once more, compared with others: it grows with the cells and the modes asked for."""
        look = seen.get(where[v])
        return forest.size[v] * (_Comparison.begin(forest.size[v], exact)[1] if look is None else look.count)

    lower, upper, bits = averaged(forest, share, refine, time)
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

    The other modes are not resolved. What they add is read from vectors that the walks carry along: the kept modes of the other view and the centers, which
    tell their part in these exactly, and random ones, half as many as there are modes at first, which tell how many positions they tell apart: so the bits
    have a standard error. The centers of a group that was joined from others are these, `pieces`.
    """

    def __init__(self, projection, device, exact=False, visits=None, whole=None, pieces=None):
        self.device, self.n = device, len(projection.order)
        self.probes, self.count = self.begin(self.n, exact)
        self.support = Support(0.0, 0.0, 0.0, 0, 0.0, 0.0)
        self.carried = None
        self.prepared = self.views = self.graphs = self.first = self.centers = None

        def observe():
            self.prepared = _evidence_observations(projection, visits=visits, device=device, whole=whole)
            if self.prepared is not None and device == "cpu" and self.n <= LARGE:
                self.first = self.count, self._look(self.count)

        def center():
            found = for_order(projection, device=device) if pieces is None else Pieces.of(*pieces) if isinstance(pieces, tuple) else Pieces.of(pieces)
            self.centers = found if found is not None and found.weight else None
        # On the host the first modes of both views and the centers are looked for at the same time, unless the steps are so short that threads wait for each
        # other longer than they work.
        share(lambda job: job(), (observe, center), None if device == "cpu" and self.n >= 2048 else 1)
        self.done = self.prepared is None

    @staticmethod
    def begin(n, exact=False):
        """The number of random vectors for n cells, and that of the modes in the first round."""
        count = int(np.ceil(tract_size(n) / np.sqrt(lifetime(n))))
        return count, n if exact or n <= SMALL else 2 * count

    def forget(self):
        """The graphs of both views, which can be found again."""
        self.views = self.graphs = None

    def _contrasts(self):
        """The contrasts of exposure, a panel at a time."""
        instruments = self.prepared[1]
        if instruments.table is None:
            yield instruments.contrasts
        else:
            yield from instruments.table.panels()

    @staticmethod
    def _trace(m, sample, seen):
        """What the random vectors have of as many Chebyshev polynomials of the walk as it takes to tell how long a walker lives, and how many positions he can
        tell apart after half of that."""
        last = 0
        while (need := 8 if not last else m.enough()) > last:
            last = need
            series = sample.go(last)
            m.sampled(series, seen)
        return series

    def _complete(self, modes, whole):
        """What the walk of each view does with random vectors, the centers and the kept modes of the other one."""
        product, basis = modes[0].columns.T @ modes[1].columns, None if self.centers is None else host(self.centers.basis)
        # Share each contrast panel across both views before releasing it.
        onto = [[m.columns.T @ x for m in modes] for x in self._contrasts()]
        for i, m in enumerate(modes):
            m.onto, m.shadow = np.column_stack([pair[i] for pair in onto]), None if basis is None else basis.T @ m.columns
        if whole:
            empty = Rest.nothing(0), np.empty(0, dtype=np.intp), 0.0
            for m in modes:
                m.rest, m.taken, m.crossing, m.inside = Rest.nothing(), Rest.nothing(), empty, empty
            return product
        z = probes(self.n, self.probes)
        if self.carried is None:
            self.carried = [self._trace(m, Carried(m.view, z), m.products(z)) for m in modes]
        for m, series in zip(modes, self.carried):
            m.sampled(series, m.products(z))
        for m, other, shared in zip(modes, modes[::-1], (product, product.T)):
            cols, missed, last = m.asked(other, shared, self.centers)
            columns, picked_shared = other.columns[:, cols], shared[:, cols]
            m.crossing = m.unseen(m.view.carry(columns, last), picked_shared), cols, missed
            if basis is not None:
                m.taken = m.unseen(m.view.carry(basis, last), m.shadow.T)
                within_prod = shared - m.shadow.T @ other.shadow
                theirs = other.shadow[:, cols]
                unseen_in = np.maximum(0.0, other.gram.diagonal() - (other.shadow**2).sum(axis=0) - (within_prod**2).sum(axis=0))
                drop = np.setdiff1d(np.arange(len(other.values)), cols, assume_unique=True)
                m.inside = (m.unseen(m.view.carry(columns - basis @ theirs, last), within_prod[:, cols]), cols,
                            float((other.weights * unseen_in)[drop].sum()))
        return product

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
        if self.views is None:
            cp = np if self.device == "cpu" else cuda_array(self.device)
            if cp is not None and self.n > (LARGE if cp is np else 4 * SMALL):
                from ._walks import paired

                found = paired(cp, self, count)
                if found is not None:
                    modes, product, self.carried = found
                    return modes, product
        modes = self.first[1] if self.first is not None and self.first[0] == count else self._look(count)
        self.first = None
        exhausted = (count >= self.n - 1) or all(len(m.values) > 0 and m.values[-1] <= 0.0 for m in modes)
        product = self._complete(modes, exhausted)
        for m in modes:
            del m.view, m.columns           # all that is asked of these from here on is in their summaries
        return modes, product

    def refine(self) -> Support:
        """The bits from twice as many modes at every call, and two standard errors on either side of them."""
        if not self.done:
            _, instruments, weight, _ = self.prepared
            # Dense full decomposition is faster only at small n (<= 512); above that keep sparse Krylov iterative.
            count = self.n if (self.n <= 512 and 8 * self.count > self.n) else min(self.count, self.n - 1)
            modes, product = self._resolved(count)
            exhausted = (count >= self.n - 1) or all(len(m.values) > 0 and m.values[-1] <= 0.0 for m in modes)

            tops = {}

            def compare(walks, by_chance=1.0):
                return _compare(*walks, instruments, weight, self.centers, product, by_chance, tops)
            walks = [Walk.of(m, m.life, m.rest) for m in modes]
            found = compare(walks)
            # The standard error is how far the bits move if one random vector after another is left out (Tukey 1958), and if what is left out in both views has
            # nothing in common, instead of as much as by chance.
            error = 0.0
            if not exhausted:
                lives = [m.lives(m.fewer) for m in modes]
                others = [compare([Walk.of(m, life[i], m.fewer.column(i)) for m, life in zip(modes, lives)]).bits for i in range(self.probes)]
                error = 2 * float(np.hypot(np.sqrt((self.probes - 1) * np.var(others)), compare(walks, 0.0).bits - found.bits))
            self.support = replace(found, lower=max(0.0, found.bits - error), upper=found.bits + error)
            self.done, self.count = exhausted, 2 * count
        return self.support
