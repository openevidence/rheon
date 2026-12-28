"""Order shared within, rather than merely between, a set of centers.

Use one measurement per distinguishable position. An isotropic simplex
model and the unrestricted model give two estimates of shared order. A
residual shape weight interpolates their evidence; it is not a test of
sphericity after estimating memberships from the same observations.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, reduce
import math

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import digamma, expit, gammaln, polygamma

from .device import share
from .geometry import EPS, blocks, squared_norm
from .tables import beyond, cross, host, norms, on_device, products, scaled, sums, take


def _scale(values, n, features):
    """First residual spectrum inside the isotropic sample covariance edge."""
    width = len(values)
    length = max(n - 1, features)
    remaining = np.arange(width, 0, -1)
    variance = values[::-1].cumsum()[::-1] / remaining
    aspect = remaining / (length - np.arange(width))
    edge = variance * (1 + np.sqrt(aspect))**2
    rank = int(np.argmax(values <= edge))
    return rank, float(variance[rank])


def _corners(x, rank):
    """Successive extremes normal to the affine hull of earlier choices."""
    y = scaled(x, columns=np.arange(rank))
    indices = []
    for j in range(rank + 1):
        i = int(np.argmax(norms(y)))
        indices.append(i)
        row = host(take(y, np.array([i])))[0]
        if j:
            axis = row / np.linalg.norm(row)
            y = products(y, np.eye(rank) - np.outer(axis, axis))
        else:
            y = scaled(y, less=row, own=True)
    return host(take(x, np.array(indices))), np.ones(rank + 1) / (rank + 1)


def _moments(x, power, noise):
    """Recover simplex directions by contracting the third moment.

    With a constant coordinate and excess power whitened, the noiseless
    centers are orthogonal up to their masses. Subtract the two noise
    pairings with the constant coordinate before diagonalizing.
    """
    z = scaled(x, 1 / np.sqrt(power), columns=np.arange(len(power)))
    u = np.r_[0.0, host(take(z, np.array([np.argmax(norms(z))])))[0]]
    cov = np.r_[0.0, noise / power]
    weight, moment = host(products(z, u[1:, None]))[:, 0], np.empty((len(u), len(u)))
    moment[0, 0], moment[0, 1:], moment[1:, 1:] = weight.sum(), sums(z, weight=weight), cross(scaled(z, rows=weight), z)
    moment[1:, 0] = moment[0, 1:]
    moment /= len(x)
    moment[0] -= u * cov
    moment[:, 0] -= u * cov
    _, axes = np.linalg.eigh(moment)
    p = _shares(products(z, axes[1:]), axes[0])
    mass = sums(p)
    return cross(p, x) / mass[:, None], mass / len(x)


def _shares(x, more):
    """(x + more)² over its sum in every row."""
    if on_device(x):
        from ._centers import shares

        return shares(x, more)
    x = (x + more)**2
    return x / x.sum(axis=1)[:, None]


def _posterior(x, by, bias, log_prior):
    """One exponential per cell and center, including very unlikely centers.

    Subtract the best geometric score per cell before adding log prior:
    at nearly zero variance the common score can dwarf the prior odds.
    Subtract the best log joint score per cell, then the best remaining
    score c per center. Each row of the resulting exponential table A
    has a one, even if exp(c) underflows. The cell normalizer s = exp(c)
    @ A lies between one and the number of centers. A/s thus keeps the
    relative cell weights for a center's mean without dividing by exp(c).
    """
    a = by @ x.T
    a += bias[:, None]
    best = np.amax(a, 0)
    a -= best
    a += log_prior[:, None]
    peak = np.amax(a, 0)
    a -= peak
    shift = np.amax(a, 1)
    a -= shift[:, None]
    np.exp(a, out=a)
    s = np.exp(shift) @ a
    a /= s
    return (best + (peak + np.log(s))).sum(), shift, a


def _probabilities(p):
    live = p.sum(axis=1) > 0.0
    return (p if live.all() else p[live]).T


def _climb(step, centers, log_prior, n):
    """The state of a mixture from which the last step gained anything, and the log likelihood, by the EM algorithm.

    Every step goes on along the one before, as far as Nesterov's rule has it. If that loses likelihood, the next one begins where the last one ended.
    """
    last, since, end, found = -np.inf, 0, (centers, log_prior), None
    while True:
        likelihood, *new = step(centers, log_prior)
        good = bool(np.isfinite(float(likelihood))) and all(bool(np.all(np.isfinite(arr))) for arr in new)
        if (not good or not (likelihood >= last)) and since:
            (centers, log_prior), since = end, 0
            continue
        if not good:
            return found if found is not None else (centers, log_prior), last if np.isfinite(float(last)) else likelihood
        if likelihood - last <= np.sqrt(EPS) * (n + abs(likelihood)):
            return found if found is not None else (centers, log_prior), likelihood
        found, last = (centers, log_prior), likelihood
        if since:
            beta = since / (since + 3)
            centers, log_prior = (b + beta * (b - a) for a, b in zip(end, new))
        else:
            centers, log_prior = new
        if not (bool(np.all(np.isfinite(centers))) and bool(np.all(np.isfinite(log_prior)))):
            centers, log_prior = new
            since = 0
        else:
            since = since + 1
        log_prior = log_prior - log_prior.max()
        log_prior -= np.log(np.exp(log_prior).sum())
        end = new


def _statistics(x, by, bias, log_prior):
    likelihood, shift, a = _posterior(x, by, bias, log_prior)
    return likelihood, shift, a.sum(axis=1), a @ x


def _combine(left, right):
    """Add sufficient statistics at a common log scale per center."""
    ll, c, mass, moment = left
    other, d, size, total = right
    shift = np.maximum(c, d)
    a, b = np.exp(c - shift), np.exp(d - shift)
    return (ll + other, shift, a * mass + b * size,
            a[:, None] * moment + b[:, None] * total)


def _pieces(n, k):
    """Rows of a table of n cells and k centers, in pieces that are worth a thread."""
    return list(blocks(n, 32 * k))


def _fit(x, noise, centers, prior):
    """Fit a common-variance mixture until likelihood gain is unresolved.

    A component may have positive mass smaller than a double. Factor
    its scale out before forming its conditional mean.
    """
    n, k = len(x), len(centers)

    def given(centers, log_prior):
        return centers / noise, -squared_norm(centers) / (2 * noise), log_prior

    def step(centers, log_prior):
        likelihood, shift, mass, moment = statistics(*given(centers, log_prior))
        return likelihood, moment / mass[:, None], shift + np.log(mass) - math.log(n)

    if on_device(x):
        from ._centers import Posteriors

        table = Posteriors(x, k)
        statistics, memberships = table.statistics, table.memberships
    else:
        pieces = _pieces(n, k)

        def statistics(*state):
            return reduce(_combine, share(lambda sl: _statistics(x[sl], *state), pieces))

        def memberships(*state):
            p = np.empty((k, n))
            for sl in blocks(n, k):
                _, shift, a = _posterior(x[sl], *state)
                np.multiply(a, np.exp(shift)[:, None], out=p[:, sl])
            return _probabilities(p)

    # Only the posteriors of the last state are written out, not a table at every step.
    found, likelihood = _climb(step, centers, np.log(prior), n)
    return memberships(*given(*found)), likelihood / n


def _log_density(gap, width, length):
    """Approximate log density of GM/AM against a uniform reference.

    For a fixed rank-m design and spherical Gaussian errors the residual
    scatter is Wishart. Its log(AM/GM) has the first two cumulants below
    from the determinant moments normalized by the trace. Match them by
    a gamma density, adding the Jacobian for GM/AM. Exact at width two.
    """
    if width == 2:
        return np.log(length - 1) - (length - 2) * gap
    j = np.arange(1, width)
    a = (length - j) / 2.0
    b = length / 2.0 + j / width
    mean = np.mean(digamma(b) - digamma(a)) * (width - 1) / width
    variance = (polygamma(1, a) - polygamma(1, b)).sum() / (width * width)
    shape = mean**2 / variance
    rate = mean / variance
    log_gap = np.log(max(gap, np.finfo(float).tiny))
    return shape * np.log(rate) - gammaln(shape) + (shape - 1) * log_gap - rate * gap + gap


def _spread(x, p, centers, share, between):
    """Sums over all cells: how much the squared distance to a center varies with the center, once with a `share` for every axis and once with one for all;
    and the mean of the latter times the mean squared distance from that center to the others."""
    if on_device(x):
        from ._centers import spread

        return spread(x, p, centers, share, between)

    def variance(dist):
        mean = np.sum(p * dist, axis=1)
        return np.sum(p * (dist - mean[:, None])**2)
    dist, root = cdist(x, centers, "sqeuclidean"), np.sqrt(share)
    return variance(cdist(x * root, centers * root, "sqeuclidean")), variance(dist), np.sum(p * dist * (p @ between))


def _shape_correction(x, means, p, shared, values):
    """Second-order correction for averaging log(AM/GM) over assignments, from coordinates in which the scatter along every axis is one.

    With S the scatter from one assignment and T its mean, the trace
    term contributes -Var(tr S) / (2 tr(T)^2). For the determinant the
    contribution is E||T^(-1/2) (S-T) T^(-1/2)||^2 / (2 d). Holding the
    fitted centers fixed, assignments are independent across sites.
    At a site, contract pairs of outer products uu' and vv' via
    2 u'v = |u|^2 + |v|^2 - |u-v|^2. No site-by-center-by-axis tensor.
    """
    between = cdist(means, means, "sqeuclidean")
    trace, whole, both = _spread(x, p, means, values / values.sum(), between)
    det = whole / 2 + both - np.sum(shared * between**2) / 4
    return (det / len(values) - trace) / 2


def _weight(x, p, features):
    """Shape of the scatter within rather than between fitted centers.

    A hard fit with K centers has at most n-K residual directions. Use
    the leading such directions of the mean scatter. In the spherical
    approximation, match the first two trace moments of the soft residual
    operator R = I - P diag(1'P)^(-1) P'. This replaces n-K by
    tr(R)^2 / tr(R^2) in the sample covariance aspect ratio.
    """
    n, d = x.shape
    width = min(d, n - p.shape[1])
    if width < 2:
        return 0.5  # No shape statistic in one dimension: equal prior weights.
    mass = sums(p)
    means, shared = cross(p, x) / mass[:, None], cross(p, p)
    residual = beyond(x, p, means)
    scatter = cross(residual, residual)
    del residual
    # The covariance of the uncertain center is the missing part of
    # total within-group scatter. Add positive terms, even for near ties.
    for j in range(len(means) - 1):
        delta = means[j + 1:] - means[j]
        scatter += delta.T @ (shared[j, j + 1:, None] * delta)
    values, axes = np.linalg.eigh(scatter)
    values, axes = values[-width:], axes[:, -width:]
    if values[0] <= 0:
        return 0.0  # Singular within-group law: GM/AM vanishes.
    gap = np.log(values.mean()) - np.mean(np.log(values))
    axes /= np.sqrt(values)
    gap += _shape_correction(products(x, axes), means @ axes, p, shared, values)
    gram = shared / np.sqrt(np.outer(mass, mass))
    trace = n - gram.trace()
    square = n - 2 * gram.trace() + np.sum(gram**2)
    length = max(features, trace**2 / square)
    return float(expit(_log_density(gap, width, length)))


@dataclass
class Condition:
    membership: np.ndarray      # or a table on the device
    weight: float

    @cached_property
    def basis(self):
        """For memberships P let R = I - P diag(1'P)^(-1) P'. On the centered subspace R = I - V V'. This is V."""
        v = scaled(self.membership, 1 / np.sqrt(sums(self.membership)))
        return scaled(v, less=sums(v) / len(v), own=True)

    @cached_property
    def shared(self):
        """The products of its columns."""
        return cross(self.basis, self.basis)

    def within(self, walk):
        """This walk A from within centers, R^(1/2) A R^(1/2), of which the part along R itself has no direction."""
        m, w = walk.modes, walk.weights
        if m.within_cache is None:
            h, z = self.shared, m.shadow
            gram = m.gram - z.T @ z
            length = np.diag(gram) - (z * z).sum(axis=0) + np.sum(z * (h @ z), axis=0)
            m.within_cache = gram, m.gram_square - gram**2, length, float(len(self.membership) - 1 - 2 * np.trace(h) + (h * h).sum()), {}
        gram, loss, length, room, seen = m.within_cache
        if walk.half not in seen:
            root = np.sqrt(w)
            seen[walk.half] = float(max(0.0, np.linalg.eigvalsh(root[:, None] * gram * root)[-1])) if len(w) else 0.0
        rest = max(0.0, walk.rest - float(m.taken.at(walk.half).sum()))
        return replace(walk, trace=float(w @ np.diag(gram)) + rest, power=max(0.0, walk.power - float(w @ loss @ w)),
                       flat=float(w @ length) + rest, slowest=seen[walk.half], room=room, rest=rest)

    def average(self, full, within):
        if self.weight == 1.0:
            return within  # Avoid zero times infinity.
        return (1 - self.weight) * full + self.weight * within


class Pieces(Condition):
    """The groups of which a larger one is made. No cell is in more than one of them."""

    def __init__(self, membership, weight, entropy=None):
        super().__init__(membership, weight)
        self._entropy = entropy

    @classmethod
    def of(cls, label, entropy=None):
        label = np.unique(label, return_inverse=True)[1]
        table = np.zeros((len(label), label.max() + 1))
        table[np.arange(len(label)), label] = 1.0
        return cls(table, 1.0, entropy)

    @cached_property
    def entropy(self):
        if self._entropy is not None:
            return float(self._entropy)
        share = self.membership.mean(axis=0)
        return -float(share @ np.log2(share))

    def average(self, full, within):
        """Two views that both know the group of a cell share no more by that than the entropy of the groups, however far apart these are. All else that they
        share is shared inside the groups."""
        return min(full, within + self.entropy)


def condition(projection, *, device="cpu"):
    """Fit the most likely of the geometric and moment starts at fixed rank."""
    x, values = projection.scores, projection.values
    n, d = x.shape
    if not d or n < 3:
        return None
    rank, noise = _scale(values, n, len(projection.center))
    if not rank or rank + 1 >= n or noise <= 0:
        return None
    starts = _moments(x, values[:rank] - noise, noise), _corners(x, rank)
    (p, first), (q, second) = share(lambda start: _fit(x, noise, *start), starts, None if device == "cpu" else 1)
    # Break arithmetic ties in start order. A term l_i of the mixture
    # score is at most |x_i|^2 / (2 * noise), so the sum of the absolute
    # terms is at most sum(|x_i|^2 / noise - l_i), even with cancellation.
    # Compare means using the summation errors of both reductions.
    gamma = n * EPS / (1 - n * EPS)
    energy = np.mean(norms(x)) / noise
    if second - first > gamma * (2 * energy - first - second):
        p = q
    del q
    return Condition(p, _weight(x, p, len(projection.center)))
