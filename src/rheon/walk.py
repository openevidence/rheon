"""Walks on a graph: a few leading modes, and sums over all others from vectors that the walk carries along."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy.special import gammaln

from .device import action, share
from .geometry import blocks
from .graph import lifetime, neighborhood, normalized, reversible
from .spectral import spectrum


@dataclass
class View:
    """The walk over the cells that one view of them defines: its symmetric operator P, the mode that never changes, and the number of steps that lead as far
    as one step to the cells of a whole tract."""

    operator: object
    stationary: np.ndarray
    stride: float

    @classmethod
    def of(cls, x, device="cpu", mapped_error=0.0):
        local = neighborhood(x, device=device, mapped_error=mapped_error)
        local.index = local.squared = None
        h, degree = normalized(reversible(local), inplace=True)
        return cls(h, np.sqrt(degree / degree.sum()), local.stride)

    @cached_property
    def product(self):
        return action(self.operator)

    @cached_property
    def spectrum(self):
        return spectrum(self.operator, self.stationary, product=self.product)

    @cached_property
    def square(self):
        """The trace of P^2: how likely a walker is back where he began after two steps, summed over all cells."""
        return float(np.sum(self.operator.data**2))

    def carry(self, x, last):
        """x'T_k(P) x for k = 0 .. last, for every column x."""
        series = np.empty((last + 1, x.shape[1]))
        for sl in blocks(x.shape[1], len(x)):
            series[:, sl] = Carried(self, x[:, sl]).go(last)
        return series


@lru_cache(1024)
def _rising(powers, last):
    p, k = np.frombuffer(powers)[:, None], np.arange(last + 1)
    whole = gammaln(p + 1) - p * np.log(2)

    def coefficient(p, k, whole):
        """2^-p binom(p, (p - k) / 2)"""
        b = (p - k) / 2 + 1
        with np.errstate(divide="ignore", invalid="ignore"):
            inside, beyond = np.exp(whole - gammaln((p + k) / 2 + 1) - gammaln(b)), np.exp(whole - gammaln((p + k) / 2 + 1) + gammaln(1 - b)) * np.sin(np.pi * b) / np.pi
        return np.where(b > 0, inside, beyond)
    share = coefficient(p, k, whole)
    share[:, 0] /= 2
    # What is beyond the last polynomial: one by one up to the power, and from there on by a sum in closed form, for every other one of them.
    end = np.maximum(last, np.ceil(p)).astype(int)
    more = np.arange(last + 1, end.max() + 1)
    left = np.sum(abs(coefficient(p, more, whole)) * (more <= end), axis=1)
    for a in ((end + 1 - p) / 2, (end + 2 - p) / 2):
        a = np.maximum(a, 0.5)
        left += (abs(np.sin(np.pi * a)) * np.exp(whole + gammaln(a) - gammaln(a + p)) / (np.pi * p))[:, 0]
    return share, left


def reached(powers, units):
    """How many Chebyshev polynomials these powers of a walk take, if those beyond the last one may add no more than so many units to each. Few steps take many
    of them, as the eigenvalues below zero have to be left out, and so do many steps."""
    last = 8
    while np.any(rising(powers, last)[1] > units):
        last += 4
    return last


def rising(powers, last):
    """max(x, 0)^p on [-1, 1] as a sum of the Chebyshev polynomials T_0 .. T_last, for every one of these powers p > 0, and how much all others can add.

    If p is even or odd the coefficients of x^p are the chances of a walk on the line to be k steps from where it began after p of them. Half of each is the
    positive part, and the others make up for the negative one. This holds for every real power (the integral of cos^p(t) cos(k t) over a quarter turn).
    """
    return _rising(np.asarray(powers, dtype=float).tobytes(), last)


class Carried:
    """Vectors that a walk carries along, without the mode that never changes: what they have in common with Chebyshev polynomials of the walk applied to them.

    T_k(P) x takes k products with P and tells 2 k of these numbers, since 2 T_j T_k = T_(j+k) + T_|j-k|. And p steps of a walk lead about as far as sqrt(p) of
    them.
    """

    def __init__(self, view, x):
        s, self.product = view.stationary, view.product
        self.now, self.before = x - s[:, None] * (s @ x), None
        self.series = [self._common(self.now, self.now)]

    @staticmethod
    def _common(x, y):
        return np.einsum("ij,ij->j", x, y)

    def _next(self):
        step = self.product @ self.now
        return step if self.before is None else 2 * step - self.before

    def go(self, last):
        """x'T_k(P) x for k = 0 .. last."""
        while len(self.series) <= last:
            after = self._next()
            both, square = self._common(self.now, after), self._common(after, after)
            self.series += [both if self.before is None else 2 * both - self.series[1], 2 * square - self.series[0]]
            self.before, self.now = self.now, after
        return np.array(self.series[:last + 1])


def probes(n, count, start=0):
    """Normal random numbers for n cells in `count` columns, from number `start` on. Each is made from the numbers of its cell and column alone, so it is the
    same in every run and on every device: 64 bits (Steele, Lea and Flood 2014) give an angle and a radius (Box and Muller)."""
    z = np.empty((count, n))

    def column(j):
        bits = np.arange(1, n + 1, dtype=np.uint64)
        bits += np.uint64((start + j) << 32)
        bits *= np.uint64(0x9E3779B97F4A7C15)
        for shift, factor in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
            bits ^= bits >> np.uint64(shift)
            bits *= np.uint64(factor)
        bits ^= bits >> np.uint64(31)
        angle = (bits & np.uint64(0xFFFFFFFF)) * (2 * np.pi / 2**32)
        bits >>= np.uint64(32)
        np.multiply(np.sqrt(-2 * np.log((bits + 0.5) / 2**32)), np.cos(angle), out=z[j])
    share(column, range(count))
    return z.T


class Rest:
    """Sums M(p) = sum_i a_i e_i^p over the modes e_i > 0 that are not kept, for any power p > 0. No e_i exceeds `top`, and a_i >= 0 is what a vector has of a
    mode, or 1. `series` holds sum_i a_i T_k(e_i) over all modes that are not kept, those below zero included, a column for every vector."""

    def __init__(self, series, top):
        self.series, self.top = series, max(0.0, float(top))

    @classmethod
    def nothing(cls, columns=1):
        return cls(np.zeros((1, columns)), 0.0)

    @classmethod
    def sampled(cls, series, known, top):
        """The number of modes for every power from normal random vectors, a column for each, if those of the first polynomials are `known`; and the same if one
        vector is left out, for each of them.

        What a vector says too much of the first polynomials it also says too much of the others as far as they are like them (control variates). For Gaussian
        vectors the covariance of two of these numbers is twice the trace of the product, and 2 T_j T_k = T_(j+k) + T_|j-k|. All of these traces are taken from
        the vectors, those that are known as well: only so they are the covariances of one spectrum, however narrow it is.
        """
        first, last, count = len(known), len(series), series.shape[1]
        k, j, mean = np.arange(last)[:, None], np.arange(first), np.r_[series.mean(axis=1), np.zeros(first)]
        alike = mean[k + j] + mean[abs(k - j)]
        each = series - alike @ np.linalg.lstsq(alike[:first], series[:first] - np.asarray(known)[:, None], rcond=1e-6)[0]
        found = each.mean(axis=1, keepdims=True)
        return cls(found, top), cls((count * found - each) / (count - 1), top)

    def column(self, i):
        return Rest(self.series[:, i:i + 1], self.top)

    def at(self, p):
        """M(p) for every column. For several powers there is a row for each."""
        powers = np.atleast_1d(np.asarray(p, dtype=float))
        if self.top:
            found = np.clip(rising(powers, len(self.series) - 1)[0] @ self.series, 0, self.top**powers[:, None] * np.maximum(self.series[0], 0))
        else:
            found = np.zeros((len(powers), self.series.shape[1]))
        return found if np.ndim(p) else found[0]


@dataclass
class Summary:
    """The modes of one view that are kept, centered on the cells, and what its walk does with everything else.

    `rest` holds the sums over all other modes, and `crossing` what these have of every kept mode of the other view. `onto` is what the kept modes have of every
    contrast of exposure. From within centers: `shadow` is what the kept modes have of the centers, `taken` what the others have of them, and `inside` what the
    others have of the modes of the other view without their part along the centers.
    """

    n: int
    stride: float
    square: float               # `View.square`
    values: np.ndarray
    mean: np.ndarray
    gram: np.ndarray
    rest: Rest | None = None
    crossing: Rest | None = None
    onto: np.ndarray | None = None
    shadow: np.ndarray | None = None
    taken: Rest | None = None
    inside: Rest | None = None
    fewer: Rest | None = None   # `rest` if one of the random vectors is left out, for each of them
    within_cache: tuple | None = None

    @cached_property
    def gram_square(self):
        return self.gram**2

    def _kept(self, last):
        """T_k of every kept mode for k = 0 .. last."""
        return np.cos(np.outer(np.arange(last + 1), np.arccos(np.clip(self.values, -1, 1))))

    def unseen(self, series, products):
        """What the modes left out have of vectors with these series, if these are the products of the kept modes with them."""
        return Rest(series - self._kept(len(series) - 1) @ products**2, self.values[-1])

    def sampled(self, series, products):
        """`rest` from the series of random vectors. How many modes are left out is known, and so are the sums of their eigenvalues, since no walk stays where it
        is, and of the squares of these."""
        known = np.array([self.n, 0, 2 * self.square - self.n]) - 1 - self._kept(2).sum(axis=1)
        self.rest, self.fewer = Rest.sampled(self.unseen(series, products).series, known, self.values[-1])

    def asked(self, other, product, centers=None):
        """Which modes of the other view this walk has to carry, what the others have of its left-out modes per mode, and how many polynomials that takes."""
        own, theirs = self.weights, other.weights
        # The kept modes of this view are orthonormal and orthogonal to the stationary one: what is left of every mode of the other view has at most this norm.
        unseen = np.maximum(0.0, other.gram.diagonal() - (product**2).sum(axis=0))
        bound = unseen
        if centers is not None:
            s = other.shadow
            part = np.maximum(0.0, np.einsum("cj,cd,dj->j", s, centers.shared, s) - ((self.shadow.T @ s)**2).sum(axis=0))
            bound = np.maximum(unseen, (np.sqrt(unseen) + np.sqrt(part))**2)
        most = theirs * own[-1] * bound
        unit = 1 / np.sqrt(self.n * len(own))
        off = max(float(own @ product**2 @ theirs), own.sum() * theirs.sum() / self.n) * unit
        if not off:
            return np.empty(0, dtype=np.intp), 0.0, reached([self.life / 2], unit)
        by = np.argsort(most)
        kept = np.cumsum(most[by]) > off
        cols = np.sort(by[kept])
        last = reached([self.life / 2], min(unit, off / max(float((theirs * unseen)[cols].sum()), off)))
        return cols, float((theirs * unseen)[by[~kept]].sum()), last

    def enough(self):
        """How many polynomials the random vectors take, for the resolution that a life is read from and for half of that life. In a sum over all modes what is
        beyond the last one counts n times, and n cells with k modes tell no closer than to one in sqrt(n k)."""
        t, positions = self.times[0], self.positions(self.rest)
        i, half = int(np.argmin(self.ground(positions))), max(self.life / 2, self.times[0][0])
        return reached([t[i], half], np.array([positions[i, 0], 1 + self.weights.sum() + self.rest.at(half)[0]]) / (self.n**1.5 * np.sqrt(len(self.values))))

    @property
    def weights(self):
        """What every kept mode still weighs after half a life."""
        return np.maximum(0.0, self.values)**(self.life / 2)

    def lives(self, rest):
        """The number of steps that a walker lives, for every column of these sums over the modes left out.

        After t steps a walk tells N(t) = tr P^t positions apart. Walkers that die after N / ln N steps of that length on average survive N of them with
        probability 1 / N: no more than one of N walkers outlives the time in which a sheet of N positions is walked over, and what is remembered longer lies
        on a line. One such step takes t / 2 steps of the graph, and the first resolution is that of tracts of sqrt(n) cells. On a line the ground covered in
        a life is least at the finest resolution. But noise fills many dimensions: there finer steps are hardly shorter, more of them are needed, and the walk
        would forget the line as well. So the walk covers the least ground of all resolutions, and this does not depend on the number of cells.
        """
        return np.minimum(self.stride * lifetime(self.n), self.ground(self.positions(rest)).min(axis=0))

    def positions(self, rest):
        """How many positions a walk tells apart at every resolution of `times`, for every column of these sums over the modes left out."""
        t, kept = self.times
        return kept[:, None] + rest.at(t)

    def ground(self, positions):
        """How many steps of the graph a walker takes to walk over so many positions, at every resolution."""
        with np.errstate(divide="ignore"):
            return self.times[0][:, None] / 2 * np.where(positions > 1, positions / np.log(positions), np.inf)

    @property
    def life(self):
        return float(self.lives(self.rest)[0])

    @cached_property
    def times(self):
        """The resolutions that `lives` looks at, and how many positions the stationary mode and the kept ones tell apart at each."""
        first = 2 * self.stride
        # N / ln N is at least e: a resolution that takes more steps than this cannot win.
        t = first * 2.0**np.arange(0, max(1e-9, np.log2(2 * self.stride * lifetime(self.n) / np.e / first)), 1 / 32)
        # Modes below zero alternate from step to step and tell no positions apart.
        return t, 1 + np.exp(np.outer(t, np.log(self.values[self.values > 0]))).sum(axis=1)


class Modes(Summary):
    """Keep both the individual columns and their summary."""

    def __init__(self, view, values, vectors):
        mean = vectors.mean(axis=0)
        self.view, self.columns = view, vectors - mean
        super().__init__(len(vectors), view.stride, view.square, values, mean, self.columns.T @ self.columns)

    def products(self, x):
        """The products of the modes themselves with these vectors."""
        return self.columns.T @ x + np.outer(self.mean, x.sum(axis=0))


@dataclass
class Walk:
    """Where the walkers of one view have come after half a life: how much every kept mode still weighs.

    `trace` counts the walkers, and `power` is the squared norm. `flat` is what the walk shares with one that has no direction, of which `room` directions are
    open to it. `slowest` is the weight of the motion that is remembered longest. The modes left out hold `rest` of the trace.
    """

    modes: Summary
    half: float
    weights: np.ndarray
    trace: float
    power: float
    flat: float
    slowest: float
    room: float
    rest: float

    @classmethod
    def of(cls, modes, life, rest):
        half, weights = life / 2, np.maximum(0.0, modes.values)**(life / 2)
        rest, square = map(float, rest.at([half, life])[:, 0])
        square = min(square, float(weights[-1]) * rest)         # none of the modes left out weighs more than the last one that is kept
        trace = float(weights @ modes.gram.diagonal()) + rest
        return cls(modes, half, weights, trace, float(weights @ modes.gram_square @ weights) + square, trace, float(weights.max(initial=0.0)), modes.n - 1.0, rest)

    @property
    def norm(self):
        """The norm without the part that has no direction."""
        return float(np.sqrt(max(0.0, self.power - self.flat**2 / self.room)))
