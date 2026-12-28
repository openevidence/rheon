"""Walks on a graph: a few leading modes, and sums over all others from vectors that the walk carries along."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.special import gammaln, ive

from .device import ColumnPowers, DeviceCSR, action, share
from .geometry import blocks, squared_norm, EPS
from .graph import lifetime, neighborhood, normalized, reversible
from .spectral import spectrum


@dataclass
class View:
    """The walk over the cells that one view of them defines: its symmetric operator P, the mode that never changes, and the number of steps that lead as far
    as one step to the cells of a whole tract."""

    operator: object
    stationary: np.ndarray
    stride: float
    device: str = "cpu"

    @classmethod
    def of(cls, x, device="cpu", mapped_error=0.0):
        local = neighborhood(x, device=device, mapped_error=mapped_error)
        local.index = local.squared = None
        h, degree = normalized(reversible(local), inplace=True)
        return cls(h, np.sqrt(degree / degree.sum()), local.stride, device)

    @cached_property
    def product(self):
        return action(self.operator, self.device)

    @cached_property
    def spectrum(self):
        return spectrum(self.operator, self.stationary, device=self.device, product=self.product)

    def carry(self, x, steps):
        """The moments x'P^p x of every column x for p = 0 .. 2 steps."""
        moments = np.empty((2 * steps + 1, x.shape[1]))
        for sl in blocks(x.shape[1], len(x)):
            moments[:, sl] = Carried(self, x[:, sl]).go(steps)
        return moments


class Carried:
    """Vectors that a walk carries along, without the mode that never changes. Every step tells two more of the moments x'P^p x of each."""

    def __init__(self, view, x):
        self.product, self.device, self._torch_v = view.product, None, None
        if isinstance(self.product.csr, DeviceCSR):
            self.device = ColumnPowers(self.product.csr, view.stationary, x)
        elif self.product.torch is not None:
            torch = self.product.torch
            with torch.no_grad():
                v = torch.as_tensor(np.ascontiguousarray(x, dtype=np.float64), dtype=torch.float64, device="cuda")
                s = torch.as_tensor(np.ascontiguousarray(view.stationary, dtype=np.float64), dtype=torch.float64, device="cuda")
                v = v - s[:, None] * (s @ v)[None, :]
                self._torch_v = v
                self.moments = [(v * v).sum(dim=0).cpu().numpy()]
        else:
            self.vectors = x - np.outer(view.stationary, view.stationary @ x)
            self.moments = [squared_norm(self.vectors.T)]

    def go(self, steps):
        if self.device is not None:
            return self.device.go(steps)
        if self._torch_v is not None:
            torch = self.product.torch
            csr = self.product.csr
            v = self._torch_v
            with torch.no_grad():
                need = 2 * steps + 1 - len(self.moments)
                if need > 0:
                    pairs = (need + 1) // 2
                    m_odd = torch.empty((pairs, v.shape[1]), dtype=torch.float64, device="cuda")
                    m_even = torch.empty((pairs, v.shape[1]), dtype=torch.float64, device="cuda")
                    for idx_p in range(pairs):
                        following = torch.sparse.mm(csr, v)
                        m_odd[idx_p] = (v * following).sum(dim=0)
                        m_even[idx_p] = (following * following).sum(dim=0)
                        v = following
                    self._torch_v = v
                    odd_np, even_np = m_odd.cpu().numpy(), m_even.cpu().numpy()
                    for idx_p in range(pairs):
                        self.moments.append(odd_np[idx_p])
                        self.moments.append(even_np[idx_p])
            return np.array(self.moments)
        while len(self.moments) <= 2 * steps:
            following = self.product @ self.vectors
            self.moments += [np.einsum("ij,ij->j", self.vectors, following), squared_norm(following.T)]
            self.vectors = following
        return np.array(self.moments)


def heat(product, x, time):
    """exp(time (P - 1)) x to working precision, for the matrix P that `product` multiplies with. The eigenvalues of P lie between -1 and 1."""
    # Chebyshev polynomials of P: the exponential takes about the square root of as many products as a power series.
    weights = ive(np.arange(int(9 * np.sqrt(time)) + 30), time)
    weights[1:] *= 2
    weights = weights[:2 + int(np.sum(np.cumsum(weights[::-1])[::-1] > np.finfo(float).eps))]
    if isinstance(product.csr, DeviceCSR):
        from ._cosine import _workspace

        with _workspace(product.csr.cp):
            return product.csr.chebyshev(x, weights).get()
    if product.torch is not None:
        torch = product.torch
        csr = product.csr
        with torch.no_grad():
            arr = np.ascontiguousarray(x, dtype=np.float64)
            is_1d = arr.ndim == 1
            before = torch.as_tensor(arr[:, None] if is_1d else arr, dtype=torch.float64, device="cuda")
            now = torch.sparse.mm(csr, before)
            total = float(weights[0]) * before + float(weights[1]) * now
            for weight in weights[2:]:
                nxt = 2.0 * torch.sparse.mm(csr, now) - before
                before, now = now, nxt
                total.add_(now, alpha=float(weight))
            out = total.cpu().numpy()
            return out[:, 0] if is_1d else out
    before, now = x, product @ x
    total = weights[0] * before + weights[1] * now
    for weight in weights[2:]:
        before, now = now, 2 * (product @ now) - before
        total += weight * now
    return total


def probes(n, count, start=0):
    """Normal random vectors number `start` and on, the same in every run. Each has a stream of its own, so the cores can share them."""
    z = np.empty((count, n))
    share(lambda j: np.random.default_rng([0, start + j]).standard_normal(out=z[j]), range(count))
    return z.T


def counted(mean, share):
    """Bounds on a sum of weights a_i >= 0 from the mean of z'Az over q normal random vectors z, where A has the eigenvalues a_i.

    A weighted sum of chi squares strays from its mean by more than 2 |a| sqrt(x) downward, or by more than that and 2 max(a) x upward, with probability
    exp(-x) at most (Laurent and Massart 2000, lemma 1). `share` is max(a) x / q, and |a|^2 is no more than max(a) times the sum itself.
    """
    return np.maximum(0.0, np.sqrt(np.maximum(0.0, mean - share)) - np.sqrt(share))**2, (np.sqrt(share) + np.sqrt(share + mean))**2


class Rest:
    """Sums M(p) = sum_i a_i e_i^p over the modes e_i > 0 that are not kept, for any power p. No e_i exceeds `top`, and a_i >= 0 is what a vector has of a mode.

    A moment x'P^p x counts the modes below zero as well: it is too large at even p, and too small at odd p. The logarithm of M is convex in p. So M lies
    below the chord between two even powers, above the line through an odd power and the even one before or after it, and beyond the last power it falls with
    every step at least by the factor `top`.
    """

    def __init__(self, moments, top, least=None, most=None):
        self.moments, self.top = moments, max(0.0, float(top))
        self.known = [self._log(m) for m in (moments if least is None else least, moments if most is None else most, moments)]

    @classmethod
    def nothing(cls, columns=1):
        return cls(np.zeros((3, columns)), 0.0)

    @classmethod
    def sampled(cls, moments, top, count, doubt):
        """The trace of every power from the mean moments of `count` normal random vectors. Every bound fails with probability exp(-doubt) at most."""
        top = max(0.0, float(top))
        if top == 0.0:
            return cls.nothing(1)
        moments = np.maximum(0.0, moments)
        p, share = np.arange(len(moments)), doubt / count
        least, most = counted(moments, top**p * share)
        # The square of the norm of P^p is the trace of P^(2p), which is known as well at first.
        half = p[2 * p < len(p)]
        spread = 2 * np.sqrt(most[2 * half] * share)
        least[half] = np.maximum(least[half], moments[half] - spread - 2 * top**half * share)
        most[half] = np.minimum(most[half], moments[half] + spread)
        most[::2] = np.minimum.accumulate(most[::2] / top**p[::2]) * top**p[::2]
        return cls(moments[:, None], top, least[:, None], most[:, None])

    @staticmethod
    def _log(x):
        return np.log(np.maximum(x, np.finfo(float).tiny))

    def _between(self, lower, upper, p):
        last = len(upper) - 1
        low = np.minimum(2 * (p // 2).astype(int), last - 2)
        along = (p - low)[:, None] / 2
        beyond = (p - last)[:, None]
        most = np.where(beyond > 0, upper[last] + beyond * self._log(self.top), (1 - along) * upper[low] + along * upper[low + 2])
        odd = np.arange(1, last, 2)
        away = p[:, None, None] - odd[:, None]
        least = (lower[odd] + np.where(away > 0, away * (lower[odd] - upper[odd - 1]), -away * (lower[odd] - upper[odd + 1]))).max(axis=1)
        return np.minimum(least, most), most

    def bounds(self, p):
        """Least value, best guess and largest value of M(p) for every column."""
        powers = np.atleast_1d(np.asarray(p, dtype=float))
        if not self.top:
            found = (np.zeros((len(powers), self.moments.shape[1])),) * 3
        else:
            least, most = self._between(*self.known[:2], powers)
            guess = np.clip(sum(self._between(self.known[2], self.known[2], powers)) / 2, least, most)
            found = tuple(np.exp(x) for x in (least, guess, most))
        return found if np.ndim(p) else tuple(x[0] for x in found)


@dataclass
class Summary:
    """The modes of one view that are kept, centered on the cells, and what its walk does with everything else.

    `rest` holds the sums over all other modes, `crossing` what these have of every kept mode of the other view, and `stray` what they have of every contrast
    of exposure, of which the kept modes have `onto`. From within centers: `shadow` is what the kept modes have of the centers, `taken` what the others have
    of them, and `inside` what the others have of the modes of the other view without their part along the centers.
    """

    n: int
    stride: float
    values: np.ndarray
    mean: np.ndarray
    gram: np.ndarray
    rest: Rest | None = None
    crossing: Rest | None = None
    stray: Rest | None = None
    onto: np.ndarray | None = None
    shadow: np.ndarray | None = None
    taken: Rest | None = None
    inside: Rest | None = None

    def unseen(self, moments, products):
        """What the modes left out have of vectors with these moments, if these are the products of the kept modes with them."""
        powers = self.values**np.arange(len(moments))[:, None]
        return moments - powers @ products**2

    def life(self):
        """The number of steps that a walker lives: least, best guess and most. And the length of a step at the resolution that decides it.

        After t steps a walk tells N(t) = tr P^t positions apart. Walkers that die after N / ln N steps of that length on average survive N of them with
        probability 1 / N: no more than one of N walkers outlives the time in which a sheet of N positions is walked over, and what is remembered longer lies
        on a line. One such step takes t / 2 steps of the graph, and the first resolution is that of tracts of sqrt(n) cells. On a line the ground covered in
        a life is least at the finest resolution. But noise fills many dimensions: there finer steps are hardly shorter, more of them are needed, and the walk
        would forget the line as well. So the walk covers the least ground of all resolutions, and this does not depend on the number of cells.
        """
        first, longest = 2 * self.stride, self.stride * lifetime(self.n)
        # N / ln N is at least e: a resolution that takes more steps than this cannot win.
        t = first * 2.0**np.arange(0, max(1e-9, np.log2(2 * longest / np.e / first)), 1 / 32)
        # Modes below zero alternate from step to step and tell no positions apart.
        kept = 1 + np.exp(np.outer(t, np.log(self.values[self.values > 0]))).sum(axis=1)
        least, middle, most = (kept + rest[:, 0] for rest in self.rest.bounds(t))

        def ground(positions):
            with np.errstate(divide="ignore"):
                return t / 2 * np.where(positions > 1, positions / np.log(positions), np.inf)

        # The cost falls with the number of positions up to e and rises from there.
        low = np.where((least <= np.e) & (most >= np.e), t / 2 * np.e, np.minimum(ground(least), ground(most)))
        lives = tuple(min(longest, float(np.min(cost, initial=np.inf))) for cost in (low, ground(middle), np.maximum(ground(least), ground(most))))
        return lives, float(t[np.argmin(ground(middle))])


class Modes(Summary):
    """Keep both the individual columns and their summary."""

    def __init__(self, view, values, vectors):
        mean = vectors.mean(axis=0)
        self.view, self.columns = view, vectors - mean
        super().__init__(len(vectors), view.stride, values, mean, self.columns.T @ self.columns)

    def products(self, x):
        """The products of the modes themselves with these vectors."""
        return self.columns.T @ x + np.outer(self.mean, x.sum(axis=0))


@dataclass
class Walk:
    """Where the walkers of one view have come after half a life: how much every kept mode still weighs.

    `trace` counts the walkers, and `power` is the squared norm. `flat` is what the walk shares with one that has no direction, of which `room` directions are
    open to it. `slowest` is the weight of the motion that is remembered longest. What the modes left out add to trace and power lies between the first and
    the last number of `more_trace` and `more_power`, and none of them weighs more than `top`.
    """

    modes: Summary
    half: float
    weights: np.ndarray
    trace: float
    power: float
    flat: float
    slowest: float
    room: float
    more_trace: tuple
    more_power: tuple
    top: float

    @classmethod
    def of(cls, modes, life):
        half, n = life / 2, modes.n
        weights = np.maximum(0.0, modes.values)**half
        more_trace, more_power = ([float(x[0]) for x in modes.rest.bounds(p)] for p in (half, life))
        top = modes.rest.top**half
        # Centering takes a little of every mode, all in one direction: from the trace no more than one mode has, and kept and omitted modes overlap there.
        more_trace[0], more_power[0] = max(0.0, more_trace[0] - top), max(0.0, more_power[0] - 2 * top**2)
        more_power[2] += 2 * n * float(weights @ modes.mean**2) * top
        trace = float(weights @ modes.gram.diagonal())
        return cls(modes, half, weights, trace, float(weights @ modes.gram**2 @ weights), trace, float(weights.max(initial=0.0)), n - 1.0, tuple(more_trace),
                   tuple(more_power), top)

    def norm(self, bound, flat=None):
        """Norm with this bound on what is left out; without the part that has no direction if a bound on that is named as well."""
        square = self.power + self.more_power[bound]
        if flat is not None:
            square -= (self.flat + self.more_trace[flat])**2 / self.room
        return float(np.sqrt(max(0.0, square)))

    @property
    def error(self):
        """Norm of what is left out, at most."""
        return float(np.sqrt(self.more_power[2]))


def _positive_power_chebyshev(t, degree: int):
    """Exact Chebyshev coefficients of x -> max(0, x)^t on [-1, 1] and exact telescoping uniform tail bound."""
    u = np.atleast_1d(np.asarray(t, dtype=np.float64))
    R = max(degree, int(np.ceil(float(np.max(u)))))
    a = np.empty((R + 3, len(u)), dtype=np.float64)
    a[0] = np.exp(gammaln((u + 1.0) * 0.5) - gammaln((u + 2.0) * 0.5)) / np.sqrt(np.pi)
    a[1] = np.exp(gammaln((u + 2.0) * 0.5) - gammaln((u + 3.0) * 0.5)) / np.sqrt(np.pi)
    for k in range(R + 1):
        a[k + 2] = a[k] * (u - k) / (u + k + 2.0)
    a[0] *= 0.5
    tail = np.abs(a[degree + 1:R + 1]).sum(axis=0) + (
        np.abs(a[R + 1]) * (R + 1.0 + u) + np.abs(a[R + 2]) * (R + 2.0 + u)
    ) / (2.0 * u)
    return a[:degree + 1].copy(), tail


def _exact_chebyshev_traces_0_to_4(P) -> np.ndarray:
    """Exact deterministic traces tr(T_0(P)) .. tr(T_4(P)) from sparse P via blocked P^2."""
    n = P.shape[0]
    tr1 = float(P.diagonal().sum())
    tr2 = float(P.data @ P.data)
    tr3 = 0.0
    tr4 = 0.0
    for sl in blocks(n, n, item_bytes=P.data.itemsize + P.indices.itemsize):
        part = P[sl]
        Q = part @ P
        tr3 += float(part.multiply(Q).sum())
        tr4 += float(Q.data @ Q.data)
        del Q, part
    return np.array([float(n), tr1, 2.0 * tr2 - float(n), 4.0 * tr3 - 3.0 * tr1, 8.0 * tr4 - 8.0 * tr2 + float(n)], dtype=np.float64)


def _chebyshev_gram(mu: np.ndarray, rows: int, cols: int) -> np.ndarray:
    i = np.arange(rows)[:, None]
    j = np.arange(cols)[None, :]
    return 0.5 * (mu[np.abs(i - j)] + mu[i + j])


class _ChebyshevTraceBasis:
    """Split-probe Chebyshev moments + exact tr(T_0..4(P)) control basis for omitted positive-mode traces."""

    def __init__(self, view: View, q: int):
        self.q = int(q)
        self.trace = _exact_chebyshev_traces_0_to_4(view.operator)
        self.orig = probes(len(view.stationary), 2 * self.q).copy(order="C")
        self.task = view.product
        self._torch = self.task.torch
        if self._torch is not None:
            torch = self._torch
            with torch.no_grad():
                self.before = torch.as_tensor(self.orig, dtype=torch.float64, device="cuda")
                self.now = torch.sparse.mm(self.task.csr, self.before)
                self.data = [
                    self._mean_torch(self.before, self.before),
                    self._mean_torch(self.now, self.before),
                ]
                self.data.append(2.0 * self._mean_torch(self.now, self.now) - self.data[0])
        else:
            self.before = self.orig
            self.now = self.task @ self.before
            self.data = [
                self._mean(self.before, self.before),
                self._mean(self.now, self.before),
            ]
            self.data.append(2.0 * self._mean(self.now, self.now) - self.data[0])

    def _mean(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->j", x, y).reshape(2, self.q).mean(axis=1)

    def _mean_torch(self, x, y) -> np.ndarray:
        return (x * y).sum(dim=0).view(2, self.q).mean(dim=1).cpu().numpy()

    def _to(self, degree: int) -> np.ndarray:
        if self._torch is not None:
            torch = self._torch
            with torch.no_grad():
                while len(self.data) <= 2 * degree:
                    nxt = 2.0 * torch.sparse.mm(self.task.csr, self.now) - self.before
                    self.data.extend([
                        2.0 * self._mean_torch(self.now, nxt) - self.data[1],
                        2.0 * self._mean_torch(nxt, nxt) - self.data[0],
                    ])
                    self.before, self.now = self.now, nxt
            return np.asarray(self.data[:2 * degree + 1], dtype=np.float64)
        while len(self.data) <= 2 * degree:
            nxt = 2.0 * (self.task @ self.now) - self.before
            self.data.extend([
                2.0 * self._mean(self.now, nxt) - self.data[1],
                2.0 * self._mean(nxt, nxt) - self.data[0],
            ])
            self.before, self.now = self.now, nxt
        return np.asarray(self.data[:2 * degree + 1], dtype=np.float64)

    def deflate(self, modes: Summary, degree: int):
        measured = self._to(degree)
        w = np.vstack((modes.products(self.orig), modes.view.stationary @ self.orig)) ** 2
        v = np.polynomial.chebyshev.chebvander(np.r_[modes.values, 1.0], 2 * degree).T
        moments = measured - v @ w.reshape(len(w), 2, self.q).mean(axis=2)
        return moments.T, self.trace - v[:5].sum(axis=1)


class ChebyshevRest:
    """Tighter provable positive-mode trace envelope intersecting exact quartic Chebyshev control with Rest."""

    def __init__(self, basis: _ChebyshevTraceBasis, modes: Summary, degree: int):
        self.q = basis.q
        self.n = int(modes.n)
        self.rem = max(0, self.n - len(modes.values) - 1)
        self.degree = int(degree)
        self.prev = modes.rest
        self.top = self.prev.top
        (train, self.test), self.exact = basis.deflate(modes, self.degree)
        self.cross = _chebyshev_gram(train, 5, self.degree + 1)
        self.check = _chebyshev_gram(self.test, self.degree + 1, self.degree + 1)
        e_chk, u_chk = np.linalg.eigh(0.5 * (self.check + self.check.T))
        self.check_pos = (u_chk * np.maximum(e_chk, 0.0)) @ u_chk.T
        self.check_floor = float(max(0.0, -float(e_chk.min())))
        self.check_scale = float(np.max(np.abs(e_chk), initial=0.0))

    def bounds(self, p):
        if np.ndim(p) == 0 or not self.top:
            return self.prev.bounds(p)
        C, tail = _positive_power_chebyshev(p, self.degree)
        g = np.linalg.lstsq(self.cross[:, :5], self.cross @ C, rcond=None)[0]
        C[:5] -= g
        mu = self.exact @ g + self.test[:len(C)] @ C
        square_raw = np.einsum("ij,ij->j", C, self.check @ C)
        square_pos = np.einsum("ij,ij->j", C, self.check_pos @ C)
        c_norm2 = np.einsum("ij,ij->j", C, C)
        gram_tol = max(self.check_floor, float(len(self.check)) * EPS * self.check_scale)
        square_safe = np.maximum(0.0, square_pos) + gram_tol * c_norm2
        doubt = float(np.log(max(self.n, 2) * 12.0 * len(C[0]) * max(np.ceil(np.log2(max(self.n, 2))), 1.0)))
        x = doubt / float(self.q)
        mu_round = (float(self.n) * EPS) * np.sum(np.abs(C), axis=0)
        err = 2.0 * (np.sqrt(x) + x) * np.exp(0.5 + x) * np.sqrt(square_safe) + self.rem * tail + mu_round
        lo0, est0, hi0 = self.prev.bounds(p)
        lo = np.maximum(lo0, np.maximum(0.0, mu - err)[:, None])
        hi = np.minimum(hi0, np.maximum(0.0, mu + err)[:, None])
        bad = (lo > hi) | (square_raw <= gram_tol * c_norm2)[:, None]
        if bad.any():
            lo = np.where(bad, lo0, lo)
            hi = np.where(bad, hi0, hi)
        return lo, np.clip(est0, lo, hi), hi
