"""The chance of every cell to end in each of several ways, for walks that end at given rates."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from . import _positive, _walks
from .device import share, upload
from .geometry import EPS, squared_norm
from .graph import normalized
from .solve import positive_factor


def _norms(x: np.ndarray) -> np.ndarray:
    """Lengths of columns whose squares may leave the range of floating point numbers."""
    scale = np.max(np.abs(x), axis=0, initial=0.0)
    usable = np.isfinite(scale) & (scale > 0)
    return np.where(usable, scale * np.sqrt(squared_norm((x / np.where(usable, scale, 1.0)).T)), scale)


def _conjugate_gradients(op, rhs, tol, most):
    """Conjugate gradients for several right sides at once, each in units of its own length. Returns the solutions and which of them converged."""
    size = _norms(rhs)
    solution, converged = np.zeros_like(rhs), size <= tol
    column = np.flatnonzero(np.isfinite(size) & ~converged)
    r, left = np.take(rhs, column, axis=1) / size[column], np.ones(len(column))
    x, p = np.zeros_like(r), r.copy()
    rows = (1 << 17) // max(16, rhs.shape[1])           # so many are worth handing them to a core, and stay in its cache
    parts = [slice(a, a + rows) for a in range(0, len(rhs), rows)]
    for _ in range(most):
        if not len(column):
            break
        q = op @ p
        energy = np.sum(share(lambda sl: np.einsum("ij,ij->j", p[sl], q[sl]), parts), axis=0)
        go = np.isfinite(energy) & (energy > 0)
        step = np.divide(left, energy, out=np.zeros_like(left), where=go)

        def forward(sl):
            x[sl] += step * p[sl]
            r[sl] -= step * q[sl]
            return np.einsum("ij,ij->j", r[sl], r[sl])
        before, left = left, np.sum(share(forward, parts), axis=0)
        ready = go & (np.sqrt(left) * size[column] <= tol[column])
        converged[column[ready]] = True
        go &= ~ready & np.isfinite(left)
        if not go.all():
            solution[:, column[~go]] = x[:, ~go] * size[column[~go]]
            column, left, before = column[go], left[go], before[go]
            x, r, p = (np.compress(go, a, axis=1) for a in (x, r, p))           # rows side by side, which `a[:, go]` is not
        turn = left / before

        def onward(sl):
            p[sl] *= turn
            p[sl] += r[sl]
        share(onward, parts)
    solution[:, column] = x * size[column]
    return solution, converged


class Ending:
    """A walk that also ends, at these `rates`: a column for every way to end. A long solution reads the graph many times: `order()` tells how to put cells that
    are near each other near each other for it."""

    def __init__(self, weight, rates, order=None):
        h, degree = normalized(weight)
        self.rates, self.diagonal, self.root = rates, 1.0 + rates.sum(axis=1), np.sqrt(degree)
        self.longest, self.steps = int(np.max(np.diff(h.indptr))), len(degree) * max(int(np.max(np.diff(h.indptr))), 2)
        walk = (sparse.diags(self.diagonal) - h).tocsr()
        del h
        self.factor = positive_factor(walk)
        self.walk = walk if self.factor is not None else _walks.Here(walk, None, order=None if order is None else order())

    def _times(self, x):
        return self.walk @ x if self.factor is not None else (self.walk @ x[self.walk.order])[self.walk.place]

    def _first(self):
        return self._more(self.rates * self.root[:, None], EPS * self.root.min() * np.maximum(_norms(self.rates), 1.0))

    def _more(self, target, tolerance):
        """The solution for every column, or None if one is not found."""
        if self.factor is not None:
            return self.factor.solve(target)
        found, ok = _conjugate_gradients(self.walk, target[self.walk.order], tolerance, self.steps)
        return found[self.walk.place] if ok.all() else None

    def _drift(self, x):
        """What a cell expects at its next step."""
        return self.diagonal[:, None] * x - self._times(self.root[:, None] * x) / self.root[:, None]

    def _state(self, x):
        """What the equation for x leaves, the largest of it, and the largest that rounding explains, for every column."""
        drift, unit = self._drift(x), (self.longest + 2) * EPS
        positive, absolute = (x, drift) if x.min() >= 0 else (abs(x), self._drift(abs(x)))
        residual = self.rates - self.diagonal[:, None] * x + drift
        size = np.max(self.diagonal[:, None] * positive + absolute + self.rates, axis=0)
        return residual, np.max(abs(residual), axis=0), unit * np.maximum(size, 1.0)

    def solve(self):
        """The chance of every cell to end in each way. The equation is solved again for what it leaves as long as that is more than rounding and falls."""
        answer, root = self._first(), self.root[:, None]
        if answer is None:
            raise ArithmeticError("Absorption equation did not converge")
        answer = answer / root
        residual, error, bound = self._state(answer)
        while (more := np.flatnonzero(error > bound)).size:
            change = self._more(residual[:, more] * root, EPS * self.root.min() * np.maximum(_norms(residual[:, more]), EPS))
            if change is None:
                break
            better = answer.copy()
            better[:, more] += change / root
            residual, new, bound = self._state(better)
            falls = new < error
            if not falls[more].any():
                break
            answer, error = np.where(falls, better, answer), np.where(falls, new, 0.0)
        return answer


class There(Ending, _walks.Graph):
    """The same on the device for a tilted walk. D^-1/2 W D^-1/2 = H becomes C H C with a number c for every cell."""

    def __init__(self, tilted, rates):
        graph = tilted.graph
        walk, self.cp, self.n = graph.far, graph.cp, graph.n
        self.ptr, self.col, self.order, self.weight = walk.ptr, walk.col, walk.order.get(), walk.weight
        tilt = tilted.beta * tilted.u[self.order] / 2
        slope = np.exp(tilt - tilt.max()) * np.sqrt(graph.degree[self.order])
        self.root = np.sqrt(slope * self._times(slope[:, None])[:, 0])      # of the sum of all affinities of a cell, after the tilt
        c, self.weight = upload(self.cp, slope / self.root), self.cp.empty_like(walk.weight)
        _walks.by_rows("balance", self.n, self.ptr, self.col, walk.weight, c, c, self.weight, np.int32(self.n))
        self.rates = rates[self.order]
        self.diagonal, self.longest = 1.0 + self.rates.sum(axis=1), int(np.max(np.diff(graph.indptr)))
        self.own, self.steps = upload(self.cp, self.diagonal), self.n * max(self.longest, 2)

    def _times(self, x):
        """H x for a table on the host."""
        now = _walks.placed(self.cp, upload(self.cp, x), width=_walks.padded(x.shape[1], 2))
        out = self.cp.empty_like(now)
        self.step(now, out)
        return out.get()[:, :x.shape[1]]

    def multiply(self, x, out):
        self.step(x, out, scale=-1.0, own=self.own)

    def _first(self):
        answer, ok = _positive.solve(self, self.rates * self.root[:, None], EPS, self.steps)
        return answer if ok.all() else None

    def _more(self, target, tolerance):
        change = [_positive.refine(self, column, limit, self.steps) for column, limit in zip(target.T, tolerance)]
        return None if any(part is None for part in change) else np.stack(change, axis=1)

    def _drift(self, x):
        return self._times(self.root[:, None] * x) / self.root[:, None]

    def solve(self):
        answer = np.empty_like(self.rates)
        answer[self.order] = super().solve()
        return answer
