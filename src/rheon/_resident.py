"""The walk of one group of cells on the device, and what is asked of it.

Its affinities are kept once, by rows in the order of the cells. A long walk reads the whole graph hundreds of times. For it there is a copy for a while in
which cells that are near each other in space are near each other in memory. Nothing as long as the list of all edges goes to the host unless it is asked for.
"""
from __future__ import annotations

from functools import cached_property
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from . import _walks, graph
from ._ending import There
from ._ordered import _ranks
from ._transit import archive
from ._walks import added, by_columns, by_rows, each, padded, panels, placed
from .arrival import Arrival, _log_resolvent, _settled, _Waves
from .device import upload, workspace
from .geometry import EPS
from .tables import filled, host, inverse, on_device, paste, peaks, scaled, take


class Sides:
    """Which cells lie side by side: the edges of a graph by rows, without weights."""

    format, has_canonical_format = "csr", True

    def __init__(self, ptr, col):
        self.indptr, self.indices, self.shape, self.nnz = ptr, col, (len(ptr) - 1,) * 2, len(col)

    def host(self):
        return sparse.csr_matrix((np.broadcast_to(1.0, self.nnz), host(self.indices), self.indptr), shape=self.shape)


class Resident(graph.StagedTransfer):
    """`graph.StagedTransfer` with all edges on the device. `x` holds the places of the cells."""

    def __init__(self, cp, ptr, col, weight, components, stride, x):
        self.cp, self.n, self.components, self.stride, self.x = cp, len(ptr) - 1, components, stride, x
        self.indptr, self.ptr, self.col, self.data = ptr, upload(cp, ptr, np.int32), col, weight
        inverse = upload(cp, 1.0 / np.sqrt(self._sums()))
        by_rows("balance", self.n, self.ptr, self.col, weight, inverse, inverse, weight, np.int32(self.n))
        self.degree = self._sums()

    @classmethod
    def of(cls, cp, w, components, stride, x):
        """From the affinities of a graph on the host."""
        w.sort_indices()
        return cls(cp, w.indptr.astype(np.int32, copy=False), upload(cp, w.indices, np.int32), upload(cp, w.data), components, stride, x)

    def _sums(self):
        out = self.cp.empty(self.n, np.float64)
        each("row_sums", self.n, self.ptr, self.data, out, np.int32(self.n))
        out = out.get()
        if np.any(out <= 0):
            raise ValueError("Zero degree in transfer operator")
        return out

    @cached_property
    def far(self):
        """The copy for long walks."""
        return _walks.Stored(self.cp, self.indptr, self.col, self.data, self.degree, self.x)

    @cached_property
    def inverse(self):
        return upload(self.cp, 1.0 / self.degree)

    @property
    def weight(self):
        return sparse.csr_matrix((self.data.get(), self.col.get(), self.indptr), shape=(self.n, self.n))

    def tilted(self, u, beta):
        return Tilted(self, u, beta)

    def for_flow(self):
        self.__dict__.pop("far", None)
        return self

    def harmonics(self, count):
        cp = self.cp
        try:
            with workspace(cp):
                return _walks.slowest(self.far, count)
        except (OverflowError, cp.cuda.memory.OutOfMemoryError):
            return None

    def __matmul__(self, x):
        """What a cell expects at its next step of every column of a table. The result is where the table is."""
        cp = self.cp
        with workspace(cp):
            there = upload(cp, x if x.ndim == 2 else x[:, None])
            out = cp.empty_like(there)
            by_columns("expected", self.n, *there.shape, self.ptr, self.col, self.data, self.inverse, np.uint64(0), there, out)
            out = out.reshape(x.shape)
            return out if on_device(x) else out.get()

    @cached_property
    def p(self):
        return graph._transition(self.weight, self.degree)

    def row(self, i):
        """The neighbors of a cell and the chances to step to each."""
        sl = slice(self.indptr[i], self.indptr[i + 1])
        return self.col[sl].get(), self.data[sl].get() * (1.0 / self.degree[i])

    def structure(self):
        return Sides(self.indptr, self.col)

    def borders(self, label, height):
        cp, kinds = self.cp, int(label.max()) + 1
        with workspace(cp):
            label, height = upload(cp, label, np.int32), upload(cp, height)
            most, first = cp.zeros(kinds**2, np.float64), filled(kinds**2, self.n, np.int32)
            for again in (0, 1):
                by_rows("borders", self.n, self.ptr, self.col, label, height, most, first, np.float64(graph.LEVEL), *map(np.int32, (self.n, kinds, again)))
            first = first.get()
        return first[first < self.n].astype(np.int64)

    def square(self, u):
        """The sum of all affinities times the squared differences between their cells."""
        cp = self.cp
        with workspace(cp):
            out = cp.empty((self.n, 1), np.float64)
            each("roughness", self.n, self.ptr, self.col, self.data, upload(cp, u), out, np.int32(self.n))
            return float(added(out, cp.empty(1, np.float64)).get()[0])

    def displacement(self, u, scores, order, tracts):
        """How far the next step leads along every axis in the direction in which u rises, averaged over tracts, in the row order of the input; and how far it
        leads along u."""
        cp, n = self.cp, self.n
        with workspace(cp):
            level, x = upload(cp, u), upload(cp, scores)
            out, back = cp.empty_like(x), upload(cp, inverse(order), np.int32)
            by_columns("expected", n, *x.shape, self.ptr, self.col, self.data, self.inverse, level, x, out)
            return placed(cp, tracts.apply(out), back).get(), tracts.average(self @ u - u)

    def saved_transition(self):
        cp = self.cp
        with workspace(cp):
            values = cp.empty_like(self.data)
            by_rows("balance", self.n, self.ptr, self.col, self.data, self.inverse, np.uint64(0), values, np.int32(self.n))
            table = archive(cp, self.ptr, self.col, values, self.degree)
        return self.p if table is None else table


class Tilted:
    """The affinities of a resident walk times exp(beta u / 2) at both ends of an edge, as `fate.tilted`."""

    def __init__(self, graph, u, beta):
        self.graph, self.u, self.beta = graph, u, beta

    def committors(self, accept, time):
        """`fate.committors`; None if the device cannot tell."""
        cp = self.graph.cp
        try:
            with workspace(cp):
                return There(self, accept.toarray() / time).solve()
        except (OverflowError, ArithmeticError, cp.cuda.memory.OutOfMemoryError):
            return None

    def host(self):
        from .fate import tilted

        return tilted(SimpleNamespace(weight=self.graph.weight), self.u, self.beta)


class Passages(Arrival):
    """`arrival.Arrival` for a resident walk: all waves travel on the device, and what they tell stays there until it is averaged over tracts."""

    def __init__(self, walk, local, start=None):
        self.graph, self.local, self.device, self.n, self.factor = walk, local, "cuda", walk.n, None
        self.decay = 1.0 / walk.life
        self.alpha = np.exp(-self.decay)
        self.scale = np.sqrt(walk.degree)
        self.start, self.known = [] if start is None or len(start) > 1 else [int(start[0])], None

    def _depths(self, places):
        """`depth` as a table on the device in the order of the cells."""
        walk, cp, n, m = self.graph.far, self.graph.cp, self.n, len(places)
        width = padded(m, 2)
        cells, values, size = self._begin([*places, *[places[-1]] * (width - m)])
        single = np.array([len(c) == 1 for c in cells])
        pole = upload(cp, np.where(single, [walk.rows[c[0]] for c in cells], -1), np.int32)
        start, shape = cp.zeros((n, width), np.float64), (np.int32(n), np.int32(width))
        rows, column = walk.rows[np.concatenate(cells)], np.repeat(np.arange(width), [len(c) for c in cells])
        each("begin", len(rows), start, upload(cp, rows, np.int32), upload(cp, column, np.int32), upload(cp, np.concatenate(values)), np.int32(len(rows)),
             np.int32(width))
        logs = _settled(_Waves(walk, placed(cp, start), self.alpha), 1.0 - self.alpha)
        strips = (n + _walks.STRIP - 1) // _walks.STRIP
        off, begin = cp.empty((strips, width), np.float64), (pole, np.uint64(0)) if single.all() else (np.uint64(0), start)
        by_columns("mismatch", strips, n, width, walk.ptr, walk.col, walk.weight, logs, *begin, off, np.float64(self.alpha))
        for j in np.flatnonzero(~(peaks(off, 1)[0] <= np.sqrt(EPS))):
            # Summed path by path on the logarithmic scale, and taken to the symmetric form of the walk.
            z = _log_resolvent(self.graph.p, cells[j], self.decay) + np.log(self.scale / size[j])
            each("set_column", n, upload(cp, z[walk.order.get()]), logs, *shape, np.int32(j), np.float64(1))
        out = cp.empty_like(logs)
        each("arriving", out.size, walk.ptr, walk.col, walk.weight, logs, walk.root, pole, out, *shape, np.float64(self.decay))
        return placed(cp, scaled(out, -1.0, less=-peaks(out, 1)[0], own=True)[:, :m], walk.place)

    def charts(self, places):
        cp, n, m = self.graph.cp, self.n, len(places)
        walks, cells, size = [*places, *self.start], [np.ravel(place) for place in places], np.array([np.size(place) for place in places])
        way = np.empty((len(walks), m))
        with workspace(cp):
            charts = cp.empty((n, m), np.float64)
            for sl in panels(len(walks)):
                work = self.graph @ self._depths(walks[sl])
                rank, width = cp.empty_like(work), work.shape[1]
                for j in range(width):
                    column = _ranks(cp, scaled(work, columns=np.array([j])).reshape(n))
                    if sl.start + j == m:
                        self.known = column.get()
                    each("set_column", n, column, rank, *map(np.int32, (n, width, j)), np.float64(1 / (n + 1)))
                there = charts[:, sl]
                if there.size:
                    paste(self.local.apply(rank)[:, :there.shape[1]], there)
                if m:
                    way[sl] = (np.add.reduceat(host(take(self.local.apply(work), np.concatenate(cells))), np.cumsum(size) - size, axis=0) / size[:, None]).T
            return charts, way[:m] - np.diag(way)[:, None]

    def ranks(self, indices):
        start = np.asarray(indices, dtype=np.int64)
        if self.known is not None and list(start) == self.start:
            return self.known
        with workspace(self.graph.cp):
            return _ranks(self.graph.cp, scaled(self.graph @ self._depths([start])).reshape(self.n)).get()

    def mean_depth(self, places):
        with workspace(self.graph.cp):
            return np.concatenate([self.local.apply(self._depths(places[sl])).get() for sl in panels(len(places))], axis=1)
