"""The trajectory graph and its neighborhood integral from packed contacts."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import sparse

from . import graph
from ._cosine import _workspace
from ._mesh import Nominations, _module
from .device import upload


class Tracts:
    """The successive means that carry a field to one tract width."""

    def __init__(self, table, mass, stride):
        self.table, self.stride = table, stride
        n = len(table.cut)
        ptr = np.zeros(n+1, np.int32)
        if mass:
            ptr[table.tied+1] = [len(ids) for ids, part in mass]
            np.cumsum(ptr, out=ptr)
            ids = np.concatenate([ids for ids, part in mass]).astype(np.int32, copy=False)
            values = np.concatenate([part for ids, part in mass])
        else:
            ids, values = np.empty(0, np.int32), np.empty(0)
        self.mass = ptr, ids, values

    def retain(self):
        """Only after the spectrum, move the packed archive to its reader."""
        table, cp = self.table, self.table.cp
        try:
            with _workspace(cp):
                self.table = replace(table, packed=upload(cp, table.packed, np.uint8))
        except cp.cuda.memory.OutOfMemoryError:
            pass

    def average(self, field):
        table, x = self.table, np.asarray(field)
        cp, n = table.cp, len(table.cut)
        if (x.dtype == np.float64 and x.ndim in (1, 2) and len(x) == n and
                0 < x.size < 1 << 31 and table.k <= 128):
            try:
                with _workspace(cp):
                    return self._average(x)
            except cp.cuda.memory.OutOfMemoryError:
                pass
        if isinstance(table.packed, cp.ndarray):
            table = replace(table, packed=table.packed.get())
        ptr, ids, values = self.mass
        mass = sparse.csr_matrix((values, ids, ptr), shape=(n, n))[table.tied]
        local = graph.Neighborhood(table.ids(table.k), None, None, None,
                                   table.tied, mass, self.stride)
        return local.average(field)

    def _average(self, field):
        return self.apply(upload(self.table.cp, field)).get()

    def apply(self, field):
        """Average a private, contiguous device field, reusing its input."""
        table = self.table
        cp, n = table.cp, len(field)
        mean = _module(table.bits).get_function('average')
        data = tuple(upload(cp, v, v.dtype) for v in (table.packed, *self.mass))
        shape = tuple(map(np.int32, (n, table.k, field.size//n)))
        x = field
        y = cp.empty_like(x)
        whole = int(self.stride)
        for step in range(whole+int(whole < self.stride)):
            fraction = np.float64(1. if step < whole else self.stride-whole)
            mean(((field.size+127)//128,), (128,), (*data, x, y, *shape, fraction))
            x, y = y, x
        return x


class _Edges:
    """The reciprocal adjacency, plus all nominations crossing a component cut."""

    def __init__(self, nominations):
        self.rows = a = nominations
        cp = a.cp
        self.n, d = a.x.shape
        self.packed = upload(cp, a.packed, np.uint8)
        self.x = upload(cp, a.x)
        self.r = np.sqrt(a.cut)
        self.cut = upload(cp, a.cut)
        self.shells = tuple(upload(cp, z, z.dtype) for z in a.shells)
        self.run = _module(a.bits).get_function
        self.grid, self.block = ((self.n+3)//4,), (128,)
        self.shape = *map(np.int32, (self.n, d, a.k)), np.float64(a.zero)

    def _interfaces(self, labels, groups):
        cp, n = self.rows.cp, self.n
        ids = upload(cp, labels, np.int32)
        best = cp.full(groups, cp.inf, cp.float64)
        fn = self.run('outgoing')
        grid = ((n*self.rows.k+127)//128,)
        args = self.packed, self.x, ids
        # First find the upper limits; a second pass emits only pairs
        # meeting one of them. Repeat with the measured capacity if needed.
        null = np.uint64(0)
        fn(grid, self.block, (*args, best, null, null, null, null, *self.shape, np.int32(0)))

        def candidates(bound):
            cap = upload(cp, bound)
            slots = n
            while True:
                origin = cp.empty(slots, cp.int32)
                target = cp.empty(slots, cp.int32)
                cost = cp.empty(slots, cp.float64)
                count = cp.zeros(1, cp.int32)
                fn(grid, self.block, (*args, cap, count, origin, target, cost, *self.shape, np.int32(slots)))
                used = int(count.get()[0])
                if used <= slots:
                    yield origin[:used].get(), target[:used].get(), cost[:used].get()
                    return
                del origin, target, cost
                slots = used

        return graph._complete_interfaces(self.rows.x, labels, self.rows.cut, best.get(), candidates)

    def _bridges(self, labels, groups):
        """Contract connected components, not individual sites, between cuts."""
        extra = []
        while groups > 1:
            pairs = self._interfaces(labels, groups)
            a, b, weight = graph._bridging(pairs, labels, groups, self.r)
            extra.append((a, b, weight))
            links = sparse.csr_matrix((np.ones(len(a)), (labels[a], labels[b])), shape=(groups, groups))
            size, new = sparse.csgraph.connected_components(links, directed=False)
            if size >= groups:
                raise ArithmeticError('Unable to connect the observation geometry')
            groups, labels = size, new[labels]
        if extra:
            # Once connected, a pair can never reappear on a later cut.
            a, b, weight = map(np.concatenate, zip(*extra))
            edge = sparse.csr_matrix((weight, (a, b)), shape=(self.n, self.n))
            return edge.maximum(edge.T)
        return None

    def _mutual(self, ptr, columns, count, parent):
        self.run('mutual')(self.grid, self.block, (
            self.packed, self.x, self.cut, *self.shells, parent, ptr, columns,
            *self.shape, np.int32(count)))

    def adjacency(self, *, weigh=True):
        """The connected graph on the host, and how many pieces it had. Without weights only which cells are neighbors."""
        from ._contacts import _labels

        cp, n, k = self.rows.cp, self.n, self.rows.k
        parent = upload(cp, np.arange(n), np.int32)
        size = cp.empty(n, cp.int32)
        null = np.uint64(0)
        self._mutual(size, null, True, parent)
        labels = _labels(parent.get())
        components = int(labels.max())+1
        extra = self._bridges(labels, components)
        del parent, labels
        ptr = np.zeros(n+1, np.int32)
        lengths = size.get().astype(np.int64)
        if extra is not None:
            lengths += np.diff(extra.indptr)
        if lengths.sum() + 32 >= 1 << 31:
            raise OverflowError('Too many directed contacts for a device row table')
        np.cumsum(lengths, out=ptr[1:])
        p = upload(cp, ptr, np.int32)
        col = cp.empty(int(ptr[-1]), cp.int32)
        self._mutual(p, col, False, null)
        if extra is not None:
            # Mutual contacts already occupy the first slots in each row.
            # Each bridge joins different components and is therefore new.
            a = np.repeat(np.arange(n, dtype=np.int32), np.diff(extra.indptr))
            j = np.arange(len(a), dtype=np.int32)
            at = ptr[a+1] - (extra.indptr[a+1] - j)
            ends = upload(cp, a, np.int32), upload(cp, extra.indices, np.int32)
            col[upload(cp, at, np.int32)] = ends[1]
        threads = min(1024, 1 << max(5, (k-1).bit_length()))
        self.run('order')((n,), (threads,), (p, col))
        if not weigh:
            graph_w = sparse.csr_matrix((np.ones(len(col), np.int8), col.get(), ptr), shape=(n, n))
            graph_w.has_sorted_indices = graph_w.has_canonical_format = True
            return graph_w, components
        raw = cp.empty(len(col), cp.float64)
        self.run('affinities')(self.grid, self.block, (
            p, col, self.x, upload(cp, self.r), raw, self.shape[0], self.shape[1], self.shape[3]))
        w = raw.get()
        if extra is not None:
            at = cp.empty(len(a), cp.int32)
            self.run('locate')(((len(a)+127)//128,), self.block, (
                p, col, *ends, at, np.int32(len(a))))
            where = at.get()
            if np.any(where < 0):
                raise ArithmeticError('Missing bridge in ordered row table')
            # Crossing weights use a different bandwidth. Do not
            # exponentiate those slots at the neighborhood scale.
            w[where] = 0.
        np.exp(w, out=w)
        if len(self.rows.shells[1]):
            raw.set(w)
            self.run('fractional')(self.grid, self.block, (p, col, raw, *self.shells, np.int32(n)))
            raw.get(out=w)
        graph_w = sparse.csr_matrix((w, col.get(), ptr), shape=(n, n))
        graph_w.has_sorted_indices = True
        if extra is not None:
            graph_w.data[where] = extra.data
        return graph_w, components

    def duplicates(self):
        dist = self.rows.cp.empty(self.n, self.rows.cp.float64)
        self.run('level')(((self.n+127)//128,), self.block, (
            self.packed, self.x, dist, *self.shape[:3], np.int32(1), self.shape[3]))
        return np.flatnonzero(dist.get() == 0.)


def sides(cp, x):
    """Which cells at `x` are neighbors of each other, every piece joined to those closest to it; None if the device cannot tell."""
    rows = Nominations.of(cp, x)
    if rows is None:
        return None
    try:
        with _workspace(cp):
            return _Edges(rows).adjacency(weigh=False)[0]
    except (cp.cuda.memory.OutOfMemoryError, OverflowError):
        return None


def motion(table, x, rings=()):
    """Return the neighborhood integral, transfer operator and coincident sites."""
    mass = []
    rows = Nominations.from_table(table, x, mass)
    if rows is None:
        return None
    try:
        with _workspace(table.cp):
            edges = _Edges(rows)
            weight, count = edges.adjacency()
            weight = graph.closed(x, weight, edges.r, rings)
            duplicates = edges.duplicates()
            del edges
    except (table.cp.cuda.memory.OutOfMemoryError, OverflowError):
        return None
    from ._transit import move

    stride = rows.stride
    del rows
    g = graph.StagedTransfer(weight, count, stride)
    g = move(table.cp, g)
    del weight
    table.recover()
    return Tracts(table, mass, stride), g, duplicates
