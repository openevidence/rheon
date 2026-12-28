"""The trajectory graph and its neighborhood integral from packed contacts."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from . import graph
from .device import workspace
from ._mesh import Nominations, kernels
from .device import upload
from .tables import counting, filled, host, on_device, put, scaled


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

    def average(self, field):
        if on_device(field):
            return self.apply(scaled(field))
        table, x = self.table, np.asarray(field)
        cp, n = table.cp, len(table.cut)
        if (x.dtype == np.float64 and x.ndim in (1, 2) and len(x) == n and
                0 < x.size < 1 << 31 and table.k <= 128):
            try:
                with workspace(cp):
                    return self._average(x)
            except cp.cuda.memory.OutOfMemoryError:
                pass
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
        run = kernels()
        data = tuple(upload(cp, v, v.dtype) for v in (table.packed, *self.mass))
        shape = tuple(map(np.int32, (n, table.k, field.size//n)))
        x = field
        y = cp.empty_like(x)
        whole = int(self.stride)
        for step in range(whole+int(whole < self.stride)):
            fraction = np.float64(1. if step < whole else self.stride-whole)
            run('average', ((field.size+127)//128,), 128, *data, x, y, *shape, fraction)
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
        self.run, self.grid = kernels(), ((self.n+3)//4,)
        self.shape = *map(np.int32, (self.n, d, a.k)), np.float64(a.zero)

    def _interfaces(self, labels, groups):
        cp, n = self.rows.cp, self.n
        ids = upload(cp, labels, np.int32)
        best, grid = filled(groups, np.inf), ((n*self.rows.k+127)//128,)
        args = self.packed, self.x, ids
        # First find the upper limits; a second pass emits only pairs
        # meeting one of them. Repeat with the measured capacity if needed.
        null = np.uint64(0)
        self.run('outgoing', grid, 128, *args, best, null, null, null, null, *self.shape, np.int32(0))

        def candidates(bound):
            cap = upload(cp, bound)
            slots = n
            while True:
                origin = cp.empty(slots, cp.int32)
                target = cp.empty(slots, cp.int32)
                cost = cp.empty(slots, cp.float64)
                count = cp.zeros(1, cp.int32)
                self.run('outgoing', grid, 128, *args, cap, count, origin, target, cost, *self.shape, np.int32(slots))
                used = int(count.get()[0])
                if used <= slots:
                    yield origin[:used].get(), target[:used].get(), cost[:used].get()
                    return
                del origin, target, cost
                slots = used

        return graph._complete_interfaces(host(self.rows.x), labels, self.rows.cut, best.get(), candidates, device="cuda")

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
        self.run('mutual', self.grid, 128, self.packed, self.x, self.cut, *self.shells, parent, ptr, columns, *self.shape, np.int32(count))

    def adjacency(self, *, weigh=True):
        """The connected graph by rows, and how many pieces it had: where every row begins, on the host, and on the device its columns in ascending order and
        what they weigh. Without weights only which cells are neighbors."""
        from ._contacts import _labels

        cp, n, k = self.rows.cp, self.n, self.rows.k
        parent = counting(n)
        size = cp.empty(n, cp.int32)
        null = np.uint64(0)
        self._mutual(size, null, True, parent)
        links = parent.get()
        labels = _labels(links) if np.any(links[1:] == np.arange(1, n)) else np.zeros(n, dtype=np.int64)
        components = int(labels.max())+1
        extra = self._bridges(labels, components)
        del parent, labels, links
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
            put(col, at, ends[1])
        threads = min(1024, 1 << max(5, (k-1).bit_length()))
        self.run('order', (n,), threads, p, col)
        if not weigh:
            return ptr, col, None, components
        w = cp.empty(len(col), cp.float64)
        self.run('affinities', self.grid, 128, p, col, self.x, upload(cp, self.r), w, self.shape[0], self.shape[1], self.shape[3])
        if len(self.rows.shells[1]):
            self.run('fractional', self.grid, 128, p, col, w, *self.shells, np.int32(n))
        if extra is not None:
            # Crossing weights use a different bandwidth.
            at = cp.empty(len(a), cp.int32)
            self.run('locate', ((len(a)+127)//128,), 128, p, col, *ends, at, np.int32(len(a)))
            if np.any(at.get() < 0):
                raise ArithmeticError('Missing bridge in ordered row table')
            put(w, at, extra.data)
        return ptr, col, w, components

    def duplicates(self):
        dist = self.rows.cp.empty(self.n, self.rows.cp.float64)
        self.run('level', ((self.n+127)//128,), 128, self.packed, self.x, dist, *self.shape[:3], np.int32(1), self.shape[3])
        return np.flatnonzero(dist.get() == 0.)


def sides(cp, x):
    """Which cells at `x` are neighbors of each other, every piece joined to those closest to it; None if the device cannot tell."""
    from ._resident import Sides

    rows = Nominations.of(cp, x)
    if rows is None:
        return None
    try:
        with workspace(cp):
            return Sides(*_Edges(rows).adjacency(weigh=False)[:2])
    except (cp.cuda.memory.OutOfMemoryError, OverflowError):
        return None


def motion(table, x, rings=()):
    """Return the neighborhood integral, transfer operator and coincident sites."""
    from ._resident import Resident

    mass, cp = [], table.cp
    rows = Nominations.from_table(table, x, mass)
    if rows is None:
        return None
    try:
        with workspace(cp):
            edges = _Edges(rows)
            ptr, col, w, count = edges.adjacency()
            duplicates = edges.duplicates()
            if rings or len(x) <= 4096:
                weight = sparse.csr_matrix((w.get(), col.get(), ptr), shape=(len(x),) * 2)
                weight = graph.closed(host(x) if rings else x, weight, edges.r, rings, device="cuda")
            del edges
            if len(x) <= 4096:
                g = graph.StagedTransfer(weight, count, rows.stride, host(x))
            else:
                g = Resident.of(cp, weight, count, rows.stride, x) if rings else Resident(cp, ptr, col, w, count, rows.stride, x)
    except (cp.cuda.memory.OutOfMemoryError, OverflowError):
        return None
    return Tracts(table, mass, rows.stride), g, duplicates
