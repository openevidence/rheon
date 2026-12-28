"""A reversible walk stored as the nominations that define it.

Between products, keep only the k neighbor IDs, one squared radius
per row, and sparse replacements for *complete* fractional shells.
The original coordinates plus these integers recover the directed
weights, including the choice of who nominated whom. Assemble the
sorted symmetric graph only while working on that view.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _contacts
from .device import program, upload, workspace
from .geometry import EPS, blocks
from .graph import _kernel, mesh, tract_size
from .tables import argsort, counting, filled, host, inverse, norms, numbered, take


def kernels():
    return program("_mesh.cu", TILE=_contacts._TILE)


def _threads(count):
    return (count + 127) // 128,


def _shells(x, k, split, cut, zero, tol, mass=None):
    """The same all-site comparison as graph.neighborhood for ambiguous rows."""
    n = len(x)
    size = np.zeros(n, dtype=np.int64)
    ids, weights = [], []
    radius = np.sqrt(cut)
    total = (n - len(split))*k
    for i in split:
        distance = norms(x, center=host(take(x, np.array([i])))[0])
        distance[distance <= zero] = 0.
        distance[i] = np.inf
        interior = distance < cut[i] - tol
        shell = np.abs(distance - cut[i]) <= tol
        fraction = (k - int(interior.sum())) / int(shell.sum())
        selected = np.flatnonzero(interior | shell)
        prob = _kernel(distance[selected], radius[i], radius[selected])
        part = np.where(shell[selected], fraction, 1.)
        prob *= part
        if mass is not None:
            mass.append((selected, part/k))
        # As in the CSR sum, discard any entries with zero weight.
        live = prob != 0.
        size[i] = int(live.sum())
        total += size[i]
        # Signed row pointers and a warp's final increment must fit.
        if not size[i] or 2*total + 32 >= 1 << 31:
            return None
        ids.append(selected[live].astype(np.int32))
        weights.append(prob[live])
    ptr = np.zeros(n+1, dtype=np.int32)
    np.cumsum(size, out=ptr[1:])
    return (ptr, np.concatenate(ids) if ids else np.empty(0, np.int32),
            np.concatenate(weights) if weights else np.empty(0))


@dataclass
class Packed:
    """Ordered neighbor IDs, their boundary and the squared tract radius.

    The optional ID just beyond the mesh allows the same table to serve
    shorter prefixes and the check for a fractional last shell. Distances
    are recovered from the caller's metric, not rounded to a shorter code.
    """

    cp: object
    k: int
    packed: object              # three bytes for every number, on the device
    following: np.ndarray | None
    far: np.ndarray | None
    cut: np.ndarray
    tied: np.ndarray
    zero: float
    tol: float

    @classmethod
    def of(cls, cp, x, mapped_error=0., *, keep_guard=True):
        n, d = x.shape
        k, s = mesh(n), tract_size(n)
        if x.dtype != np.float64 or not 128 < n <= 1 << 24 or k+1 >= n or 2*n*k + 32 >= 1 << 31:
            return None
        largest = np.max(norms(x))
        err = max(n, d)*EPS*np.sqrt(largest) + mapped_error
        zero = (2*err)**2
        gamma = (d+2)*EPS / (1 - (d+2)*EPS)
        tol = 8 * largest * gamma
        packed = cut = split = following = None

        def collect(raw, query, index, distance, start, groups, reverse, order=None):
            nonlocal packed, cut, split, following
            if packed is None:
                packed = cp.empty(3*n*k, cp.uint8)
                cut, split = cp.empty(n, cp.float64), cp.empty(n, cp.uint8)
                following = cp.empty(n, cp.int32) if keep_guard else np.uint64(0)
            rows = len(index)
            kernels()("pack", _threads(rows*k), 128, index, distance, packed, cut, split, following,
                      *map(np.int32, (n, k, start, groups, rows)), np.float64(zero), np.float64(tol), np.uint64(0) if order is None else order)

        far = np.empty(n) if k < s else None
        if not _contacts.accelerated(x, x, k+1, max(k+1, s), True, consume=collect, outer=far):
            return None
        return cls(cp, k, packed, following.get() if keep_guard else None, far, cut.get(), np.flatnonzero(split.get()), zero, tol)

    @property
    def width(self):
        return self.k + int(self.following is not None)

    def ids(self, count):
        """The same numbers on the host."""
        if not 0 < count <= self.width:
            raise ValueError("Invalid rank count")
        n, near = len(self.cut), min(self.k, count)
        out = np.empty((n, count), np.int32)
        out[:, :near] = host(self.packed).reshape(n, self.k, 3)[:, :near] @ np.array([1, 1 << 8, 1 << 16], np.int32)
        if count > self.k:
            out[:, self.k] = self.following
        return out

    def _host(self, x, count):
        index, x = self.ids(count), host(x)
        values, d = np.zeros(index.shape), x.shape[1]
        for sl in blocks(len(x), count, item_bytes=16):
            for j in range(d):
                diff = x[sl, j:j+1] - x[index[sl], j]
                values[sl] += diff * diff
        return index, values

    def _read(self, x, count):
        cp = self.cp
        packed = upload(cp, self.packed, np.uint8)
        guard = upload(cp, self.following, np.int32) if count > self.k else np.uint64(0)
        source = upload(cp, x)
        rows, d = x.shape
        index, values = np.empty((rows, count), np.int32), np.empty((rows, count))
        for sl in blocks(rows, count, item_bytes=12):
            size = sl.stop-sl.start
            ids, cost = cp.empty((size, count), cp.int32), cp.empty((size, count), cp.float64)
            kernels()("prefix", _threads(size*count), 128, packed, guard, source, ids, cost, *map(np.int32, (d, self.k, count, sl.start, size)))
            index[sl], values[sl] = ids.get(), cost.get()
            del ids, cost
        return index, values

    def prefix(self, x, count):
        if not 0 < count <= self.width or len(x) != len(self.cut):
            raise ValueError("Incompatible contact table")
        try:
            with workspace(self.cp):
                return self._read(x, count)
        except self.cp.cuda.memory.OutOfMemoryError:
            pass
        return self._host(x, count)

    def components(self, eligible):
        """Eligible rows can nominate every site, whether eligible or not."""
        cp, n = self.cp, len(self.cut)
        if np.shape(eligible) != (n,):
            raise ValueError("Invalid site mask")
        try:
            with workspace(cp):
                parent = counting(n)
                kernels()("connect_sites", _threads(n*self.k), 128, upload(cp, self.packed, np.uint8), upload(cp, eligible, np.uint8), parent,
                                   np.int32(n), np.int32(self.k))
                labels = parent.get()
                del parent
        except cp.cuda.memory.OutOfMemoryError:
            return None
        return _contacts._labels(labels)


def forest(table, x, k):
    """The spanning passes of the density graph, in descending order of height.

    Each undirected pair has a distinct key: the two site ranks in
    decreasing order. The least pair leaving any component therefore
    belongs to the unique minimum spanning forest. Select all such
    pairs at once, then sort the selected keys to recover the same
    ordering as visiting every pair in turn.
    """
    cp = table.cp
    if not 0 < k <= table.k or len(x) != len(table.cut):
        raise ValueError("Incompatible density graph")
    try:
        with workspace(cp):
            return _forest(cp, table, x, k)
    except cp.cuda.memory.OutOfMemoryError:
        return None


def _forest(cp, table, x, k):
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    n, d = x.shape
    run, grid, shape = kernels(), _threads(n*k), tuple(map(np.int32, (n, table.k, k)))
    near = upload(cp, table.packed, np.uint8)
    squared = cp.empty(n, cp.float64)
    run("level", _threads(n), 128, near, upload(cp, x), squared, shape[0], np.int32(d), *shape[1:], np.float64(table.zero))
    order = argsort(np.sqrt(squared.get()), device="cuda")
    rank = inverse(order)
    index = upload(cp, rank, np.int32)
    best = index.copy()
    run("ascent", grid, 128, near, index, best, *shape)
    basin = order[best.get()]
    while True:
        step = basin[basin]
        if np.array_equal(step, basin):
            break
        basin = step
    roots, component, _ = numbered(basin)
    count, selected = len(roots), []
    # Components are numbered by their least peak before and after
    # contraction. Each edge reduces the component count by one.
    sentinel = np.uint64(n*n)
    while count > 1:
        keys = filled(count, sentinel, np.uint64)
        run("links", grid, 128, near, index, upload(cp, component, np.int32), keys, *shape)
        chosen = np.unique(keys.get())
        chosen = chosen[chosen < sentinel].astype(np.int64)
        if not len(chosen):
            break
        selected.append(chosen)
        a, b = np.divmod(chosen, n)
        pairs = component[order[a]], component[order[b]]
        links = sparse.csr_matrix((np.ones(len(a)), pairs), shape=(count, count))
        size, label = connected_components(links, directed=False)
        if size != count-len(chosen):
            raise ArithmeticError("Inconsistent spanning forest")
        component = label[component]
        count = size
    keys = np.sort(np.concatenate(selected)) if selected else np.empty(0, np.int64)
    a, b = np.divmod(keys, n)
    late = order[a]
    found = [(i, i, j, h) for i, j, h in zip(late.tolist(), basin[late].tolist(), basin[order[b]].tolist())]
    return rank, basin, found, component if count > 1 else None


@dataclass
class Nominations:
    cp: object
    x: np.ndarray
    k: int
    packed: np.ndarray
    cut: np.ndarray
    zero: float
    stride: float
    shells: tuple

    @classmethod
    def of(cls, cp, x, mapped_error=0.):
        table = Packed.of(cp, x, mapped_error, keep_guard=False)
        return None if table is None else cls.from_table(table, x)

    @classmethod
    def from_table(cls, table, x, mass=None):
        cp, k, archive = table.cp, table.k, table.packed
        far, radius2, tied, zero, tol = table.far, table.cut, table.tied, table.zero, table.tol
        step = 1.
        if far is not None and np.any(radius2):
            near = radius2 > 0
            step = float(np.exp(np.mean(np.log(far[near] / radius2[near]))))
        table = _shells(x, k, tied, radius2, zero, tol, mass)
        if table is None:
            return None
        return cls(cp, x, k, archive, radius2, zero, step, table)

    def edges(self):
        """The symmetric affinities by rows on the device: where a row begins, its columns, and what they weigh once each is divided by the roots of the sums of
        both rows. These sums, and for every cell a link toward the first one of its part of the graph, are on the host. Every row begins at a multiple of four,
        and in what is left of the one before it the cell itself has no weight."""
        cp, k, (n, d) = self.cp, self.k, self.x.shape
        run, grid = kernels(), ((n + 3) // 4,)         # one warp for every row
        x, cut, packed = upload(cp, self.x), upload(cp, self.cut), upload(cp, self.packed, np.uint8)
        shells = tuple(upload(cp, t, t.dtype) for t in self.shells)
        parent, incoming = counting(n), cp.zeros(n, cp.int32)
        shape = *map(np.int32, (n, d, k)), np.float64(self.zero)
        run("neighbors", grid, 128, packed, x, cut, *shells, parent, incoming, incoming, incoming, *shape, np.int32(1))
        own = np.diff(self.shells[0])
        own[own == 0] = k
        ptr = np.zeros(n + 1, dtype=np.int32)
        np.cumsum((own + incoming.get() + 3) // 4 * 4, out=ptr[1:])
        start, cursor = upload(cp, ptr, np.int32), upload(cp, ptr[:-1] + own, np.int32)
        col = filled(int(ptr[-1]), np.iinfo(np.int32).max, np.int32)
        run("neighbors", grid, 128, packed, x, cut, *shells, parent, start, cursor, col, *shape, np.int32(0))
        # Twice the average number of nominations, rounded up to whole warps. Longer rows are sorted by one lane.
        run("order", (n,), min(1024, 1 << max(5, (2 * k - 1).bit_length())), start, col)
        weight, mass = cp.empty(len(col), cp.float64), cp.empty(n, cp.float64)
        run("weights", grid, 128, start, col, x, cut, upload(cp, np.sqrt(self.cut)), *shells, weight, mass, *shape[:2], shape[3])
        mass = mass.get()
        if not np.all(mass > 0):
            raise ValueError("Zero degree in transfer operator")
        run("scale", grid, 128, start, col, weight, upload(cp, 1 / np.sqrt(mass)), shape[0])
        return start, col, weight, mass, parent.get()


def terminal_forest(cp, depth, matrix):
    """Upper-triangle minimum spanning forest, in stable depth order.

    Every cut has a unique lightest (depth, row, column) edge and its
    inclusion is forced. The keys are integers, including at exact ties.
    Fall back to the general sort for duplicated entries or wide keys.
    """
    n = len(depth)
    if (not n or depth.shape != (n,) or getattr(matrix, 'format', None) != 'csr' or
            matrix.shape != (n, n) or
            not matrix.has_canonical_format or matrix.nnz + 32 >= 1 << 31 or
            depth.dtype != np.int64 or depth.min() < 0 or int(depth.max()) >= 1 << 53 or
            (int(depth.max())+1)*n*n > np.iinfo(np.uint64).max):
        return None
    try:
        with workspace(cp):
            keys = _terminal_keys(cp, depth, matrix)
    except cp.cuda.memory.OutOfMemoryError:
        return None
    keys.sort()
    level, pair = np.divmod(keys, n*n)
    row, col = np.divmod(pair, n)
    return level.astype(float) + 1., row, col


def _terminal_keys(cp, depth, matrix):
    n = len(depth)
    run, grid = kernels(), _threads(n)
    ptr, col = (upload(cp, a, np.int32) for a in (matrix.indptr, matrix.indices))
    order, label = upload(cp, depth, np.int64), counting(n)
    parent, tree, count = cp.empty_like(label), cp.empty(n, cp.uint64), cp.zeros(1, cp.int32)
    changed, previous = cp.zeros(1, cp.int32), 0
    while previous < n-1:
        best = filled(n, np.iinfo(np.uint64).max, np.uint64)
        run("terminal_cuts", ((n+3)//4,), 128, ptr, col, order, label, best, np.int32(n))
        run("terminal_join", grid, 128, best, label, parent, tree, count, np.int32(n))
        total = int(count.get()[0])
        if not previous <= total < n:
            raise ArithmeticError('Invalid number of edges in a forest')
        if total == previous:
            break
        previous = total
        # At most n-1 links to a root. Each jump doubles the distance.
        for _ in range((n-1).bit_length()):
            changed.fill(0)
            run("double_path", grid, 128, parent, label, changed, np.int32(n))
            parent, label = label, parent
            if not int(changed.get()[0]):
                break
        label, parent = parent, label
    return tree[:previous].get()
