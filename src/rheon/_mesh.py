"""A reversible walk stored as the nominations that define it.

Between products, keep only the k neighbor IDs, one squared radius
per row, and sparse replacements for *complete* fractional shells.
The original coordinates plus these integers recover the directed
weights, including the choice of who nominated whom. Assemble the
sorted symmetric graph only while working on that view.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np

from . import _contacts
from .device import _Rows, upload
from .geometry import EPS, blocks, squared_norm
from .graph import _kernel, mesh, tract_size


@lru_cache(None)
def _module(bits):
    import cupy as cp

    header = f"constexpr int Bits = {bits}, Tile = {_contacts._TILE};\n"
    program = files(__package__).joinpath("_mesh.cu").read_text(encoding="utf-8")
    return cp.RawModule(code=header + program, options=("--fmad=false", "--std=c++17"))


class _Operator(_Rows):
    def __init__(self, cp, ptr, col, data, degree, connected):
        self.cp, self.shape, self.large = cp, (len(degree),) * 2, False
        self.ptr, self.col, self.data = ptr, col, data
        self.stationary = np.sqrt(degree / degree.sum())
        self.connected = connected

    def _compact(self, module):
        """In-place, lossless coding of the weights with a half-word site index."""
        cp = self.cp
        words = self.data.view(cp.uint64)
        # At least one bit leaves a valid shift even for a matrix with
        # fewer than 65536 rows. In that case the high ID part is zero.
        borrow = max(1, (self.shape[0]-1).bit_length()-16)
        low, high = words.min(), words.max()
        base = np.uint64(low.get())
        shift = 64-borrow
        if int(high.get())-int(base) >= 1 << shift:
            return
        ids = cp.empty(len(words), cp.uint16)
        module.get_function('encode_rows')(((len(words)+127)//128,), (128,), (
            self.col, ids, words, base, np.int32(shift), np.int32(len(words))))
        self.col, self.data, self.base, self.borrowed = ids, words, base, borrow


def _shells(x, k, split, cut, zero, tol, mass=None):
    """The same all-site comparison as graph.neighborhood for ambiguous rows."""
    n, d = x.shape
    size = np.zeros(n, dtype=np.int64)
    ids, weights = [], []
    radius = np.sqrt(cut)
    total = (n - len(split))*k
    for i in split:
        distance = np.empty(n)
        for sl in blocks(n, d):
            distance[sl] = squared_norm(x[sl] - x[i])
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
    bits: int
    packed: np.ndarray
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
        bits = (n-1).bit_length()
        stride = (bits*k + 7)//8
        if (x.dtype != np.float64 or not 8 <= bits <= 24 or k+1 >= n or
                2*n*k + 32 >= 1 << 31):
            return None
        largest = np.max(squared_norm(x))
        err = max(n, d)*EPS*np.sqrt(largest) + mapped_error
        zero = (2*err)**2
        gamma = (d+2)*EPS / (1 - (d+2)*EPS)
        tol = 8 * largest * gamma
        packed = cut = split = following = None
        pool = cp.cuda.MemoryPool()

        def collect(raw, query, index, distance, start, groups, reverse, order=None):
            nonlocal packed, cut, split, following
            if packed is None:
                packed = cp.zeros(n*stride + 3, cp.uint8)
                cut, split = cp.empty(n, cp.float64), cp.empty(n, cp.uint8)
                following = cp.empty(n, cp.int32) if keep_guard else np.uint64(0)
            rows = len(index)
            _module(bits).get_function("pack")(((rows*stride + 127)//128,), (128,), (
                index, distance, packed, cut, split, following,
                *map(np.int32, (n, k, start, groups, rows)), np.float64(zero), np.float64(tol),
                np.uint64(0) if order is None else order,
            ))

        far = np.empty(n) if k < s else None
        try:
            if not _contacts.accelerated(x, x, k+1, max(k+1, s), True, consume=collect, pool=pool, outer=far):
                return None
            archive, radius2, tied = packed.get(), cut.get(), np.flatnonzero(split.get())
            next_id = following.get() if keep_guard else None
        except cp.cuda.memory.OutOfMemoryError:
            return None
        finally:
            packed = cut = split = following = None
            pool.free_all_blocks()
        return cls(cp, k, bits, archive, next_id, far, radius2, tied, zero, tol)

    @property
    def width(self):
        return self.k + int(self.following is not None)

    def hold(self):
        """Store the main nominations on their reader's device between stages."""
        from ._cosine import _workspace

        cp = self.cp
        try:
            with _workspace(cp):
                self.packed = upload(cp, self.packed, np.uint8)
        except cp.cuda.memory.OutOfMemoryError:
            pass

    def recover(self):
        """Return the bytes before using device memory to grow the basis."""
        if isinstance(self.packed, self.cp.ndarray):
            self.packed = self.packed.get()

    def ids(self, count):
        """Decode in row order without a device or a full table of bits."""
        if not 0 < count <= self.width:
            raise ValueError("Invalid rank count")
        n = len(self.cut)
        self.recover()
        out = np.empty((n, count), np.int32)
        stride = (self.k*self.bits + 7)//8
        for j in range(min(self.k, count)):
            start, shift = divmod(j*self.bits, 8)
            word = np.ndarray((n,), '<u4', self.packed, start, (stride,))
            out[:, j] = (word >> shift) & ((1 << self.bits) - 1)
        if count > self.k:
            out[:, self.k] = self.following
        return out

    def _host(self, x, count):
        index, d = self.ids(count), x.shape[1]
        values = np.zeros(index.shape)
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
        take = _module(self.bits).get_function('prefix')
        for sl in blocks(rows, count, item_bytes=12):
            size = sl.stop-sl.start
            ids, cost = cp.empty((size, count), cp.int32), cp.empty((size, count), cp.float64)
            take(((size*count + 127)//128,), (128,), (
                packed, guard, source, ids, cost, *map(np.int32, (d, self.k, count, sl.start, size))))
            ids.get(out=index[sl])
            cost.get(out=values[sl])
            del ids, cost
        return index, values

    def prefix(self, x, count):
        if not 0 < count <= self.width or len(x) != len(self.cut):
            raise ValueError("Incompatible contact table")
        from ._cosine import _workspace

        try:
            with _workspace(self.cp):
                return self._read(x, count)
        except self.cp.cuda.memory.OutOfMemoryError:
            pass
        return self._host(x, count)

    def components(self, eligible):
        """Eligible rows can nominate every site, whether eligible or not."""
        cp, n = self.cp, len(self.cut)
        if np.shape(eligible) != (n,):
            raise ValueError("Invalid site mask")
        from ._cosine import _workspace

        try:
            with _workspace(cp):
                parent = upload(cp, np.arange(n, dtype=np.int32), np.int32)
                _module(self.bits).get_function('connect_sites')(((n*self.k+127)//128,), (128,), (
                    upload(cp, self.packed, np.uint8), upload(cp, eligible, np.uint8), parent,
                    np.int32(n), np.int32(self.k)))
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
    from ._cosine import _workspace

    cp = table.cp
    if not 0 < k <= table.k or len(x) != len(table.cut):
        raise ValueError("Incompatible density graph")
    try:
        with _workspace(cp):
            return _forest(cp, table, x, k)
    except cp.cuda.memory.OutOfMemoryError:
        return None


def _forest(cp, table, x, k):
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    n, d = x.shape
    module = _module(table.bits)
    grid, block = ((n*k+127)//128,), (128,)
    shape = tuple(map(np.int32, (n, table.k, k)))
    near = upload(cp, table.packed, np.uint8)
    squared = cp.empty(n, cp.float64)
    module.get_function('level')(((n+127)//128,), block, (
        near, upload(cp, x), squared, shape[0], np.int32(d), *shape[1:], np.float64(table.zero)))
    order = np.argsort(np.sqrt(squared.get()), kind='stable')
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    index = upload(cp, rank, np.int32)
    best = index.copy()
    module.get_function('ascent')(grid, block, (near, index, best, *shape))
    basin = order[best.get()]
    while True:
        step = basin[basin]
        if np.array_equal(step, basin):
            break
        basin = step
    roots, component = np.unique(basin, return_inverse=True)
    count, selected = len(roots), []
    # Components are numbered by their least peak before and after
    # contraction. Each edge reduces the component count by one.
    sentinel = np.uint64(n*n)
    while count > 1:
        keys = cp.full(count, sentinel, cp.uint64)
        module.get_function('links')(grid, block, (
            near, index, upload(cp, component, np.int32), keys, *shape))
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
    bits: int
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
        cp, k, bits, archive = table.cp, table.k, table.bits, table.packed
        far, radius2, tied, zero, tol = table.far, table.cut, table.tied, table.zero, table.tol
        step = 1.
        if far is not None and np.any(radius2):
            near = radius2 > 0
            step = float(np.exp(np.mean(np.log(far[near] / radius2[near]))))
        table = _shells(x, k, tied, radius2, zero, tol, mass)
        if table is None:
            return None
        return cls(cp, x, k, bits, archive, radius2, zero, step, table)

    def _operator(self, pool, spatial):
        cp, k = self.cp, self.k
        n, d = self.x.shape
        module = _module(self.bits)
        grid, block = ((n+3)//4,), (128,)  # one warp per row
        x, cut = upload(cp, self.x), upload(cp, self.cut)
        packed = upload(cp, self.packed, np.uint8)
        table = tuple(upload(cp, t, t.dtype) for t in self.shells)
        parent = upload(cp, np.arange(n, dtype=np.int32), np.int32)
        cursor = cp.zeros(n, cp.int32)
        shape = np.int32(n), np.int32(d), np.int32(k), np.float64(self.zero)
        edges = module.get_function("neighbors")
        edges(grid, block, (packed, x, cut, *table, parent, cursor, cursor, cursor, *shape, np.int32(1)))
        # Roots only decrease; the graph is connected iff zero is the sole root.
        connected = not np.any(parent.get()[1:] == np.arange(1, n))
        width = np.diff(self.shells[0])
        width[width == 0] = k
        lengths = cursor.get() + width
        ptr = np.zeros(n+1, dtype=np.int32)
        if spatial:
            # Consecutive warps see nearby rows of their input when the
            # leading coordinate is informative. Reorder the *storage*,
            # not the sites or the within-row floating point sequence.
            order = np.argsort(self.x[:, 0], kind='stable')
            site = upload(cp, order, np.int32)
            np.cumsum(lengths[order], out=ptr[1:])
            start = np.empty(n, dtype=np.int32)
            start[order] = ptr[:-1]
        else:
            site = np.uint64(0)
            np.cumsum(lengths, out=ptr[1:])
            start = ptr[:-1]
        p = upload(cp, ptr, np.int32)
        cursor = upload(cp, start + width, np.int32)
        col = cp.empty(int(ptr[-1]), cp.int32)
        begin = upload(cp, start, np.int32) if spatial else p
        edges(grid, block, (packed, x, cut, *table, parent, begin, cursor, col, *shape, np.int32(0)))
        if not np.array_equal(cursor.get(), start + lengths):
            raise ArithmeticError("Incomplete reversible adjacency")
        del parent, cursor, packed, begin
        pool.free_all_blocks()
        # At most twice the average number of nominations, rounded up
        # to a block of full warps. Longer rows use in-place heapsort.
        threads = min(1024, 1 << max(5, (2*k-1).bit_length()))
        module.get_function("order")((n,), (threads,), (p, col))
        w, degree = cp.empty(len(col), cp.float64), cp.empty(n, cp.float64)
        module.get_function("weights")(grid, block, (
            p, col, x, cut, upload(cp, np.sqrt(self.cut)), *table, w, degree,
            np.int32(n), np.int32(d), np.float64(self.zero), site,
        ))
        mass = degree.get()
        if not np.all(mass > 0):
            raise ValueError("Zero degree in transfer operator")
        module.get_function("scale")(grid, block, (
            p, col, w, upload(cp, 1./np.sqrt(mass)), np.int32(n), site))
        op = _Operator(cp, p, col, w, mass, connected)
        op.site = site
        if spatial:
            del x, cut, table
            pool.free_all_blocks()
            op._compact(module)
        return op

    @contextmanager
    def expand(self, *, spatial=False):
        """Use this view's graph, then release its memory even on a failed solve."""
        from ._cosine import _release_unused

        # A basis exchanged through the host just lost its last reader.
        # Release its cached columns before constructing the next graph.
        _release_unused()
        cp = self.cp
        pool = cp.cuda.MemoryPool()
        try:
            with cp.cuda.using_allocator(pool.malloc):
                operator = self._operator(pool, spatial)
            # The operator is self-contained. Only a caller intending
            # to expand the nominations again needs to retain them.
            del self
            pool.free_all_blocks()
            try:
                yield operator
            finally:
                operator.ptr = operator.col = operator.data = operator.site = operator.base = None
        finally:
            pool.free_all_blocks()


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
    from ._cosine import _workspace

    try:
        with _workspace(cp):
            keys = _terminal_keys(cp, depth, matrix)
    except cp.cuda.memory.OutOfMemoryError:
        return None
    keys.sort()
    level, pair = np.divmod(keys, n*n)
    row, col = np.divmod(pair, n)
    return level.astype(float) + 1., row, col


def _terminal_keys(cp, depth, matrix):
    n = len(depth)
    run = _module(max(8, (n-1).bit_length())).get_function
    cuts, join, jump = (run(name) for name in ('terminal_cuts', 'terminal_join', 'double_path'))
    ptr, col = (upload(cp, a, np.int32) for a in (matrix.indptr, matrix.indices))
    order = upload(cp, depth, np.int64)
    label = upload(cp, np.arange(n, dtype=np.int32), np.int32)
    parent = cp.empty_like(label)
    tree, best = cp.empty(n, cp.uint64), cp.empty(n, cp.uint64)
    changed, count = cp.empty(1, cp.int32), cp.zeros(1, cp.int32)
    warp, grid, block = ((n+3)//4,), ((n+127)//128,), (128,)
    previous = 0
    while previous < n-1:
        best.fill(np.iinfo(np.uint64).max)
        cuts(warp, block, (ptr, col, order, label, best, np.int32(n)))
        join(grid, block, (best, label, parent, tree, count, np.int32(n)))
        total = int(count.get()[0])
        if not previous <= total < n:
            raise ArithmeticError('Invalid number of edges in a forest')
        if total == previous:
            break
        previous = total
        # At most n-1 links to a root. Each jump doubles the distance.
        for _ in range((n-1).bit_length()):
            changed.fill(0)
            jump(grid, block, (parent, label, changed, np.int32(n)))
            parent, label = label, parent
            if not int(changed.get()[0]):
                break
        label, parent = parent, label
    return tree[:previous].get()
