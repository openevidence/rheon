"""The walks of both views of many cells: their graphs, their slow modes, and what they do with everything else, on the host or on the device.

A view keeps its cells in the order of a tree. So most neighbors of a cell are stored near it, and those of the next cells are the same. All results are sums
over cells. `cp` stands for the arrays of either side: it is NumPy on the host.
"""
from __future__ import annotations

from contextlib import nullcontext
from functools import partial
import math

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import _mesh
from ._contacts import _labels
from ._near import Tree
from scipy.sparse import _sparsetools
from .device import CACHE_BYTES, cores, cuda_array, pieces, program, release_unused, share, share_tasks, upload, workspace
from .geometry import EPS
from .tables import counting, filled, host, inverse, on_device, paste, peaks, picked, put, sums
from .walk import Summary, View, probes

STRIP, THREADS = 64, 128        # rows and threads of a block in a step of a walk
ROWS = 2048                     # of a graph that a core of the host takes at a time
WIDTH, BLOCK = 32, 16           # columns of a table that are looked at together, and of a block of the basis
RESIDUAL = 2.0**-13             # of a mode in single precision: its root
STARTS = 1 << 31                # the first random vectors that no walk is asked about


class Misplaced(ArithmeticError):
    """Fewer modes than asked for lie beyond the edge of the polynomial."""


class Unresolved(ArithmeticError):
    """The other way to compare both views is slower, but resolves everything."""


# How many columns a warp takes in a step, and how many of them a thread reads at once: so many lanes share the edges of a row. For vectors and weights of
# single or double precision.
FORMS = {("float", "float"): ((8, 2), (16, 4), (32, 4)), ("double", "float"): ((32, 2),), ("double", "double"): ((2, 2), (4, 2), (8, 2), (16, 2), (32, 2))}


def stepping(tile, count, vector, weight):
    return program("_step.cu", fused=True, STRIP=STRIP, THREADS=THREADS, LANES=tile // count, COUNT=count, VECTOR=vector, WEIGHT=weight)


def kernels():
    return program("_walks.cu", fused=True, STRIP=STRIP, THREADS=THREADS)


def padded(count, each=4):
    """Tables for steps have a multiple of two or four columns. The last ones may be zero."""
    return -(-count // each) * each


def _kind(x):
    return "float" if x.dtype == np.float32 else "double"


def each(name, count, *args):
    kernels()(name, ((count + 127) // 128,), 128, *args)


def by_rows(name, n, *args):
    """One warp for every row of a graph."""
    kernels()(name, ((n + 3) // 4,), 128, *args)


def by_columns(name, rows, n, width, *args):
    """One warp for every row, or for every strip of rows, and every few columns of a table."""
    tile = next((t for t in (8, 16) if width <= t), 32)
    kernels()(name, ((rows + 3) // 4, -(-width // tile)), 128, *args, *map(np.int32, (n, width, tile)))


def _pitch(x):
    return np.int32(x.strides[0] // x.itemsize)


def panels(count):
    return [slice(i, min(count, i + WIDTH)) for i in range(0, count, WIDTH)]


def added(part, out):
    """The sums over the first axis."""
    if not on_device(part):
        return np.sum(part, axis=0, out=out)
    columns = part.size // len(part)
    kernels()("add_up", (columns,), THREADS, part, out, np.int32(len(part)), np.int32(columns))
    return out


def _blocks(p, q):
    """How `cross` shares out p columns of one table and q of the other, and the rows that a block adds up."""
    # Threads for all columns, as far as a block can hold them, and if there is room several for the same ones.
    tall, wide = (min(most, 1 << (-(-count // each) - 1).bit_length()) for count, each, most in ((p, 4, 64), (q, 8, 2)))
    turns = min(32, 128 // (tall * wide))
    return tall, wide, turns, 4 * turns * max(64, -(-8 * p * q // ((p + q) * turns)))


def cross(cp, a, b):
    """a' b in double precision, on the host."""
    (n, p), q = a.shape, b.shape[1]
    if cp is np:
        return sum(share(lambda sl: a[sl].astype(np.float64).T @ b[sl].astype(np.float64), pieces(n, p + q)))
    tall, wide, turns, piece = _blocks(p, q)
    part = cp.empty(((n + piece - 1) // piece, p, q), cp.float64)
    even = sum(bit for bit, x in ((1, a), (2, b)) if x.strides[0] % (4 * x.itemsize) == x.data.ptr % 16 == 0)
    program("_cross.cu", fused=True, LEFT=_kind(a), RIGHT=_kind(b))("cross", (len(part), -(-p // (4 * tall)), -(-q // (8 * wide))), tall * wide * turns, a, np.int32(p), _pitch(a),
                                                            b, np.int32(q), _pitch(b), part, *map(np.int32, (n, piece, tall, wide, turns, even)))
    return added(part, cp.empty((p, q), cp.float64)).get()


def additions(n, p, q):
    """How many additions a number goes through at most in `cross`."""
    _, _, turns, piece = _blocks(p, q)
    return 4 + piece // (4 * turns) + turns.bit_length() + -(-n // piece) // THREADS + 1 + THREADS.bit_length()


def placed(cp, x, order=None, *, columns=None, less=None, rows=None, dtype=np.float64, width=None):
    """The rows of a table in this order, for these columns, less a number for each, times one for every row, and columns of zeros up to this width."""
    n, count = len(x) if order is None else len(order), x.shape[1] if columns is None else len(columns)
    if cp is np:
        out = np.zeros((n, count if width is None else width), dtype)
        if count:
            def part(sl):
                sub = x[sl if order is None else order[sl]]
                z = (sub if columns is None else sub[:, columns]) - (0.0 if less is None else less)
                out[sl, :count] = z if rows is None else z * rows[sl, None]
            share(part, pieces(n, count))
        return out
    out, nothing = cp.empty((n, count if width is None else width), dtype), np.uint64(0)
    if out.size:
        each(f"place_{_kind(x)}_{_kind(out)}", out.size, x, _pitch(x), np.int32(count),
             nothing if columns is None else upload(cp, columns, np.int32), nothing if order is None else order,
             nothing if less is None else upload(cp, less), nothing if rows is None else rows, out, *map(np.int32, out.shape))
    return out


def beside(a, b):
    """The columns of one table after those of another."""
    if not on_device(a):
        return np.column_stack((a, b))
    out = cuda_array("cuda").empty((len(a), a.shape[1] + b.shape[1]), a.dtype)
    paste(a, out[:, :a.shape[1]])
    paste(b, out[:, a.shape[1]:])
    return out


def random(cp, n, order, count, start=0, dtype=np.float32):
    """`walk.probes` for n cells in this order."""
    if cp is np:
        return placed(cp, probes(n, count, start), order, dtype=dtype)
    out = cp.empty((n, count), dtype)
    each(f"normal_{_kind(out)}", out.size, out, np.uint64(0) if order is None else order, np.int32(n), np.int32(count), np.uint32(start))
    return out


def combine(cp, a, c, out, scale=0.0):
    """out := a c + scale out in the precision of these tables."""
    (n, k), m, kind = a.shape, c.shape[1], a.dtype.type
    if cp is np:
        c = np.ascontiguousarray(c, kind)

        n_lanes = min(cores(), max(1, math.isqrt((a.nbytes + out.nbytes) // (256 * 1024))))
        if n_lanes <= 1:
            out[:] = a @ c + (out * kind(scale) if scale else 0)
        else:
            cuts = [(i * n) // n_lanes for i in range(n_lanes + 1)]
            spans = [slice(cuts[i], cuts[i + 1]) for i in range(n_lanes) if cuts[i + 1] > cuts[i]]
            scale_k = kind(scale)
            def part(sl):
                if scale:
                    out[sl] = a[sl] @ c + out[sl] * scale_k
                else:
                    out[sl] = a[sl] @ c
            share_tasks(part, spans, most=n_lanes)
        return out
    if hasattr(cp, "add_product"):
        cp.add_product(out, scale, a, upload(cp, c, kind))
        return out
    small, one, old = upload(cp, c, kind), np.array(1.0, kind), np.array(scale, kind)
    multiply = cp.cuda.cublas.sgemm if kind == np.float32 else cp.cuda.cublas.dgemm
    # The library stores columns: this is out' := c' a' + scale out'.
    multiply(cp.cuda.device.get_cublas_handle(), 0, 0, m, n, k, one.ctypes.data, small.data.ptr, m, a.data.ptr, int(_pitch(a)), old.ctypes.data,
             out.data.ptr, int(_pitch(out)))
    return out


def turned(cp, tables, c, rows=1 << 16):
    """The product of a table that lies in pieces side by side with a matrix, written over the first piece."""
    first, c = tables[0], np.ascontiguousarray(c, tables[0].dtype) if cp is np else upload(cp, c, tables[0].dtype.type)
    n, m = len(first), c.shape[1]
    if cp is np:
        ends = np.cumsum([0] + [x.shape[1] for x in tables])

        def part(sl):
            first[sl, :m] = sum(x[sl] @ c[a:b] for x, a, b in zip(tables, ends, ends[1:]))
        share(part, pieces(n, ends[-1] + m))
        return first[:, :m]
    space = cp.empty((min(n, rows), m), first.dtype)
    for i in range(0, n, rows):
        out, at = space[:min(rows, n - i)], 0
        for x in tables:
            combine(cp, x[i:i + rows], c[at:at + x.shape[1]], out, float(at > 0))
            at += x.shape[1]
        paste(out, first[i:i + rows, :m])
    return first[:, :m]


def _read(edges, dtype):
    """The bytes that a product with so many edges reads: weights, columns and the entries there."""
    return edges * (2 * np.dtype(dtype).itemsize + 4)


class Graph:
    """The walk of one view: `View.operator` with weights in single precision, which moves an eigenvalue by about 1e-12."""

    def __init__(self, cp, x, error):
        self.cp, self.n = cp, len(x)
        tree = Tree.over(cp, x)
        if tree is None:
            raise Unresolved("no tree")
        self.order, x = tree.order, tree.x
        del tree
        table = _mesh.Packed.of(cp, x, error, keep_guard=False)
        view = None if table is None else _mesh.Nominations.from_table(table, x)
        if view is None:
            raise Unresolved("no graph")
        self.stride = view.stride
        self.ptr, self.col, weight, mass, parent = view.edges()
        self.weight = placed(cp, weight[:, None], dtype=np.float32).reshape(-1)
        self.read, self.square = _read(len(self.col), np.float32), float(sums(self.weight[:, None], self.weight[:, None])[0])
        del weight, view, table
        self.stationary, self.parts = upload(cp, np.sqrt(mass / mass.sum())), 1
        if np.any(parent[1:] == np.arange(1, self.n)):
            part = _labels(parent)
            whole = np.bincount(part, mass)
            self.parts, self.part, self.share = len(whole), upload(cp, part, np.int32), np.sqrt(whole / mass.sum())
            self.own = upload(cp, np.sqrt(mass / whole[part]))

    def still(self, turn=None, *, dtype=np.float64, width=None):
        """What never changes, since a walk never leaves a part of the graph: one mode for every part, or these times a matrix."""
        if self.parts == 1:
            return placed(self.cp, self.stationary[:, None], dtype=dtype, width=width)
        turn = np.eye(self.parts) if turn is None else turn
        return placed(self.cp, turn if self.cp is np else upload(self.cp, turn), self.part, rows=self.own, dtype=dtype, width=width)

    def step(self, now, before, common=None, *, scale=1.0, shift=0.0, first=True, total=None, fade=1.0, own=None):
        """before := (scale P + shift) now, minus `before` itself unless it is the first. Their sums of products by strips go to `common`. It is added to
        `total`, after that is divided by `fade`. Rows may have a shift of their `own`."""
        width, kinds = now.shape[1], (_kind(now), _kind(self.weight))
        tile, count = next((f for f in FORMS[kinds] if width <= f[0]), FORMS[kinds][-1])
        assert width % count == 0
        stepping(tile, count, *kinds)("step", (-(-self.n // STRIP), -(-width // tile)), THREADS, self.ptr, self.col, self.weight, now, before,
                                      *(np.uint64(0) if a is None else a for a in (common, total, own)), np.int32(self.n), np.int32(width), np.float64(scale),
                                      np.float64(shift), np.float64(fade), np.int32(first))

    def common(self, width):
        return self.cp.empty(((self.n + STRIP - 1) // STRIP, 2, width), self.cp.float64)


class Here(Graph):
    """The symmetric form of a walk on the host, in pieces of rows that a core reads while the results stay in its cache.

    `h` holds its entries, or what they are after each is multiplied by the numbers `by` of its two cells. The cells are taken in this order.
    """

    def __init__(self, h, stationary, *, order=None, by=None, dtype=np.float64):
        self.cp, self.n, self.parts, self.stationary = np, h.shape[0], 1, stationary
        self.read = _read(h.nnz, dtype)
        self.order = np.arange(self.n, dtype=np.int32) if order is None else order.astype(np.int32)
        self.place = inverse(self.order)
        self.pieces = [slice(i, min(self.n, i + ROWS)) for i in range(0, self.n, ROWS)]

        # Single contiguous pre-allocated CSR backing (zero duplicate row-block copies or concatenate spikes)
        sizes = h.indptr[self.order + 1] - h.indptr[self.order]
        self.nnz = int(sizes.sum())
        indptr = np.empty(self.n + 1, dtype=np.int32 if self.nnz < (1 << 31) else np.int64)
        indptr[0] = 0
        np.cumsum(sizes, out=indptr[1:])
        self._indptr = indptr
        self._indices = np.empty(self.nnz, dtype=np.int32)
        self._data = np.empty(self.nnz, dtype=dtype)

        def fill_part(sl):
            e0, e1 = int(indptr[sl.start]), int(indptr[sl.stop])
            if e0 == e1:
                return
            rows = self.order[sl]
            sz = sizes[sl]
            end = np.cumsum(sz)
            at = np.repeat(h.indptr[rows] - end + sz, sz) + np.arange(end[-1])
            column, weight = h.indices[at], h.data[at]
            if by is not None:
                weight = weight * by[column] * np.repeat(by[rows], sz)
            self._indices[e0:e1] = self.place[column]
            self._data[e0:e1] = weight.astype(dtype, copy=False)

        share(fill_part, self.pieces)
        self._band_cache: dict[tuple[str, int], list] = {}

    @classmethod
    def over(cls, x, error):
        """The walk of one view, with weights in single precision."""
        order = _tree_order(x)
        view = View.of(x[order], mapped_error=error)
        out = cls(view.operator, view.stationary, dtype=np.float32)
        out.order, out.place, out.stride, out.square = order, inverse(order), view.stride, view.square
        parts, part = connected_components(view.operator, directed=False)
        if parts > 1:
            mass = np.bincount(part, view.stationary**2)
            out.parts, out.part, out.share = parts, part, np.sqrt(mass)
            out.own = view.stationary / out.share[part]
        return out

    def _cached_bands(self, mode: str, n_lanes: int) -> list:
        key = (mode, n_lanes)
        bands = self._band_cache.get(key)
        if bands is not None:
            return bands
        indptr, indices, data, n = self._indptr, self._indices, self._data, self.n
        bands = []
        if mode == "free":
            if n_lanes <= 1:
                cuts = [(0, n)]
            else:
                cut = np.searchsorted(indptr, np.linspace(0, self.nnz, n_lanes + 1))
                cut[0], cut[-1] = 0, n
                cuts = [(int(a), int(b)) for a, b in zip(cut[:-1], cut[1:]) if b > a]
            for r0, r1 in cuts:
                p0, p1 = int(indptr[r0]), int(indptr[r1])
                bands.append((r0, r1, r1 - r0, indptr[r0 : r1 + 1] - p0, indices[p0:p1], data[p0:p1]))
        else:
            n_pieces = len(self.pieces)
            pieces_list = self.pieces
            if n_lanes <= 1:
                pgs = [(0, n_pieces)]
            else:
                p_cuts = [(i * n_pieces) // n_lanes for i in range(n_lanes + 1)]
                pgs = [(p_cuts[i], p_cuts[i + 1]) for i in range(n_lanes) if p_cuts[i + 1] > p_cuts[i]]
            for p0, p1 in pgs:
                r0 = pieces_list[p0].start
                r1 = pieces_list[p1 - 1].stop
                e0, e1 = int(indptr[r0]), int(indptr[r1])
                bands.append((p0, p1, r0, r1, r1 - r0, indptr[r0 : r1 + 1] - e0, indices[e0:e1], data[e0:e1]))
        self._band_cache[key] = bands
        return bands

    def step(self, now, before, common=None, *, scale=1.0, shift=0.0, first=True, total=None, fade=1.0, own=None):
        kind = now.dtype.type
        now_c = np.ascontiguousarray(now)
        width = 1 if now_c.ndim == 1 else now_c.shape[1]
        scale_k = kind(scale)
        shift_k = kind(shift)
        inv_fade_k = kind(1 / fade)
        n = self.n
        use_before_direct = first and (not shift) and (own is None) and (before is not now_c) and before.flags.c_contiguous
        y_all = before if use_before_direct else np.empty(now_c.shape, dtype=now_c.dtype)
        fast_sp = now_c.dtype == self._data.dtype == y_all.dtype and now_c.flags.c_contiguous and y_all.flags.c_contiguous
        is_2d = now_c.ndim == 2

        # Optimal barrier-work scaling T* = sqrt(W / alpha) balances SpMM compute against per-thread barrier overhead
        work_threads = max(1, math.isqrt((self.nnz * width) // 160_000))
        n_lanes = min(cores(), work_threads)

        if common is None:
            bands = self._cached_bands("free", n_lanes)

            def run_band(band):
                r0, r1, m_r, sub_ptr, sub_idx, sub_dat = band
                y = y_all[r0:r1]
                y.fill(0)
                if sub_dat.size:
                    if fast_sp:
                        if is_2d:
                            _sparsetools.csr_matvecs(m_r, n, width, sub_ptr, sub_idx, sub_dat, now_c, y)
                        else:
                            _sparsetools.csr_matvec(m_r, n, sub_ptr, sub_idx, sub_dat, now_c, y)
                    else:
                        y[:] = sparse.csr_matrix((sub_dat, sub_idx, sub_ptr), shape=(m_r, n), copy=False) @ now_c
                if scale != 1:
                    y *= scale_k
                if shift:
                    y += now_c[r0:r1] * shift_k
                if own is not None:
                    y += now_c[r0:r1] * own[r0:r1, None]
                if not first:
                    np.subtract(y, before[r0:r1], out=before[r0:r1])
                elif not use_before_direct:
                    before[r0:r1] = y
                if total is not None:
                    t_sl = total[r0:r1]
                    t_sl *= inv_fade_k
                    t_sl += before[r0:r1]

            share_tasks(run_band, bands, most=len(bands))
            return

        # When `common` is requested, keep exact per-piece reduction order for bit-exact thread-count invariance
        n_lanes = min(n_lanes, len(self.pieces))
        bands = self._cached_bands("common", n_lanes)
        pieces_list = self.pieces

        def run_pieces(band):
            p0, p1, r0, r1, m_r, sub_ptr, sub_idx, sub_dat = band
            y = y_all[r0:r1]
            y.fill(0)
            if sub_dat.size:
                if fast_sp:
                    if is_2d:
                        _sparsetools.csr_matvecs(m_r, n, width, sub_ptr, sub_idx, sub_dat, now_c, y)
                    else:
                        _sparsetools.csr_matvec(m_r, n, sub_ptr, sub_idx, sub_dat, now_c, y)
                else:
                    y[:] = sparse.csr_matrix((sub_dat, sub_idx, sub_ptr), shape=(m_r, n), copy=False) @ now_c
            if scale != 1:
                y *= scale_k
            if shift:
                y += now_c[r0:r1] * shift_k
            if own is not None:
                y += now_c[r0:r1] * own[r0:r1, None]
            if not first:
                np.subtract(y, before[r0:r1], out=before[r0:r1])
            elif not use_before_direct:
                before[r0:r1] = y
            if total is not None:
                t_sl = total[r0:r1]
                t_sl *= inv_fade_k
                t_sl += before[r0:r1]
            for pi in range(p0, p1):
                sl = pieces_list[pi]
                h_i = now_c[sl]
                y_i = before[sl]
                common[pi] = np.einsum("ij,ij->j", h_i, y_i), np.einsum("ij,ij->j", y_i, y_i)

        share_tasks(run_pieces, bands, most=len(bands))

    def common(self, width):
        return np.empty((len(self.pieces), 2, width))

    def __matmul__(self, x):
        out = np.empty_like(x)
        self.step(x, out)
        return out

    def settle(self, total, found, enough, offset, everywhere):
        """Take the log of all sums that are large enough, plus an offset, and no longer count them. Is any left? If the waves have been `everywhere`, those that
        none has reached do not count."""
        def part(sl):
            here = total[sl]
            live = np.isnan(found[sl])
            done = live & (here > enough)
            found[sl] = np.where(done, np.log(np.where(done, here, 1.0)) + offset, found[sl])
            live &= ~done
            here *= live
            return bool((live & (here != 0) if everywhere else live).any())
        return any(share(part, self.pieces))

    def mismatch(self, values, x):
        """How far columns are from modes with these values, the rounding of every product included, and their largest size compared with the root of the
        stationary share."""
        size = abs(x)

        def part(i):
            sl = self.pieces[i]
            e0, e1 = int(self._indptr[sl.start]), int(self._indptr[sl.stop])
            sub_ptr = self._indptr[sl.start : sl.stop + 1] - e0
            rows = sparse.csr_matrix((self._data[e0:e1], self._indices[e0:e1], sub_ptr), shape=(sl.stop - sl.start, self.n), copy=False)
            right, gamma = x[sl] * values, (np.diff(sub_ptr) + 2) * EPS
            error = abs(rows @ x - right) + (gamma / (1 - gamma))[:, None] * (rows @ size + abs(right))
            return (error * error).sum(axis=0), (size[sl] / self.stationary[sl, None]).max(axis=0)
        square, most = map(np.array, zip(*share(part, range(len(self.pieces)))))
        return np.sqrt(square.sum(axis=0)), most.max(axis=0)


def _tree_order(x):
    """Cells in the order of a search tree: those that are near each other in space are near each other in it."""
    return cKDTree(x, balanced_tree=False, compact_nodes=False).indices.astype(np.int32)


def far(weight, degree, x):
    """The symmetric form of a connected walk on the host, its cells in the order of a tree over the places `x` if these are known."""
    order, root = np.arange(len(degree)) if x is None else _tree_order(x), np.sqrt(degree)
    walk = Here(weight, root[order] / np.sqrt(degree.sum()), order=order, by=1 / root)
    walk.root = root[order]
    return walk


class Stored(Graph):
    """The symmetric form of a connected walk with weights in double precision, its cells in the order of a tree over the places `x`."""

    def __init__(self, cp, ptr, col, weight, degree, x):
        self.cp, self.n, self.parts = cp, len(degree), 1
        tree = Tree.over(cp, x)
        order = np.arange(self.n) if tree is None else tree.order.get()
        del tree
        self.rows = inverse(order)                              # where every cell is
        self.order, self.place = upload(cp, order, np.int32), upload(cp, self.rows, np.int32)
        start = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum((np.diff(ptr)[order] + 3) // 4 * 4, out=start[1:])
        if start[-1] >= 1 << 31:
            raise OverflowError("Too many edges for a table on the device")
        self.ptr, self.col, self.weight = upload(cp, start, np.int32), cp.empty(int(start[-1]), np.int32), cp.empty(int(start[-1]), np.float64)
        self.read = _read(int(start[-1]), np.float64)
        root = np.sqrt(degree)
        by_rows("rearrange", self.n, upload(cp, ptr, np.int32), col, weight, upload(cp, 1 / root), self.order, self.place, self.ptr, self.col, self.weight,
                np.int32(self.n))
        self.root = upload(cp, root[order])
        self.stationary = upload(cp, root[order] / np.sqrt(degree.sum()))


    def settle(self, total, found, enough, offset, everywhere):
        """`Here.settle`."""
        left = self.cp.zeros(1, self.cp.int32)
        each("settle", total.size, total, found, left, np.float64(enough), np.float64(offset), np.int32(everywhere), *map(np.int32, total.shape))
        return bool(left.get()[0])

    def mismatch(self, values, x):
        """`Here.mismatch`."""
        cp, n, m = self.cp, *x.shape
        strips = (n + STRIP - 1) // STRIP
        square, size = cp.empty((strips, m), np.float64), cp.empty((strips, m), np.float64)
        by_columns("residual", strips, n, m, self.ptr, self.col, self.weight, x, upload(cp, values), self.stationary, square, size)
        return np.sqrt(added(square, cp.empty(m, np.float64)).get()), peaks(size, 1)[0]


class Carried:
    """`walk.Carried` for the columns of a table on the device, which is used up."""

    def __init__(self, graph, x):
        cp, s = graph.cp, graph.stationary
        dot = cross(cp, s[:, None], x)[0]
        if cp is np:
            combine(cp, s[:, None].astype(x.dtype), -dot[None], x, 1.0)
        else:
            each(f"remove_{_kind(x)}", x.size, x, s, upload(cp, dot), *map(np.int32, x.shape))
        # In single precision a step is off by less than the modes are.
        self.graph, self.count, self.series = graph, x.shape[1], [sums(x, x)]
        self.now = x if x.dtype == np.float32 and padded(self.count) == self.count else placed(cp, x, dtype=np.float32, width=padded(self.count))
        self.before, self.common = cp.empty_like(self.now), graph.common(self.now.shape[1])

    def go(self, last):
        need = (last + 2 - len(self.series)) // 2
        if need > 0:
            cp, first = self.graph.cp, len(self.series) == 1
            found = cp.empty((need, *self.common.shape[1:]), cp.float64)
            for i in range(need):
                self.graph.step(self.now, self.before, self.common, scale=1.0 if first and not i else 2.0, first=first and not i)
                added(self.common, found[i])
                self.now, self.before = self.before, self.now
            for both, square in host(found)[..., :self.count]:
                self.series += [both if len(self.series) == 1 else 2 * both - self.series[1], 2 * square - self.series[0]]
        return np.array(self.series[:last + 1])


def _ranks(moments, n):
    """How many of n modes lie beyond every angle on the half circle, from the cosine moments of the spectrum smoothed by Jackson's kernel."""
    degree = len(moments) - 1
    j, unit = np.arange(1, degree + 1), np.pi / (degree + 2)
    taper = ((degree - j + 2) * np.cos(j * unit) + np.sin(j * unit) / np.tan(unit)) / (degree + 2)
    angle = np.pi * np.linspace(0, 1, 2049)**2
    return angle, np.maximum.accumulate(n / np.pi * (angle + np.sin(np.outer(angle, j)) @ (2 * taper * moments[1:] / j)))


class _Slow:
    """The slow modes of a graph: a block Lanczos basis of a Chebyshev polynomial of the walk, in the precision of `dtype`.

    The polynomial oscillates between -1 and 1 over the fast modes, and beyond an edge it rises. So the slow modes stand out, and polynomials of this one part
    them from the others. In exact arithmetic a new block is orthogonal to all but the last two. Rounding grows with every round, along the slowest mode as fast
    as the polynomial. Before it reaches the residual asked for, or the root of the precision, two blocks in a row are made orthogonal to the whole basis: then
    all values are as exact as if every block were (Simon 1984; Grimes, Lewis and Simon 1994).
    """

    def __init__(self, graph, count, residual, dtype, share=1.0):
        cp, n, self.graph, self.count, self.residual, self.type = graph.cp, graph.n, graph, count, residual, dtype
        # What never changes and the basis lie in pieces side by side. The first one has room for all that is asked for.
        self.fixed, self.pieces, self.room = padded(graph.parts), [], 0
        self.now, self.before = random(cp, n, graph.order, BLOCK, STARTS, dtype), cp.empty((n, BLOCK), dtype)
        self._widen(self.fixed + (count // BLOCK + 2) * BLOCK)
        paste(graph.still(dtype=dtype, width=self.fixed), self.pieces[0][:, :self.fixed])
        self.size, self.recent = 0, 0
        self._orthogonal(True)
        angle, rank = self._moments()
        self._plan(angle, share * rank)
        paste(self._columns(self.fixed, self.fixed + BLOCK)[0], self.now)

    def _widen(self, more):
        if self.graph.cp is not np:
            release_unused()
        self.pieces.append(self.graph.cp.empty((self.graph.n, more), self.type))
        self.room += more

    def _columns(self, start, stop):
        """These columns, a table for every piece that has some of them."""
        first = np.cumsum([0] + [x.shape[1] for x in self.pieces])
        return [x[:, max(start - a, 0):stop - a] for x, a, b in zip(self.pieces, first, first[1:]) if a < stop and start < b]

    def _moments(self, some=8, most=64):
        """The cosine moments of the first block tell how many modes there are beyond every angle: as many of them as show the angle that the last mode asked for
        lies at sixteen times as wide as they blur it. The many modes beyond it would seem to be slower than they are."""
        graph, series, angle = self.graph, [float(BLOCK)], 0.0
        common, found = graph.common(BLOCK), graph.cp.empty((some, 2, BLOCK), graph.cp.float64)
        while len(series) <= 2 * most and angle * len(series) < 16 * np.pi:
            for i in range(some):
                first = len(series) == 1 and not i
                graph.step(self.now, self.before, common, scale=1.0 if first else 2.0, first=first)
                added(common, found[i])
                self.now, self.before = self.before, self.now
            for both, square in host(found).sum(axis=2):
                series += [both if len(series) == 1 else 2 * both - series[1], 2 * square - series[0]]
            beyond, rank = _ranks(np.array(series) / BLOCK, graph.n - graph.parts)
            angle = float(np.interp(self.count, rank, beyond))
        return beyond, rank

    def _plan(self, angle, rank):
        """The degree of the polynomial, its edge and the size of the basis that take the least time, or nearly so.

        In k rounds the last mode asked for grows, compared with all others, as much as under the best polynomial of degree k in the first one, T. Give that a
        zero at every BLOCK modes up to some rank z, but for those around the last one, and let it be a Chebyshev polynomial over all beyond. A zero t costs a
        factor (1 + t) / |t - T(last)|, and every other round gives what the last polynomial rises (Saad 1980).
        """
        graph, n = self.graph, self.graph.n - self.graph.parts
        unit = float(np.finfo(self.type).eps)
        growth, bearable = math.log(math.sqrt(n / BLOCK) / self.residual), math.log(min(self.residual, math.sqrt(unit)) / unit)
        last, most, plans = self.count // BLOCK, (n // 2 - BLOCK) // BLOCK, []      # blocks
        if most < last + 2:
            raise Unresolved("few cells")
        center = np.cos(np.interp(BLOCK * (np.arange(min(most, 16 * (last + 2))) + 0.5), rank, angle))
        beyond = np.cos(np.interp(BLOCK * np.arange(1.0, len(center) + 1), rank, angle))
        slow = np.cos(np.interp(self.count, rank, angle))
        for edge in np.cos(np.interp(self.count * 2.0**np.arange(0.25, math.log2(n / self.count), 0.25), rank, angle)):
            scale, shift = 2 / (1 + edge), (1 - edge) / (1 + edge)
            first = math.acosh(scale + shift)
            degree = np.unique(np.ceil(2.0**np.arange(0, 8, 0.25)))
            degree = degree[degree * first <= bearable][:, None]
            if not len(degree):
                continue
            zero, end, own = (np.cosh(degree * np.arccosh(np.maximum(1, scale * v + shift))) for v in (center, beyond, slow))
            with np.errstate(divide="ignore", invalid="ignore"):
                loss = np.log((1 + zero) / abs(zero - own))
                loss[:, last] = 0.0
                rise = np.arccosh(np.maximum(1, (2 * own + 1 - end) / (1 + end)))
                rounds = np.arange(len(center)) + (growth + np.cumsum(loss, axis=1)) / rise
            rounds = np.ceil(np.where(rounds < most, rounds, np.inf))
            z = np.argmin(rounds, axis=1)
            rounds, rise = (np.take_along_axis(a, z[:, None], axis=1) for a in (rounds, rise))
            again = 2 + np.floor(bearable / (degree * first))
            # What is read in a round: every edge and its two ends in a product, the last blocks, and two blocks out of `again` read the basis twice.
            time = rounds * (degree * graph.read + n * BLOCK * self.now.itemsize * (22 + 2 / again * rounds))
            plans += [(*plan, scale, shift) for plan in np.column_stack((time, rounds, degree, again, rise)) if np.isfinite(plan[1])]
        if not plans:
            raise Unresolved("few cells")
        # A smaller basis often takes hardly any longer.
        enough = min(plans)[0] * 17 / 16
        _, rounds, degree, again, self.rise, self.scale, self.shift = min((plan for plan in plans if plan[0] <= enough), key=lambda plan: plan[1])
        self.degree, self.cap, self.again = int(degree), int(rounds) * BLOCK, int(again)

    def _orthogonal(self, whole):
        """Take from the next block what it has in common with the last two, and then with the `whole` basis or with these again, and make it orthonormal.
        Return both parts as coefficients."""
        cp, m, x = self.graph.cp, self.fixed + self.size, self.now
        taken, left = np.zeros((m, BLOCK)), np.eye(BLOCK)
        for start in (self.recent, 0 if whole else self.recent):
            for part in self._columns(start, m):
                c = cross(cp, part, x)
                combine(cp, part, -c, x, 1.0)
                taken[start:start + len(c)] += c
                start += len(c)
        for _ in range(2):
            r = np.linalg.cholesky(cross(cp, x, x)).T
            if not np.diag(r).min() > EPS**0.25 * np.diag(r).max():
                raise Unresolved("a block without new directions")
            combine(cp, x, np.linalg.inv(r), self.before)
            self.now, self.before = self.before, self.now
            x, left = self.now, r @ left
        if m == self.room:
            self._widen(max(BLOCK, self.fixed + self.cap + BLOCK - m))
        paste(x, self._columns(m, m + BLOCK)[0])
        return taken[self.fixed:], left

    def _grow(self):
        old, graph = self.size, self.graph
        self.size += BLOCK
        for i in range(self.degree):
            graph.step(self.now, self.before, scale=(2.0 if i else 1.0) * self.scale, shift=(2.0 if i else 1.0) * self.shift, first=not i)
            self.now, self.before = self.before, self.now
        self.round += 1
        c, self.link = self._orthogonal((self.round - 1) % self.again < 2)
        self.recent = self.fixed + max(0, self.size - 2 * BLOCK)
        self.projected = np.block([[self.projected, c[:old]], [c.T]])

    def solve(self):
        self.round, self.projected, before, looked, planned = 0, np.empty((0, 0)), np.inf, 0, self.cap
        while True:
            while self.size < self.cap:
                self._grow()
            h, wanted = self.projected, min(self.count + BLOCK, self.size)
            # To find only some of these vectors takes longer.
            values, vectors = (a[..., :-wanted - 1:-1] for a in np.linalg.eigh((h + h.T) / 2))
            # An error e of the polynomial along a fast mode is no more than (1 + v) e / (T(v) - 1) of the walk.
            place = (np.cosh(np.arccosh(np.maximum(values, 1)) / self.degree) - self.shift) / self.scale
            with np.errstate(divide="ignore"):
                errors = np.where(values > 1, np.linalg.norm(self.link @ vectors[-BLOCK:], axis=0) * (1 + place) / (values - 1), np.inf)
            worst = np.max(errors[:self.count + 1])
            if worst <= self.residual:
                # A vector that is not known yet could pass for a mode among those that are.
                return self._finish(vectors[:, :int(np.argmax(np.r_[errors > self.residual, True]))])
            if not values[self.count] > 1:
                raise Misplaced
            # On at the rate that is expected, or if they fell more slowly since the last look, at that one. As long as modes come in between that were not seen
            # before, those at the end do not fall at all.
            worst = min(worst, 1.0)
            rate = max(self.rise / 4, min(self.rise, math.log(before / worst) / (self.round - looked)))
            self.cap += math.ceil(math.log(worst / self.residual) / rate) * BLOCK
            if self.cap > min(4 * planned, self.graph.n // 2):
                raise Unresolved("no progress")
            before, looked = worst, self.round

    def _finish(self, vectors):
        """The modes of the walk itself in the span of these vectors, and what tells whether they are."""
        cp, graph, m = self.graph.cp, self.graph, vectors.shape[1]
        x = turned(cp, self._columns(self.fixed, self.fixed + self.size), vectors)
        self.pieces = self.now = self.before = None
        gram, image = cross(cp, x, x), []
        for sl in panels(m):
            count = sl.stop - sl.start
            now = placed(cp, x[:, sl], width=padded(count))
            before = cp.empty_like(now)
            graph.step(now, before)
            image.append(cross(cp, x, before[:, :count]))
        values, turn = eigh((lambda h: (h + h.T) / 2)(np.column_stack(image)), gram)
        values, turn = values[::-1], turn[:, ::-1]
        keep = int(np.count_nonzero(values >= values[self.count - 1] - max(self.residual**2, graph.n * EPS)))
        x = turned(cp, [x], turn[:, :keep])
        values, left = [], []
        for sl in panels(keep):
            count = sl.stop - sl.start
            now, common = placed(cp, x[:, sl], width=padded(count)), graph.common(padded(count))
            before, size = cp.empty_like(now), sums(now, now)[:count]
            graph.step(now, before, common)
            value = host(added(common, cp.empty(common.shape[1:], cp.float64)))[0, :count] / size
            combine(cp, now, -np.diag(np.r_[value, np.zeros(now.shape[1] - count)]), before, 1.0)
            values.append(value)
            left.append(sums(before, before)[:count] / size)
        error = math.sqrt(np.max(np.concatenate(left)))
        if not error <= 4 * self.residual:
            raise Unresolved("a mode is not one")
        return np.concatenate(values), x, error


def _solved(*problem):
    for fewer in (1.0, 0.5, 0.25):
        try:
            return _Slow(*problem, fewer).solve()
        except Misplaced:
            # There are fewer slow modes than the first block said: 16 random vectors tell the number of a few modes to a third.
            continue
    raise Unresolved("no edge")


def leading(graph, count, residual=RESIDUAL, dtype=np.float32):
    """At least so many slow modes of a graph but for the stationary one: their eigenvalues, the vectors, and how far any is from a mode."""
    parts = graph.parts
    if parts == 1:
        return _solved(graph, count, residual, dtype)
    # A reflection takes the stationary mode to the first part, and all other parts to what never changes besides.
    v = graph.share + np.eye(1, parts)[0]
    rest = np.arange(1, min(parts, count + 1))
    turn = np.eye(parts, len(rest) + 1)[:, 1:] - 2 / (v @ v) * np.outer(v, v[rest])
    values, vectors, error = np.ones(len(rest)), graph.still(turn, dtype=dtype), math.sqrt(EPS)
    if count < parts:
        return values, vectors, error
    more, slow, error = _solved(graph, count + 1 - parts, residual, dtype)
    return np.r_[values, more], beside(vectors, slow), error


def slowest(walk, count):
    """At least so many leading modes of a connected walk, exact to rounding, the stationary one first, for the cells in their own order; how far each is from
    one, and its largest size compared with the root of the stationary share. None if there are too few cells."""
    try:
        values, vectors, _ = leading(walk, count - 1, walk.n * EPS / 2, np.float64)
    except (Unresolved, np.linalg.LinAlgError):
        return None
    values, vectors = np.r_[1.0, values], beside(walk.still(), vectors)
    return values, host(placed(walk.cp, vectors, walk.place)), *walk.mismatch(values, vectors)


class _View:
    """One view of a comparison: its graph, its modes, and what these have in common with everything that is asked for."""

    def __init__(self, cp, comparison, i, count):
        observations, _, _, errors = comparison.prepared
        self.cp = cp
        self.graph = comparison.graphs[i] if comparison.graphs else (Here.over if cp is np else partial(Graph, cp))(observations[i], errors[i])
        self.values, self.modes, _ = leading(self.graph, count)
        n = self.graph.n
        one = np.ones((n, 1), np.float32) if cp is np else filled((n, 1), 1, np.float32)
        self.mean = cross(cp, one, self.modes)[0] / n
        self.summary = Summary(n, self.graph.stride, self.graph.square, self.values, self.mean, cross(cp, self.modes, self.modes) - n * np.outer(self.mean, self.mean))

    def _onto(self, x):
        """The products of the centered modes with these vectors."""
        return cross(self.cp, self.modes, x) - np.outer(self.mean, sums(x))

    def sampled(self, comparison, basis, series):
        """What the random vectors tell, the contrasts and the centers. The walk has carried the random vectors in the round before if there was one."""
        cp, graph, m = self.cp, self.graph, self.summary
        z = random(cp, graph.n, graph.order, comparison.probes)
        seen = cross(cp, self.modes, z)
        if series is None:
            series = comparison._trace(m, Carried(graph, z), seen)
        else:
            m.sampled(series, seen)
        del z
        # Cells along two or three axes show no exposure.
        m.onto = np.column_stack([np.empty((len(self.values), 0)), *(self._onto(x) for x in _contrasts(cp, comparison, graph.order))])
        if basis is not None:
            m.shadow = np.column_stack([self._onto(placed(cp, basis[:, sl], graph.order)) for sl in panels(basis.shape[1])]).T
        return series

    def crossed(self, other, basis, centers):
        """The products of the modes of both views, and what this walk does with the centers and those modes of the other view that weigh enough, with and without
        their part along the centers."""
        cp, graph, m, there = self.cp, self.graph, self.summary, _moved(self.cp, other.graph.order, self.graph.order)
        product = np.column_stack([cross(cp, self.modes, placed(cp, other.modes[:, sl], there, less=other.mean[sl])) for sl in panels(len(other.values))])
        cols, missed, last = m.asked(other.summary, product, centers)

        def carry(tables):
            return np.column_stack([np.empty((last + 1, 0)), *(Carried(graph, x).go(last) for x in tables)])

        def chosen(sl):
            idx = cols[sl]
            return placed(cp, other.modes, there, columns=idx, less=other.mean[idx])

        m.crossing = m.unseen(carry(chosen(sl) for sl in panels(len(cols))), product[:, cols]), cols, missed
        if basis is not None:
            basis, theirs = placed(cp, basis, graph.order), other.summary.shadow[:, cols]
            m.taken = m.unseen(carry(placed(cp, basis[:, sl]) for sl in panels(basis.shape[1])), m.shadow.T)
            within_prod = product - m.shadow.T @ other.summary.shadow
            unseen_in = np.maximum(0.0, other.summary.gram.diagonal() - (other.summary.shadow**2).sum(axis=0) - (within_prod**2).sum(axis=0))
            drop = np.setdiff1d(np.arange(len(other.values)), cols, assume_unique=True)
            m.inside = (m.unseen(carry(combine(cp, basis, -theirs[:, sl], chosen(sl), 1.0) for sl in panels(len(cols))), within_prod[:, cols]), cols,
                        float((other.summary.weights * unseen_in)[drop].sum()))
        return product


def _moved(cp, a, b):
    """Where the cells in the order b are in the order a."""
    if cp is np:
        return inverse(a)[b]
    place = cp.empty(len(a), np.int32)
    put(place, a, counting(len(a)))
    return picked(place, b)


def _contrasts(cp, comparison, order):
    """The contrasts of exposure, a panel at a time, for the cells in this order."""
    instruments = comparison.prepared[1]
    if instruments.table is None:
        x = instruments.contrasts if cp is np else upload(cp, instruments.contrasts)
        yield from (placed(cp, x[:, sl], order) for sl in panels(x.shape[1]))
    else:
        yield from (placed(cp, x, order) for x in instruments.table.charts())


def paired(cp, comparison, count):
    """The summaries of both views with at least so many modes each, their products, and what the next round needs; None if the device cannot tell."""
    carried = comparison.carried if comparison.carried is not None else (None, None)
    try:
        with nullcontext() if cp is np else workspace(cp):
            if cp is np and not comparison.graphs:
                # Build each view's kNN graph sequentially with all cores to avoid doubling peak kNN RAM
                obs, _, _, errs = comparison.prepared
                comparison.graphs = [Here.over(obs[i], errs[i]) for i in (0, 1)]
            sub_t = None
            if cp is np and comparison.graphs:
                # Run both views concurrently only when host cores >= 2x single-view SpMM capacity
                view_lanes = max(1, math.isqrt((comparison.graphs[0].nnz * max(count, 16)) // 160_000))
                if cores() >= 2 * view_lanes:
                    side = None
                    sub_t = max(1, cores() // 2)
                else:
                    side = 1
            else:
                side = 1
            views = share(lambda i: _View(cp, comparison, i, count), (0, 1), side, sub_threads=sub_t)
            basis = None if comparison.centers is None else comparison.centers.basis if cp is np else upload(cp, comparison.centers.basis)
            carried = share(lambda i: views[i].sampled(comparison, basis, carried[i]), (0, 1), side, sub_threads=sub_t)
            product = share(lambda i: views[i].crossed(views[1 - i], basis, comparison.centers), (0, 1), side, sub_threads=sub_t)[0]
            return [view.summary for view in views], product, carried
    except (Unresolved, np.linalg.LinAlgError, MemoryError if cp is np else cp.cuda.memory.OutOfMemoryError):
        return None
