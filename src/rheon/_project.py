"""The part of `geometry.project` that reads all cells, on the device. See ``_project.cu``."""
from __future__ import annotations

import math

import numpy as np

from .device import cuda_array, program, upload
from .tables import LARGE, PIECE, THREADS

TYPES = {np.dtype(np.float32): "float", np.dtype(np.float64): "double"}


def kernels(kind):
    """For observations of this type."""
    return program("_project.cu", PIECE=PIECE, INPUT=TYPES[np.dtype(kind)])


def _sum(parts):
    """The sum of the exact numbers hi + lo in every column of a table of pieces, rounded once."""
    def one(v):
        high = math.fsum(v)
        return np.longdouble(high) + np.longdouble(math.fsum(v + [-high]))
    return np.array([one(parts[:, j].ravel().tolist()) for j in range(parts.shape[1])], dtype=np.longdouble)


def _triangle(cp, work):
    """R of the QR factorization of a table that has a row for every column. The table is used up."""
    if hasattr(cp, "triangle"):
        return cp.triangle(work)
    (d, n), solver, handle = work.shape, cp.cuda.cusolver, cp.cuda.device.get_cusolver_handle()
    size = solver.dgeqrf_bufferSize(handle, n, d, work.data.ptr, n)
    tau, space, info = cp.empty(d, cp.float64), cp.empty(size, cp.float64), cp.empty(1, cp.int32)
    solver.dgeqrf(handle, n, d, work.data.ptr, n, tau.data.ptr, space.data.ptr, size, info.data.ptr)
    return np.triu(np.array([c[:d].get() for c in work]).T)


class Cells:
    """All cells of a table on the device: their center, their radial order, the scale, and their coordinates along any axes, as `geometry._Cells`."""

    @classmethod
    def of(cls, x, device):
        """None if there are few, or if the device cannot hold them."""
        cp = cuda_array(device)
        if (cp is None or not isinstance(x, (np.ndarray, cp.ndarray)) or x.dtype not in TYPES or not 0 < x.shape[1] <= min(128, len(x))
                or 8 * x.size < LARGE):
            return None
        try:
            cells = cls(cp, x)
        except cp.cuda.memory.OutOfMemoryError:
            return None
        return cells if cells.scale else None

    def __init__(self, cp, x):
        self.cp, (self.n, self.d), self.kernels = cp, x.shape, kernels(x.dtype)
        self.x, self.shape = upload(cp, x, x.dtype), (np.int64(self.n), np.int32(self.d))
        self.work, self.pieces, self.scale = cp.empty((self.d, self.n), cp.float64), (self.n + PIECE - 1) // PIECE, None
        largest = self._center()
        if 2.0**-400 < largest < 2.0**400:                      # else a square may leave the range of a double
            self._radial()

    def _run(self, name, count, *args):
        """A kernel with one thread for each of `count` results, or on a grid of blocks."""
        self.kernels(name, count if isinstance(count, tuple) else ((count + THREADS - 1) // THREADS,), THREADS, *args)

    def _center(self):
        cp, n, d = self.cp, self.n, self.d
        wrong = cp.zeros(1, cp.int32)
        self._run("columns", n * d, self.x, self.work, wrong, *self.shape)
        if wrong.get()[0]:
            raise ValueError("Nonfinite observations are not supported")
        # In this order a sum is the same however the cells are arranged, and beyond its middle entry a constant column is exactly zero.
        ends = np.empty((d, 3))
        for j, c in enumerate(self.work):
            c.sort()
            ends[j] = [float(c[i].get()) for i in (0, n // 2, n - 1)]
        beyond = cp.empty((self.pieces, d, 2), cp.float64)
        self._run("beyond", (self.pieces, (d + THREADS - 1) // THREADS), self.work, upload(cp, ends[:, 1]), beyond, *self.shape)
        c_full = ends[:, 1].astype(np.longdouble) + _sum(beyond.get()) / n
        self.center = c_full.astype(float)
        self.center_lo = (c_full - self.center.astype(np.longdouble)).astype(float)
        return np.max(abs(ends))

    def _radial(self):
        cp, n, d = self.cp, self.n, self.d
        self.there = upload(cp, np.ascontiguousarray(np.column_stack((self.center, self.center_lo)), dtype=np.float64))
        hi, lo = cp.empty(n, cp.float64), cp.empty(n, cp.float64)
        self._run("radii", n, self.x, self.there, hi, lo, *self.shape)
        order, self.copies = cp.argsort(hi), np.ones(n, dtype=np.int64)
        tie, copy = cp.empty(n, cp.uint8), cp.empty(n, cp.uint8)
        self._run("same", n, self.x, order, hi, tie, copy, *self.shape)
        if tie.get().any():
            # Cells with the same radius in the order of their coordinates: one stable sort for every key, the last one first.
            order, step, key = upload(cp, np.arange(n), np.int64), None, cp.empty(n, cp.float64)
            for c in range(d - 1, -3, -1):
                if c >= 0:
                    self._run("key", n, self.x, order, key, *self.shape, np.int32(c))
                else:
                    self._run("follow", n, lo if c == -1 else hi, order, key, self.shape[0])
                step, following = cp.argsort(key), cp.empty(n, cp.int64)
                self._run("compose", n, step, order, following, self.shape[0])
                order = following
            self._run("same", n, self.x, order, hi, tie, copy, *self.shape)
            first = np.flatnonzero(copy.get() == 0)
            self.copies[:] = 0
            self.copies[first] = np.diff(np.r_[first, n])
        total = cp.empty((self.pieces, 1, 2), cp.float64)
        self._run("total", self.pieces, hi, lo, order, total, self.shape[0])
        self.size, self.power = np.frexp(np.sqrt(_sum(total.get())[0] / n))
        self.scale = np.ldexp(np.longdouble(float(self.size)), self.power)
        self.by, self.order = order, order.get()

    def reduced(self):
        from .geometry import _spectrum

        cp, n, d = self.cp, self.n, self.d
        self._run("standard", n * d, self.x, self.by, self.there, np.float64(self.scale), self.work, *self.shape)
        core, self.work = _triangle(cp, self.work), None
        _, variance, vt, precision, keep = _spectrum(core, n, d)
        return variance[keep], vt[keep].T.copy(), precision

    def turned(self, axes, *, record=True):
        cp, m = self.cp, axes.shape[1]
        scores, power = cp.empty((self.n, m), cp.float64) if record else np.uint64(0), cp.empty((self.pieces, m, 2), cp.float64)
        self._run("turn", (self.pieces,), self.x, self.by, self.there, np.float64(self.scale), upload(cp, axes), scores, power, *self.shape, np.int32(m))
        return scores if record else None, _sum(power.get())
