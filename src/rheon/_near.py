"""Exact nearest neighbors on the device where boxes around nearby cells exclude most others. See ``_near.cu``."""
from __future__ import annotations

import numpy as np

from .device import program, upload
from .geometry import BLOCK_BYTES, EPS
from .tables import counting, take

TILE, THREADS = 64, 256
LIST = 256                      # cells that may be the nearest of one, or lie at the edge of its tract: more are looked for cell by cell
SOME = 8                        # axes after which it is seen whether any of these cells is still in reach


def _ceil(n, size):
    return (n + size - 1) // size


def kernels(n, d):
    """For so many cells with so many axes. The loops over axes are unrolled for up to `DIM` of them."""
    dim = 64 if 32 < d <= 64 else 32
    return program("_ranks.cu", "_near.cu", TILE=TILE, WIDE=boxes_in_set(n), THREADS=THREADS, NBIN=2048, LISTED=2048, GAMMA=f"{(128 + 4) * 2.0**-24!r}f", DIM=dim, GROUP=16,
                   BINS=8192 // dim, LIST=LIST, SOME=SOME)


def boxes_in_set(n):
    """Boxes are looked at in sets of 16, or of more if there were more than 4,096 sets."""
    return 16 * max(1, 2 ** (_ceil(n, TILE * 16 * 4096) - 1).bit_length())


def boxes(cp, x):
    """The box around every tile of cells: its lowest and its highest value along every axis."""
    (n, d), g = x.shape, _ceil(len(x), TILE)
    low, high = cp.empty((d, g), cp.float64), cp.empty((d, g), cp.float64)
    kernels(n, d)("extent", (g, _ceil(d, 4)), 128, x, low, high, *map(np.int32, (n, d, g)))
    return low, high


class Tree:
    """Cells in the order of a balanced tree, with a box around every tile of them and around every few boxes.

    Every part of the tree is halved across the widest axis of its box until it is a single tile. The order decides how fast neighbors are found, not which.
    """

    @classmethod
    def over(cls, cp, x):
        """A tree of all cells; None if they have too many axes, or if the squares of their distances may leave the range of a double."""
        if not 0 < x.shape[1] <= 128:
            return None
        source = upload(cp, x)
        low, high = (b.get() for b in boxes(cp, source))
        low, high = low.min(axis=1), high.max(axis=1)
        return cls(cp, source, low, high) if 2.0**-450 < np.max(high / 2 - low / 2) < 2.0**450 else None

    @classmethod
    def of(cls, cp, x, k, rank, *, always=False):
        """A tree if most tiles are out of reach of a cell, else None: then a comparison of all pairs takes less time, if there is no reason to look into boxes
        `always`.

        To look into the cells of one box takes as long as that comparison takes for d + 14 tiles of cells with up to 32 axes.
        """
        n, d = x.shape
        tree = cls.over(cp, x) if 2 * rank + 1 < n else None
        # The cells of a tile look into a box together three times as fast as one by one.
        return tree if tree is not None and (always or tree.within(k, rank) * (d + 14) < (3 if tree.joins(k) else 1) * tree.tiles * _ceil(d, 32)) else None

    def __init__(self, cp, source, low, high):
        self.cp, self.source, (self.n, self.d) = cp, source, source.shape
        self.tiles, wide = _ceil(self.n, TILE), boxes_in_set(self.n)
        self.run, shape, sizes = kernels(self.n, self.d), (np.int32(self.n), np.int32(self.d)), (np.int32(self.tiles), np.int32(self.d))
        center, factor = low / 2 + high / 2, 1 / np.max(high / 2 - low / 2)
        # Both cells are rounded once in double and once in single precision.
        self.error = np.float32(1.01 * factor * (2.0**-23 * np.linalg.norm(high / 2 - low / 2) + 4 * EPS * np.linalg.norm(np.maximum(abs(low), abs(high)))))
        y, grid = cp.empty(source.shape, cp.float32), (_ceil(self.n, 128),)
        self.run("shorten", grid, 128, source, upload(cp, center), upload(cp, np.argsort(low - high, kind="stable"), np.int32), y, np.float64(factor), *shape)
        self.order, self.low, self.high = self._sorted(y, shape)
        self.x, self.y = take(source, self.order), cp.empty(self.tiles * self.d * TILE, cp.float32)
        self.run("arrange", (_ceil(self.tiles * TILE, 128),), 128, y, self.order, self.y, *shape)
        self.sets = _ceil(self.tiles, wide)
        self.Low, self.High = cp.empty((self.d, self.sets), cp.float32), cp.empty((self.d, self.sets), cp.float32)
        self.run("enclose", (_ceil(self.sets * self.d, 128),), 128, self.low, self.high, self.Low, self.High, *sizes, np.int32(self.sets))

    def _sorted(self, y, shape):
        cp, n, d, g = self.cp, self.n, self.d, self.tiles
        grid, order, low, high = (_ceil(n, 128),), counting(n), cp.empty((d, g), cp.float32), cp.empty((d, g), cp.float32)
        key, start = cp.empty(n, cp.uint64), np.array([0, g])
        while True:
            self.run("boxes", (g, _ceil(d, 4)), 128, y, order, low, high, *shape, np.int32(g))
            size = np.diff(start)
            if np.max(size) == 1:
                return order, low, high
            extent = np.maximum.reduceat(high.get(), start[:-1], axis=1) - np.minimum.reduceat(low.get(), start[:-1], axis=1)
            part, axis = np.repeat(np.arange(len(size)), size), np.repeat(np.argmax(extent, axis=0), size)
            self.run("keys", grid, 128, y, order, upload(cp, part, np.int32), upload(cp, axis, np.int32), key, *shape)
            following = cp.empty_like(order)
            self.run("follow", grid, 128, cp.argsort(key), order, following, np.int32(n))
            order, start = following, np.unique(np.r_[start, (start[:-1] + start[1:]) // 2])

    def _launch(self, count, k, rank, *, rows=None, offset=0, ids=None, dist=None, far=None, flag=None, within=None, place=False):
        """Look for the neighbors of so many cells one by one."""
        arrays = (np.uint64(0) if a is None else a for a in (ids, dist, far, flag, within))
        self.run("nearest", (count,), THREADS, self.x, self.y, self.order, self.low, self.high, self.Low, self.High,
                 *map(np.int32, (self.n, self.d, self.tiles, self.sets, k, rank)), self.error, np.uint64(0) if rows is None else rows, np.int32(offset), *arrays, np.int32(place))

    def within(self, k, rank, sample=512):
        """How many boxes a cell has to look into on average, told by a few cells."""
        rows = np.unique(np.linspace(0, self.n - 1, min(self.n, sample)).astype(np.int32))
        count = self.cp.empty(len(rows), self.cp.int32)
        self._launch(len(rows), k, rank, rows=upload(self.cp, rows, np.int32), within=count)
        return float(np.mean(count.get()))

    def joins(self, k):
        """Whether the cells of a tile can look for so many neighbors together."""
        return self.d <= 64 and 4 * k <= 3 * LIST

    def _together(self, count, k, rank, offset, ids, dist, far, place, space):
        """Look for the neighbors of so many cells tile by tile. Return the cells that are left: near those there are too many others as near as the last."""
        cells, found, omitted = space
        sizes = tuple(map(np.int32, (k, rank)))
        self.run("gather", (_ceil(count, TILE),), THREADS, self.y, self.low, self.high, self.Low, self.High, *map(np.int32, (self.d, self.tiles, self.sets)), *sizes,
                 self.error, np.int32(offset), np.int32(count), cells, found, omitted)
        self.run("arrange_near", (count,), THREADS, self.x, self.order, cells, found, omitted, np.int32(self.d), *sizes, np.int32(offset), ids, dist, far, np.int32(place))
        return np.flatnonzero(found[:count].get() < 0)

    def search(self, k, rank, consume=None):
        """The k nearest others of all cells with their squared distances, and that of number `rank` >= k.

        Without `consume` return all three on the host. Otherwise pass it a slab of cells in the order of the tree at a time, and return only the last.
        """
        cp, n, whole, together = self.cp, self.n, consume is None, self.joins(k)
        rows = min(self.tiles, max(1, BLOCK_BYTES // (12 * k * TILE))) * TILE
        ids, dist = (cp.empty((n if whole else rows, k), t) for t in (cp.int32, cp.float64))
        far, flag = cp.empty(n, cp.float64), cp.zeros(1, cp.int32)
        space = (cp.empty((rows, LIST), cp.int32), cp.empty(rows, cp.int32), cp.empty(rows, cp.int32)) if together else None
        for begin in range(0, n, rows):
            size = min(rows, n - begin)
            left = self._together(size, k, rank, begin, ids, dist, far, whole, space) if together else np.arange(size)
            if len(left):
                self._launch(len(left), k, rank, rows=upload(cp, begin + left, np.int32), offset=begin, ids=ids, dist=dist, far=far, flag=flag, place=whole)
            if not whole:
                consume(self.source, self.source, ids[:size], dist[:size], begin, self.tiles, None, order=self.order)
        if flag.get()[0]:
            raise ArithmeticError("Incomplete search among boxes")
        return (ids.get(), dist.get(), far.get()) if whole else far
