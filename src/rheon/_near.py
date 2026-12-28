"""Exact nearest neighbors on the device where boxes around nearby cells exclude most others. See ``_near.cu``."""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from .device import upload
from .geometry import BLOCK_BYTES, EPS

TILE, THREADS = 64, 256


def _ceil(n, size):
    return (n + size - 1) // size


@lru_cache(None)
def _kernels(wide):
    import cupy as cp

    header = (f"#define TILE {TILE}\n#define WIDE {wide}\n#define THREADS {THREADS}\n#define NBIN 2048\n#define LISTED 2048\n"
              f"#define GAMMA {(128 + 4) * 2.0**-24!r}f\n")
    program = "".join(files(__package__).joinpath(name).read_text(encoding="utf-8") for name in ("_ranks.cu", "_near.cu"))
    return cp.RawModule(code=header + program, options=("--fmad=false", "--std=c++17")).get_function


def boxes_in_set(n):
    """Boxes are looked at in sets of 16, or of more if there were more than 4,096 sets."""
    return 16 * max(1, 2 ** (_ceil(n, TILE * 16 * 4096) - 1).bit_length())


class Tree:
    """Cells in the order of a balanced tree, with a box around every tile of them and around every few boxes.

    Every part of the tree is halved across the widest axis of its box until it is a single tile. The order decides how fast neighbors are found, not which.
    """

    @classmethod
    def of(cls, cp, x, k, rank):
        """A tree if most tiles are out of reach of a cell, else None: then a comparison of all pairs takes less time.

        To look into the cells of one box takes as long as that comparison takes for d + 14 tiles of cells with up to 32 axes.
        """
        n, d = x.shape
        if not 0 < d <= 128 or not 2 * rank + 1 < n:
            return None
        source, g, shape = upload(cp, x), _ceil(n, TILE), (np.int32(n), np.int32(d))
        low, high = cp.empty((d, g), cp.float64), cp.empty((d, g), cp.float64)
        _kernels(boxes_in_set(n))("extent")((g, _ceil(d, 4)), (32, 4), (source, low, high, *shape, np.int32(g)))
        low, high = low.get().min(axis=1), high.get().max(axis=1)
        if not 2.0**-450 < np.max(high / 2 - low / 2) < 2.0**450:
            return None
        tree = cls(cp, source, low, high)
        return tree if tree.within(k, rank) * (d + 14) < g * _ceil(d, 32) else None

    def __init__(self, cp, source, low, high):
        self.cp, self.source, (self.n, self.d) = cp, source, source.shape
        self.tiles, wide = _ceil(self.n, TILE), boxes_in_set(self.n)
        self.run, shape, sizes = _kernels(wide), (np.int32(self.n), np.int32(self.d)), (np.int32(self.tiles), np.int32(self.d))
        center, factor = low / 2 + high / 2, 1 / np.max(high / 2 - low / 2)
        # Both cells are rounded once in double and once in single precision.
        self.error = np.float32(1.01 * factor * (2.0**-23 * np.linalg.norm(high / 2 - low / 2) + 4 * EPS * np.linalg.norm(np.maximum(abs(low), abs(high)))))
        y, grid = cp.empty(source.shape, cp.float32), (_ceil(self.n, 128),)
        self.run("shorten")(grid, (128,), (source, upload(cp, center), y, np.float64(factor), *shape))
        self.order, self.low, self.high = self._sorted(y, shape)
        self.y = cp.empty((self.d, self.n), cp.float32)
        self.run("arrange")(grid, (128,), (y, self.order, self.y, *shape))
        self.sets = _ceil(self.tiles, wide)
        self.Low, self.High = cp.empty((self.d, self.sets), cp.float32), cp.empty((self.d, self.sets), cp.float32)
        self.run("enclose")((_ceil(self.sets * self.d, 128),), (128,), (self.low, self.high, self.Low, self.High, *sizes, np.int32(self.sets)))

    def _sorted(self, y, shape):
        cp, n, d, g = self.cp, self.n, self.d, self.tiles
        grid, block = (_ceil(n, 128),), (128,)
        order, low, high = upload(cp, np.arange(n, dtype=np.int32), np.int32), cp.empty((d, g), cp.float32), cp.empty((d, g), cp.float32)
        key, start = cp.empty(n, cp.uint64), np.array([0, g])
        while True:
            self.run("boxes")((g, _ceil(d, 4)), (32, 4), (y, order, low, high, *shape, np.int32(g)))
            size = np.diff(start)
            if np.max(size) == 1:
                return order, low, high
            extent = np.maximum.reduceat(high.get(), start[:-1], axis=1) - np.minimum.reduceat(low.get(), start[:-1], axis=1)
            part, axis = np.repeat(np.arange(len(size)), size), np.repeat(np.argmax(extent, axis=0), size)
            self.run("keys")(grid, block, (y, order, upload(cp, part, np.int32), upload(cp, axis, np.int32), key, *shape))
            following = cp.empty_like(order)
            self.run("follow")(grid, block, (cp.argsort(key), order, following, np.int32(n)))
            order, start = following, np.unique(np.r_[start, (start[:-1] + start[1:]) // 2])

    def _launch(self, count, k, rank, *, rows=None, offset=0, ids=None, dist=None, far=None, flag=None, within=None, place=False):
        arrays = (np.uint64(0) if a is None else a for a in (ids, dist, far, flag, within))
        self.run("nearest")((count,), (THREADS,), (
            self.source, self.y, self.order, self.low, self.high, self.Low, self.High, *map(np.int32, (self.n, self.d, self.tiles, self.sets, k, rank)),
            self.error, np.uint64(0) if rows is None else rows, np.int32(offset), *arrays, np.int32(place)))

    def within(self, k, rank, sample=512):
        """How many boxes a cell has to look into on average, told by a few cells."""
        rows = np.unique(np.linspace(0, self.n - 1, min(self.n, sample)).astype(np.int32))
        count = self.cp.empty(len(rows), self.cp.int32)
        self._launch(len(rows), k, rank, rows=upload(self.cp, rows, np.int32), within=count)
        return float(np.mean(count.get()))

    def search(self, k, rank, consume=None):
        """The k nearest others of all cells with their squared distances, and that of number `rank` >= k.

        Without `consume` return all three on the host. Otherwise pass it a slab of cells in the order of the tree at a time, and return only the last.
        """
        cp, n = self.cp, self.n
        rows = n if consume is None else min(n, max(1, BLOCK_BYTES // (12 * k)))
        ids, dist = cp.empty((rows, k), cp.int32), cp.empty((rows, k), cp.float64)
        far, flag = cp.empty(n, cp.float64), cp.zeros(1, cp.int32)
        for begin in range(0, n, rows):
            size = min(rows, n - begin)
            self._launch(size, k, rank, offset=begin, ids=ids, dist=dist, far=far, flag=flag, place=consume is None)
            if consume is not None:
                consume(self.source, self.source, ids[:size], dist[:size], begin, self.tiles, None, order=self.order)
        if flag.get()[0]:
            raise ArithmeticError("Incomplete search among boxes")
        return far if consume is not None else (ids.get(), dist.get(), far.get())
