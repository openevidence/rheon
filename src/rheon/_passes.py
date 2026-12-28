"""Balls around many density passes at once.

A plan says what the sides of every pass are if all earlier ones join, so
that a side is an interval in a depth-first numbering of the basins. The
device proposes the cells of a ball; exact distances are compared on the
host. Counts in volumes are proved, see _slices.py.
"""
from __future__ import annotations

import numpy as np

from . import _slices
from ._near import TILE
from .device import pieces, program, share, upload, workspace
from .geometry import BLOCK_BYTES, SAME, squared_norm
from .tables import filled, host, norms, on_device, take

LANES = 16                      # passes that share one look at every box
ROOM = 16 * BLOCK_BYTES         # what a batch may take on the device
FEW = 8                         # passes that are looked at one by one unless they are large


def kernels():
    return program("_passes.cu", LANES=LANES, TILE=TILE)


def _distance(x, index, point):
    if on_device(x):
        return norms(take(x, index), center=point)
    # Keep exactly the feature reduction used by the spatial index.
    return np.concatenate(share(lambda sl: squared_norm(x[index[sl]] - point), pieces(len(index), x.shape[1])) or [np.empty(0)])


class Passes:
    """What the device finds for a batch of passes at a time: candidates for the ball around each and around the first of its two peaks, and, if the balls hold
    many cells, the cells in the volumes of both."""

    def __init__(self, cp, cells, plan, k, *, most=None):
        from .gaps import _can_dip

        self.cp, self.cells, self.x, self.plan, self.k = cp, cells, cells.table, plan, k
        rows = np.flatnonzero(_can_dip(plan.size.min(axis=1), len(self.x)))
        self.index = np.full(len(plan.size), -1)
        self.index[rows] = np.arange(len(rows))
        self.between, self.peak, self.small = plan.between[rows], plan.peak[rows, 0], plan.size[rows].min(axis=1)
        self.limits = np.column_stack((plan.edge[rows], 2 * self.small)).astype(np.int32)
        looks = 2 + np.maximum(0, np.frexp(self.small / k)[1] - 1)
        # 32768 counts of 32 bits, and two ballots with their lengths for every 32 boxes.
        self.width = max(1, ROOM//(4*32768 + len(self.x)//(2*TILE) + 1)) if most is None else most
        # Every slice, with twice as many cells as the one before, asks for
        # another look at all coordinates of the ball. The compact contact
        # format bounds the feature count and the signed device offsets.
        self.measures = self.x.shape[1] <= 128 and (
            len(rows) > FEW or int(self.limits[:, 3] @ looks) * self.x.shape[1] * 8 > BLOCK_BYTES)
        self.start = self.stop = 0
        self.label = self.place = self.data = None

    def _load(self, r):
        """The place of a pass in the batch at hand, or in a new one that begins with it; None if there is none."""
        q = int(self.index[r])
        if q < 0:
            return None
        if not self.start <= q < self.stop:
            # Half of the candidates are expected at the passes, and half at the peaks.
            fit = np.searchsorted(np.cumsum(self.limits[q:q+self.width, 3], dtype=np.int64), ROOM//64, side='right')
            m = max(1, min(self.width, len(self.limits)-q, int(fit)))
            while True:
                try:
                    with workspace(self.cp):
                        self.data = self._batch(q, m)
                except self.cp.cuda.memory.OutOfMemoryError:
                    self.data = None
                if self.data is not None or m == 1:
                    break
                m = (m+1)//2
            self.start, self.stop = q, q+m
        return None if self.data is None else q-self.start

    def _near(self, points, radius, limit):
        """The tiles whose boxes reach into the ball around every point, one ball after the other: their numbers, the ball of each, and where every ball ends.
        None if there are more than `limit`."""
        cp, run, (m, d) = self.cp, kernels(), points.shape
        _, _, low, high = self.cells.tiles(cp)
        tiles = low.shape[1]
        w = (tiles+31)//32
        bits, length = cp.empty((m, w), cp.uint32), cp.empty((m, w), cp.int32)
        run('reach', ((tiles+127)//128, (m+LANES-1)//LANES), 128, low, high, points, radius, bits, length, *map(np.int32, (d, m, tiles)))
        end = np.cumsum(length.get(), dtype=np.int64)
        last = end[w-1::w]
        if last[-1] > limit:
            return None
        ids, row = cp.empty(int(last[-1]), cp.int32), cp.empty(int(last[-1]), cp.int32)
        run('gather', ((bits.size+127)//128,), 128, bits, upload(cp, end, np.int32), ids, row, np.int32(w), np.int32(bits.size))
        return ids, row, last

    def _batch(self, start, m):
        cp, run = self.cp, kernels()
        n, d = self.x.shape
        rows, limit = slice(start, start+m), ROOM//32 if m > 1 else np.inf
        source, basin = self.cells.image(cp)
        x, order, low, high = self.cells.tiles(cp)
        if self.label is None:
            self.label, self.place = cp.empty(n, cp.int32), cp.empty(n, cp.int32)
            run('number', ((n+127)//128,), 128, basin, upload(cp, self.plan.number, np.int32), order, self.label, self.place, np.int32(n))
        middle, top = host(take(self.x, self.between[rows].T.ravel())).reshape(2, m, d).sum(axis=0)/2, host(take(self.x, self.peak[rows]))
        points, peaks = upload(cp, middle), upload(cp, top)
        limits, count = upload(cp, self.limits[rows], np.int32), upload(cp, self.limits[rows, 3], np.int32)
        both = upload(cp, self.limits[rows][:, [0, 2]], np.int32)
        hist, cut, tiles = cp.zeros((m, 32768), cp.int32), filled(m, np.inf), low.shape[1]
        # The spatial query expands the squared radius by 1/same.
        # Expand once more: with <=128 coordinates the two FP64 sums
        # differ by much less than sqrt(eps) in relative error, and
        # any ambiguous next rank must be included in the replay.
        guard = np.float64(1./SAME**2)
        run('spread', ((tiles+127)//128, (m+LANES-1)//LANES), 128, low, high, self.place, points, both, hist, *map(np.int32, (n, d, m, tiles)))
        run('cut', (m,), 1024, hist, cut, count, guard)

        def look(name, tile, *args):
            run(name, ((len(tile)*TILE+127)//128,), 128, tile, *args, *map(np.int32, (n, d, len(tile))))
        found = self._near(points, cut, limit)
        if found is None:
            return None
        hist.fill(0)
        look('bins', *found[:2], x, self.place, both, points, hist)
        run('cut', (m,), 1024, hist, cut, count, guard)
        del hist, found
        # The cells around a pass, and those of its first piece around its peak.
        points2, cut2 = upload(cp, np.stack((middle, top), axis=1).reshape(2*m, d)), upload(cp, np.repeat(cut.get(), 2))
        range2 = np.tile([-1, np.iinfo(np.int32).max], (2*m, 1))
        range2[1::2] = self.limits[rows, :2]
        found = self._near(points2, cut2, limit)
        if found is None:
            return None
        tile, row, last = found
        bits, length = cp.empty(2*len(tile), cp.uint32), cp.empty(2*len(tile), cp.int32)
        look('inside', tile, row, x, self.place, upload(cp, range2, np.int32), points2, cut2, bits, length)
        end = np.cumsum(length.get(), dtype=np.int64)
        offsets = end[2*last-1]
        if offsets[-1] > limit:
            return None
        out = cp.empty(int(offsets[-1]), cp.int32)
        run('cells', ((len(bits)+127)//128,), 128, bits, upload(cp, end, np.int32), tile, order, out, np.int32(len(bits)))
        del bits, length, tile, row, found
        counts = None
        if self.measures:
            try:
                counts = _slices.measure(cp, source, self.label, out, offsets, points, peaks, limits, SAME, self.small[rows], self.k)
            except (cp.cuda.memory.OutOfMemoryError, np.linalg.LinAlgError):
                # Discard only the speculative calculation. The cells
                # themselves are complete and can still be used as is.
                pass
        return out, np.r_[0, offsets], counts

    def _sites(self, row):
        sites, end, _ = self.data
        return np.sort(sites[int(end[row]):int(end[row+1])].get())

    def counts(self, r):
        """The cells in every volume at the pass and at its first peak; None if they are not proved."""
        q = self._load(r)
        if q is None or self.data[2] is None or self.data[2][q].max() < 0:
            return None
        return self.data[2][q].astype(np.int64)

    def ball(self, r):
        """Squared radius of the ball around the pass, and its cells."""
        q = self._load(r)
        if q is None:
            return None
        at, (first, _, last) = self._sites(2*q), self.plan.edge[r]
        group = self.plan.number[self.cells.basin[at]]
        distance, count = _distance(self.x, at, host(take(self.x, self.plan.between[r])).sum(axis=0)/2), 2*int(self.small[self.index[r]])
        own = distance[(group >= first) & (group < last)]
        if len(own) < count:
            raise ArithmeticError('Incomplete pass candidates')
        own.partition(count-1)
        squared = own[count-1]/SAME
        return squared, at[distance <= squared].astype(np.int64, copy=False)

    def summit(self, r, squared):
        """The cells of the first piece in an equal ball around its peak."""
        q = self._load(r)
        if q is None:
            return None
        at = self._sites(2*q+1)
        return at[_distance(self.x, at, host(take(self.x, self.plan.peak[r, :1]))[0]) <= squared].astype(np.int64, copy=False)
