"""Balls around many density passes at once.

A plan says what the sides of every pass are if all earlier ones join, so
that a side is an interval in a depth-first numbering of the basins. The
device proposes the cells of a ball; exact distances are compared on the
host. Counts in volumes are proved, see _slices.py.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from ._cosine import _workspace
from .device import upload
from .geometry import BLOCK_BYTES, SAME, blocks, squared_norm


@lru_cache(None)
def _module():
    import cupy as cp

    code = files(__package__).joinpath('_passes.cu').read_text(encoding='utf-8')
    return cp.RawModule(code=code, options=('--std=c++17', '--fmad=false'))


def _distance(x, index, point):
    # Keep exactly the feature reduction used by the spatial index.
    result = np.empty(len(index))
    for sl in blocks(len(index), x.shape[1]):
        result[sl] = squared_norm(x[index[sl]] - point)
    return result


def _within(index, dist, cut):
    # Ballots are in increasing site order, so this is the same order
    # as sorting by (distance, site).
    keep = dist <= cut
    return index[keep][np.argsort(dist[keep], kind='stable')].astype(np.int64, copy=False)


class Passes:
    """What the device finds for a batch of passes at a time: candidates for the ball around each and around the first of its two peaks, and, if the balls hold
    many cells, the cells in the volumes of both."""

    def __init__(self, cp, cells, plan, k, *, most=None):
        from .gaps import _can_dip

        self.cp, self.cells, self.x, self.plan, self.k = cp, cells, cells.x, plan, k
        rows = np.flatnonzero(_can_dip(plan.size.min(axis=1), len(self.x)))
        self.index = np.full(len(plan.size), -1)
        self.index[rows] = np.arange(len(rows))
        self.between, self.peak, self.small = plan.between[rows], plan.peak[rows, 0], plan.size[rows].min(axis=1)
        self.limits = np.column_stack((plan.edge[rows], 2 * self.small)).astype(np.int32)
        # Two 32-bit ballots per 32 cells, or 32768 32-bit bin counts.
        # Both the total number of sites and the scan fit signed offsets.
        self.words = (len(self.x)+31)//32
        self.width = max(1, BLOCK_BYTES//(4*max(32768, 2*self.words))) if most is None else most
        # Every slice, with twice as many cells as the one before, asks for
        # another look at all coordinates of the ball. Amortize the window
        # kernels only if these looks span more than one host block. The
        # compact contact format bounds the feature count and the signed
        # device offsets.
        looks = 2 + np.maximum(0, np.frexp(self.small / k)[1] - 1)
        self.measures = self.x.shape[1] <= 128 and int(self.limits[:, 3] @ looks) * self.x.shape[1] * self.x.itemsize > BLOCK_BYTES
        self.start = self.stop = 0
        self.label = self.data = None

    def _load(self, r):
        """The place of a pass in the batch at hand, or in a new one that begins with it; None if there is none."""
        q = int(self.index[r])
        if q < 0:
            return None
        if not self.start <= q < self.stop:
            # Half of the candidates are expected at the passes, and half at the peaks.
            fit = np.searchsorted(np.cumsum(self.limits[q:q+self.width, 3], dtype=np.int64), BLOCK_BYTES//16, side='right')
            m = max(1, int(fit)) if self.measures else min(self.width, len(self.limits)-q)
            while True:
                try:
                    with _workspace(self.cp):
                        self.data = self._batch(q, m)
                except self.cp.cuda.memory.OutOfMemoryError:
                    self.data = None
                if self.data is not None or m == 1:
                    break
                m = (m+1)//2
            self.start, self.stop = q, q+m
        return None if self.data is None else q-self.start

    def _batch(self, start, m):
        cp = self.cp
        n, d = self.x.shape
        rows, w = slice(start, start+m), self.words
        run = _module().get_function
        source, basin = self.cells.image(cp)
        if self.label is None:
            self.label = cp.empty(n, cp.int32)
            run('number')(((n+127)//128,), (128,), (basin, upload(cp, self.plan.number, np.int32), self.label, np.int32(n)))
        i, j = self.between[rows].T
        points = upload(cp, (self.x[i] + self.x[j])/2)
        peaks = upload(cp, self.x[self.peak[rows]])
        limits = upload(cp, self.limits[rows], np.int32)
        hist = cp.zeros((m, 32768), cp.int32)
        cut = cp.full(m, cp.inf, cp.float64)
        shape = tuple(map(np.int32, (n, d, m)))
        grid = ((n+127)//128, (m+3)//4)
        run('bins')(grid, (128,), (source, self.label, points, limits, hist, *shape))
        # The spatial query expands the squared radius by 1/same.
        # Expand once more: with <=128 coordinates the two FP64 sums
        # differ by much less than sqrt(eps) in relative error, and
        # any ambiguous next rank must be included in the replay.
        run('cut')((m,), (1024,), (hist, cut, limits, np.float64(1./SAME**2)))
        del hist
        take = cp.empty((2*m, w), cp.uint32)
        length = cp.empty((2*m, w), cp.int32)
        run('select_sites')(grid, (128,), (
            source, self.label, points, peaks, limits, cut, take, length, *shape, np.int32(w)))
        end = cp.cumsum(length.ravel(), dtype=cp.int32)
        offsets = end[w-1::w].get()
        del length
        if self.measures and offsets[-1] > BLOCK_BYTES//8 and m > 1:
            return None
        if not self.measures and offsets[-1] >= take.size:
            return take.get(), None, None
        out = cp.empty(int(offsets[-1]), cp.int32)
        run('gather')(((take.size+127)//128,), (128,), (
            take, end, out, np.int32(w), np.int32(take.size)))
        del take, end
        counts = None
        if self.measures:
            from . import _slices

            try:
                counts = _slices.measure(cp, self.x, source, self.label, out, offsets, points, peaks, limits, SAME, self.small[rows], self.k)
            except (cp.cuda.memory.OutOfMemoryError, np.linalg.LinAlgError):
                # Discard only the speculative calculation. The original
                # ballots are complete and can still be used as is.
                pass
        return out.get(), np.r_[0, offsets], counts

    def _sites(self, row):
        sites, end, _ = self.data
        if end is None:
            bits = sites[row].astype('<u4', copy=False).view(np.uint8)
            return np.flatnonzero(np.unpackbits(bits, bitorder='little'))
        return sites[end[row]:end[row+1]]

    def counts(self, r):
        """The cells in every volume at the pass and at its first peak; None if they are not proved."""
        q = self._load(r)
        if q is None or self.data[2] is None or self.data[2][q].max() < 0:
            return None
        return self.data[2][q].astype(np.int64)

    def ball(self, r):
        """Squared radius of the ball around the pass, and its cells, closest first; None if they are in doubt."""
        q = self._load(r)
        if q is None:
            return None
        at, (first, _, last), (i, j) = self._sites(2*q), self.plan.edge[r], self.plan.between[r]
        group = self.plan.number[self.cells.basin[at]]
        distance, count = _distance(self.x, at, (self.x[i]+self.x[j])/2), 2*int(self.small[self.index[r]])
        own = distance[(group >= first) & (group < last)]
        if len(own) < count:
            raise ArithmeticError('Incomplete pass candidates')
        if len(own) > count:
            own.partition((count-1, count))
            if own[count]*SAME <= own[count-1]:
                # At an unresolved rank let the spatial index choose the
                # very same sequence as in a single query.
                return None
        else:
            own.partition(count-1)
        if own[count-1] < np.finfo(float).tiny:
            return None
        squared = own[count-1]/SAME
        return squared, _within(at, distance, squared)

    def summit(self, r, squared):
        """The cells of the first piece in an equal ball around its peak, closest first."""
        q = self._load(r)
        if q is None:
            return None
        at = self._sites(2*q+1)
        return _within(at, _distance(self.x, at, self.x[self.plan.peak[r, 0]]), squared)
