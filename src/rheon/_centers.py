"""The row loops of `conditional` on the device. See ``_centers.cu``."""
from __future__ import annotations

import numpy as np

from .device import cuda_array, program, upload
from .tables import THREADS, cross, peaks, scaled, sums


def kernels():
    return program("_centers.cu")


def _each(name, count, *args):
    kernels()(name, ((count + THREADS - 1) // THREADS,), THREADS, *args)


class Posteriors:
    """How likely every cell of a table on the device belongs to each of so many centers."""

    def __init__(self, x, count):
        self.x, self.shape = x, (np.int64(len(x)), np.int32(x.shape[1]), np.int32(count))
        self.table = cuda_array("cuda").empty((len(x), count + 1), np.float64)

    def statistics(self, by, bias, log_prior):
        """`conditional._statistics` of all cells."""
        cp, (n, _, k) = cuda_array("cuda"), self.shape
        _each("posteriors", n, self.x, *(upload(cp, a) for a in (by, bias, log_prior)), self.table, *self.shape)
        likelihood, self.shift = sums(self.table)[-1], peaks(self.table, 1)[0][:-1]
        _each("relative", n * k, self.table, upload(cp, self.shift), n, k)
        return likelihood, self.shift, sums(self.table)[:-1], cross(self.table[:, :-1], self.x)

    def memberships(self, by, bias, log_prior):
        """All of them, without centers to which no cell belongs."""
        mass = self.statistics(by, bias, log_prior)[2] * np.exp(self.shift)
        live = np.flatnonzero(mass > 0)
        return scaled(self.table, np.exp(self.shift[live]), columns=live)


def shares(x, more):
    """(x + more)² over its sum in every row, in the place of x."""
    _each("shares", len(x), x, upload(cuda_array("cuda"), more), np.int64(len(x)), np.int32(x.shape[1]))
    return x


def spread(x, p, centers, share, between):
    """The sums of `conditional._spread`."""
    cp, out = cuda_array("cuda"), cuda_array("cuda").empty((len(x), 3), np.float64)
    _each("spread", len(x), x, p, *(upload(cp, a) for a in (centers, share, between)), out, np.int64(len(x)), *map(np.int32, centers.shape[::-1]))
    return sums(out)
