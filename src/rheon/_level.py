"""How much of the variance of a table other cells explain, on the device. See ``_level.cu`` and `geometry.unexplained`."""
from __future__ import annotations

import numpy as np

from .device import cuda_array, program, upload
from .tables import THREADS, take


def kernels():
    return program("_level.cu")


def beside(x, columns, other, k, share, error, rows=None):
    """What is left of it once the k nearest others in the table `other` have told where a cell is; None if the device cannot find these. If only some `rows`
    are asked, each finds itself as well."""
    from ._contacts import accelerated
    from ._walks import added

    cp, (_, d), m, sums = cuda_array("cuda"), x.shape, len(columns), []
    column, share, cell = upload(cp, columns, np.int32), upload(cp, share), np.uint64(0) if rows is None else upload(cp, rows, np.int32)
    query, near = (other, k) if rows is None else (take(other, rows), k + 1)

    def collect(raw, query, index, distance, begin, groups, reverse, order=None):
        count, out = len(index), cp.empty(((len(index) + 31) // 32, m), cp.float64)
        kernels()("beside", ((count + THREADS - 1) // THREADS,), THREADS, x, column, index, distance, share, np.uint64(0) if order is None else order, cell, out,
                  np.float64(error), *map(np.int64, (len(share), begin, count)), *map(np.int32, (d, m, near, groups)))
        sums.append(added(out, cp.empty(m, cp.float64)).get())
    return np.sum(sums, axis=0) if accelerated(other, query, near, near, rows is None, consume=collect) else None
