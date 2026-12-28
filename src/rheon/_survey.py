"""Reduce exact contact lists and count conformal rank changes on CUDA."""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from ._contacts import accelerated
from .device import upload
from .geometry import EPS


@lru_cache(None)
def _kernels():
    import cupy as cp

    source = files(__package__).joinpath("_survey.cu").read_text(encoding="utf-8")
    module = cp.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
    return tuple(module.get_function(name) for name in ("moments", "changes"))


def _survey(cp, x, k, query=None, table=None, residual=None, tolerance=None):
    n, d = x.shape
    train = query is None
    y = x if train else query
    m, width = len(y), min(k + 1, n - int(train))
    out = cp.empty((m, 4), cp.float64)
    extra = cp.empty((2, m if train else 0, d), cp.float64)
    reverse = None
    if not train:
        if np.any(residual < 0):
            return None
        reverse = table.radius + table.error
        delta = cp.zeros(m, cp.int32)
        uncertain = cp.zeros(m, cp.uint32)
        inputs = tuple(upload(cp, a) for a in (
            residual, table.shift, table.shell_mean, table.radius, table.previous,
            table.equal, table.variance, table.score,
        ))
        # The arithmetic uncertainty for a query variance is bounded by
        # the same tolerance as on the host. For a reverse update bound
        # both reduction orders by gamma for the d products plus at most
        # sixteen more operations on their way to the final score.
        rounding = (d + 16) * EPS
        bounds = tuple(map(np.float64, (table.error, rounding / (1 - rounding),
                                        tolerance, table.error * EPS * (d + 2))))

    def collect(raw, new, index, cost, start, groups, active, order=None):
        kernel, update = _kernels()
        kernel((len(index),), (128,), (
            raw, index, cost, out, extra[0], extra[1],
            *map(np.int32, (m, d, k, width, start, groups, train)),
            np.uint64(0) if order is None else order,
        ))
        if not train:
            tiles = active.shape[1]
            update((len(index), (tiles + 127) // 128), (128,), (
                raw, new, active, out, *inputs, delta, uncertain,
                *map(np.int32, (m, d, k, start, groups, tiles)), *bounds,
            ))

    if not accelerated(x, y, width, width, train, consume=collect, reverse=reverse):
        return None
    if train:
        return out.get().T, extra.get()
    return out.get().T, delta.get(), uncertain.get().astype(bool)


def moments(cp, x, k, **query):
    """Adjacent squared radii and variance; in training also the center and shell.

    Only a slab of ordered contacts and reverse masks is ever resident.
    For a query also return the change in rank, except that split shells
    and overlapping arithmetic intervals request a direct recount.
    """
    pool = cp.cuda.MemoryPool()
    try:
        with cp.cuda.using_allocator(pool.malloc):
            return _survey(cp, x, k, **query)
    except cp.cuda.memory.OutOfMemoryError:
        return None
    finally:
        pool.free_all_blocks()
