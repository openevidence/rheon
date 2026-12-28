"""Batched positive solves without squaring the scale of the right side.

Write the residual as a positive scalar times a unit vector. If the
new relative length is c, replace the old search direction p by
r_new / c + c p. Every caller still checks the physical walk.
"""
from __future__ import annotations

import numpy as np

from .device import program, upload, workspace
from .geometry import rows_per_block
from .tables import filled


def kernels():
    return program("_positive.cu")


def _iterate(matrix, initial, tolerance, steps):
    with workspace(matrix.cp):
        return _recurrence(matrix, initial, tolerance, steps)


def _recurrence(matrix, initial, tolerance, steps):
    cp, run = matrix.cp, kernels()
    n, m = initial.shape
    direction, residual = upload(cp, initial), upload(cp, initial)
    image, value = cp.empty_like(direction), cp.zeros((n, m))
    result = filled((n, m), -np.inf)
    gain, length, amplitude = cp.empty(m, cp.float64), cp.empty(m, cp.float64), filled(m, 1)
    active = cp.empty(m, cp.uint32)
    # One warp has 32 lanes; a block owns 256 rows across its eight warps.
    blocks = (n + 255) // 256
    partial = cp.empty((blocks, m), cp.float64)
    tile = 1 << (m - 1).bit_length()
    dims = np.int64(n), np.int32(m), np.int32(tile)
    product = (direction, image, residual, value, partial, gain, amplitude, *dims)
    update = (direction, residual, value, result, gain, length, amplitude, active, *dims)
    sums = [(partial, out, np.int64(blocks), np.int32(m), np.int32(norm))
            for norm, out in enumerate((gain, length))]
    for step in range(1, steps + 1):
        matrix.multiply(direction, image)
        for second in (0, 1):
            run("move", (blocks,), 256, *product, np.int32(second))
            run("reduce_columns", (m,), 256, *sums[second])
        active.fill(0)
        run("rescale", (blocks,), 256, *update, np.float64(tolerance), np.int32(step == steps))
        run("advance", (1,), 32, amplitude, length, np.int32(m))
        live = active.get()
        if not live.any():
            break
    return result.get(), live == 0


def _panels(size, n):
    # The recurrence uses at most a warp of columns, and an even number. Each floating
    # array stays within one dense block, except where two columns are larger.
    width = min(32, max(2, rows_per_block(n) // 2 * 2))
    for start in range(0, size, width):
        yield slice(start, min(start + width, size))


def solve(matrix, rhs, tolerance, steps):
    """Return the approximate solutions and which reached the requested precision."""
    n, m = rhs.shape
    out = np.zeros((n, m))
    ok = np.zeros(m, dtype=bool)
    for sl in _panels(m, n):
        scale = np.max(np.abs(rhs[:, sl]), axis=0)
        ok[sl] = scale == 0.
        keep = (scale > 0.) & np.isfinite(scale)
        if not keep.any() or steps < 1:
            continue
        idx = np.flatnonzero(keep) + sl.start
        u = rhs[:, idx] / scale[keep]
        length = np.sqrt(np.einsum("ij,ij->j", u, u))
        pairs = np.minimum(np.arange((len(idx) + 1) // 2 * 2), len(idx) - 1)
        solution, converged = (a[..., :len(idx)] for a in _iterate(matrix, np.ascontiguousarray((u / length)[:, pairs], dtype=float), tolerance, steps))
        out[:, idx] = (solution * length) * scale[keep]
        ok[idx] = converged & np.isfinite(out[:, idx]).all(axis=0)
    return out, ok


def refine(matrix, target, absolute, maxiter):
    """Solve a correction at the original absolute residual tolerance.

    The positive device recurrence starts with a unit residual. Supply
    the absolute tolerance divided by the same norm, never the much
    looser relative tolerance of the first solve. Failure leaves the
    normalized host solve available; the caller still checks every
    component of the original, unscaled physical equation.
    """
    scale = np.max(np.abs(target))
    if not (0. < scale < np.inf and 0. < absolute < np.inf):
        return None
    z = target / scale
    length = scale * np.sqrt(np.einsum('i,i->', z, z))
    if not (0. < length < np.inf):
        return None
    relative = absolute / length
    if not (0. < relative < 1.):
        return None
    try:
        result, ok = solve(matrix, target[:, None], relative, maxiter)
        if ok[0]:
            return result[:, 0]
    except matrix.cp.cuda.memory.OutOfMemoryError:
        pass
    return None
