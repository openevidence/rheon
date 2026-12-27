"""Batched positive solves without squaring the scale of the right side.

Write the residual as a positive scalar times a unit vector. If the
new relative length is c, replace the old search direction p by
r_new / c + c p. Every caller still checks the physical walk.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from .device import upload
from .geometry import rows_per_block


@lru_cache(None)
def _kernels():
    import cupy as cp

    source = files(__package__).joinpath("_positive.cu").read_text(encoding="utf-8")
    module = cp.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
    return tuple(module.get_function(name) for name in ("move", "reduce_columns", "rescale", "advance", "wave", "settle"))


def _iterate(matrix, initial, tolerance, steps):
    from ._cosine import _workspace

    with _workspace(matrix.cp):
        return _recurrence(matrix, initial, tolerance, steps)


def _recurrence(matrix, initial, tolerance, steps):
    cp = matrix.cp
    n, m = initial.shape
    move, reduce, rescale, advance = _kernels()[:4]
    direction = upload(cp, initial)
    residual = direction.copy()
    image = cp.empty_like(direction)
    value = cp.zeros_like(direction)
    result = cp.full_like(direction, -np.inf)
    gain = cp.empty(m, cp.float64)
    length = cp.empty_like(gain)
    amplitude = cp.ones_like(gain)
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
            move((blocks,), (256,), (*product, np.int32(second)))
            reduce((m,), (256,), sums[second])
        active.fill(0)
        rescale((blocks,), (256,), (*update, np.float64(tolerance), np.int32(step == steps)))
        advance((1,), (32,), (amplitude, length, np.int32(m)))
        live = active.get()
        if not live.any():
            break
    return result.get(), live == 0


def _panels(size, n):
    # The recurrence uses at most a warp of columns; each floating array
    # stays within one dense block, except where one column itself is larger.
    width = min(32, rows_per_block(n))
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
        solution, converged = _iterate(matrix, np.ascontiguousarray(u / length, dtype=float), tolerance, steps)
        out[:, idx] = (solution * length) * scale[keep]
        ok[idx] = converged & np.isfinite(out[:, idx]).all(axis=0)
    return out, ok


class Waves:
    """`arrival._Waves` on the device, with kernels of its own: CuPy would compile one for every operation."""

    def __init__(self, matrix, start):
        cp = matrix.cp
        self.matrix, self.now, self.last = matrix, upload(cp, start), cp.zeros(start.shape)
        self.total, self.image, self.found = self.now.copy(), cp.empty(start.shape), cp.empty(start.shape)
        self.found.data.memset(255, self.found.nbytes)          # nan
        self.left, self.size = cp.zeros(1, cp.int32), np.int64(start.size)
        self.grid = (min((start.size + 255) // 256, 1 << 20),), (256,)

    def go(self, twice, q):
        self.matrix.multiply(self.now, self.image)
        _kernels()[4](*self.grid, (self.now, self.image, self.last, self.total, np.float64(twice), np.float64(q), self.size))
        self.now, self.last = self.last, self.now

    def settle(self, enough, offset, everywhere):
        self.left.fill(0)
        _kernels()[5](*self.grid, (self.total, self.found, self.left, np.float64(enough), np.float64(offset), np.int32(everywhere), self.size))
        return bool(self.left.get()[0])


def shifted(weight, degree, diagonal, scale, device):
    """Prepare the ordered shifted system without two host matrix copies.

    An obstruction to both direct layouts must be proved on the exact
    sparsity pattern first. The generated matrix has the same sorted
    columns as sparse subtraction, including the new diagonal.
    """
    from ._cosine import _workspace
    from .device import DeviceCSR, cuda_array
    from .solve import iterative_shift

    cp = cuda_array(device)
    if cp is None or not iterative_shift(weight):
        return None
    try:
        with _workspace(cp):
            inv = 1.0 / np.sqrt(degree)
            h = DeviceCSR(cp, weight)._normalize(inv, inv)
            return h._shift(diagonal, scale)
    except cp.cuda.memory.OutOfMemoryError:
        return None


@lru_cache(None)
def _drift():
    import cupy as cp

    source = files(__package__).joinpath("_positive.cu").read_text(encoding="utf-8")
    return cp.RawKernel(source, "drift", options=("--std=c++17", "--fmad=false"))


def walk_product(cp, weight, degree):
    """Return both physical products in exact row order, or request the host."""
    from ._cosine import _workspace
    from .device import DeviceCSR

    if (weight.dtype != np.float64 or np.any(degree <= 0) or
            max(*weight.shape, weight.nnz) >= 1 << 31):
        return None
    try:
        with _workspace(cp):
            p = DeviceCSR(cp, weight)._normalize(1. / degree)
    except cp.cuda.memory.OutOfMemoryError:
        return None

    def apply(field):
        n = len(field)
        try:
            with _workspace(cp):
                out = cp.empty((2, n), cp.float64)
                _drift()(((n+127)//128,), (128,), (
                    p.ptr, p.col, p.data, upload(cp, field), out, np.int32(n)))
                return out.get()
        except cp.cuda.memory.OutOfMemoryError:
            return None

    return apply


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
