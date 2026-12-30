"""Tables with a row for every cell, and the few operations on them that a fit is made of.

A table stays where it is, on the host or on the device, and an operation runs there. What has one number for every cell or for every column is on the host.
"""
from __future__ import annotations

import numpy as np

import math
from .device import CACHE_BYTES, cores, cuda_array, pieces, program, share, upload

PIECE, THREADS = 4096, 128      # rows of a table that are added up at a time on the device, and lanes of a block there
LARGE = 8 << 20                 # bytes: a smaller table takes no less time on the device


def on_device(x):
    return hasattr(x, "__cuda_array_interface__")


def host(x):
    return x.get() if on_device(x) else x


def kernels():
    return program("_tables.cu", PIECE=PIECE)


def _dense(*args):
    """A kernel that is not told how far the rows of a table are from each other takes them as one after another."""
    if not all(a.flags.c_contiguous for a in args if on_device(a)):
        raise ValueError("The rows of a table lie apart")


def _run(name, count, *args):
    if not name.startswith("paste"):
        _dense(*args)
    if count:
        kernels()(name, ((count + THREADS - 1) // THREADS,), THREADS, *args)


def _over(name, x, *args, out):
    """Run a kernel for all pieces of rows and all columns; one table of results on the host for every type in `out`."""
    cp, (n, d) = cuda_array("cuda"), x.shape
    assert x.dtype == np.float64 or name.endswith("_4")
    pieces = (n + PIECE - 1) // PIECE
    found = [cp.empty((pieces, d), t) for t in out]
    before, after = args if len(args) == 2 else (args[0], ())
    _dense(x, *before)
    if pieces:
        kernels()(name, (pieces, (d + THREADS - 1) // THREADS), THREADS, x, *before, *found, np.int64(n), np.int32(d), *after)
    return [f.get() for f in found]


def _there(v, dtype=np.float64):
    """A small array where a kernel reads it, or nothing."""
    return np.uint64(0) if v is None else upload(cuda_array("cuda"), v, dtype)


def counting(n):
    """The numbers from 0 to n - 1 on the device."""
    out = cuda_array("cuda").empty(n, np.int32)
    _run("count_up", n, out, np.int64(n))
    return out


def filled(shape, value, dtype=np.float64):
    """A table on the device that holds one number everywhere."""
    out = cuda_array("cuda").empty(shape, dtype)
    _run(f"fill_{out.itemsize}", out.size, out, np.asarray(value, dtype=dtype).view(f"u{out.itemsize}")[()], np.int64(out.size))
    return out


def even(x, value):
    """A table of the size and type of x, where that is, that holds one number everywhere."""
    return filled(x.shape, value, x.dtype) if on_device(x) else np.full_like(x, value)


def picked(x, index):
    """The entries of a list on the device at these places."""
    index = _there(index, np.int32)
    out = cuda_array("cuda").empty(len(index), x.dtype)
    _run(f"pick_{x.itemsize}", len(index), x, index, out, np.int64(len(index)))
    return out


def put(x, index, values):
    """Set the entries of a list on the device at these places."""
    _run(f"put_{x.itemsize}", len(index), _there(values, x.dtype), _there(index, np.int32), x, np.int64(len(index)))


def paste(x, out):
    """Copy a table into another one of the same size, or a part of one. Their rows may lie apart."""
    if not on_device(x):
        out[:] = x
        return out
    pitch, other = (np.int64(a.strides[0] // a.itemsize) for a in (x, out))
    _run(f"paste_{x.itemsize}", x.size, x, pitch, out, other, np.int64(len(x)), np.int32(x.shape[1]))
    return out


def scaled(x, by=1.0, *, columns=None, rows=None, less=None, own=False):
    """x[:, columns] * by * rows[:, None] - less, in the place of x if that is not needed any more (`own`)."""
    if not on_device(x):
        z = np.multiply(x if columns is None else x[:, columns], by, out=x if own else None)
        if rows is not None:
            z *= rows[:, None]
        if less is not None:
            z -= less
        return z
    (n, d), m = x.shape, x.shape[1] if columns is None else len(columns)
    by = np.broadcast_to(by, m)
    out = x if own else cuda_array("cuda").empty((n, m), np.float64)
    _run("scaled", n * m, x, out, _there(columns, np.int32), *map(_there, (by, rows, less)), np.int64(n), np.int32(d), np.int32(m))
    return out


def _products(x, a, square):
    a = np.asarray(a, dtype=float)
    (n, d), m = x.shape, 1 if a.ndim == 1 else a.shape[1]
    out = cuda_array("cuda").empty((n, m), np.float64)
    _run("products", n * m, x, _there(a.reshape(d, m)), out, np.int64(n), np.int32(d), np.int32(m), np.int32(square))
    return out.get()[:, 0] if a.ndim == 1 else out


def products(x, a):
    """x @ a. Rows that are the same have the same result."""
    if on_device(x):
        return _products(x, a, False)
    if len(x) * x.shape[1] * 8 > CACHE_BYTES:
        most = max(1, math.isqrt((len(x) * x.shape[1] * 8) // (256 * 1024)))
        return np.concatenate(share(lambda sl: x[sl] @ a, pieces(*x.shape), most=most))
    return x @ a


def squares(x, a):
    """(x * x) @ a."""
    return _products(x, a, True) if on_device(x) else (x * x) @ a


def norms(x, by=None, *, center=None):
    """The sum of squares of every row, or its squared distance from a center, every square times `by`."""
    if not on_device(x):
        if not len(x):
            return np.empty(0)
        if x.nbytes <= CACHE_BYTES:
            z = x if center is None else x - center
            return np.einsum("ij,ij->i", z, z if by is None else z * by)
        most = max(1, math.isqrt(x.nbytes // (256 * 1024)))
        def part(sl):
            z = x[sl] if center is None else x[sl] - center
            return np.einsum("ij,ij->i", z, z if by is None else z * by)
        return np.concatenate(share(part, pieces(*x.shape), most=most))
    out = cuda_array("cuda").empty(len(x), np.float64)
    _run("norms", len(x), x, _there(by), _there(center), out, np.int64(len(x)), np.int32(x.shape[1]))
    return out.get()


def beside(x, axis, center=None):
    """How far along an axis through this center every row is, and its squared distance from it."""
    if on_device(x):
        out = cuda_array("cuda").empty((2, len(x)), np.float64)
        _run("beside", len(x), x, _there(axis), _there(center), out, np.int64(len(x)), np.int32(x.shape[1]))
        return out.get()

    if not len(x):
        return np.empty((2, 0))
    if x.nbytes <= CACHE_BYTES:
        z = x if center is None else x - center
        along = z @ axis
        return np.stack((along, np.einsum("ij,ij->i", z, z) - along**2))
    most = max(1, math.isqrt(x.nbytes // (256 * 1024)))
    def part(sl):
        z = x[sl] if center is None else x[sl] - center
        along = z @ axis
        return along, np.einsum("ij,ij->i", z, z) - along**2
    return np.concatenate(share(part, pieces(*x.shape), most=most), axis=1)


def whole(x, unit, part=None):
    """Sum over all rows, or those marked in `part`, of the whole numbers next to x * unit: the same in every order and on every device."""
    if on_device(x):
        return _over("whole", x, (_there(part, np.uint8),), (np.float64(unit),), out=(np.int64,))[0].sum(axis=0)

    def total(sl):
        return np.rint((x[sl] if part is None else x[sl][part[sl]]) * unit).astype(np.int64).sum(axis=0)
    return np.sum(share(total, pieces(*x.shape)), axis=0)


def sums(x, y=None, *, weight=None):
    """Sum over all rows of every column of x, times that of y, times a weight for every row."""
    if on_device(x):
        return _over(f"sums_{x.itemsize}", x, (np.uint64(0) if y is None else y, _there(weight)), out=(np.float64,))[0].sum(axis=0)
    if weight is not None:
        return weight @ x if y is None else np.einsum("i,ij,ij->j", weight, x, y)
    return x.sum(axis=0, dtype=np.float64) if y is None else np.einsum("ij,ij->j", x, y, dtype=np.float64)


def cross(a, b):
    """a' b."""
    if on_device(a):
        from . import _walks

        return _walks.cross(cuda_array("cuda"), a, b)
    return a.T @ b


def beyond(x, a, b):
    """x - a b."""
    if on_device(x):
        from ._walks import combine

        return combine(cuda_array("cuda"), a, -b, scaled(x), 1.0)
    return x - a @ b


def peaks(x, sign=0):
    """The largest entry of every column of sign * x, or the one of largest size, and the first row that has it."""
    if on_device(x):
        value, place = _over("peaks", x, (), (np.int32(sign),), out=(np.float64, np.int32))
        by = np.argmax(sign * value if sign else abs(value), axis=0), np.arange(x.shape[1])
        return value[by], place[by]
    parts, columns = pieces(len(x), x.shape[1]), np.arange(x.shape[1])
    place = np.stack(share(lambda sl: np.argmax(sign * x[sl] if sign else abs(x[sl]), axis=0) + sl.start, parts))
    value = x[place, columns]
    by = np.argmax(sign * value if sign else abs(value), axis=0), columns
    return value[by], place[by]


def above(x, level):
    """How many entries of every column are at least as large as its level."""
    return _over("above", x, (_there(level),), out=(np.int32,))[0].sum(axis=0) if on_device(x) else np.count_nonzero(x >= level, axis=0)


def take(x, order):
    """The rows in this order, which may be on the device as well."""
    if not on_device(x):
        return x[order]
    out = cuda_array("cuda").empty((len(order), x.shape[1]), np.float64)
    _run("take", out.size, x, _there(order, np.int32), out, np.int64(len(order)), np.int32(x.shape[1]))
    return out


def columns(x):
    """All cells of one column after those of another, on the device."""
    cp, (n, d) = cuda_array("cuda"), x.shape
    if not on_device(x):
        return upload(cp, x.T)
    out = cp.empty((d, n), np.float64)
    _run("columns", n * d, x, out, np.int64(n), np.int32(d))
    return out


def column(x, j):
    return scaled(x, columns=np.array([j])).get()[:, 0] if on_device(x) else x[:, j]


def argsort(*keys, device="cpu"):
    """The order of cells by the last of these keys; those that have the same in the order of the key before it, and so on. No key is nan."""
    cp = cuda_array(device)
    if cp is None or keys[0].nbytes * THREADS < LARGE:
        return np.lexsort(keys) if len(keys) > 1 else np.argsort(keys[0], kind="stable")
    order = None
    for key in keys:
        step = cp.argsort(upload(cp, key if order is None else key[order], key.dtype)).get()
        order = step if order is None else order[step]
    return order


def inverse(order):
    """Where everything is that this order holds."""
    place = np.empty_like(order)
    place[order] = np.arange(len(order), dtype=order.dtype)
    return place


def numbered(label):
    """What `np.unique` tells of whole numbers from zero on, without a sort: the distinct ones, the place of each among them, and how often each occurs."""
    count = np.bincount(label)
    found = count > 0
    return np.flatnonzero(found), (np.cumsum(found) - 1)[label], count[found]


def levels(x, device="cpu"):
    """The number of every value among the distinct ones, in ascending order."""
    order = argsort(x, device=device)
    place, values = np.empty(len(x), dtype=np.int64), x[order]
    place[order] = np.cumsum(np.r_[False, values[1:] > values[:-1]])
    return place
