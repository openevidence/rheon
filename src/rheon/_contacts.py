"""Exact two-rank Euclidean search with an optional integer CUDA screen.

The screen returns the smallest k ordered pairs and the distance to a
possibly much more distant rank, not the intervening edges. All distances
are squared. Full work is quadratic; storage is linear in the output and
input sizes plus bounded tile workspaces. See ``_contacts.cu`` for the
exclusion proof and the streaming sort. Where boxes around nearby sites
exclude most pairs, these are looked into instead; see ``_near.py``.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import cdist

from ._near import Tree
from .device import cuda_array, program, upload, workspace
from .geometry import BLOCK_BYTES, blocks
from .tables import counting, norms, numbered, on_device, peaks


# Two warps of reference addresses per tile. Four query warps, each
# carrying 16 rows, form an equally sized slab for each matrix product.
_TILE = 64
_WARPS = _TILE // 16
WIDEST = 1024                   # coordinates


def _ceil(n, size):
    return (n + size - 1) // size


def direct(x, query, k, rank, leave_out):
    """Blocked all-pairs reference, including boundary ties by input index."""
    n, m = len(x), len(query)
    index = np.empty((m, k), np.int32 if n < (1 << 31) else np.int64)
    values = np.empty((m, k), np.float64)
    far = np.empty(m, np.float64)
    for sl in blocks(m, n, item_bytes=24):
        d2 = cdist(query[sl], x, "sqeuclidean")
        if not np.isfinite(d2).all():
            raise ValueError("Nonfinite squared distances are not supported")
        if leave_out:
            np.fill_diagonal(d2[:, sl], np.inf)
        # An unordered partition is enough except at a tie on the
        # boundary. Fill those rows from a stable complete order.
        next_slot = min(k, n - 1)
        order = np.argpartition(d2, (k - 1, next_slot, rank - 1), axis=1)
        near = order[:, :k]
        row = np.arange(len(order))
        far[sl] = d2[row, order[:, rank - 1]]
        if next_slot == k:
            tied = d2[row, order[:, k - 1]] == d2[row, order[:, k]]
            if tied.any():
                near[tied] = np.argsort(d2[tied], axis=1, kind="stable")[:, :k]
        by = np.lexsort((near, np.take_along_axis(d2, near, axis=1)))
        ids = np.take_along_axis(near, by, axis=1)
        index[sl] = ids
        values[sl] = np.take_along_axis(d2, ids, axis=1)
    return index, values, far


def _scale(x, query):
    """A common shift and scale, used only for integer exclusion.

    At most 1024 coordinates, each in units of the data radius. With
    norm at most 127*128, rounding a vector to the nearest integer gives
    norm <= 16256 + sqrt(1024)/2 + roundoff. Its largest pairwise squared
    distance is below 2**30. Thus both signed base-128 digits, their
    products and the exact sum fit the integer types in the kernels.

    Subtraction, scaling and the direct sum cost less than one additional
    unit of length: even 2**15 times gamma_(1024+8) is below 1e-8. The
    exponent check leaves at least 100 bits at either end for squaring
    and summing or for subnormal contributions after rescaling. Outside
    this range use the reference search instead of making exclusions.
    """
    tables = (x,) if query is x else (x, query)
    lo, hi = (extreme([peaks(a, sign)[0] for a in tables], axis=0) for extreme, sign in ((np.min, -1), (np.max, 1)))
    if not np.max(np.maximum(-lo, hi)) < math.ldexp(1., 450):
        return None
    center = 0.5 * lo + 0.5 * hi
    radius2 = max(norms(a, center=center).max() for a in tables)
    if not radius2:
        return (center, 1.) if np.array_equal(lo, hi) else None
    radius = math.sqrt(radius2)
    if abs(math.frexp(radius)[1]) > 450:
        return None
    return center, (127 * 128) / radius


def _shape(d, target):
    # A CUDA block holds up to 1024 lanes. Larger ranks use as many
    # ordered pages of these lanes as necessary, not a shorter rank.
    return _ceil(d, 32), 1 << min(10, max(7, (target - 1).bit_length()))


def kernels(columns, threads, reverse):
    # At most 2**25 packed distance units. Seven mantissa bits and
    # exponents 0 through 18 need 19*128 bins, rounded to a whole block.
    return program("_ranks.cu", "_contacts.cu", REVERSE=int(reverse), COL=columns, NW=_WARPS, TILE=_TILE, THREADS=threads,
                   NBIN=_ceil(19 * 128, threads) * threads)


class _Rows:
    def __init__(self, cp, x, columns, center, factor, run):
        self.size, d = x.shape
        self.groups = _ceil(self.size, _TILE)
        n = self.padded = self.groups * _TILE
        self.raw = upload(cp, x)
        self.codes = cp.empty((2, columns, 8, n), cp.int32)
        self.norm = cp.empty(n, cp.int32)
        self.quantized = cp.empty((d, n), cp.int16)
        run("encode", (_ceil(n, 128),), 128, self.raw, center, self.codes, self.norm, self.quantized,
            np.int32(n), np.int32(self.size), np.int32(d), np.float64(factor))


def _device_search(cp, x, query, k, rank, leave_out, origin, factor, consume, reverse):
    n, d = x.shape
    m = len(query)
    target = max(rank, k)
    columns, threads = _shape(d, target)
    run, center = kernels(columns, threads, reverse is not None), upload(cp, origin)
    ref = _Rows(cp, x, columns, center, factor, run)
    src = ref if query is x else _Rows(cp, query, columns, center, factor, run)
    far = cp.empty(m, cp.float64)
    checks = cp.zeros((m, 4), cp.int32)
    g = ref.groups
    # Counting both end points, each distance has a rounding uncertainty
    # of sqrt(d); reserve one more unit for floating arithmetic. The two
    # rank intervals use TWICE this bound, once for each compared pair.
    error = math.ceil(math.sqrt(d)) + 1
    entries = BLOCK_BYTES // 8  # each record and each candidate occupies eight bytes
    per_tile = g * _TILE * (1 + int(reverse is not None))
    step = max(_TILE, entries // per_tile * _TILE)
    if reverse is not None:
        # Residual distances are nonnegative. A pair inside training
        # ball j must have coded length <= factor * radius[j] + error,
        # by the same norm bound as the forward exclusion. Store in tile
        # order and reject all padding. A squared length of 2**30 already
        # includes every valid pair, even for a very large input radius.
        side = np.minimum(np.ceil(np.sqrt(reverse) * factor) + error, 1 << 15)
        limits = np.full(ref.padded, -1, dtype=np.int32)
        limits[:n] = side * side
        bounds = upload(cp, limits.reshape(_TILE, g).T, np.int32)
    else:
        bounds = ref.norm  # unused
    # A consumer uses the pairs in tile order, before the next slab.
    # No invocation below owns more rows than step or more than one
    # candidate buffer (whose width is at least target).
    slots = m if consume is None else min(src.padded, step, max(1, entries // target))
    index = cp.empty((slots, k), cp.int32)
    distance = cp.empty((slots, k), cp.float64)
    for start in range(0, src.padded, step):
        rows = min(step, src.padded - start)
        records = cp.empty((rows, g, 2), cp.uint32)
        mask = cp.empty((rows, g), cp.uint64) if reverse is not None else records
        # Split the reference tiles across the two grid dimensions
        # with 65,535 addresses each. Preserve linear tile numbering.
        layers = _ceil(g, 65535)
        run("tile_records", (rows // _TILE, _ceil(g, layers), layers), _WARPS * 32, src.codes, ref.codes, src.norm, ref.norm, records, bounds, mask,
            *map(np.int32, (src.padded, ref.padded, start, rows, g)))
        begin = 0
        width = min(n, max(target, entries // rows))
        while begin < rows:
            count = min(rows - begin, max(1, entries // width))
            pairs = cp.empty((count, width, 2), cp.int32)
            sizes = cp.empty(count, cp.int32)
            offset = start + begin
            run("candidates", (count,), threads, src.quantized, ref.quantized, records[begin:begin+count], pairs, sizes,
                *map(np.int32, (src.padded, m, ref.padded, n, offset, g, d, target, error, width, leave_out)))
            needed = int(sizes.get().max())
            if needed > width:
                # Repeat the same rows with a larger stride and fewer
                # simultaneous rows. A complete row always fits.
                del pairs, sizes
                if needed > n:
                    raise ArithmeticError("Invalid candidate count")
                width = min(n, 1 << (needed - 1).bit_length())
                continue
            run("select_pairs", (count,), threads, src.raw, ref.raw, pairs, sizes, index, distance, far, checks,
                *map(np.int32, (m, offset, src.groups, d, k, target, error, width, consume is not None)))
            if consume is not None:
                active = mask[begin:begin+count] if reverse is not None else None
                consume(ref.raw, src.raw, index[:count], distance[:count], offset, src.groups, active)
                del active
            begin += count
            del pairs, sizes
        del mask, records
    seen, kept, pos, merged = checks.get().T
    valid = ((seen >= target) & (kept >= k) & (pos >= k) & (pos <= target)
             & (pos <= kept) & (merged * threads >= kept))
    if not valid.all():
        raise ArithmeticError("Incomplete rank search")
    if consume is not None:
        return far
    values = distance.get()
    radius = far.get() if rank > k else values[:, rank-1].copy()
    return index.get(), values, radius


def accelerated(x, query, k, rank, leave_out, *, consume=None, reverse=None, outer=None):
    """Return the ranks (or True if streamed), or None outside the hardware domain.

    A consumer reads the selected pairs before the slab is reused. To
    screen reverse neighbors as well, supply the squared radii of the
    reference balls (including their arithmetic uncertainty). If a
    device allocation fails, discard partial writes and use the reference.
    A consumer may supply `outer` to receive the squared radii when rank
    is at least k.
    """
    n, d = x.shape
    m = len(query)
    if query.shape != (m, d):
        raise ValueError("Query and reference must have the same number of columns")
    if outer is not None and (consume is None or rank < k or np.shape(outer) != (m,)):
        raise ValueError("Expected a streamed outer radius of rank at least k")
    # Signed addresses index flattened arrays. When streaming, only
    # one output slab is addressed even for a long requested prefix.
    if (not m or not 0 < d <= WIDEST or n <= 2 * _TILE
            or not 0 < min(k, rank) or max(k, rank) > n - int(leave_out)
            or _ceil(max(n, m), _TILE) * _TILE * max(d, 128) >= (1 << 31)
            or (consume is None and m * k >= (1 << 31))):
        return None
    cp = cuda_array("cuda")
    if cp is None:
        return None
    try:
        with workspace(cp):
            return _accelerated(cp, x, query, k, rank, leave_out, consume, reverse, outer)
    except cp.cuda.memory.OutOfMemoryError:
        return None


def _accelerated(cp, x, query, k, rank, leave_out, consume, reverse, outer):
    # The signed 8-bit matrix instruction came with compute capability 8.0. Older devices only look into boxes.
    integers = int(cp.cuda.Device().compute_capability) >= 80
    same = query is x
    x = x if on_device(x) else np.asarray(x, dtype=np.float64)
    query = x if same else query if on_device(query) else np.asarray(query, dtype=np.float64)
    tree = Tree.of(cp, x, k, max(k, rank), always=not integers) if same and leave_out and reverse is None else None
    if tree is not None:
        result = tree.search(k, max(k, rank), consume)
    else:
        scaled = _scale(x, query) if integers else None
        if scaled is None:
            return None
        result = _device_search(cp, x, query, k, rank, leave_out, *scaled, consume, reverse)
    if consume is None:
        return result if rank > k or tree is None else (*result[:2], result[1][:, rank - 1].copy())
    if outer is not None:
        outer[:] = result.get()
    return True


def components(cp, x, k, eligible):
    """Weak components of the exact nominations from eligible sites.

    Only the parent pointers outlive a slab. A site's final root is the
    least vertex in its component, so sorting roots gives the same labels
    as visiting sites in order. Outside the screen's domain return None.
    """
    n, d = x.shape
    if not 0 < k < n or np.shape(eligible) != (n,):
        raise ValueError("Invalid site mask or neighbor count")
    parent = active = None

    def collect(raw, query, index, distances, start, groups, reverse, order=None):
        nonlocal parent, active
        if parent is None:
            parent = counting(n)
            active = upload(cp, eligible, np.uint8)
        length = index.size
        kernels(*_shape(d, k), False)("join", (_ceil(length, 128),), 128, index, active, parent, *map(np.int32, (n, k, start, groups, length)),
                                      np.uint64(0) if order is None else order)

    return _labels(parent.get()) if accelerated(x, x, k, k, True, consume=collect) else None


def _labels(labels):
    """Visit components in order of their least site."""
    while True:
        step = labels[labels]
        if np.array_equal(step, labels):
            break
        labels = step
    return numbered(labels)[1]
