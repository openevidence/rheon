"""Recover terminal arms from an ordered spanning tree in parallel.

Edge i gives its component the name n+i. In each interval of edge
ranks, contract the edges in its first half, then relabel only the
second half. A contracted component takes the name of its last edge.
Each such name is new, and an untouched endpoint cannot occur in the
first half. Thus the two subproblems have disjoint sets of names. One
pass per rank bit, most significant first, makes every edge's endpoints
the two components present immediately before it. No tie is reordered.
"""
from __future__ import annotations

import numpy as np

from .device import cuda_array, program, upload, workspace


def kernels():
    return program('_arms.cu', fused=True)


def _call(name, count, *args):
    kernels()(name, ((count+127)//128,), 128, *args)


def _double(name, x, other):
    """After k passes every path of at most 2**k links has reached its end."""
    count = len(x)
    for _ in range((count-1).bit_length()):
        _call(name, count, x, other, np.int32(count))
        x, other = other, x
    return x, other


def _tree(cp, row, col):
    n = len(row) + 1
    m = 2*n - 1
    a, b = upload(cp, row, np.int32), upload(cp, col, np.int32)
    parent, top = cp.empty(m, cp.int32), cp.empty(m, cp.int32)
    for j in reversed(range((n-2).bit_length())):
        bit = np.int32(1 << j)
        _call('trees', m, parent, top, np.int32(m))
        _call('join_lower', n, a, b, parent, bit, np.int32(n))
        _call('name_lower', n, a, parent, top, bit, np.int32(n))
        _call('lift_upper', n, a, b, parent, top, bit, np.int32(n))
    return a, b


def recover(height, level, row, col, least, device):
    """Exact arm lists or None for the general integer forest traversal. An arm holds at least half of `least` cells."""
    n = len(height)
    # A tree gives 2n-1 nodes, two tour events each. In a disconnected
    # forest the final insertion order also depends on the last join
    # in each tree; leave it to the general traversal.
    if n < 2 or 4*n >= 1 << 31 or len(row) != n-1:
        return None
    cp = cuda_array(device)
    if cp is None:
        return None
    low, high = int(height.min()), int(height.max())
    if high-low >= 1 << 53 or n*max(abs(low), abs(high)) >= 1 << 62:
        return None
    try:
        with workspace(cp):
            return _ordered(cp, height, high, level, row, col, np.int32(least))
    except cp.cuda.memory.OutOfMemoryError:
        return None


def _ordered(cp, height, high, level, row, col, least):
    n = len(height)
    m = 2*n - 1
    sites = np.int32(n)
    a, b = _tree(cp, row, col)
    parent = cp.empty(m, cp.int32)
    path = cp.empty((2*m, 2), cp.int32)
    _call('tour', n, a, b, parent, path, sites)
    path, buf = _double('sum_path', path, cp.empty_like(path))
    begin, size = cp.empty_like(parent), cp.empty_like(parent)
    visit = cp.empty(n, cp.int32)
    lev = upload(cp, level, np.int64)
    group, other = buf[:m], buf[m:]
    _call('parts', m, path, parent, lev, begin, size, visit, group, sites)
    del path
    group, other = _double('flatten', group, other)
    cells = visit.get()
    total = upload(cp, np.r_[0, np.cumsum(height[cells])], np.int64)
    excess = cp.empty(m-1, cp.int64)
    count = cp.zeros(m, cp.int32)
    _call('eligible', m, parent, begin, size, group, total, lev, np.int64(high), excess, count, least, sites)
    marks = cp.zeros(n, cp.int32)
    _call('split_at', n, b, begin, count, marks, sites)
    marks = upload(cp, np.cumsum(marks.get()), np.int32)
    keep = cp.empty(m-1, cp.uint8)
    _call('terminals', m, parent, begin, size, group, count, marks, keep, least, sites)
    found = np.flatnonzero(keep.get())
    del marks, total, keep, count
    if not len(found):
        return []
    order = level[group.get()[parent.get()[found], 0] - n]
    start, length, mass = (a.get()[found] for a in (begin, size, excess))
    del excess
    place = start
    if np.unique(order).size < len(order):
        # A tie needs the original left/right order. Recover the
        # winning child at each join and add its interval translation.
        up, swap = cp.empty_like(parent), cp.empty_like(parent)
        winner = cp.empty_like(parent)
        _call('sizes', m, parent, group, up, winner, sites)
        for _ in range((m-1).bit_length()):
            _call('largest', m, up, swap, winner, sites)
            up, swap = swap, up
        _call('shifts', n, a, b, size, winner, group, sites)
        delta, _ = _double('sum_path', group, other)
        place = start + delta.get()[found, 1]
    out = []
    for j in np.lexsort((place, order)):
        part = cells[start[j]:start[j]+length[j]].astype(np.int64)
        part.sort()
        out.append((part, int(mass[j]) / (2*n)))
    return out
