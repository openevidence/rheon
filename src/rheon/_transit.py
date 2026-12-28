"""The transition matrix that is kept with a fitted model, in half the space: every edge once, and what recovers its reverse to the last bit."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .device import program, upload


def kernels():
    return program('_transit.cu', fused=True)


class _Paired:
    """A frozen transition matrix. Decode without a GPU or the observations.

    In a sorted row i, higher-numbered neighbors occupy its suffix. For
    each of these edges store P_ij, the name j, the reverse slot in
    row j and the signed distance, in floating-point words, from
    (P_ij / scale_i) * scale_j to P_ji. Both rounded operations are
    verified during encoding. No probability is requantized.
    """
    def __init__(self, ptr, upper, inverse, record, source, bits, shift):
        self.shape = (len(inverse),)*2
        self.storage = ptr, upper, inverse, record, source
        self.bits, self.shift = bits, shift

    def __matmul__(self, x):
        return self.tocsr() @ x

    @property
    def nbytes(self):
        arrays = self.storage
        if not isinstance(arrays, tuple):
            arrays = arrays.indptr, arrays.indices, arrays.data
        return sum(a.nbytes for a in arrays)

    def tocsr(self):
        from .geometry import rows_per_block

        # A caller explicitly asking for the full graph receives the
        # same CSR that an uncompressed fit would have kept. Only then
        # relinquish the compact representation, never retain both.
        storage = self.storage
        if not isinstance(storage, tuple):
            return storage
        ptr, upper, inverse, record, source = storage
        n = len(inverse)
        col = np.empty(int(ptr[-1]), np.int32)
        data = np.empty(len(col), np.float64)
        first = 0
        while first < n:
            goal = int(upper[first]) + rows_per_block(7)
            stop = max(first+1, upper.searchsorted(goal, side='right')-1)
            sl = slice(upper[first], upper[stop])
            i = np.repeat(np.arange(first,stop,dtype=np.int32), np.diff(upper[first:stop+1]))
            key = record[sl]
            j = (key & ((1<<self.bits)-1)).astype(np.int32)
            a = ptr[i+1]-upper[i+1]+np.arange(sl.start,sl.stop,dtype=np.int32)
            b = ptr[j]+((key >> self.bits) & ((1 << (self.shift-self.bits))-1)).astype(np.int32)
            v = source[sl]
            col[a], data[a] = j, v
            r = v/inverse[i]
            r *= inverse[j]
            r.view(np.int64)[:] += key.view(np.int32) >> self.shift
            col[b], data[b] = i, r
            first = stop
        matrix = sparse.csr_matrix((data, col, ptr), shape=self.shape)
        self.storage = matrix
        return matrix


def archive(cp, ptr, col, value, degree):
    """From the chances to step, by rows on the device; None if a reverse edge cannot be recovered."""
    n = len(degree)
    start = ptr.get()
    length = np.diff(start)
    bits = (n-1).bit_length()
    if n < 2 or not len(col) or len(col) % 2 or length.min() < 0:
        return None
    shift = bits + (int(length.max())-1).bit_length()
    if shift >= 32:
        return None
    fail = cp.zeros(1, cp.int32)
    cells = cp.empty(n, cp.int32)
    kernels()('upper', ((n+3)//4,), 128, ptr, col, cells, fail, np.int32(n))
    target = np.zeros(n+1, np.int32)
    np.cumsum(cells.get(), out=target[1:])
    size = int(target[n])
    if fail.get()[0] or size*2 != len(col):
        return None
    inverse = 1./degree
    key, source = cp.empty(size, cp.uint32), cp.empty(size, cp.float64)
    kernels()('record_edges', ((n+3)//4,), 128, ptr, col, value, upload(cp, target, np.int32), upload(cp, inverse), key, source, fail,
              *map(np.int32, (bits, shift, n)))
    return None if fail.get()[0] else _Paired(start, target, inverse, key.get(), source.get(), bits, shift)
