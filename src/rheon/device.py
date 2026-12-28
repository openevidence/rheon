"""Products of a sparse matrix with a block of vectors, on all cores or on the device."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from functools import lru_cache
from importlib.resources import files
import os
import threading
import warnings

import numpy as np
from scipy import sparse


CACHE_BYTES = 1 << 20       # of temporary arrays that one core works on


def cores() -> int:
    """Threads to use: as many as OMP_NUM_THREADS says, otherwise as many as this process may run on."""
    from joblib import cpu_count

    wanted = os.environ.get("OMP_NUM_THREADS", "").split(",")[0]
    return max(1, int(wanted)) if wanted.isdigit() else cpu_count()


@lru_cache(None)
def _libraries():
    from threadpoolctl import ThreadpoolController

    return ThreadpoolController()


@contextmanager
def one_thread_per_product():
    """BLAS works on the calling thread alone, and the blocks of our own loops share the cores. The threads of BLAS wait for their next call by running idle and
    hold up all others: with them small data takes two to three times as long, and large data no less."""
    with _libraries().limit(limits=1, user_api="blas"):
        yield


@lru_cache(None)
def _crew(workers):
    return ThreadPoolExecutor(workers, thread_name_prefix=__name__)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_crew.cache_clear)       # A forked process has none of these threads.


def share(work, parts, most=None):
    """`[work(p) for p in parts]`, the parts shared among the cores, or among so many at `most`. This thread takes one after another as well, all of them if the
    others are busy. So it never waits for work that has not begun, and a part can share its own work again."""
    parts = list(parts)
    helpers = min(cores(), len(parts), len(parts) if most is None else most) - 1
    if helpers < 1:
        return [work(p) for p in parts]
    done, left, lock, policy = [None] * len(parts), iter(range(len(parts))), threading.Lock(), np.geterr()

    def go():
        with np.errstate(**policy):
            while True:
                with lock:
                    i = next(left, None)
                if i is None:
                    return
                done[i] = work(parts[i])
    others = [_crew(cores() - 1).submit(go) for _ in range(helpers)]
    try:
        go()
    finally:
        others = [f for f in others if not f.cancel()]
        wait(others)
    for f in others:
        f.result()
    return done


def pieces(n, width, size=CACHE_BYTES):
    """Rows of a table in pieces that fit into the cache of a core."""
    step = max(1, size // (8 * width))
    return [slice(a, min(n, a + step)) for a in range(0, n, step)]


def _tall(a, b):
    """The rows of two tables that are read once, in pieces that take longer than handing them to another core."""
    return pieces(len(a), a.shape[1] + b.shape[-1], 4 * CACHE_BYTES)


def inner(a, b):
    """`a.T @ b` for tables of many rows. How they are added up does not depend on the number of cores."""
    parts = share(lambda sl: a[sl].T @ b[sl], _tall(a, b))
    return sum(parts[1:], start=parts[0])


def turned(a, c):
    """`a @ c` for a table of many rows."""
    return np.concatenate(share(lambda sl: a[sl] @ c, _tall(a, c)))


def less(x, a, c):
    """Take `a @ c` away from x, a table of many rows."""
    def part(sl):
        x[sl] -= a[sl] @ c
    share(part, _tall(a, x))


def cuda_array(device):
    """The array runtime, if installed on a CUDA host. No GPU imports on the CPU path."""
    if device != "cuda":
        return None
    try:
        import cupy as cp
    except ImportError:
        return None
    try:
        return cp if not cp.cuda.runtime.is_hip and cp.is_available() else None
    except cp.cuda.runtime.CUDARuntimeError:
        # A CUDA wheel may be installed on a machine without the driver.
        return None


def upload(cp, a, dtype=np.float64):
    """A contiguous device copy without pinning a second host matrix.

    The source may be temporary. Preserve it until the caller's current
    stream, not an implicit default stream, has finished the transfer.
    """
    if isinstance(a, cp.ndarray):
        return cp.ascontiguousarray(a, dtype=dtype)
    source = np.ascontiguousarray(a, dtype=dtype)
    target = cp.empty(source.shape, dtype=source.dtype)
    if source.size:
        stream = cp.cuda.get_current_stream()
        target.set(source, stream=stream)
        stream.synchronize()
    return target


@lru_cache(None)
def _product_module(large, borrowed=0):
    import cupy as cp

    index = "long long" if large else "int"
    header = f"using Index = {index}; constexpr int Borrowed = {borrowed};\n"
    source = files(__package__).joinpath("_product.cu").read_text(encoding="utf-8")
    # Compile the six power-of-two subdivisions of a warp together.
    # Each still has its own, statically unrolled reduction tree.
    names = tuple(f"{name}<{1 << i}>" for name in ("product", "advance", "series")
                  for i in range(6))
    return cp.RawModule(code=header + source, options=("--std=c++17",), name_expressions=names)


class _Rows:
    """Slab products in original coordinates, regardless of sparse row placement."""

    site = np.uint64(0)
    base = np.uint64(0)
    borrowed = 0

    @property
    def csr_bytes(self):
        """Logical CSR payload. A storage code must not change the Krylov space."""
        return self.data.nbytes + len(self.col) * self.ptr.itemsize

    def multiply(self, x, out, *, columns=None):
        n, m = self.shape
        if x.ndim != 2 or x.shape[0] != m or out.shape != (n, x.shape[1]):
            raise ValueError("Incompatible sparse product dimensions")
        k = x.shape[1]
        if not k or not n:
            return out
        if (x.dtype != np.float64 or out.dtype != np.float64 or
                (k > 1 and (x.strides[1] != 8 or out.strides[1] != 8))):
            raise ValueError("Expected rows of contiguous doubles")
        # Tile ownership matches the warp. Grid y has 65,535 slots.
        # If the input was split into panels, keep the same reduction
        # tree as a product with all of its original columns.
        columns = k if columns is None else int(columns)
        if columns < k:
            raise ValueError("Panel wider than the original matrix")
        tile = min(32, 1 << (columns - 1).bit_length())
        span = 65535 * tile
        fn = _product_module(self.large, self.borrowed).get_function(f"product<{tile}>")
        for j in range(0, k, span):
            width = min(span, k - j)
            fn(((n + 3) // 4, (width + tile - 1) // tile), (128,), (
                self.ptr, self.col, self.data, x[:, j:], out[:, j:],
                np.int64(n), np.int32(width), np.int64(x.strides[0] // 8), np.int64(out.strides[0] // 8),
                self.site, self.base,
            ))
        return out

    def __matmul__(self, x):
        cp = self.cp
        a = upload(cp, x)
        v = a.reshape(-1, 1) if a.ndim == 1 else a
        out = cp.empty((self.shape[0], v.shape[1]), dtype=cp.float64)
        self.multiply(v, out)
        return out[:, 0] if a.ndim == 1 else out


class DeviceCSR(_Rows):
    """A read-only CSR and its sparse matrix product on the array device."""

    def __init__(self, cp, matrix):
        self.cp, self.shape = cp, matrix.shape
        self.large = max(*matrix.shape, matrix.nnz) >= 1 << 31
        dtype = cp.int64 if self.large else cp.int32
        self.ptr = upload(cp, matrix.indptr, dtype)
        self.col = upload(cp, matrix.indices, dtype)
        self.data = upload(cp, matrix.data)

    def _normalize(self, left, right=None):
        """Scale a private matrix copy, in the original column-then-row order."""
        cp, (n, m) = self.cp, self.shape
        if left.shape != (n,) or (right is not None and right.shape != (m,)):
            raise ValueError("Incompatible scales")
        if n:
            fn = _product_module(self.large).get_function("normalize")
            a = upload(cp, left)
            b = np.uint64(0) if right is None else (a if left is right else upload(cp, right))
            fn(((n+3)//4,), (128,), (self.ptr, self.col, self.data, a, b, np.int64(n)))
        return self

    def _shift(self, diag, scale):
        """Produce diag - scale * self from a canonical off-diagonal CSR."""
        cp, (n, m) = self.cp, self.shape
        if m != n or diag.shape != (n,):
            raise ValueError("Incompatible shift")
        length = len(self.col)+n
        if not n or (not self.large and length >= 1 << 31):
            return None
        out = DeviceCSR.__new__(DeviceCSR)
        out.cp, out.shape, out.large = cp, self.shape, self.large
        out.ptr = cp.empty_like(self.ptr)
        out.col = cp.empty(length, self.col.dtype)
        out.data = cp.empty(length, self.data.dtype)
        flag = cp.zeros(1, cp.int32)
        fn = _product_module(self.large).get_function("shift_rows")
        fn(((n+3)//4,), (128,), (self.ptr, self.col, self.data, upload(cp, diag), np.float64(scale),
                               out.ptr, out.col, out.data, flag, np.int64(n)))
        return None if flag.get()[0] else out

    def host(self):
        return sparse.csr_matrix((self.data.get(), self.col.get(), self.ptr.get()), shape=self.shape)

    def residual(self, vectors, values, gamma):
        """Absolute row residual, with the dot-product rounding allowance."""
        cp = self.cp
        n, k = vectors.shape
        if self.shape != (n, n) or values.shape != (k,) or gamma.shape != (n,):
            raise ValueError("Inconsistent residual dimensions")
        x = upload(cp, vectors)
        out = cp.empty_like(x)
        if n and k:
            fn = _product_module(self.large).get_function("residual")
            fn(((n*k+127)//128,), (128,), (
                self.ptr, self.col, self.data, x, upload(cp, values), upload(cp, gamma),
                out, np.int64(n), np.int32(k)))
        return out, x

    def chebyshev(self, x, weights, *, work=None, out=None):
        """Apply a Chebyshev series of this matrix to a panel.

        The caller supplies all coefficients in increasing order, including
        the constant. Use two alternating buffers and the answer itself;
        none of the intermediate products leave the device.
        """
        cp = self.cp
        c = np.asarray(weights, dtype=np.float64)
        if c.ndim != 1 or not len(c):
            raise ValueError("Expected a nonempty vector of coefficients")
        if x.ndim != 2 or self.shape != (len(x), len(x)):
            raise ValueError("Expected a square matrix and a compatible panel")
        n, k = x.shape
        work = cp.empty((2, n, k), dtype=cp.float64) if work is None else work
        out = cp.empty((n, k), dtype=cp.float64) if out is None else out
        for a, shape in ((work, (2, n, k)), (out, (n, k))):
            if (not isinstance(a, cp.ndarray) or a.shape != shape or
                    a.dtype != cp.float64 or not a.flags.c_contiguous):
                raise ValueError("Expected contiguous device scratch panels of doubles")
        if not n or not k:
            return out
        if cp.may_share_memory(work, out) or (
            isinstance(x, cp.ndarray) and any(cp.may_share_memory(x, a) for a in (work, out))
        ):
            raise ValueError("Input and scratch panels must be disjoint")
        term, older = work
        _fill(cp, term, x)
        if len(c) == 1:
            cp.multiply(term, c[0], out=out)
            return out
        tile = min(32, 1 << (k - 1).bit_length())
        span = 65535 * tile
        fn = _product_module(self.large).get_function(f"series<{tile}>")
        for i in range(1, len(c)):
            for j in range(0, k, span):
                width = min(span, k - j)
                fn(((n + 3) // 4, (width + tile - 1) // tile), (128,), (
                    self.ptr, self.col, self.data, term[:, j:], older[:, j:], out[:, j:],
                    np.int64(n), np.int32(width), np.int64(k), np.int32(i == 1), c[0], c[i],
                ))
            term, older = older, term
        return out


def _fill(cp, target, x):
    """Copy a panel into existing storage, with bounded host staging."""
    from .geometry import blocks

    if isinstance(x, cp.ndarray):
        target[...] = x
    else:
        stream = cp.cuda.get_current_stream()
        for sl in blocks(*x.shape):
            panel = np.ascontiguousarray(x[sl], dtype=np.float64)
            target[sl].set(panel, stream=stream)
            stream.synchronize()
            del panel


class ColumnPowers:
    """Column products against successive powers of a symmetric matrix.

    Remove the stationary part once. Consecutive vectors give moments
    of odd order, squared lengths the even ones. Keep both vectors on
    the device and bring back just the requested rows of moments.
    """

    def __init__(self, matrix, stationary, x, *, scratch=None):
        n, width = x.shape
        if matrix.shape != (n, n) or stationary.shape != (n,):
            raise ValueError("Incompatible walk dimensions")
        self.matrix = matrix
        cp = matrix.cp
        self.history = np.zeros((1, width))
        if not n or not width:
            return
        self.pool = cp.cuda.MemoryPool()
        self.shared = scratch is not None
        with cp.cuda.using_allocator(self.pool.malloc):
            if self.shared:
                # The caller owns two nonoverlapping panels. Only the
                # first stores state between calls; different blocks
                # can share the second for one product at a time.
                if (any(not isinstance(a, cp.ndarray) or a.dtype != cp.float64 or
                        not a.flags.c_contiguous or a.shape != (n, width) for a in (x, scratch)) or
                        cp.may_share_memory(x, scratch)):
                    raise ValueError("Expected disjoint contiguous device panels")
                self.current = x
            else:
                self.current = cp.empty((n, width), dtype=cp.float64)
                _fill(cp, self.current, x)
            # Four warps in one block; a grid has at most 65,535 y slots.
            self.shape = np.int64(n), np.int64(width)
            self.grid = (n + 127) // 128, min(65535, (width + 127) // 128)
            self.partial = cp.empty((self.grid[0], 2, width), dtype=cp.float64)
            module = _product_module(matrix.large)
            self.reduce = module.get_function("columns")
            stationary = upload(cp, stationary)
            dot = self._pair(stationary, self.current, broadcast=True)[0]
            count = min(2**31 - 1, (n * width + 127) // 128)
            module.get_function("subtract_projection")(
                (count,), (128,), (self.current, stationary, dot, *self.shape))
            self.history[0] = self._pair(self.current, self.current)[0].get()
            self.following = scratch if self.shared else cp.empty_like(self.current)
            del dot, stationary
        # The private pool outlives each input panel. Return temporary
        # storage before a smaller reduction can split the free block.
        self.pool.free_all_blocks()

    def _pair(self, x, y, broadcast=False):
        self.reduce(self.grid, (128,), (x, y, self.partial, *self.shape, np.int32(broadcast)))
        return self.partial.sum(axis=0)

    def go(self, steps):
        length = 2 * steps + 1
        first, width = self.history.shape
        if length > first:
            if not width or not self.matrix.shape[0]:
                self.history = np.zeros((length, width))
            else:
                cp = self.matrix.cp
                with cp.cuda.using_allocator(self.pool.malloc):
                    out = cp.empty((length - first, width), dtype=cp.float64)
                    for j in range(0, length - first, 2):
                        self.matrix.multiply(self.current, self.following)
                        out[j:j+2] = self._pair(self.current, self.following)
                        if self.shared:
                            self.current[:] = self.following
                        else:
                            self.following, self.current = self.current, self.following
                    self.history = np.vstack((self.history, out.get()))
        return self.history.copy()


def to_cuda_csr(matrix):
    """Upload a SciPy CSR matrix as a CUDA float64 sparse CSR tensor using int32 indices when safe."""
    mat = matrix.tocsr()
    cp = cuda_array("cuda")
    if cp is not None:
        return DeviceCSR(cp, mat)
    import torch

    itype = torch.int32 if (mat.nnz < (1 << 31) - 1 and max(mat.shape) < (1 << 31) - 1) else torch.int64
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")
        return torch.sparse_csr_tensor(
            torch.as_tensor(mat.indptr, dtype=itype, device="cuda"),
            torch.as_tensor(mat.indices, dtype=itype, device="cuda"),
            torch.as_tensor(mat.data, dtype=torch.float64, device="cuda"),
            size=mat.shape,
            dtype=torch.float64,
            device="cuda",
        )


class Connected(DeviceCSR):
    """Symmetric transfer of a connected graph, with its row boundaries on the host."""

    def __init__(self, cp, weight, degree):
        super().__init__(cp, weight)
        inv = 1.0 / np.sqrt(degree)
        self._normalize(inv, inv)
        self.indptr, self.indices = weight.indptr, weight.indices
        self.dtype = self.data.dtype
        self.has_canonical_format = weight.has_canonical_format

    def toarray(self, **kwargs):
        return self.host().toarray(**kwargs)


def device_product(stored):
    """Storage crossover for sending a sparse product to the array device."""
    return stored > (8 << 20)


class action:
    """`action(matrix, device) @ x` equals `matrix @ x`: every entry is a sum over one row."""

    def __init__(self, matrix, device):
        if isinstance(matrix, DeviceCSR):
            if device == "cuda":
                self.csr = self.matrix = matrix
                self.shape, self.parts, self.torch = matrix.shape, None, None
                return
            matrix = matrix.host()
        self.matrix = matrix = matrix.tocsr()
        self.shape, self.parts, self.torch, self.csr = matrix.shape, None, None, None
        stored = matrix.data.nbytes + matrix.indices.nbytes
        threads = cores()
        if device == "cuda" and device_product(stored):
            self.csr = to_cuda_csr(matrix)
            if not isinstance(self.csr, DeviceCSR):
                import torch

                self.torch = torch
        # Below a megabyte a product takes less time than handing it to other threads.
        elif threads > 1 and stored > (1 << 20):
            cut = np.searchsorted(matrix.indptr, np.linspace(0, matrix.nnz, threads + 1))
            cut[0], cut[-1] = 0, matrix.shape[0]
            self.parts = [_rows(matrix, a, b) for a, b in zip(cut[:-1], cut[1:]) if b > a]

    def __matmul__(self, x):
        if isinstance(self.csr, DeviceCSR):
            return (self.csr @ x).get()
        if self.csr is not None:
            torch = self.torch
            with torch.no_grad():
                arr = np.ascontiguousarray(x, dtype=np.float64)
                is_1d = arr.ndim == 1
                v = torch.as_tensor(arr[:, None] if is_1d else arr, dtype=torch.float64, device="cuda")
                y = torch.sparse.mm(self.csr, v).cpu().numpy()
                return y[:, 0] if is_1d else y
        if self.parts is None:
            return self.matrix @ x
        x = np.ascontiguousarray(x)
        return np.concatenate(share(lambda part: part @ x, self.parts))


def _rows(matrix, a, b):
    """Rows a to b of a matrix, sharing its memory."""
    start, end = matrix.indptr[a], matrix.indptr[b]
    return sparse.csr_matrix((matrix.data[start:end], matrix.indices[start:end], matrix.indptr[a:b + 1] - start), shape=(b - a, matrix.shape[1]), copy=False)
