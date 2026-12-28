"""The cores of the host, and the arrays and programs of the device."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from functools import lru_cache
from importlib.resources import files
import os
import threading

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
    """CuPy, or what stands in for it if only Torch is installed; None without a GPU. For the CPU nothing of either is imported."""
    return _runtime() if device == "cuda" else None


@lru_cache(None)
def _runtime():
    try:
        import cupy as cp

        # A CUDA wheel may be installed on a machine without the driver.
        if cp.is_available() and not cp.cuda.runtime.is_hip:
            return cp
    except (ImportError, OSError, RuntimeError):
        pass
    try:
        from . import _torch
    except (ImportError, OSError, RuntimeError):
        return None
    return _torch if _torch.is_available() else None


def upload(cp, a, dtype=np.float64):
    """A contiguous device copy without pinning a second host matrix.

    The source may be temporary. Preserve it until the caller's current
    stream, not an implicit default stream, has finished the transfer.
    """
    if isinstance(a, cp.ndarray):
        return a if a.dtype == dtype and a.flags.c_contiguous else cp.ascontiguousarray(a, dtype=dtype)
    source = np.ascontiguousarray(a, dtype=dtype)
    target = cp.empty(source.shape, dtype=source.dtype)
    if source.size:
        stream = cp.cuda.get_current_stream()
        target.set(source, stream=stream)
        stream.synchronize()
    return target


_POOLS, _GATE = {}, threading.Lock()          # of all workspaces, and whether each is still open


def release_unused():
    """Give back what lies unused in all workspaces. A closed one is kept as long as an array of it is."""
    with _GATE:
        for pool, is_open in list(_POOLS.items()):
            pool.free_all_blocks()
            if not is_open and not pool.used_bytes():
                del _POOLS[pool]


@contextmanager
def workspace(cp):
    """What is allocated in here has a pool of its own. What lies unused there is given back at the end, and before another one begins."""
    release_unused()
    pool = cp.cuda.MemoryPool()
    _POOLS[pool] = True
    try:
        with cp.cuda.using_allocator(pool.malloc):
            yield pool
    finally:
        pool.free_all_blocks()
        _POOLS[pool] = False


class Program:
    """The kernels of one file, or of some in a row, compiled for a device. `program(name, grid, threads, *arguments)` starts one."""

    def __init__(self, cp, sources, fused, constants):
        source = "".join(files(__package__).joinpath(name).read_text(encoding="utf-8") for name in sources)
        header = "".join(f"#define {name} {value}\n" for name, value in constants)
        self.module = cp.RawModule(code=header + source, options=("--std=c++17",) if fused else ("--std=c++17", "--fmad=false"))
        self.module.compile()
        self.kernels = {}

    def __call__(self, name, grid, threads, *args):
        if name not in self.kernels:
            self.kernels[name] = self.module.get_function(name)
        self.kernels[name](grid, (threads,), args)


_PROGRAMS, _ENTRY = {}, threading.Lock()


def program(*sources, fused=False, **constants):
    """The kernels of these files with constants set before them. Whoever asks first compiles them, and all others wait. Only a `fused` program may leave out
    the rounding between a product and a sum."""
    cp = cuda_array("cuda")
    key = cp.cuda.Device().id, sources, fused, *constants.items()
    with _ENTRY:
        first = key not in _PROGRAMS
        if first:
            _PROGRAMS[key] = Future()
        found = _PROGRAMS[key]
    if first:
        try:
            found.set_result(Program(cp, sources, fused, constants.items()))
        except BaseException as error:
            with _ENTRY:
                del _PROGRAMS[key]
            found.set_exception(error)
    return found.result()


class action:
    """`action(matrix) @ x` equals `matrix @ x`: every entry is a sum over one row, and the rows are shared among the cores."""

    def __init__(self, matrix):
        self.matrix = matrix = matrix.tocsr()
        self.shape, self.parts, threads = matrix.shape, None, cores()
        # Below a megabyte a product takes less time than handing it to other threads.
        if threads > 1 and matrix.data.nbytes + matrix.indices.nbytes > 1 << 20:
            cut = np.searchsorted(matrix.indptr, np.linspace(0, matrix.nnz, threads + 1))
            cut[0], cut[-1] = 0, matrix.shape[0]
            self.parts = [_rows(matrix, a, b) for a, b in zip(cut[:-1], cut[1:]) if b > a]

    def __matmul__(self, x):
        if self.parts is None:
            return self.matrix @ x
        x = np.ascontiguousarray(x)
        return np.concatenate(share(lambda part: part @ x, self.parts))


def _rows(matrix, a, b):
    """Rows a to b of a matrix, sharing its memory."""
    start, end = matrix.indptr[a], matrix.indptr[b]
    return sparse.csr_matrix((matrix.data[start:end], matrix.indices[start:end], matrix.indptr[a:b + 1] - start), shape=(b - a, matrix.shape[1]), copy=False)
