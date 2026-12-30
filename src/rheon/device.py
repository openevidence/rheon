"""The cores of the host, and the arrays and programs of the device."""
from __future__ import annotations

from concurrent.futures import Future
from contextlib import contextmanager
import contextvars
from functools import lru_cache
from importlib.resources import files
import atexit
import itertools
import os
import _thread
import threading

import numpy as np
from scipy import sparse
from scipy.sparse import _sparsetools


CACHE_BYTES = 1 << 20       # of temporary arrays that one core works on

_ACTIVE_THREADS: contextvars.ContextVar[int | None] = contextvars.ContextVar("_rheon_n_threads", default=None)
_POOL_CAP: contextvars.ContextVar[int | None] = contextvars.ContextVar("_rheon_pool_cap", default=None)
_HOST_CPUS: int | None = None


def normalize_n_threads(n_threads: int | None) -> int | None:
    """Validate optional n_threads (None = auto, or a positive integer)."""
    if n_threads is None:
        return None
    if isinstance(n_threads, bool) or not isinstance(n_threads, (int, np.integer)):
        raise TypeError(f"n_threads must be a positive integer or None, got {type(n_threads).__name__}")
    val = int(n_threads)
    if val < 1:
        raise ValueError(f"n_threads must be >= 1, got {val}")
    return val


def _host_cpus() -> int:
    global _HOST_CPUS
    if _HOST_CPUS is None:
        try:
            from joblib import cpu_count
            _HOST_CPUS = max(1, int(cpu_count()))
        except Exception:
            _HOST_CPUS = max(1, int(os.cpu_count() or 1))
    return _HOST_CPUS


def cores() -> int:
    """Threads to use: active n_threads scope, else OMP_NUM_THREADS, else host core count."""
    scoped = _ACTIVE_THREADS.get()
    if scoped is not None:
        return scoped
    wanted = os.environ.get("OMP_NUM_THREADS", "")
    if wanted:
        first = wanted.split(",", 1)[0]
        if first.isdigit():
            return max(1, int(first))
    return _host_cpus()


@contextmanager
def thread_scope(n_threads: int | None):
    """Bound worker threads and active pool size to `n_threads` for the duration of the block."""
    limit = normalize_n_threads(n_threads)
    if limit is None:
        yield
        return
    tok = _ACTIVE_THREADS.set(limit)
    tok_cap = _POOL_CAP.set(limit)
    try:
        _trim_workers(limit - 1)
        yield
    finally:
        _POOL_CAP.reset(tok_cap)
        _ACTIVE_THREADS.reset(tok)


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


@contextmanager
def blas_threads(limit: int):
    """Limit BLAS/LAPACK thread pools to `limit` threads for dense matrix kernels."""
    with _libraries().limit(limits=max(1, int(limit)), user_api="blas"):
        yield


class _Worker:
    """Persistent daemon thread driven by a raw C futex lock (zero Event/Condition/Future overhead)."""

    __slots__ = ("_wake", "_stop", "_job", "_ctx_n", "_cap_n", "thread")

    def __init__(self, idx: int):
        self._wake = _thread.allocate_lock()
        self._wake.acquire()
        self._stop = False
        self._job = None
        self._ctx_n = None
        self._cap_n = None
        self.thread = threading.Thread(target=self._loop, name=f"{__name__}-{idx}", daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        wake = self._wake
        worker_err = np.geterr()
        while not self._stop:
            wake.acquire()
            if self._stop:
                return
            fn, arg, err_box, ctx_n, cap_n, policy, on_done = self._job
            self._job = None
            if ctx_n != self._ctx_n:
                _ACTIVE_THREADS.set(ctx_n)
                self._ctx_n = ctx_n
            if cap_n != self._cap_n:
                _POOL_CAP.set(cap_n)
                self._cap_n = cap_n
            if policy != worker_err:
                np.seterr(**policy)
                worker_err = policy
            try:
                fn(arg)
            except BaseException as exc:
                err_box.append(exc)
            finally:
                _return_worker(self)
                on_done()


_POOL_LOCK = _thread.allocate_lock()
_ALL_WORKERS: list[_Worker] = []
_IDLE_WORKERS: list[_Worker] = []
_NEXT_WORKER_ID = 0
_SHUTTING_DOWN = False


def _reset_pool() -> None:
    """Drop stale thread references in a forked child process."""
    global _POOL_LOCK, _ALL_WORKERS, _IDLE_WORKERS, _NEXT_WORKER_ID, _SHUTTING_DOWN
    _POOL_LOCK = _thread.allocate_lock()
    _ALL_WORKERS = []
    _IDLE_WORKERS = []
    _NEXT_WORKER_ID = 0
    _SHUTTING_DOWN = False


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_pool)       # A forked process has none of these threads.


def _shutdown_pool() -> None:
    """Stop and join all persistent worker threads before interpreter finalization."""
    global _SHUTTING_DOWN
    with _POOL_LOCK:
        _SHUTTING_DOWN = True
    _trim_workers(0)


atexit.register(_shutdown_pool)


def _trim_workers(max_helpers: int) -> None:
    """Stop excess idle workers so live helper threads stay bounded by `max_helpers`."""
    to_stop: list[_Worker] = []
    with _POOL_LOCK:
        while len(_ALL_WORKERS) > max_helpers and _IDLE_WORKERS:
            w = _IDLE_WORKERS.pop()
            try:
                _ALL_WORKERS.remove(w)
            except ValueError:
                pass
            to_stop.append(w)
    for w in to_stop:
        w._stop = True
        w._wake.release()
    for w in to_stop:
        w.thread.join(timeout=1.0)


def _acquire_workers(wanted: int, max_helpers: int) -> list[_Worker]:
    global _NEXT_WORKER_ID
    if _SHUTTING_DOWN:
        return []
    taken: list[_Worker] = []
    to_stop: list[_Worker] = []
    with _POOL_LOCK:
        if _SHUTTING_DOWN:
            return []
        idle = _IDLE_WORKERS
        all_w = _ALL_WORKERS
        while len(taken) < wanted and idle:
            taken.append(idle.pop())
        while len(taken) < wanted and len(all_w) < max_helpers:
            w = _Worker(_NEXT_WORKER_ID)
            _NEXT_WORKER_ID += 1
            all_w.append(w)
            taken.append(w)
        while len(all_w) > max_helpers and idle:
            w = idle.pop()
            try:
                all_w.remove(w)
            except ValueError:
                pass
            to_stop.append(w)
    if to_stop:
        for w in to_stop:
            w._stop = True
            w._wake.release()
    return taken


def _return_worker(w: _Worker) -> None:
    with _POOL_LOCK:
        if _SHUTTING_DOWN:
            w._stop = True
            try:
                _ALL_WORKERS.remove(w)
            except ValueError:
                pass
            return
        if not w._stop:
            _IDLE_WORKERS.append(w)


def share_tasks(fn, tasks, most=None):
    """Run `fn(task)` for each item in `tasks` across up to `min(cores(), len(tasks), most)` threads (1 task per thread)."""
    n_tasks = len(tasks)
    if n_tasks == 0:
        return
    if n_tasks == 1:
        fn(tasks[0])
        return
    n_cores = cores()
    helpers = min(n_cores, n_tasks, n_tasks if most is None else most) - 1
    if helpers < 1:
        for t in tasks:
            fn(t)
        return
    pool_cap = _POOL_CAP.get()
    max_helpers = (pool_cap if pool_cap is not None else n_cores) - 1
    workers = _acquire_workers(helpers, max_helpers)
    if not workers:
        for t in tasks:
            fn(t)
        return

    n_w = len(workers)
    policy = np.geterr()
    err_box: list[BaseException] = []
    remaining = [n_w]
    done_lock = _thread.allocate_lock()
    done_lock.acquire()
    fin_lock = _thread.allocate_lock()
    ctx_n = _ACTIVE_THREADS.get()

    def on_done() -> None:
        with fin_lock:
            remaining[0] -= 1
            if remaining[0] == 0:
                done_lock.release()

    total_lanes = n_w + 1
    if n_tasks == total_lanes:
        def run_one(item) -> None:
            if not err_box:
                fn(item)
        for idx, w in enumerate(workers):
            w._job = (run_one, tasks[idx + 1], err_box, ctx_n, pool_cap, policy, on_done)
            w._wake.release()
        main_exc: BaseException | None = None
        try:
            run_one(tasks[0])
        except BaseException as exc:
            main_exc = exc
            err_box.append(exc)
        finally:
            done_lock.acquire()
    else:
        def run_slice(task_group) -> None:
            for item in task_group:
                if err_box:
                    return
                fn(item)
        cuts = [((i * n_tasks) // total_lanes) for i in range(total_lanes + 1)]
        for idx, w in enumerate(workers):
            w._job = (run_slice, tasks[cuts[idx + 1]:cuts[idx + 2]], err_box, ctx_n, pool_cap, policy, on_done)
            w._wake.release()
        main_exc = None
        try:
            run_slice(tasks[cuts[0]:cuts[1]])
        except BaseException as exc:
            main_exc = exc
            err_box.append(exc)
        finally:
            done_lock.acquire()

    if main_exc is not None:
        raise main_exc
    if err_box:
        raise err_box[0]


def share(work, parts, most=None, *, sub_threads: int | None = None):
    """`[work(p) for p in parts]`, the parts shared among the cores, or among so many at `most`. This thread takes one after another as well, all of them if the
    others are busy. So it never waits for work that has not begun, and a part can share its own work again."""
    parts = list(parts)
    n_parts = len(parts)
    if n_parts == 0:
        return []
    if n_parts == 1:
        return [work(parts[0])]
    n_cores = cores()
    helpers = min(n_cores, n_parts, n_parts if most is None else most) - 1
    if helpers < 1:
        return [work(p) for p in parts]
    parent_cap = _POOL_CAP.get()
    pool_cap = parent_cap if parent_cap is not None else (n_cores if sub_threads is not None else None)
    max_helpers = (pool_cap if pool_cap is not None else n_cores) - 1
    workers = _acquire_workers(helpers, max_helpers)
    if not workers:
        return [work(p) for p in parts]

    done = [None] * n_parts
    next_idx = itertools.count().__next__
    policy = np.geterr()
    err_box: list[BaseException] = []
    n_w = len(workers)
    remaining = [n_w]
    done_lock = _thread.allocate_lock()
    done_lock.acquire()
    fin_lock = _thread.allocate_lock()
    parent_ctx = _ACTIVE_THREADS.get()
    child_ctx: int | None = sub_threads if sub_threads is not None else parent_ctx

    def on_done() -> None:
        with fin_lock:
            remaining[0] -= 1
            if remaining[0] == 0:
                done_lock.release()

    def go(_unused) -> None:
        while not err_box:
            i = next_idx()
            if i >= n_parts:
                return
            done[i] = work(parts[i])

    for w in workers:
        w._job = (go, None, err_box, child_ctx, pool_cap, policy, on_done)
        w._wake.release()

    main_exc: BaseException | None = None
    tok = _ACTIVE_THREADS.set(child_ctx) if child_ctx != parent_ctx else None
    tok_cap = _POOL_CAP.set(pool_cap) if pool_cap != parent_cap else None
    try:
        go(None)
    except BaseException as exc:
        main_exc = exc
        err_box.append(exc)
    finally:
        if tok_cap is not None:
            _POOL_CAP.reset(tok_cap)
        if tok is not None:
            _ACTIVE_THREADS.reset(tok)
        done_lock.acquire()

    if main_exc is not None:
        raise main_exc
    if err_box:
        raise err_box[0]
    return done


def csr_matmul_into(mat: sparse.csr_matrix, x: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Compute `out = mat @ x` via SciPy's GIL-releasing C++ sparsetools when dtypes and layouts match."""
    out.fill(0)
    if mat.nnz == 0:
        return out
    if x.dtype == mat.data.dtype == out.dtype and x.flags.c_contiguous and out.flags.c_contiguous:
        if x.ndim == 1:
            _sparsetools.csr_matvec(mat.shape[0], mat.shape[1], mat.indptr, mat.indices, mat.data, x, out)
            return out
        if x.ndim == 2:
            _sparsetools.csr_matvecs(mat.shape[0], mat.shape[1], x.shape[1], mat.indptr, mat.indices, mat.data, x, out)
            return out
    out[:] = mat @ x
    return out


def csr_slice_matmul_into(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    n_cols: int,
    r0: int,
    r1: int,
    x: np.ndarray,
    out: np.ndarray,
) -> None:
    """Compute `out = A[r0:r1] @ x` directly into `out` via GIL-releasing C++ sparsetools with zero matrix copy."""
    out.fill(0)
    p0 = int(indptr[r0])
    p1 = int(indptr[r1])
    if p0 == p1:
        return
    sub_ptr = indptr[r0 : r1 + 1] - p0
    sub_idx = indices[p0:p1]
    sub_dat = data[p0:p1]
    if x.dtype == sub_dat.dtype == out.dtype and x.flags.c_contiguous and out.flags.c_contiguous:
        if x.ndim == 1:
            _sparsetools.csr_matvec(r1 - r0, n_cols, sub_ptr, sub_idx, sub_dat, x, out)
            return
        if x.ndim == 2:
            _sparsetools.csr_matvecs(r1 - r0, n_cols, x.shape[1], sub_ptr, sub_idx, sub_dat, x, out)
            return
    sub_mat = sparse.csr_matrix((sub_dat, sub_idx, sub_ptr), shape=(r1 - r0, n_cols), copy=False)
    out[:] = sub_mat @ x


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
            self.parts = [(int(a), int(b)) for a, b in zip(cut[:-1], cut[1:]) if b > a]

    def __matmul__(self, x):
        if self.parts is None:
            return self.matrix @ x
        x = np.ascontiguousarray(x)
        out_dtype = np.result_type(self.matrix.dtype, x.dtype)
        out_shape = (self.shape[0],) if x.ndim == 1 else (self.shape[0], x.shape[1])
        out = np.empty(out_shape, dtype=out_dtype)
        m = self.matrix
        indptr, indices, data, n_cols = m.indptr, m.indices, m.data, m.shape[1]
        share_tasks(
            lambda span: csr_slice_matmul_into(indptr, indices, data, n_cols, span[0], span[1], x, out[span[0]:span[1]]),
            self.parts,
        )
        return out


def _rows(matrix, a, b):
    """Rows a to b of a matrix, sharing its memory."""
    start, end = matrix.indptr[a], matrix.indptr[b]
    return sparse.csr_matrix((matrix.data[start:end], matrix.indices[start:end], matrix.indptr[a:b + 1] - start), shape=(b - a, matrix.shape[1]), copy=False)
