"""The programs of a large fit, compiled side by side before they are needed."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product

import numpy as np

from . import _arms, _centers, _level, _mesh, _near, _order_bounds, _ordered, _passes, _positive, _project, _slices, _transit, _walks, tables
from .device import cores, cuda_array, program


def prepare(n, d, kind):
    """Begin to compile what a fit of so many cells asks for. Whoever needs a program waits for that one alone."""
    cp = cuda_array("cuda")
    if cp is None or not 4096 < n <= 1 << 24 or np.dtype(kind) not in _project.TYPES or int(cp.cuda.Device().compute_capability) < 80:
        return
    precisions = "float", "double"
    wanted = [partial(_project.kernels, kind), tables.kernels, *(partial(_near.kernels, n, axes) for axes in sorted({min(d, 32), d}, reverse=True)), _level.kernels,
              _mesh.kernels, _slices.kernels, _passes.kernels, _walks.kernels, _ordered.kernels,
              *(partial(program, "_cross.cu", fused=True, LEFT=a, RIGHT=b) for a, b in product(precisions, precisions)),
              *(partial(_walks.stepping, *form, *kinds) for kinds, forms in _walks.FORMS.items() for form in forms),
              *(partial(_sort, cp, key) for key in (np.float64, np.uint64, np.int64)), partial(_libraries, cp),
              _transit.kernels, _order_bounds.kernels, _centers.kernels, _positive.kernels, _arms.kernels]
    here = cp.cuda.Device().id

    def compile_one(what):
        with cp.cuda.Device(here):
            what()
    pool = ThreadPoolExecutor(min(len(wanted), cores()), thread_name_prefix=__name__)
    for what in wanted:
        pool.submit(compile_one, what)
    pool.shutdown(wait=False)


def _sort(cp, kind):
    """CuPy compiles what copies the keys."""
    cp.argsort(cp.zeros(2, kind))


def _libraries(cp):
    """Those for products and factors are loaded at their first use."""
    for kind in (np.float32, np.float64):
        _walks.combine(cp, cp.zeros((2, 2), kind), np.eye(2), cp.empty((2, 2), kind))
    _project._triangle(cp, cp.zeros((1, 2)))
