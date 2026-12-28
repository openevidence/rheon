"""Compile independent device programs alongside host projection work."""
from concurrent.futures import ThreadPoolExecutor

from . import _arms, _mesh, _near, _ordered, _order_bounds, _passes, _positive, _slices, _transit, device
from .geometry import BLOCK_BYTES


def _prepare(data, where, projection):
    """Overlap only large work arrays and supported device kernels."""
    n, d = map(int, data.shape)
    if where != 'cuda' or n*d*8 <= BLOCK_BYTES or not 8 <= (n-1).bit_length() <= 24:
        return projection(data)
    cp = device.cuda_array(where)
    if cp is None or int(cp.cuda.Device().compute_capability) < 80:
        return projection(data)
    current = cp.cuda.Device().id
    bits = (n-1).bit_length()
    borrow = max(1, bits-16)

    def ready(callback):
        with cp.cuda.Device(current):
            callback()

    # No data are read on the preparation threads. The compiled modules
    # belong to this CUDA device; do not change the caller's stream.
    tasks = [lambda: _mesh._module(bits).compile(),
             lambda: _slices._module().compile(),
             lambda: _passes._module().compile(),
             lambda: device._product_module(False, borrow).compile(),
             lambda: device._product_module(False).compile(),
             _order_bounds._within, _positive._kernels,
             lambda: _transit._module().compile(),
             lambda: _ordered._module().compile(),
             lambda: _arms._module().compile(), lambda: _near._kernels(_near.boxes_in_set(n))]
    # Split the available workers equally between the two tasks.
    count = min(len(tasks), device.cores()//2)
    if not count:
        return projection(data)
    with ThreadPoolExecutor(count) as pool:
        pending = [pool.submit(ready, callback) for callback in tasks]
        result = projection(data)
        for job in pending:
            job.result()
    return result
