"""The initial components use the undirected closure of eligible nominations."""
import sys

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from rheon import geometry, model


@pytest.fixture
def gpu(monkeypatch):
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.is_hip or not cp.is_available() or int(cp.cuda.Device().compute_capability) < 80:
        pytest.skip("integer matrix instructions required")
    monkeypatch.setitem(sys.modules, "torch", None)
    return cp


def _separated():
    rng = np.random.default_rng(21)
    x = rng.normal(size=(1337, 3))
    x[:, 0] += 30 * (np.arange(len(x)) % 7)
    return np.repeat(x, 1 + 47 * (np.arange(len(x)) % 19 == 0), axis=0)


def test_partition_without_host_neighbors(gpu, monkeypatch):
    x = _separated()
    p = geometry.project(x)
    expected = model._partition_components(x, p)
    assert len(expected) == 7
    requests = []
    reference = model.nearest

    def record(*args, **kwargs):
        requests.append(args[1])
        return reference(*args, **kwargs)

    monkeypatch.setattr(model, "nearest", record)
    result = model._partition_components(x, p, device="cuda")
    assert len(result) == len(expected)
    for a, b in zip(result, expected):
        np.testing.assert_array_equal(a, b)
    # The contacts in the metric. Those in the scores with all their noise are joined on the device.
    assert len(requests) == 1


def test_order_components_with_one_inverse(monkeypatch):
    x = _separated()
    p = geometry.project(x)
    original, sizes = model.np.empty, []

    def count(shape, *args, **kwargs):
        if isinstance(shape, (int, np.integer)) and shape == len(x):
            sizes.append(shape)
        return original(shape, *args, **kwargs)

    monkeypatch.setattr(model.np, "empty", count)
    assert len(model._partition_components(x, p)) == 7
    assert len(sizes) <= 1


def test_component_masks_and_ties(gpu, monkeypatch):
    from rheon import _contacts

    rng = np.random.default_rng(9127)
    n, k = 714, 9
    x = rng.integers(-3, 4, (n, 5)).astype(float)
    x[:, 0] += 17 * (np.arange(n) % 8)
    x[1::10] = x[::10]
    monkeypatch.setattr(_contacts, "BLOCK_BYTES", 1 << 15)
    for mask in (np.ones(n, bool), np.zeros(n, bool), (np.arange(n) % 7 > 1)):
        d = cdist(x, x, "sqeuclidean")
        np.fill_diagonal(d, np.inf)
        keep = np.argsort(d, kind="stable")[:, :k][mask]
        src = np.repeat(np.flatnonzero(mask), k)
        w = sparse.csr_matrix((np.ones(len(src)), (src, keep.ravel())), shape=(n, n))
        _, expected = connected_components(w, directed=False)
        labels = _contacts.components(gpu, x, k, mask)
        np.testing.assert_array_equal(labels, expected)


def test_missing_or_invalid_sites(gpu):
    from rheon import _contacts

    x = np.zeros((145, 3))
    assert _contacts.components(gpu, x[:5], 2, np.ones(5, bool)) is None
    for k, n in ((0, 145), (145, 145), (2, 144)):
        with pytest.raises(ValueError):
            _contacts.components(gpu, x, k, np.ones(n, bool))


def test_discard_partial_partition(gpu, monkeypatch):
    from rheon import _contacts

    x = _separated()
    p = geometry.project(x)
    expected = model._partition_components(x, p)
    original = _contacts._device_search
    pool = gpu.cuda.MemoryPool()
    monkeypatch.setattr(gpu.cuda, "MemoryPool", lambda: pool)
    failure = []

    def search(cp, x, query, k, rank, leave_out, origin, factor, consume, reverse):
        if consume is not None:
            def stop(*slab):
                consume(*slab)
                failure.append(True)
                raise cp.cuda.memory.OutOfMemoryError(1, 1)
        else:
            stop = None
        return original(cp, x, query, k, rank, leave_out, origin, factor, stop, reverse)

    monkeypatch.setattr(_contacts.Tree, "of", lambda *args: None)
    monkeypatch.setattr(_contacts, "_device_search", search)
    actual = model._partition_components(x, p, device="cuda")
    assert failure == [True]
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    assert pool.total_bytes() == 0
    monkeypatch.setattr(_contacts, "_device_search", original)
    model._partition_components(x, p, device="cuda")
    assert pool.used_bytes() == 0 and pool.total_bytes() == 0
