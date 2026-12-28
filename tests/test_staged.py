"""A staged transfer never changes an entry of the sparse systems."""
import numpy as np
import pytest
from scipy import sparse

from rheon import device, fate, geometry, graph, model


def random_graph(n, k, seed):
    rng = np.random.default_rng(seed)
    left = np.repeat(np.arange(n), k)
    right = (left + rng.integers(1, n, size=n*k)) % n
    w = sparse.csr_matrix((rng.uniform(.1, .9, n*k), (left, right)), shape=(n, n))
    w = w + w.T
    w.sort_indices()
    return w


def same(a, b):
    assert a.shape == b.shape
    for x, y in ((a.indptr, b.indptr), (a.indices, b.indices), (a.data, b.data)):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize('n,k', [(27, 3), (317, 6), (5213, 72)])
def test_full_transfer(n, k):
    w = random_graph(n, k, 71074)
    a = graph._transfer(w.copy(), 1, 3.5)
    b = graph.StagedTransfer(w.copy(), 1, 3.5)
    same(b.weight, a.weight)
    np.testing.assert_array_equal(b.degree, a.degree)
    same(b.symmetric, a.symmetric)
    held = b.weight.data
    c = b.for_flow()
    assert np.shares_memory(c.p.data, held)
    same(a.p, c.p)


def test_sparse_passes_across_blocks(monkeypatch):
    n = 273
    rng = np.random.default_rng(37190)
    w = random_graph(n, 12, 37190)
    w = w.multiply((np.arange(n) % 4 != 0)[:, None]).tocsr()
    w.eliminate_zeros()
    degree = np.asarray(w.sum(axis=1)).ravel()
    g = graph.Transfer(w, w, None, degree, 1)
    order = rng.permutation(n)
    probs, entropy = np.eye(4)[order % 4], np.round(rng.random(n), 2)
    clock = rng.normal(size=n)
    row = np.repeat(np.arange(n), np.diff(w.indptr))
    diff = clock[w.indices] - clock[row]
    want = 1. / np.sqrt(float(w.data @ (diff * diff) / degree.sum()) * 2.)
    stops = model._extract_branchpoints(g, probs, entropy, order, None)
    assert len(stops) > 1
    monkeypatch.setattr(geometry, 'BLOCK_BYTES', 1 << 10)
    assert want == fate.mobility(g, clock, 2.)
    g.weight = None
    cut = model._extract_branchpoints(g, probs, entropy, order, None)
    np.testing.assert_array_equal(cut, stops)
    g.p = sparse.csr_matrix(w.shape)
    assert not len(model._extract_branchpoints(g, probs, entropy, order, None))


def test_a_workspace_keeps_its_pool_for_arrays_that_leave_it(cp):
    with device.workspace(cp) as pool:
        array = device.upload(cp, np.ones((10_000, 8)))
    assert array.get().sum() == 80_000.0
    del array
    device.release_unused()
    assert pool.used_bytes() == 0
