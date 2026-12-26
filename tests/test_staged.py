"""A staged transfer never changes an entry of the sparse systems."""
import numpy as np
import pytest
from scipy import sparse

from rheon import _positive, arrival, device, fate, geometry, graph, kinetic, model, solve


@pytest.fixture
def gpu():
    cp = pytest.importorskip('cupy')
    if not cp.is_available() or cp.cuda.runtime.is_hip:
        pytest.skip('CUDA required')
    return cp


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


@pytest.mark.parametrize('n,k', [(27, 3), (317, 6), (573, 22), (5213, 72)])
def test_full_transfer(gpu, n, k):
    w = random_graph(n, k, 71074)
    a = graph._transfer(w.copy(), 1, 3.5)
    b = graph.StagedTransfer(w.copy(), 1, 3.5)
    same(b.weight, a.weight)
    np.testing.assert_array_equal(b.degree, a.degree)
    with gpu.cuda.Stream(non_blocking=True):
        h = b.for_modes('cuda')
        if isinstance(h, device.Connected):
            same(h.host(), a.symmetric)
            same(device.action(h, 'cpu').matrix, a.symmetric)
        else:
            same(h, a.symmetric)
        op = device.Connected(gpu, b.weight, b.degree)
        if n < 600:
            np.testing.assert_array_equal(op.toarray(order='F'), a.symmetric.toarray())
        u = np.random.default_rng(n).normal(size=(n, 6))
        old = device.DeviceCSR(gpu, a.symmetric)
        np.testing.assert_array_equal((op @ u).get(), (old @ u).get())
        col = kinetic._subspace_errors(a.symmetric, np.arange(6.), u, a.degree, 3, product=device.action(a.symmetric, 'cpu'))
        out = kinetic._subspace_errors(op, np.arange(6.), u, b.degree, 3, product=device.action(op, 'cuda'))
        np.testing.assert_array_equal(col, out)
    ptr = b.weight.data
    c = b.for_flow()
    assert np.shares_memory(c.p.data, ptr)
    same(a.p, c.p)


def test_iterative_equation_and_recovery(gpu, monkeypatch):
    w = random_graph(4891, 90, 32345)
    a = graph._transfer(w.copy(), 1, 2.)
    b = graph.StagedTransfer(w.copy(), 1, 2.)
    monkeypatch.setattr(solve, 'BLOCK_BYTES', 1)
    assert solve.iterative_shift(b.weight)
    walk = arrival.Arrival(b, None, device='cuda')
    reference = arrival.Arrival(a, None, device='cuda')
    assert walk.factor is reference.factor is None
    assert 'matrix' not in vars(walk) and 'symmetric' not in vars(b) and 'p' not in vars(b)
    same(walk._a_gpu.host(), reference.matrix)
    same(walk._transition().csr.host(), a.p)
    poles = np.array([116, 1199, 2001])
    first = reference.log_green_batch(poles)
    other = walk.log_green_batch(poles)
    np.testing.assert_array_equal(first, other)
    for i, j in enumerate(poles):
        np.testing.assert_array_equal(reference._arriving(first[:, i], j), walk._arriving(other[:, i], j))
    assert 'p' not in vars(b)
    np.testing.assert_array_equal(reference.ranks(poles), walk.ranks(poles))
    same(walk.matrix, reference.matrix)
    t = np.linspace(0., 1., len(b.degree))
    assert fate.mobility(b, t, 4.) == fate.mobility(a, t, 4.)


@pytest.mark.parametrize('kind', ['diagonal', 'zero', 'noncanonical', 'collision', 'allocation', 'overflow'])
def test_incompatible_shift(gpu, monkeypatch, kind):
    w = random_graph(579, 10, 8484)
    monkeypatch.setattr(solve, 'BLOCK_BYTES', 1)
    assert solve.iterative_shift(w)
    diag = np.ones(w.shape[0])
    degree = np.asarray(w.sum(axis=1)).ravel()
    if kind == 'diagonal':
        w.setdiag(1.)
        w.sort_indices()
    if kind == 'zero':
        w.data[0] = 0.
    if kind == 'noncanonical':
        w.indices[:2] = w.indices[:2][::-1]
        w.has_sorted_indices = False
        w.has_canonical_format = False
    if kind == 'collision':
        diag[1] = 0.
    if kind == 'allocation':
        def fail(*args, **kwargs):
            raise gpu.cuda.memory.OutOfMemoryError(1, 0)
        monkeypatch.setattr(device.DeviceCSR, '_shift', fail)
    if kind == 'overflow':
        degree[0] = np.finfo(float).tiny
        degree[w.indices[0]] = np.finfo(float).tiny
        w.data[0] = np.finfo(float).max
    assert _positive.shifted(w, degree, diag, .5, 'cuda') is None


def test_refinement_and_cpu_recovery(gpu, monkeypatch):
    n = 4173
    w = random_graph(n, 8, 4837)
    accept = sparse.csr_matrix((np.ones(n), (np.arange(n), np.arange(n) % 3)), shape=(n, 3))
    monkeypatch.setattr(solve, 'BLOCK_BYTES', 1)
    reference = w.copy()
    before = fate.committors(w, accept, 3.)
    same(w, reference)
    monkeypatch.setattr(geometry, 'BLOCK_BYTES', 1 << 12)
    calls = []

    def rejected(op, rhs, **kwargs):
        calls.append(type(op))
        return np.zeros_like(rhs), np.zeros(rhs.shape[1], dtype=bool)

    monkeypatch.setattr(fate, '_gpu_batched_cg', rejected)
    after = fate.committors(w, accept, 3., device='cuda')
    assert calls == [device.DeviceCSR]
    np.testing.assert_array_equal(before, after)
    same(w, reference)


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


def test_lazy_transition_recovery(gpu, monkeypatch):
    n = 4301
    w = random_graph(n, 89, 108815)
    a = graph._transfer(w.copy(), 1, 3.)
    b = graph.StagedTransfer(w, 1, 3.)
    monkeypatch.setattr(solve, 'BLOCK_BYTES', 1)
    walk = arrival.Arrival(b, None, device='cuda')
    assert isinstance(walk._a_gpu, device.DeviceCSR)

    def fail(*args):
        raise gpu.cuda.memory.OutOfMemoryError(1, 0)

    monkeypatch.setattr(device.DeviceCSR, '_normalize', fail)
    same(b.for_modes('cuda'), a.symmetric)
    same(walk._transition().matrix, a.p)
    same(b.for_flow().p, a.p)


def test_workspace_retains_pool_for_escaped_arrays(gpu):
    from rheon._cosine import _workspace

    with _workspace(gpu):
        arr = gpu.ones((10_000, 8), dtype=gpu.float64)
    gpu.cuda.Device().synchronize()
    assert float(arr.sum()) == 80_000.0
    del arr


def test_physical_products_in_row_order(gpu, monkeypatch):
    w = random_graph(5709, 23, 194)
    d = w.sum(axis=1).A1
    p = w.copy()
    graph.scale_csr_rows_inplace(p.data, p.indptr, 1.0 / d)
    x = np.random.default_rng(1918).normal(size=(len(d), 3))
    with gpu.cuda.Stream(non_blocking=True):
        apply = _positive.walk_product(gpu, w, d)
        for f in x.T:
            np.testing.assert_array_equal(apply(f), np.stack((p @ f, p @ abs(f))))

        def failed_allocation(*_):
            raise gpu.cuda.memory.OutOfMemoryError(1, 0)

        monkeypatch.setattr(_positive, '_drift', failed_allocation)
        assert apply(x[:, 0]) is None


def test_refinement_uses_absolute_tolerance(gpu, monkeypatch):
    h, _ = graph.normalized(random_graph(982, 5, 581))
    a = sparse.eye(len(h.indptr)-1, format='csr') - h * .995
    mat = device.DeviceCSR(gpu, a)
    t = np.random.default_rng(912).normal(size=mat.shape[0])
    observed = []
    old = _positive.solve

    def record(op, rhs, tol, steps):
        observed.append(tol)
        return old(op, rhs, tol, steps)

    monkeypatch.setattr(_positive, 'solve', record)
    for exponent in [-670, 510]:
        y = np.ldexp(t, exponent)
        tol = np.ldexp(geometry.EPS, exponent)
        assert _positive.refine(mat, y, tol, 1) is None
        v = _positive.refine(mat, y, tol, len(y))
        np.testing.assert_allclose(np.ldexp(a @ v, -exponent), t, atol=5.e-13)
    np.testing.assert_allclose(observed, geometry.EPS/np.linalg.norm(t), rtol=4*geometry.EPS, atol=0.)
