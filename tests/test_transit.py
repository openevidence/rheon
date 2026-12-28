"""Recover every entry of the trajectory graph before and after a shift."""
import numpy as np
import pytest
from scipy import sparse

from rheon import arrival, device, fate, graph, orientation, solve


@pytest.fixture
def cp():
    array = pytest.importorskip('cupy')
    if not array.is_available() or array.cuda.runtime.is_hip:
        pytest.skip('CUDA required')
    return array


def _same(a, b):
    assert a.shape == b.shape
    for x, y in zip((a.indptr, a.indices, a.data), (b.indptr, b.indices, b.data)):
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x.view(np.uint8), y.view(np.uint8))


def _affinities(n):
    rng = np.random.default_rng(43342114)
    left = np.arange(n).repeat(11)
    right = (left + rng.integers(1, n, len(left))) % n
    a = sparse.csr_matrix((rng.random(len(left)), (left, right)), shape=(n, n))
    w = a + a.T
    w.sort_indices()
    return w


@pytest.mark.parametrize('n', [4201, 4382, 4925])
def test_lifetime(cp, n, monkeypatch):
    from rheon import _transit

    monkeypatch.setattr(solve, 'BLOCK_BYTES', 1)
    monkeypatch.setattr(device, 'device_product', lambda size: True)
    w = _affinities(n)
    a = graph._transfer(w.copy(), 1, 2.)
    b = graph.StagedTransfer(w, 1, 2.)
    with cp.cuda.Stream(non_blocking=True):
        g = _transit.move(cp, b)
        assert isinstance(g, _transit.Resident)
        h = g.for_modes('cuda')
        assert isinstance(h, device.Connected)
        _same(a.symmetric, h.host())
        _same(a.weight, g.weight)
        check = arrival.Arrival(a, None, device='cuda')
        walk = arrival.Arrival(g, None, device='cuda')
        assert walk.factor is None and not g.tape.symmetric
        _same(check.matrix, walk._a_gpu.host())
        _same(a.symmetric, h.host())
        _same(a.weight, g.tape.restore().host())
        _same(a.weight, g.weight)
        _same(a.p, walk._transition().matrix.host())
        rng = np.random.default_rng(43)
        target = np.array([8, 781, n-1])
        np.testing.assert_array_equal(walk.log_green_batch(target), check.log_green_batch(target))
        np.testing.assert_array_equal(walk.ranks(target), check.ranks(target))
        u = rng.normal(size=n)
        for p in target:
            np.testing.assert_array_equal(walk._arriving(u, p), check._arriving(u, p))
        assert fate.mobility(a, u, 4.) == fate.mobility(g, u, 4.)
        _same(fate.tilted(a, u, 3.), fate.tilted(g, u, 3.))
        _same(a.weight, g.weight)
        z = rng.integers(0, n, n).astype(float)
        want = fate.arms(z, a.weight, device='cpu')
        for where in ('cpu', 'cuda'):
            have = fate.arms(z, g.structure(), device=where)
            assert len(want) == len(have)
            for p, q in zip(want, have):
                assert p[1] == q[1]
                np.testing.assert_array_equal(p[0], q[0])
        assert 'p' not in vars(g)
        f = g.for_flow()
        scores = rng.normal(size=(n, 32))
        expected = orientation.tangent(a, u, scores, device='cuda')
        actual = orientation.tangent(f, u, scores, device='cuda')
        for p, q in zip(expected, actual):
            np.testing.assert_array_equal(p, q)
        assert 'p' not in vars(f)
        _same(a.p, f.p)
        _same(a.p, g.p)
        _same(a.weight, g.weight)
        _same(a.symmetric, g.symmetric)


@pytest.mark.parametrize('exponent', [-950, -360, 0, 360, 950])
def test_roundoff_witness(cp, exponent):
    from rheon import _transit

    n = 837
    seed = np.random.default_rng(123)
    x = np.ldexp(seed.uniform(.02, .96, n), exponent)
    degree = np.ldexp(seed.uniform(.02, .96, n), -exponent)
    w = sparse.diags(x, format='csr')
    tape = _transit._Tape(cp, w, degree)
    assert bool(tape.safe) == (abs(exponent) < 950)
    if tape.safe:
        _same(w, tape.read())
        _same(w, tape.restore().host())


def test_sign_and_zeros(cp):
    from rheon import _transit

    x = np.array([1., 0., -0., np.nextafter(0., 1.), np.finfo(float).tiny])
    w = sparse.diags(np.ones_like(x), format='csr')
    w.data[:] = x
    for z in (1., np.nan, -1., np.inf):
        w.data[0] = z
        tape = _transit._Tape(cp, w, np.ones_like(x))
        assert bool(tape.safe) == (z == 1.)
        if tape.safe:
            _same(w, tape.read())
            _same(w, tape.restore().host())


@pytest.mark.parametrize('place', ['encode', 'restore', 'normalize', 'direct', 'diagonal'])
def test_recovery(cp, place, monkeypatch):
    from rheon import _transit

    n = 4447
    w = _affinities(n)
    if place == 'diagonal':
        w.setdiag(.5)
        w.sum_duplicates()          # sorts, and marks the format as canonical, which not every version of SciPy does here by itself
    a = graph._transfer(w.copy(), 1, 3.)
    initial = graph.StagedTransfer(w, 1, 3.)

    def unavailable(*args):
        raise cp.cuda.memory.OutOfMemoryError(1, 0)

    monkeypatch.setattr(device, 'device_product', lambda size: True)
    if place != 'direct':
        monkeypatch.setattr(solve, 'BLOCK_BYTES', 1)
    if place == 'encode':
        monkeypatch.setattr(_transit._Tape, '__init__', unavailable)
    g = _transit.move(cp, initial)
    if place in ('encode', 'direct'):
        assert g is initial
        _same(g.weight, a.weight)
        return
    assert g is not initial
    if place == 'restore':
        monkeypatch.setattr(_transit._Tape, 'restore', unavailable)
    if place == 'normalize':
        monkeypatch.setattr(_transit._Tape, 'transition', unavailable)
    op = arrival.Arrival(g, None, device='cuda')
    assert op._a_gpu is None and g.tape.symmetric and g.transfer() is None
    _same(g.weight, a.weight)
    _same(g.symmetric, a.symmetric)
    _same(op.matrix, arrival.Arrival(a, None).matrix)
    _same(g.for_flow().p, a.p)


@pytest.mark.parametrize('d', [1, 7, 17, 32, 59])
def test_field_before_row_return(cp, d, monkeypatch):
    from rheon import _motion, _transit, geometry, model

    rng = np.random.default_rng(8561)
    n = 5727
    x = rng.normal(size=(n, 5))
    contacts = graph.Contacts.shared(x, device='cuda')
    if contacts.packed is None:
        pytest.skip('Integer matrix multiplication required')
    monkeypatch.setattr(solve, 'BLOCK_BYTES', 1)
    monkeypatch.setattr(device, 'device_product', lambda size: True)
    with cp.cuda.Stream(non_blocking=True):
        t, g, dup = _motion.motion(contacts.packed, x)
        assert isinstance(g, _transit.Resident)
        p = graph.Transfer(g.weight, g.p, g.symmetric, g.degree, g.components, g.stride)
        walk = arrival.Arrival(g, t, device='cuda')
        assert walk._a_gpu is not None and not g.tape.symmetric
        assert isinstance(t.table.packed, cp.ndarray)
        assert isinstance(contacts.packed.packed, np.ndarray)
        actual = g.for_flow()
        score = rng.normal(size=(n, d))[:, ::-1]
        proj = geometry.Projection(np.zeros(d), 1.2, np.eye(d), np.ones(d), score, rng.permutation(n), 0.)
        theta = rng.normal(size=n)[::-1]
        # Force a final, incomplete panel and a fractional last jump.
        monkeypatch.setattr(geometry, 'BLOCK_BYTES', n*7*8)
        t.stride = 1.25
        before = orientation.flow(p, theta, .7, proj, local=t, factored=True, device='cuda')
        after = orientation.flow(actual, theta, .7, proj, local=t, factored=True, device='cuda')
        assert 'p' not in vars(actual)
        for a, b in ((before[0].left, after[0].left), (before[1], after[1])):
            np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))
        routes = np.eye(3)[rng.integers(0, 3, n)]
        entropy = rng.normal(size=n)
        old = model._extract_branchpoints(p, routes, entropy, proj.order, None)
        new = model._extract_branchpoints(actual, routes, entropy, proj.order, None)
        np.testing.assert_array_equal(old, new)
        assert 'p' not in vars(actual)
        _same(actual.p, p.p)
        order = proj.order.copy()
        order[0] = n
        assert actual.displacement(theta, score, order, t) is None

        def fail(*args):
            raise cp.cuda.memory.OutOfMemoryError(1, 0)

        expected = t.average(theta)
        monkeypatch.setattr(t, 'apply', fail)
        assert actual.displacement(theta, score, proj.order, t) is None
        np.testing.assert_allclose(t.average(theta), expected, rtol=1.e-13, atol=1.e-14)
