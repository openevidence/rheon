"""Whatever is asked of a walk on the device is what the same walk says on the host."""
import numpy as np
import pytest
from scipy import sparse

from rheon import _resident, arrival, fate, geometry, graph, model, orientation
from rheon.device import upload
from rheon.tables import host


def _data(n):
    """A branching path with noise, and a few copies of one cell."""
    rng = np.random.default_rng(8561)
    t, side = rng.random(n), rng.choice([-1.0, 1.0], n)
    x = np.c_[t, side * np.maximum(t - 0.5, 0), np.zeros((n, 3))] * 12 + 0.5 * rng.normal(size=(n, 5))
    x[40:43] = x[7]
    return x


@pytest.fixture(params=[4999, 5732])
def walks(cp, request):
    x = _data(request.param)
    near = graph.Contacts.shared(x, device="cuda")
    with cp.cuda.Stream(non_blocking=True):
        tracts, there, copies = model._motion(x, "cuda", near)
    assert isinstance(there, _resident.Resident)
    local, here, again = model._motion(x, "cpu", None)
    np.testing.assert_array_equal(copies, again)
    return tracts, there, local, here


def _close(a, b, tol=1e-12):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol * max(1.0, np.max(np.abs(b))))


@pytest.mark.parametrize("count", [9, 18, 40])
def test_slowest_modes(walks, count):
    """The device resolves them to rounding by itself. Nothing is left to the solver on the host."""
    _, there, _, here = walks
    values, vectors, left, size = there.harmonics(count)
    exact = np.linalg.eigvalsh(here.symmetric.toarray())[::-1][:len(values)] if there.n < 5000 else None
    assert len(values) >= count and np.max(left) < 1e-11
    _close(here.symmetric @ vectors, vectors * values)
    _close(vectors.T @ vectors, np.eye(len(values)))
    if exact is not None:
        _close(values, exact)


def test_graph_and_its_products(walks):
    tracts, there, local, here = walks
    n, rng = there.n, np.random.default_rng(43)
    w = there.weight
    np.testing.assert_array_equal(w.indptr, here.weight.indptr)
    np.testing.assert_array_equal(w.indices, here.weight.indices)
    _close(w.data, here.weight.data)
    _close(there.degree, here.degree)
    assert (there.structure().host() != here.weight.astype(bool)).nnz == 0
    for u in (rng.normal(size=n), rng.normal(size=(n, 1)), rng.normal(size=(n, 11))):
        _close(there @ u, here.p @ u)
        _close(tracts.average(u), local.average(u))
    index, chance = there.row(781)
    np.testing.assert_array_equal(index, here.p[781].indices)
    _close(chance, here.p[781].data)
    u = rng.normal(size=n)
    assert fate.mobility(there, u, 4.0) == pytest.approx(fate.mobility(here, u, 4.0), rel=1e-12)
    for kinds in (2, 13):
        label, level = rng.integers(0, kinds, n), np.round(rng.random(n), 2)
        np.testing.assert_array_equal(np.sort(there.borders(label, level)), np.sort(here.borders(label, level)))
    height = rng.integers(0, n, n).astype(float)
    expected = fate.arms(height, here.weight)
    for device in ("cpu", "cuda"):
        found = fate.arms(height, there.structure(), device=device)
        assert len(expected) == len(found)
        for p, q in zip(expected, found):
            assert p[1] == q[1]
            np.testing.assert_array_equal(p[0], q[0])


def test_every_arrival(walks):
    tracts, there, local, here = walks
    n = there.n
    # Places are single cells or several. The cell that is announced is looked for as well, beside others or by itself after 32 of them.
    poles = [n - 1, np.array([8, 9, 700]), *range(781, 811)]
    for places in (poles[1:], poles[:3], poles):
        fast, slow = arrival.passages(there, tracts, [3], device="cuda"), arrival.passages(here, local, [3])
        assert isinstance(fast, _resident.Passages) and not isinstance(slow, _resident.Passages)
        (charts, way), (expected, lengths) = fast.charts(places), slow.charts(places)
        _close(charts.get(), expected, 1e-9)
        _close(way, lengths, 1e-9)
        assert fast.known is not None
    for start in ([3], [5, 90, 4000]):
        # A rank is off by a half if two arrivals are told apart on one side only.
        assert np.max(abs(fast.ranks(start) - slow.ranks(start))) <= 1
    _close(fast.mean_depth(poles[:3]), slow.mean_depth(poles[:3]), 1e-9)


def test_chances_of_a_tilted_walk(walks):
    _, there, _, here = walks
    n = there.n
    u = np.linspace(0, 1, n)[np.argsort(np.argsort(_data(n)[:, 0]))]
    accept = sparse.csr_matrix((np.ones(80), (np.r_[np.argsort(u)[:40], np.argsort(u)[-40:]], np.repeat([0, 1], 40))), shape=(n, 2))
    for beta in (0.0, 3.0, 40.0):
        found, expected = (fate.committors(fate.tilted(g, u, beta), accept, 3.0) for g in (there, here))
        np.testing.assert_allclose(found, expected, rtol=0, atol=1e-10)
        assert np.max(abs(found.sum(axis=1) - 1)) < 1e-13


def test_arrivals_too_small_for_waves_are_summed_path_by_path(walks, monkeypatch):
    tracts, there, local, here = walks
    settled = _resident._settled

    def wrong(waves, gap):
        logs = settled(waves, gap)
        _resident.each("set_column", there.n, _resident.filled(there.n, 0.0), logs, *map(np.int32, (*logs.shape, 0)), np.float64(1))
        return logs
    monkeypatch.setattr(_resident, "_settled", wrong)
    fast, slow = arrival.passages(there, tracts, device="cuda"), arrival.passages(here, local)
    _close(fast.mean_depth([8, 781]), slow.mean_depth([8, 781]), 1e-9)


@pytest.mark.parametrize("stride", [1.0, 1.25, 3.5])
def test_flow(walks, stride):
    tracts, there, local, here = walks
    n, rng = there.n, np.random.default_rng(3)
    for d in (1, 7, 32, 59):
        scores = rng.normal(size=(n, d))
        p = geometry.Projection(np.zeros(d), 1.2, np.eye(d), np.ones(d), scores, rng.permutation(n), 0.0)
        theta = rng.normal(size=n)
        tracts.stride = local.stride = stride
        found, expected = (orientation.flow(g.for_flow(), theta, 0.7, p, local=t, factored=True, device="cuda") for g, t in ((there, tracts), (_whole(here), local)))
        _close(found[0].left, expected[0].left)
        _close(found[1], expected[1])


def _whole(g):
    return graph.Transfer(g.weight, g.p, g.symmetric, g.degree, g.components, g.stride)


def test_the_transition_that_is_kept(walks):
    """Half of the edges tell the others to the last bit."""
    _, there, _, _ = walks
    p, kept = there.p, there.saved_transition()
    assert not sparse.issparse(kept) and kept.nbytes < 0.6 * (p.data.nbytes + p.indices.nbytes) + p.indptr.nbytes + 8 * there.n
    found = kept.tocsr()
    np.testing.assert_array_equal(found.indptr, p.indptr)
    np.testing.assert_array_equal(found.indices, p.indices)
    np.testing.assert_array_equal(found.data.view(np.int64), p.data.view(np.int64))


def test_a_graph_from_the_host(cp):
    n = 4301
    rng = np.random.default_rng(108815)
    left = np.repeat(np.arange(n), 9)
    w = sparse.csr_matrix((rng.uniform(0.1, 0.9, len(left)), (left, (left + rng.integers(1, n, len(left))) % n)), shape=(n, n))
    w = (w + w.T).tocsr()
    here = graph._transfer(w.copy(), 1, 3.0)
    there = _resident.Resident.of(cp, w.copy(), 1, 3.0, rng.normal(size=(n, 4)))
    _close(there.weight.toarray(), here.weight.toarray())
    x = rng.normal(size=(n, 3))
    _close(there @ x, here.p @ x)
    walk = there.far                                    # its rows lie in another order
    order = walk.order.get()
    now, after = upload(cp, x[order][:, [0, 1, 2, 2]]), cp.empty((n, 4), np.float64)
    walk.step(now, after)
    _close(after.get()[:, :3], (here.symmetric @ x)[order])


@pytest.mark.parametrize("link", [1e-3, 1e-30, 1e-60])
def test_a_pair_of_cells_with_hardly_a_link(cp, link):
    """The chance to come there is as exact as elsewhere, and so small that it has no place in a number of the usual kind."""
    n, rng = 400, np.random.default_rng(1)
    w = np.zeros((n, n))
    for k in range(1, 41):
        w[np.arange(n - 2 - k), np.arange(k, n - 2)] = rng.uniform(0.2, 1, n - 2 - k) * np.exp(-(k / 20)**2)
    w[10, n - 2], w[n - 2, n - 1] = link, 1.0
    w = sparse.csr_matrix(w + w.T)
    here, there = graph._transfer(w.copy(), 1, 0.2), _resident.Resident.of(cp, w.copy(), 1, 0.2, np.arange(n)[:, None] * 1.0)
    poles = np.array([0, 200, n - 1])
    expected = arrival.Arrival(here, None).depth(poles)
    assert expected.max() > -np.log(link) - 10
    _close(host(arrival.passages(there, None, device="cuda")._depths(poles)), expected, 1e-10)
