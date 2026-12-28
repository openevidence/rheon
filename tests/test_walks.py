"""The walks of both views on the device: tables, steps, slow modes and the comparison itself against the host."""
from copy import copy

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from rheon import support, walk
from rheon.conditional import Condition
from rheon.device import upload
from rheon.geometry import project
from rheon.tables import host


def _curve(n, scale, d=15):
    rng = np.random.default_rng(193)
    t = rng.uniform(0.0, 1.0, n)
    path = np.column_stack([t, np.sin(4 * t), np.cos(4 * t)])
    return rng.normal(size=(n, d)) + scale * (path @ rng.normal(size=(3, d)))


def _matrix(graph):
    return sparse.csr_matrix((graph.weight.get().astype(float), graph.col.get(), graph.ptr.get()), shape=(graph.n, graph.n))


def test_random_numbers_do_not_depend_on_their_panel():
    at = np.cumsum([0, 3, 16, 1, 20, 4])
    panels = [walk.probes(849, b - a, a) for a, b in zip(at[:-1], at[1:])]
    assert np.array_equal(np.column_stack(panels), walk.probes(849, 44))


@pytest.mark.parametrize("p,q", [(1, 16), (3, 2), (16, 16), (32, 16), (13, 7), (130, 33), (300, 16)])
def test_products_of_tables(cp, p, q):
    from rheon import _walks

    n, rng = 5003, np.random.default_rng(p)
    a, b = rng.normal(size=(n, p + 5)), rng.normal(size=(n, q + 5))
    for A in (np.float32, np.float64):
        for B in (np.float32, np.float64):
            for off in (0, 1, 4):
                u, v = upload(cp, a, A)[:, off:off + p], upload(cp, b, B)[:, off:off + q]
                expected = a[:, off:off + p].astype(A).astype(float).T @ b[:, off:off + q].astype(B).astype(float)
                np.testing.assert_allclose(_walks.cross(cp, u, v), expected, rtol=0, atol=n * (1e-15 if A == B == np.float64 else 1e-7))


def test_steps_of_every_width(cp):
    from rheon import _walks

    x = _curve(3001, 2.0)
    graph = _walks.Graph(cp, upload(cp, x), 0.0)
    h, rng = _matrix(graph), np.random.default_rng(4)
    assert np.all(np.diff(graph.ptr.get()) % 4 == 0) and abs(h - h.T).max() < 1e-7
    for dtype, tol in ((np.float32, 2e-6), (np.float64, 1e-13)):
        for width in (2, 4, 8, 12, 16, 20, 32, 36):
            if dtype == np.float32 and width % 4:
                continue
            now, last, total = (rng.normal(size=(graph.n, width)).astype(dtype) for _ in range(3))
            for first in (True, False):
                a, b, c, both = *(upload(cp, v, dtype) for v in (now, last, total)), graph.common(width)
                graph.step(a, b, both, scale=1.7, shift=-0.3, first=first, total=c, fade=0.8)
                expected = 1.7 * (h @ now.astype(float)) - 0.3 * now - (0.0 if first else 1.0) * last
                np.testing.assert_allclose(b.get(), expected, rtol=0, atol=10 * tol)
                np.testing.assert_allclose(c.get(), total / 0.8 + expected, rtol=0, atol=20 * tol)
                common = both.get().sum(axis=0)
                np.testing.assert_allclose(common[0], np.sum(now * expected, axis=0), rtol=0, atol=100 * tol * np.sqrt(graph.n))
                np.testing.assert_allclose(common[1], np.sum(expected**2, axis=0), rtol=0, atol=100 * tol * np.sqrt(graph.n))


@pytest.mark.parametrize("parts", [1, 5, 70])
def test_slow_modes(cp, parts):
    from rheon import _walks

    n, count = 4005, 40
    x = _curve(n, 3.0, 6)
    x[:, 0] += 1e3 * (np.arange(n) % parts)
    graph = _walks.Graph(cp, upload(cp, x), 0.0)
    assert graph.parts == parts
    h = _matrix(graph)
    values, vectors, error = _walks.leading(graph, count)
    expected = np.linalg.eigvalsh(h.toarray())[::-1]
    assert len(values) >= count and vectors.shape == (n, len(values)) and error < 4 * _walks.RESIDUAL
    # The stationary mode is known anyway.
    np.testing.assert_allclose(values, expected[1:len(values) + 1], rtol=0, atol=error**2 + 1e-6)
    u = vectors.get().astype(float)
    assert np.max(np.linalg.norm(h @ u - u * values, axis=0)) < error + 1e-6
    np.testing.assert_allclose(u.T @ u, np.eye(len(values)), rtol=0, atol=1e-5)
    assert np.max(abs(graph.stationary.get() @ u)) < 1e-5


def test_modes_of_one_group_are_exact_to_rounding(cp):
    from rheon._resident import Resident
    from rheon.graph import neighborhood, normalized, reversible

    x = _curve(6007, 3.0, 6)
    w = sparse.csr_matrix(reversible(neighborhood(x)))
    walk = Resident.of(cp, w, 1, 1.0, x)
    h, _ = normalized(walk.weight)
    values, vectors, residual, size = walk.harmonics(12)
    expected = np.linalg.eigvalsh(h.toarray())[::-1]
    np.testing.assert_allclose(values, expected[:len(values)], rtol=0, atol=1e-12)
    off = np.linalg.norm(h @ vectors - vectors * values, axis=0)
    assert np.all(off <= residual) and np.max(residual) < 1e-10
    root = np.sqrt(walk.degree / walk.degree.sum())
    np.testing.assert_allclose(size, np.max(abs(vectors) / root[:, None], axis=0), rtol=1e-12)


def test_every_plan_finds_the_modes(cp, monkeypatch):
    """Whatever polynomial is chosen, and also if the basis has to be larger than planned."""
    from rheon import _walks

    graph = _walks.Graph(cp, upload(cp, _curve(6001, 3.0, 6)), 0.0)
    expected = np.linalg.eigvalsh(_matrix(graph).toarray())[::-1]
    plan = _walks._Slow._plan
    for degree, cap, again in ((3, 80, 2), (9, 64, 2), (4, 128, 5), (12, 48, 3)):
        def fixed(self, *density):
            plan(self, *density)
            self.degree, self.cap, self.again = degree, cap, again
        with monkeypatch.context() as patch:
            patch.setattr(_walks._Slow, "_plan", fixed)
            values, _, _ = _walks.leading(graph, 30)
        np.testing.assert_allclose(values[:30], expected[1:31], rtol=0, atol=1e-6)


def test_vectors_carried_by_a_walk(cp):
    from rheon import _walks

    x = _curve(3001, 2.0)
    graph = _walks.Graph(cp, upload(cp, x), 0.0)
    h, order = _matrix(graph), graph.order.get()
    z = walk.probes(graph.n, 7)[order]
    assert np.max(abs(_walks.random(cp, graph.n, graph.order, 7).get() - z)) < 1e-6
    assert np.max(abs(_walks.random(cp, graph.n, graph.order, 7, dtype=np.float64).get() - z)) < 1e-13
    np.testing.assert_allclose(graph.square, np.sum(h.data**2), rtol=1e-6)
    s = graph.stationary.get()
    start = z - np.outer(s, s @ z)
    before, now, series = start, h @ start, [np.sum(start**2, axis=0)]
    for _ in range(22):
        series.append(np.sum(start * now, axis=0))
        before, now = now, 2 * (h @ now) - before
    carried = _walks.Carried(graph, upload(cp, z))
    carried.go(4)
    np.testing.assert_allclose(carried.go(22), series, rtol=0, atol=1e-6 * graph.n)
    np.testing.assert_allclose(carried.go(9), series[:10], rtol=0, atol=1e-6 * graph.n)


@pytest.mark.parametrize("scale,centers", [(0.0, True), (1.0, False), (2.0, True)])
def test_comparison_of_both_views(cp, scale, centers):
    n = 5009
    fast = support._Comparison(project(_curve(n, scale)), "cuda")
    fast.centers = Condition(np.random.default_rng(4).dirichlet([1, 2, 1], n), 0.5) if centers else None
    slow = copy(fast)
    slow.device = "cpu"
    for _ in range(2):
        a, b = fast.refine(), slow.refine()
        assert fast.views is None and fast.carried is not None              # the device did it
        assert a.active == b.active and abs(a.modes - b.modes) <= 1
        for key in ("bits", "common", "nuisance_share", "effective_rank"):
            np.testing.assert_allclose(getattr(a, key), getattr(b, key), rtol=1e-4, atol=1e-4)
        # Single precision leaves a little more room for what is not known.
        for key in ("lower", "upper"):
            np.testing.assert_allclose(getattr(a, key), getattr(b, key), rtol=1e-3, atol=0.2 * (b.upper - b.lower) + 1e-3)
        for x, y in zip(fast.carried, slow.carried):
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-6 * np.max(abs(y)))


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_cells_along_two_axes_show_no_exposure(cp, device, monkeypatch):
    """There is no contrast to carry along, nor any center."""
    x = np.random.default_rng(6).uniform(-1, 1, (5009, 2))
    plain = support._Comparison(project(x), "cpu")
    first = plain.refine()
    monkeypatch.setattr(support, "LARGE", 1000)
    large = support._Comparison(project(x), device)
    assert not len(large.prepared[1].inverse) and large.centers is None
    second = large.refine()
    assert large.views is None and plain.views is not None
    np.testing.assert_allclose(second.bits, first.bits, rtol=1e-3, atol=2e-3)


def test_what_the_device_cannot_tell_is_left_to_the_host(cp, monkeypatch):
    from rheon import _walks

    current = support._Comparison(project(_curve(5009, 1.0)), "cuda")
    before = copy(current)
    before.device = "cpu"

    def fail(*args):
        raise _walks.Unresolved

    monkeypatch.setattr(_walks, "leading", fail)
    assert _walks.paired(cp, current, current.count) is None and current.carried is None
    np.testing.assert_allclose(current.refine().bits, before.refine().bits, rtol=1e-9)


def test_parts_of_a_graph_are_found(cp):
    from rheon import _walks

    x = _curve(2500, 1.0, 4)
    x[:, 1] += 1e3 * (np.arange(len(x)) % 3)
    graph = _walks.Graph(cp, upload(cp, x), 0.0)
    count, label = connected_components(_matrix(graph), directed=False)
    assert count == graph.parts == 3
    still = host(graph.still())
    assert np.all(np.count_nonzero(still, axis=1) == 1)
    np.testing.assert_allclose(_matrix(graph) @ still, still, atol=1e-6)
    np.testing.assert_allclose(still @ graph.share, graph.stationary.get(), atol=1e-14)
