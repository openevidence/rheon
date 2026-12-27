import numpy as np
import pytest
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.sparse import csgraph

from rheon.graph import nearest, neighborhood, tract_size, transport


@pytest.mark.parametrize("d", [1, 2, 17])
def test_transfer_and_nearest(d):
    rng = np.random.default_rng(918)
    x = rng.normal(size=(201, d))
    x[100:] += 20
    x[-1] += 80
    n, k = len(x), tract_size(len(x))
    idx, sq = nearest(x, k)
    cost = cdist(x, x, "sqeuclidean")
    np.fill_diagonal(cost, np.inf)
    assert np.array_equal(idx, np.argsort(cost, axis=1)[:, :k])
    assert np.allclose(sq, np.sort(cost, axis=1)[:, :k])
    idx, sq = nearest(x, k, x)
    assert np.array_equal(idx[:, 0], np.arange(n))
    assert np.all(sq[:, 0] == 0)
    t = transport(x, neighborhood(x, k))
    assert t.components > 1
    assert csgraph.connected_components(t.weight)[0] == 1
    assert np.allclose(t.p @ np.ones(n), 1)
    assert np.allclose(t.symmetric @ np.sqrt(t.degree), np.sqrt(t.degree))


def test_fractional_shell():
    theta = np.arange(111) * 2 * np.pi / 111
    x = np.column_stack((np.cos(theta), np.sin(theta)))
    local = neighborhood(x, 9)
    assert np.all(np.diff(local.directed.indptr) == 10)
    assert np.allclose(np.sort(local.directed.toarray(), axis=1)[:, -10],
                       np.exp(-1) / 2)
    assert np.array_equal(neighborhood(np.zeros((40, 4)), 8).directed.diagonal(), np.zeros(40))


def test_identical_rows():
    x = np.repeat([[1.0], [2.0], [3.0]], 30, axis=0)
    h = neighborhood(x, 9)
    assert np.allclose(h.directed.sum(axis=1), 9)
    t = transport(x, h)
    assert t.components == 3
    assert csgraph.connected_components(t.p)[0] == 1


@pytest.mark.parametrize("clusters", [2, 3, 5, 17])
def test_component_interfaces(clusters):
    from rheon.graph import _interfaces

    rng = np.random.default_rng(192)
    labels = rng.integers(clusters, size=323)
    x = rng.normal(size=(len(labels), 6)) + 6 * labels[:, None]
    local = neighborhood(x, tract_size(len(x)))
    i, j, d = _interfaces(x, labels, clusters, local)
    cost = cdist(x, x, "sqeuclidean")
    cost[labels[:, None] == labels[None, :]] = np.inf
    for c in range(clusters):
        assert labels[i[c]] == c and labels[j[c]] != c
        assert cost[i[c], j[c]] == np.min(cost[labels == c])
        # Tree distances pass through one sqrt and square.
        np.testing.assert_array_max_ulp(cost[i[c], j[c]], d[c], maxulp=2)


def test_singleton_search_is_linear(monkeypatch):
    import rheon.graph as graph

    rng = np.random.default_rng(213)
    x = rng.normal(size=(321, 13))
    x[-1] += 1000
    labels = np.zeros(len(x), int)
    labels[-1] = 1
    local = neighborhood(x, tract_size(len(x)))
    sizes = []

    def measured(a, b, metric):
        sizes.append(len(a) * len(b))
        return cdist(a, b, metric)

    monkeypatch.setattr(graph, "cdist", measured)
    graph._interfaces(x, labels, 2, local)
    assert sum(sizes) <= len(x)


def test_empirical_average_tied_boundary():
    n, k = 33, 7
    theta = np.arange(n) * 2 * np.pi / n
    x = np.column_stack((np.cos(theta), np.sin(theta)))
    local = neighborhood(x, k)
    assert np.allclose(local.average(np.ones(n)), 1.0)
    field = np.arange(n)**2
    expected = sum(np.roll(field, i) + np.roll(field, -i) for i in (1, 2, 3))
    expected = (expected + (np.roll(field, 4) + np.roll(field, -4))/2) / k
    assert np.allclose(local.average(field), expected)
    assert np.allclose(local.average(x)[:, 0], local.average(x[:, 0]))


def test_transfer_atom_and_singleton():
    from rheon.graph import reversible

    x = np.zeros((65, 2))
    x[-1] = [0.5, 0.25]
    local = neighborhood(x, tract_size(len(x)))
    w = reversible(local)
    assert np.all(w.sum(axis=1) > 0)
    assert np.isclose(np.sum(w[-1].data), np.exp(-2) * local.index.shape[1]/2)
    assert np.allclose(local.average(np.ones(len(x))), 1)


def test_an_open_place_of_a_ring_gets_one_link():
    from rheon.graph import _kernel, closed

    n = 60
    phase = 2 * np.pi * (np.arange(n) + 0.5) / n
    x = np.c_[np.cos(phase), np.sin(phase)]
    at = np.arange(n)
    ring = sparse.csr_matrix((np.ones(n), (at, (at + 1) % n)), shape=(n, n))
    ring = (ring + ring.T).tocsr()
    radius = np.full(n, 0.15)
    assert (closed(x, ring, radius, [phase]) != ring).nnz == 0
    # The cells need not be in the order of the ring, and others lie beside it.
    by = np.random.default_rng(0).permutation(n + 5)
    y, angle = np.vstack([x, np.random.default_rng(1).normal(size=(5, 2)) + 9])[by], np.r_[phase, np.full(5, np.nan)][by]
    place = np.argsort(by)
    for gaps in ([(20, 21)], [(59, 0)], [(10, 11), (40, 41)]):
        a, b = place[np.array(gaps)].T
        full = sparse.block_diag([ring, sparse.csr_matrix(np.ones((5, 5)))]).tocsr()[by][:, by].tolil()
        full[a, b] = full[b, a] = 0.0
        opened = full.tocsr()
        opened.eliminate_zeros()
        result = closed(y, opened, np.full(n + 5, 0.15), [angle])
        added = (result - opened).tocoo()
        assert {tuple(sorted(e)) for e in zip(added.row[added.data > 0], added.col[added.data > 0])} == {tuple(sorted(e)) for e in zip(a, b)}
        assert np.allclose(added.data[added.data > 0], _kernel(((y[a[0]] - y[b[0]])**2).sum(), 0.15, 0.15))
