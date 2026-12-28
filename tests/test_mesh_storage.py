"""Expanded nominations recover the ordinary reversible graph."""
import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from rheon import graph
from rheon.geometry import EPS
from rheon.tables import host


def inputs():
    rng = np.random.default_rng(1531)
    a = rng.normal(size=(261, 11))
    b = rng.normal(size=(1523, 43))
    b /= np.linalg.norm(b, axis=1)[:, None]
    b[0] = 0.
    separated = np.vstack((a, a + 50.))
    return [a[:129], a[::-1, ::2], np.repeat(a, 3, axis=0), a*2.**-170,
            np.zeros((256, 1)), separated, b, rng.normal(size=(2537, 8))]


@pytest.mark.parametrize('x', inputs(), ids=['short', 'view', 'ties', 'tiny', 'same', 'apart', 'hub', 'far'])
def test_reversible_walk(cp, x):
    """Rows begin at multiples of four. What is left at the end of one has no weight."""
    from rheon._mesh import Nominations

    n, d = x.shape
    original = graph.neighborhood(x, device='cuda')
    h, degree = graph.normalized(graph.reversible(original), inplace=True)
    h.sort_indices()
    limit = (2*np.diff(h.indptr).max() + 32 + 2*d) * EPS
    with cp.cuda.Stream(non_blocking=True):
        use = Nominations.of(cp, x)
        assert use is not None and use.stride == original.stride
        ids = host(use.packed).reshape(n, use.k, 3) @ (1 << 8*np.arange(3))
        np.testing.assert_array_equal(ids, original.index)
        np.testing.assert_array_equal(use.cut, original.squared[:, -1])
        np.testing.assert_array_equal(np.flatnonzero(np.diff(use.shells[0])), original.tied)
        start, col, weight, mass, link = use.edges()
        start, col, weight = start.get(), col.get(), weight.get()
    assert np.all(start % 4 == 0)
    actual = sparse.csr_matrix((weight, col, start), shape=(n, n))
    left = np.repeat(np.arange(n), np.diff(start)) == col
    assert not np.any(weight[left]) and np.count_nonzero(~left) == h.nnz
    actual.eliminate_zeros()
    actual.sort_indices()
    np.testing.assert_array_equal(actual.indptr, h.indptr)
    np.testing.assert_array_equal(actual.indices, h.indices)
    np.testing.assert_allclose(actual.data, h.data, atol=0., rtol=limit)
    np.testing.assert_allclose(mass, degree, atol=0., rtol=limit)
    while np.any(link[link] != link):
        link = link[link]
    count, label = connected_components(h, directed=False)
    assert len(np.unique(link)) == count == len(np.unique(link + n*label))
    if d == 43:
        assert np.diff(h.indptr).max() > 1024


def test_packing_outside_integer_domain(cp):
    from rheon._mesh import Nominations

    for shape in [(54, 2), (203, 1025)]:
        assert Nominations.of(cp, np.zeros(shape)) is None


def test_private_storage(pool, cp):
    from rheon._mesh import Nominations
    from rheon.device import release_unused

    use = Nominations.of(cp, np.random.default_rng(65).normal(size=(1000, 3)))
    release_unused()
    assert use is not None and pool.total_bytes() == pool.used_bytes() < use.packed.nbytes + 512
