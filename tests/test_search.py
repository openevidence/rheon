"""Both searches on the host find the true nearest neighbors, whatever the cells are."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from rheon import _search
from rheon.graph import mesh, nearest, tract_size


def _cells(kind, n, d):
    rng = np.random.default_rng([n, d])
    x = rng.standard_normal((n, d)) * np.linspace(3, 1, d)
    if kind == "islands":
        x += rng.normal(0, 6, (30, d))[rng.integers(0, 30, n)]
    elif kind == "lattice":
        x = np.round(x)
    elif kind == "copies":
        x = x[rng.integers(0, n // 3, n)]
    elif kind == "far":
        x += 1e6 * rng.integers(0, 3, (n, 1))
    elif kind == "outlier":
        x[0] += 1e8
    elif kind == "same":
        x[:] = x[0]
    elif kind == "line":
        x = np.outer(np.sort(rng.random(n)), np.ones(d)) + 1e-9 * x
    return x


def _all_pairs(x, query, k, rows):
    """The nearest cells of every query. If it is a cell itself, `rows` tells which one, and it is left out."""
    index, square = np.empty((len(query), k), dtype=int), np.empty((len(query), k))
    for i, q in enumerate(query):
        d = np.sum((x - q)**2, axis=1)
        if rows is not None:
            d[rows[i]] = np.inf
        index[i] = np.lexsort((np.arange(len(x)), d))[:k]
        square[i] = d[index[i]]
    return index, square


@pytest.mark.parametrize("kind", ["noise", "islands", "lattice", "copies", "far", "outlier", "same", "line"])
@pytest.mark.parametrize("n, d", [(60, 3), (2500, 25)])
def test_searches_against_all_pairs(kind, n, d, monkeypatch):
    """However many neighbors are asked for, and whether the radius of one with a larger or a smaller number is asked for as well."""
    x = _cells(kind, n, d)
    tree, some = cKDTree(x, leafsize=_search.LEAF), np.linspace(0, n - 1, 60).astype(int)
    for count, rank in ((1, 1), (17, 58), (58, 17)):
        for own in (True, False):
            query = None if own else _cells(kind, 300, d)
            rows = some if own else np.arange(300)
            index, square = _all_pairs(x, x[rows] if own else query, max(count, rank), rows if own else None)
            for space in (_search.SPACE, 0):            # for all finds together, or part by part
                monkeypatch.setattr(_search, "SPACE", space)
                found, distance, last = _search.Products(x, count, rank, query, tree).solve()
                np.testing.assert_array_equal(found[rows], index[:, :count])
                np.testing.assert_allclose(distance[rows], square[:, :count], rtol=1e-12, atol=1e-12 * square.max())
                np.testing.assert_allclose(last[rows], square[:, rank - 1], rtol=1e-12, atol=1e-12 * square.max())
            found, distance = _search.by_tree(x, count, query, tree)
            np.testing.assert_allclose(distance[rows], square[:, :count], rtol=1e-12, atol=1e-12 * square.max())
            if kind in ("noise", "islands", "outlier"):
                # Elsewhere the tree may take any of several as far as the last one.
                np.testing.assert_array_equal(found[rows], index[:, :count])


@pytest.mark.parametrize("scale", [2.0**-300, 2.0**300])
def test_products_have_no_scale(scale):
    x = _cells("islands", 3000, 12)
    (index, square, last), (again, other, end) = (_search.Products(x * by, 20, 90, None, cKDTree(x * by, leafsize=_search.LEAF)).solve() for by in (1.0, scale))
    np.testing.assert_array_equal(index, again)
    np.testing.assert_allclose(other / scale**2, square, rtol=1e-12)
    np.testing.assert_allclose(end / scale**2, last, rtol=1e-12)


def test_a_radius_that_is_too_small_is_found_out(monkeypatch):
    """The first radii hold hardly any cells."""
    x, guess = _cells("noise", 3000, 10), _search.Products._guess
    monkeypatch.setattr(_search.Products, "_guess", lambda self, rows, rank: guess(self, rows, max(1, rank // 8)))
    index, _, _ = _search.Products(x, 64, 64, None, cKDTree(x, leafsize=_search.LEAF)).solve()
    some = np.arange(0, 3000, 40)
    np.testing.assert_array_equal(index[some], _all_pairs(x, x[some], 64, some)[0])


@pytest.mark.parametrize("kind", ["islands", "line"])
def test_the_quicker_search_is_taken(kind, monkeypatch):
    """A tree where it can leave out most cells, products elsewhere. In all cases the neighbors come in the order of the rows."""
    n, taken = 3000, []
    x = _cells("noise" if kind == "islands" else "line", n, 20)
    for name in ("Products", "by_tree"):
        way = getattr(_search, name)
        monkeypatch.setattr(_search, name, lambda *args, name=name, way=way: taken.append(name) or way(*args))
    some = np.arange(50)
    for rank in (mesh(n), tract_size(n)):
        index, square, far = nearest(x, mesh(n), radius_at=rank)
        expected, distance = _all_pairs(x, x[some], rank, some)
        np.testing.assert_array_equal(index[some], expected[:, :mesh(n)])
        np.testing.assert_allclose(square[some], distance[:, :mesh(n)], rtol=1e-12)
        np.testing.assert_allclose(far[some], distance[:, -1], rtol=1e-12)
    assert set(taken) == {"Products" if kind == "islands" else "by_tree"}
    for step in (7, 60):            # many, or so few that all others are looked at
        index, square = nearest(x, 5, x[::step] + 0.01)
        np.testing.assert_array_equal(index, _all_pairs(x, x[::step] + 0.01, 5, None)[0])


def test_distant_queries_beyond_single_precision_range_remain_exact():
    rng = np.random.default_rng(11)
    x = rng.standard_normal((120, 30))
    q = np.vstack([rng.standard_normal((3, 30)), np.full((2, 30), 1e20), -np.full((1, 30), 1e40)])
    q[3, 0] += 5.0
    index, square, last = _search.Products(x, 5, 12, q, None).solve()
    assert np.all((0 <= index) & (index < len(x)))
    for r in range(3):
        d2 = ((x - q[r]) ** 2).sum(axis=1)
        order = np.argsort(d2)
        np.testing.assert_array_equal(index[r], order[:5])
        np.testing.assert_allclose(square[r], d2[order[:5]], rtol=1e-12)
        assert last[r] == pytest.approx(d2[order[11]], rel=1e-12)
    assert np.all(np.isfinite(square[:5])) and np.all(np.isfinite(last[:5]))
