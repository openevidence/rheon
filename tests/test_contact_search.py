"""Two distance ranks against all query-reference pairs."""
import numpy as np
import pytest
from scipy.spatial.distance import cdist

from rheon.graph import nearest


def _reference(x, query, k, s):
    d2 = cdist(x if query is None else query, x, "sqeuclidean")
    if query is None:
        np.fill_diagonal(d2, np.inf)
    order = np.argsort(d2, axis=1, kind="stable")
    sorted_d2 = np.take_along_axis(d2, order, axis=1)
    return order[:, :k], sorted_d2[:, :k], sorted_d2[:, s - 1]


@pytest.mark.parametrize("query, rank", [(True, 101), (False, 7), (True, 557)])
def test_distant_rank_preserves_query_order_and_neighbor_count(query, rank):
    x = np.random.default_rng(812).normal(size=(557, 13))
    y = x[::-3] if query else None
    j, d, r = nearest(x, 21, query=y, radius_at=rank)
    i0, d0, r0 = _reference(x, y, 21, rank)
    np.testing.assert_array_equal(j, i0)
    np.testing.assert_allclose(d, d0, atol=0., rtol=20 * np.finfo(float).eps)
    np.testing.assert_allclose(r, r0, atol=0., rtol=20 * np.finfo(float).eps)


def test_invalid_radius_rank():
    x = np.zeros((131, 2))
    for s in (0, -1, len(x)):
        with pytest.raises(ValueError, match="rank"):
            nearest(x, 2, radius_at=s)
    with pytest.raises(TypeError):
        nearest(x, 2, radius_at=2.5)


def test_safe_domain_exit(cp):
    from rheon._contacts import accelerated

    x = np.zeros((257, 3))
    assert accelerated(x, x, 20, 1025, True) is None
    with pytest.raises(ValueError):
        accelerated(x, x[:, :-1], 20, 24, False)
    wide = np.ones((167, 1025))
    query = wide[:3]
    actual = nearest(wide, 5, query, radius_at=7, device="cuda")
    for a, b in zip(actual, _reference(wide, query, 5, 7), strict=True):
        np.testing.assert_array_equal(a, b)


def _search_by(monkeypatch, way):
    """Compare all pairs, or look into boxes even where that takes longer. Return the trees that are built."""
    from rheon._near import Tree

    built, of = [], Tree.of
    if way == "pairs":
        monkeypatch.setattr(Tree, "of", lambda *args, **options: None)
    else:
        def traced(*args, **options):
            tree = of(*args, **options)
            built.append(tree is not None)
            return tree
        monkeypatch.setattr(Tree, "of", traced)
        monkeypatch.setattr(Tree, "within", lambda *args: 0.0)
    return built


@pytest.mark.parametrize("way", ["pairs", "boxes"])
@pytest.mark.parametrize("d, k, s", [(1, 20, 32), (13, 73, 448), (50, 81, 1000), (128, 20, 7), (300, 20, 45), (1024, 9, 9)])
def test_integer_screen(cp, monkeypatch, d, k, s, way):
    from rheon._contacts import accelerated

    built = _search_by(monkeypatch, way)
    rng = np.random.default_rng(221)
    x = rng.normal(size=(1117, d))
    x[::3] = x[0]
    x[1] = np.nextafter(x[2], 0)
    shifted = x + 2. ** 38
    small = np.ldexp(x, -321)
    for ref, y in [(x, None), (x, x), (x, x[::-2]), (shifted, shifted[::7]),
                   (x[::-1, ::-1], None), (small, small[::3])]:
        candidate = accelerated(ref, ref if y is None else y, k, s, y is None)
        assert candidate is not None
        for a, b in zip(candidate, _reference(ref, y, k, s), strict=True):
            np.testing.assert_array_equal(a, b)
    assert built == ([] if way == "pairs" else 2 * [2 * max(k, s) + 1 < len(x) and d <= 128])


@pytest.mark.parametrize("kind", ["plane", "lattice", "copies", "far", "dense", "outlier"])
def test_boxes_exclude_no_neighbor(cp, monkeypatch, kind):
    """Single precision only proposes cells. Ties, copies, a shift by far more than the width and groups much denser than the rest change nothing."""
    from rheon import _near

    n, rng = 9001, np.random.default_rng(58)
    x = rng.normal(size=(n, 3))
    if kind == "lattice":
        x = rng.integers(0, 70, (n, 2)).astype(float)
    elif kind == "copies":
        x = np.repeat(x, 40, axis=0)[:n]
    elif kind == "far":
        x += 1e9
    elif kind == "dense":
        x[: n // 2] *= 1e-8
    elif kind == "outlier":
        x[:3] *= 1e8
    built = _search_by(monkeypatch, "boxes")
    monkeypatch.setattr(_near, "BLOCK_BYTES", 1 << 20)
    for k, s in ((14, 14), (55, 95), (300, 700)):
        found = nearest(x, k, radius_at=s, device="cuda")
        for a, b in zip(found, _reference(x, None, k, s), strict=True):
            np.testing.assert_array_equal(a, b)
    assert built == [True] * 3


@pytest.mark.parametrize("d", [20, 40])
def test_most_cells_are_looked_for_together(cp, monkeypatch, d):
    """With many axes as well as with few. One that is left over is looked for alone, which takes much longer."""
    from rheon._near import Tree

    rng = np.random.default_rng(3)
    t, x = rng.uniform(0, 1, 20000), 0.3 * rng.normal(size=(20000, d))
    x[:, :3] += 20 * np.column_stack((np.cos(5 * t), np.sin(5 * t), t))
    left, together = [], Tree._together
    monkeypatch.setattr(Tree, "_together", lambda *args: left.append(together(*args)) or left[-1])
    Tree.over(cp, x).search(20, 60)
    assert left and sum(map(len, left)) < 0.1 * len(x)


def test_exact_overflow_and_plain_result(cp, monkeypatch):
    from rheon import _contacts

    # Every pair survives both proofs. The workspace cannot hold all
    # candidates for the requested rows, so the search has to subdivide.
    monkeypatch.setattr(_contacts, "BLOCK_BYTES", 1 << 16)
    x = np.zeros((533, 3))
    expected = _reference(x, None, 21, 147)
    for call in [nearest(x, 21, radius_at=147, device="cuda"),
                 nearest(x, 21, device="cuda")]:
        for a, b in zip(call, expected[:len(call)], strict=True):
            np.testing.assert_array_equal(a, b)
    extreme = np.ldexp(np.arange(533).reshape(-1, 1).astype(float), -500)
    assert _contacts.accelerated(extreme, extreme, 21, 147, True) is None


@pytest.mark.parametrize("k,rank", [(91, 2225), (1025, 1025), (2113, 2219), (2113, 8)])
def test_multiple_rank_pages(cp, monkeypatch, k, rank):
    from rheon import _contacts

    monkeypatch.setattr(_contacts, "BLOCK_BYTES", 1 << 16)
    rng = np.random.default_rng(740)
    for x in (rng.standard_normal((2461, 9)), np.zeros((2461, 9))):
        q = x[::-37]
        with cp.cuda.Stream(non_blocking=True):
            out = _contacts.accelerated(x, q, k, rank, False)
        assert out is not None
        for a, b in zip(out, _reference(x, q, k, rank), strict=True):
            np.testing.assert_array_equal(a, b)


def test_private_pool_emptied(pool):
    x = np.random.default_rng(714).normal(size=(397, 3))
    for _ in range(2):
        nearest(x, 21, radius_at=71, device="cuda")
        assert pool.used_bytes() == pool.total_bytes() == 0


@pytest.mark.parametrize("n, d, k, rank", [(64, 256, 8, 16), (1040, 6, 1025, 512), (300, 1200, 8, 90)])
def test_what_the_device_does_not_find_the_host_does(monkeypatch, n, d, k, rank):
    import rheon._contacts as contacts

    x = np.random.default_rng(7).normal(size=(n, d))
    expected = nearest(x, k, radius_at=rank)
    monkeypatch.setattr(contacts, "accelerated", lambda *args, **options: None)
    for a, b in zip(nearest(x, k, radius_at=rank, device="cuda"), expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_a_device_without_integer_products_looks_into_boxes(cp, monkeypatch):
    from rheon import _contacts

    class Older(cp.cuda.Device):
        compute_capability = "75"

    x = np.random.default_rng(3).normal(size=(3000, 12))
    monkeypatch.setattr(cp.cuda, "Device", Older)
    monkeypatch.setattr(_contacts, "_device_search", None)
    for a, b in zip(_contacts.accelerated(x, x, 20, 55, True), _reference(x, None, 20, 55), strict=True):
        np.testing.assert_array_equal(a, b)
    assert _contacts.accelerated(x, x[:7], 20, 55, False) is None
