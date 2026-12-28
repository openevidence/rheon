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


def test_safe_domain_exit():
    from rheon._contacts import accelerated

    x = np.zeros((257, 3))
    assert accelerated(x, x, 20, 1025, True) is None
    with pytest.raises(ValueError):
        accelerated(x, x[:, :-1], 20, 24, False)
    wide = np.ones((167, 129))
    query = wide[:3]
    actual = nearest(wide, 5, query, radius_at=7, device="cuda")
    for a, b in zip(actual, _reference(wide, query, 5, 7), strict=True):
        np.testing.assert_array_equal(a, b)


def _require_cuda():
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.is_hip or not cp.is_available():
        pytest.skip("CUDA not present")
    if int(cp.cuda.Device().compute_capability) < 80:
        pytest.skip("Signed-byte matrix instructions not present")


def _search_by(monkeypatch, way):
    """Compare all pairs, or look into boxes even where that takes longer. Return the trees that are built."""
    from rheon._near import Tree

    built, of = [], Tree.of
    if way == "pairs":
        monkeypatch.setattr(Tree, "of", lambda *args: None)
    else:
        def traced(*args):
            tree = of(*args)
            built.append(tree is not None)
            return tree
        monkeypatch.setattr(Tree, "of", traced)
        monkeypatch.setattr(Tree, "within", lambda *args: 0.0)
    return built


@pytest.mark.parametrize("way", ["pairs", "boxes"])
@pytest.mark.parametrize("d, k, s", [(1, 20, 32), (13, 73, 448), (50, 81, 1000), (128, 20, 7)])
def test_integer_screen(monkeypatch, d, k, s, way):
    _require_cuda()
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
    assert built == ([] if way == "pairs" else 2 * [2 * max(k, s) + 1 < len(x)])


@pytest.mark.parametrize("kind", ["plane", "lattice", "copies", "far", "dense", "outlier"])
def test_boxes_exclude_no_neighbor(monkeypatch, kind):
    """Single precision only proposes cells. Ties, copies, a shift by far more than the width and groups much denser than the rest change nothing."""
    _require_cuda()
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


def test_exact_overflow_and_plain_result(monkeypatch):
    _require_cuda()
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


def test_private_pool_emptied(monkeypatch):
    _require_cuda()
    import cupy as cp

    pool = cp.cuda.MemoryPool()
    monkeypatch.setattr(cp.cuda, "MemoryPool", lambda: pool)
    x = np.random.default_rng(714).normal(size=(397, 3))
    for _ in range(2):
        nearest(x, 21, radius_at=71, device="cuda")
        assert pool.used_bytes() == pool.total_bytes() == 0


def test_gpu_fallback_high_dim_and_large_k_avoids_single_threaded_direct(monkeypatch):
    import rheon._contacts as contacts_mod
    from rheon.graph import nearest

    def _forbid_direct(*args, **kwargs):
        raise AssertionError("nearest(device='cuda') must not fall back to single-threaded _contacts.direct")

    monkeypatch.setattr(contacts_mod, "accelerated", lambda *a, **kw: None)
    monkeypatch.setattr(contacts_mod, "direct", _forbid_direct)

    rng = np.random.default_rng(7)
    # 1. d = 256 (> 128 column limit of accelerated CUDA kernel)
    X_hi = rng.normal(size=(64, 256))
    i_cpu, d_cpu, r_cpu = nearest(X_hi, 8, device="cpu", radius_at=16)
    i_gpu, d_gpu, r_gpu = nearest(X_hi, 8, device="cuda", radius_at=16)
    np.testing.assert_array_equal(i_gpu, i_cpu)
    np.testing.assert_allclose(d_gpu, d_cpu, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(r_gpu, r_cpu, atol=1e-12, rtol=1e-12)

    # 2. k = 1025 (> 1024 neighbor limit of accelerated CUDA kernel), plus radius_at < k
    X_big = rng.normal(size=(1040, 6))
    i_c2, d_c2, r_c2 = nearest(X_big, 1025, device="cpu", radius_at=512)
    i_g2, d_g2, r_g2 = nearest(X_big, 1025, device="cuda", radius_at=512)
    np.testing.assert_array_equal(i_g2, i_c2)
    np.testing.assert_allclose(d_g2, d_c2, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(r_g2, r_c2, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("k,rank", [(91, 2225), (1025, 1025), (2113, 2219), (2113, 8)])
def test_multiple_rank_pages(monkeypatch, k, rank):
    _require_cuda()
    import cupy as cp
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


def test_torch_cuda_search_windowed_and_radius_at_exact_parity():
    import pytest
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch not available")
    if not torch.cuda.is_available():
        pytest.skip("PyTorch CUDA not available")
    from rheon.graph import _cuda_search, _cuda_windowed_self_search, nearest

    rng = np.random.default_rng(42)
    # 1. Exact radius_at > k parity vs CPU (incl. ties & duplicates!)
    x = rng.normal(size=(600, 12))
    x[10] = x[0]
    x[25] = x[0]
    i_cpu, d_cpu, f_cpu = nearest(x, 12, device="cpu", radius_at=45)
    i_gpu, d_gpu, f_gpu = _cuda_search(x, x, 12, True, radius_at=45)
    np.testing.assert_array_equal(i_gpu, i_cpu)
    np.testing.assert_allclose(d_gpu, d_cpu, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(f_gpu, f_cpu, rtol=1e-13, atol=1e-13)

    # 2. Windowed self-search parity on 20k 2D disc (triggers _cuda_windowed_self_search directly!)
    n2 = 20_000
    r = np.sqrt(rng.random(n2))
    th = rng.uniform(0.0, 2.0 * np.pi, n2)
    x2 = np.column_stack([r * np.cos(th), r * np.sin(th)])
    win = _cuda_windowed_self_search(x2, 16, 140)
    assert win is not None
    iw, dw, fw = win
    # Verify exact parity against CPU cKDTree on 200 random rows
    sample = rng.choice(n2, 200, replace=False)
    ic, dc, fc = nearest(x2, 16, device="cpu", radius_at=140)
    np.testing.assert_array_equal(iw[sample], ic[sample])
    np.testing.assert_allclose(dw[sample], dc[sample], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(fw[sample], fc[sample], rtol=1e-13, atol=1e-13)


def test_gaps_cells_torch_cuda_exact_parity(monkeypatch):
    import pytest
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch not available")
    if not torch.cuda.is_available():
        pytest.skip("PyTorch CUDA not available")
    import rheon.gaps as G

    rng = np.random.default_rng(7)
    x = rng.normal(size=(9000, 6))
    basin = rng.integers(0, 4, size=9000, dtype=np.int64)
    noise = np.ones(6, dtype=np.float64)
    monkeypatch.setattr(G, "cuda_array", lambda dev: None)
    c_cpu, c_gpu = (G._Cells(x, noise, basin, device=device) for device in ("cpu", "cuda"))
    assert c_gpu._torch is not None and c_cpu._torch is None
    pt = x[123] + 0.1
    for count, own in ((400, [0, 2]), (500, [0, 1, 2]), (3, [3])):
        own = np.isin(np.arange(4), own)
        r_cpu, r_gpu = c_cpu.reach(pt, count, own), c_gpu.reach(pt, count, own)
        assert abs(r_cpu - r_gpu) <= 1e-12 * max(1.0, abs(r_cpu))
        np.testing.assert_array_equal(c_gpu.within(pt, r_gpu), c_cpu.within(pt, r_cpu))
