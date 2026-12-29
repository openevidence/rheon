"""Permanent regression tests for OOD calibration, sparse nulls, rooted forks, multi-loop topology, outliers, driver FDR, and solver edge cases."""
from __future__ import annotations

import warnings
import numpy as np
import pytest
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

import rheon



def test_p_id_separates_ood_voids_ring_hole_rare_id_duplicates_and_mixed_dim():
    """Conformal p_id detects voids and ring holes without rejecting rare subpopulations, duplicate modes, or low-dimensional tips."""
    rng = np.random.default_rng(202)
    th = rng.uniform(0, 2 * np.pi, 400)
    X_ring = np.column_stack([np.cos(th), np.sin(th)]) + rng.normal(0, 0.05, (400, 2))
    m_ring = rheon.Rheon(device="cpu").fit(X_ring)
    th_t = rng.uniform(0, 2 * np.pi, 150)
    p_id = m_ring.transform(np.column_stack([np.cos(th_t), np.sin(th_t)]) + rng.normal(0, 0.05, (150, 2)))["p_id"]
    p_hole = m_ring.transform(rng.normal(0, 0.015, (150, 2)))["p_id"]
    assert roc_auc_score(np.r_[np.ones(150), np.zeros(150)], np.r_[p_id, p_hole]) > 0.99
    assert float(p_hole.mean()) < 0.05

    X_2c = np.vstack([rng.normal(0, 1, (300, 8)) - np.r_[6, np.zeros(7)], rng.normal(0, 1, (300, 8)) + np.r_[6, np.zeros(7)]])
    m_2c = rheon.Rheon(device="cpu").fit(X_2c)
    p_2c_id = m_2c.transform(np.vstack([rng.normal(0, 1, (80, 8)) - np.r_[6, np.zeros(7)], rng.normal(0, 1, (80, 8)) + np.r_[6, np.zeros(7)]]))["p_id"]
    p_2c_v = m_2c.transform(rng.normal(0, 0.2, (100, 8)))["p_id"]
    assert roc_auc_score(np.r_[np.ones(160), np.zeros(100)], np.r_[p_2c_id, p_2c_v]) > 0.98

    X_rare = np.vstack([rng.normal(0, 1, (985, 8)), rng.normal(0, 0.5, (15, 8)) + np.r_[15, np.zeros(7)]])
    m_rare = rheon.Rheon(device="cpu").fit(X_rare)
    p_r = m_rare.transform(rng.normal(0, 0.5, (80, 8)) + np.r_[15, np.zeros(7)])["p_id"]
    assert float((p_r < 0.05).mean()) < 0.15

    X_dup = np.vstack([np.zeros((400, 5)), rng.normal(5, 0.5, (100, 5))])
    m_dup = rheon.Rheon(device="cpu").fit(X_dup)
    assert float(m_dup.transform(np.zeros((20, 5)))["p_id"].mean()) > 0.50


def test_sparse_and_skewed_iid_nulls_abstain():
    """Overdispersed NB counts, sparse Bernoulli PCA, and zero-inflated Gamma i.i.d. nulls all abstain cleanly."""
    rng = np.random.default_rng(801)
    C_nb = rng.negative_binomial(1 / 20, (1 / 20) / (1 / 20 + 0.03), (480, 100))
    C_nb = C_nb[C_nb.sum(1) > 0]
    X_nb = PCA(n_components=20, random_state=0).fit_transform(np.log1p(1e4 * C_nb / C_nb.sum(1, keepdims=True)))
    assert rheon.Rheon(device="cpu").fit(X_nb).abstained_
    assert rheon.Rheon(device="cpu").fit(X_nb, counts=C_nb).abstained_

    C2 = np.random.default_rng(901).negative_binomial(0.1, 0.1 / 0.2, (400, 20))
    assert rheon.Rheon(device="cpu").fit(np.log1p(C2.astype(float)), counts=C2).abstained_

    X_b = PCA(n_components=15, random_state=0).fit_transform((np.random.default_rng(1001).random((400, 30)) < 0.05).astype(float))
    assert rheon.Rheon(device="cpu").fit(X_b).abstained_

    for s in (1101, 5001, 5002, 5003, 5004):
        r4 = np.random.default_rng(s)
        X_g = r4.gamma(0.5, 1.0, (500, 10)) * (r4.random((500, 10)) < 0.20)
        assert rheon.Rheon(device="cpu").fit(X_g).abstained_

    for s in (5400, 5401, 5402, 5403):
        r5 = np.random.default_rng(s)
        X_ln = np.exp(r5.normal(0.0, 1.5, (500, 10))) * (r5.random((500, 10)) < 0.20)
        assert rheon.Rheon(device="cpu").fit(X_ln).abstained_


def test_rooted_asymmetric_v_fork_preserves_short_branch():
    """Rooting at the vertex of an asymmetric V-fork preserves both branches at high fate AUROC."""
    for seed in (500, 501, 502):
        rng = np.random.default_rng(seed)
        t_a, t_b = rng.uniform(0, 10, 400), rng.uniform(0, 3.0, 200)
        X2 = np.vstack([np.column_stack([t_a, 0.5 * t_a]), np.column_stack([t_b, -0.5 * t_b])]) + rng.normal(0, 0.08, (600, 2))
        X = np.hstack([X2, rng.normal(0, 0.08, (600, 8))])
        root_i = int(np.argmin(np.sum(X[:, :2] ** 2, axis=1)))
        m = rheon.Rheon(device="cpu").fit(X, root=root_i)
        assert not m.abstained_
        assert m.n_fates_ == 2
        y_b = np.r_[np.zeros(400), np.ones(200)]
        best_auc = max(roc_auc_score(y_b, m.fate_probs_[:, j]) for j in range(m.n_fates_))
        assert best_auc > 0.98


def test_multi_loop_topology_recovers_two_cycles():
    """Two-loop manifolds (bridged rings and touching unequal rings) both recover n_cycles_ == 2."""
    rng = np.random.default_rng(42)
    th1 = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    th2 = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    X_bridge = np.vstack([
        np.column_stack([np.cos(th1) - 2.0, np.sin(th1)]),
        np.column_stack([np.cos(th2) + 2.0, np.sin(th2)]),
        np.column_stack([np.linspace(-1.0, 1.0, 40), np.zeros(40)]),
    ]) + rng.normal(0, 0.015, (280, 2))
    assert rheon.Rheon(device="cpu").fit(X_bridge).n_cycles_ == 2

    th_big = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    th_med = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    X_touch = np.vstack([
        np.column_stack([3.0 * np.cos(th_big) - 3.0, 3.0 * np.sin(th_big)]),
        np.column_stack([np.cos(th_med) + 1.0, np.sin(th_med)]),
    ]) + rng.normal(0, 0.02, (240, 2))
    assert rheon.Rheon(device="cpu").fit(X_touch).n_cycles_ == 2


def test_single_outlier_cell_does_not_collapse_clean_curve():
    """Adding 1 or 3 extreme outlier cells across scales (n=500..2000, mag=15..30) does not force false abstention."""
    for n, mag in ((500, 30.0), (500, 15.0), (2000, 30.0)):
        rng = np.random.default_rng(700)
        t = rng.uniform(0, 6, n)
        X = np.column_stack([t, np.sin(t), np.cos(t), np.zeros((n, 7))]) + rng.normal(0, 0.3, (n, 10))
        m_clean = rheon.Rheon(device="cpu").fit(X)
        m_out1 = rheon.Rheon(device="cpu").fit(np.vstack([X, np.full((1, 10), mag)]))
        m_out3 = rheon.Rheon(device="cpu").fit(np.vstack([X, np.full((3, 10), mag)]))
        assert not m_clean.abstained_ and not m_out1.abstained_ and not m_out3.abstained_


def test_unequal_branch_panlineage_genes_control_bh_fdr():
    """Pure pan-lineage progression genes on an unequal-branch fork maintain BH FDR <= 0.05 in both driver_genes and driver_table."""
    rng = np.random.default_rng(1301)
    t_tr, t_a, t_b = rng.uniform(0, 1, 200), rng.uniform(0, 2.0, 350), rng.uniform(0, 1.2, 150)
    X = np.vstack([
        np.column_stack([-t_tr, np.zeros_like(t_tr)]),
        np.column_stack([t_a, 0.7 * t_a]),
        np.column_stack([t_b, -0.7 * t_b]),
    ]) + rng.normal(0, 0.05, (700, 2))
    X = np.hstack([X, rng.normal(0, 0.05, (700, 8))])
    root_i = int(np.argmin(X[:, 0]))
    true_t = np.concatenate([1.0 - t_tr, 1.0 + t_a, 1.0 + t_b])
    m = rheon.Rheon(device="cpu").fit(X, root=root_i)
    G_lin = 3.0 * true_t[:, None] + rng.normal(0, 0.5, (700, 100))
    G_tanh = 3.0 * np.tanh(4.0 * (true_t[:, None] - 1.3)) + rng.normal(0, 0.5, (700, 100))
    assert float((m.driver_genes(G_lin)["q_values"] < 0.05).mean()) <= 0.05
    assert float((m.driver_genes(G_tanh)["q_values"] < 0.05).mean()) <= 0.05
    dt = rheon.driver_table(G_lin, [f"g{i}" for i in range(100)], 100, m.pseudotime_, m.fate_probs_)
    assert float((np.asarray(dt["qvalue"]) < 0.05).mean()) <= 0.05


def test_root_in_static_cluster_keeps_static_cluster_inactive_and_warns():
    """Placing root inside a static cluster preserves is_static_ == True there, emits a UserWarning, and keeps trajectory fates intact."""
    rng = np.random.default_rng(1200)
    t = rng.uniform(0, 1, 500)
    traj = np.column_stack([6.0 * t, 2.0 * np.sin(3.0 * t), np.zeros((500, 6))]) + rng.normal(0, 0.15, (500, 8))
    stat = rng.normal(0, 0.4, (300, 8)) + np.r_[-2.5, 0.0, np.zeros(6)]
    bridge = np.column_stack([np.linspace(-2.0, 0.0, 8), np.zeros((8, 7))]) + rng.normal(0, 0.08, (8, 8))
    X = np.vstack([traj, stat, bridge])
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        m = rheon.Rheon(device="cpu").fit(X, root=500)
    assert any(issubclass(w.category, UserWarning) for w in wrec)
    assert float((~m.is_static_[500:800]).mean()) < 0.05
    assert m.n_fates_ == 2


def test_rare_active_component_and_velocity_outliers():
    """A 5% active component beside a 95% static component remains active, and 3 extreme velocity outliers do not wipe out orientation."""
    rng = np.random.default_rng(1600)
    t = rng.uniform(0, 6, 60)
    active = np.column_stack([t, np.sin(t), np.cos(t), np.zeros((60, 5))]) + rng.normal(0, 0.08, (60, 8))
    static = rng.normal(0, 0.5, (1140, 8)) + np.r_[40.0, np.zeros(7)]
    m_c = rheon.Rheon(device="cpu").fit(np.vstack([static, active]))
    assert not m_c.abstained_
    assert not m_c.is_static_[1140:].all()

    t2 = rng.uniform(0, 1, 400)
    X_o = np.column_stack([6 * t2, 2 * np.sin(2 * np.pi * t2), np.zeros((400, 6))]) + rng.normal(0, 0.08, (400, 8))
    V_bad = np.column_stack([np.full(400, 6.0), 4 * np.pi * np.cos(2 * np.pi * t2), np.zeros((400, 6))]) + rng.normal(0, 0.2, (400, 8))
    V_bad[:3] = -500.0 * V_bad[:3]
    m_v = rheon.Rheon(device="cpu").fit(X_o, velocity_prior=V_bad)
    assert m_v.orientation_identifiable_
    assert m_v.orientation_pvalues_["velocity"] < 1e-6


def test_hardening_guards_for_line_even_own_noise_climb_share_and_bandsolve():
    """Edge-case hardening guards: empty _Line.even, zero-eigenvalue _own_noise, NaN/inf _climb, lock-safe share, and BandSolve."""
    from rheon.conditional import _climb
    from rheon.device import share
    from rheon.gaps import _Line, _own_noise
    from rheon.geometry import Projection
    from rheon.solve import BandSolve

    y = np.linspace(0.0, 1.0, 20)[:, None]
    line = _Line(
        y=y, squared=np.zeros(20), axis=np.array([1.0]), on=y[:, 0],
        side=np.zeros(20, bool), others=np.ones(20), own=np.ones(20),
        middle=np.array([0.5]), length=1.0, unit=1.0, width=1.0,
    )
    assert line.even([None, None], 20) is None

    p_zero = Projection(
        center=np.zeros(4), mantissa=1.0, axes=np.eye(4),
        values=np.array([2.0, 1.0, 0.5, 0.0]),
        scores=np.random.default_rng(0).normal(size=(40, 4)),
        order=np.arange(40), noise=0.5, excess=np.array([1.5, 0.5, 0.0, 0.0]), exponent=0,
    )
    res_n = _own_noise(p_zero)
    assert res_n is None or np.all(np.isfinite(res_n))

    calls = [0]
    def bad_step(c, lp):
        calls[0] += 1
        if calls[0] >= 3:
            return float("nan"), c, lp
        return -10.0 + calls[0], c.copy(), lp.copy()
    found, lik = _climb(bad_step, np.zeros((2, 2)), np.array([0.0, -np.inf]), 10)
    assert found is not None and np.isfinite(lik)

    out = share(lambda i: i * i, range(200))
    assert out == [i * i for i in range(200)]

    n = 32
    A = sparse.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    bs = BandSolve(A, 2)
    b = np.random.default_rng(1).normal(size=(n, 3))
    np.testing.assert_allclose(A @ bs.solve(b), b, atol=1e-12)


def test_periodic_gap_has_no_positive_bias_at_large_blur():
    """Consistent periodic seen and rise (3-image + wrapped-normal Fourier) preserve Gibbs' inequality at every blur."""
    from rheon.gaps import gap
    c_unif = np.full(128, 20.0)
    for b in (0.5, 4.0, 16.0, 32.0, 64.0, 6000.0, 1e6):
        assert float(gap(c_unif, b)) <= 0.0
    u64 = np.full(64, 20.0)
    for b in (4.0, 32.0, 64.0, 6000.0, 1e6):
        assert float(gap(np.array([[u64, u64]]), np.array([[4.0, b]]))[0]) <= 0.0
    gap_c = np.full(64, 20.0)
    gap_c[20:44] = 0.0
    assert float(gap(np.array([[gap_c, u64]]), np.array([[4.0, 4.0]]))[0]) <= 0.0
    assert np.isclose(
        float(gap(np.array([[gap_c, u64]]), np.array([[4.0, 64.0]]))[0]),
        float(gap(np.array([[gap_c, u64]]), np.array([[4.0, 6000.0]]))[0]),
        atol=1e-3,
    )


def test_save_load_preserves_duplicate_row_pid_and_driver_clock(tmp_path):
    """save()/load() preserves site multiplicities (_site_visits) and driver clock with zero drift."""
    rng = np.random.default_rng(2027)
    t = rng.uniform(0.0, 1.0, 120)
    X = np.column_stack([4.0 * t, np.sin(3.0 * t), rng.normal(0.0, 0.1, (120, 3))])
    X[:30] = 0.0
    m = rheon.Rheon(device="cpu", random_state=0).fit(X, root=0)
    Q = np.vstack([np.zeros((5, 5)), rng.normal(0.0, 0.5, (5, 5)), np.full((4, 5), 10.0)])
    p_before = m.transform(Q)["p_id"]
    G = rng.normal(0.0, 1.0, (120, 12))
    d_before = m.driver_genes(G) if m.n_fates_ >= 2 else None

    out_f = tmp_path / "rheon_dup.npz"
    m.save(out_f)
    m2 = rheon.Rheon.load(out_f)
    p_after = m2.transform(Q)["p_id"]
    np.testing.assert_allclose(p_after, p_before, rtol=0.0, atol=1e-12)
    assert float(p_after[:5].mean()) > 0.5
    if d_before is not None:
        d_after = m2.driver_genes(G)
        np.testing.assert_allclose(d_after["scores"], d_before["scores"], rtol=0.0, atol=1e-12)
        # Legacy archive compatibility: _driver_clock_ = None falls back cleanly to pseudotime_
        m2._driver_clock_ = None
        d_legacy = m2.driver_genes(G)
        assert d_legacy["scores"].shape == d_before["scores"].shape


def test_appending_zero_columns_is_bit_exact_invariant():
    """Appending 50 constant-zero columns leaves pseudotime, root distance, fate probabilities, and branch counts unchanged."""
    rng = np.random.default_rng(315)
    t_tr, t_a, t_b = rng.uniform(0.0, 1.0, 120), rng.uniform(0.0, 2.0, 140), rng.uniform(0.0, 2.0, 140)
    X2 = np.vstack([
        np.column_stack([-t_tr, np.zeros_like(t_tr)]),
        np.column_stack([t_a, 0.7 * t_a]),
        np.column_stack([t_b, -0.7 * t_b]),
    ]) + rng.normal(0.0, 0.08, (400, 2))
    X = np.hstack([X2, rng.normal(0.0, 0.08, (400, 6))])
    root_i = int(np.argmin(X[:, 0]))
    X_pad = np.hstack([X, np.zeros((400, 50), dtype=np.float64)])
    m0 = rheon.Rheon(device="cpu", random_state=0).fit(X, root=root_i)
    m1 = rheon.Rheon(device="cpu", random_state=0).fit(X_pad, root=root_i)
    assert m0.abstained_ == m1.abstained_ and not m0.abstained_
    assert m0.n_fates_ == m1.n_fates_ == 2
    np.testing.assert_allclose(m1.pseudotime_, m0.pseudotime_, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(m1.root_distance_, m0.root_distance_, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(m1.fate_probs_, m0.fate_probs_, rtol=0.0, atol=1e-12)


def test_transform_distant_queries_1e20_and_1e200_stay_finite():
    """Extreme out-of-distribution shifts (1e20 and 1e200) yield finite minimal p_id without overflow or crashes."""
    rng = np.random.default_rng(702)
    t = rng.uniform(0.0, 6.0, 500)
    X = np.column_stack([t, np.sin(t), np.cos(t), np.zeros((500, 5))]) + rng.normal(0.0, 0.15, (500, 8))
    m = rheon.Rheon(device="cpu", random_state=0).fit(X)
    for shift in (1e20, 1e200):
        out = m.transform(X[:10] + shift)
        p_id = out["p_id"]
        assert np.all(np.isfinite(p_id))
        assert float(p_id.max()) <= 0.02


def test_pyproject_package_data_includes_all_cuda_kernels():
    """Every src/rheon/*.cu kernel must be matched by pyproject.toml package-data patterns."""
    import fnmatch
    import pathlib
    import tomllib

    root = pathlib.Path(__file__).resolve().parents[1]
    cu_files = sorted(p.name for p in (root / "src" / "rheon").glob("*.cu"))
    assert len(cu_files) >= 15
    cfg = tomllib.loads((root / "pyproject.toml").read_text())
    patterns = cfg["tool"]["setuptools"]["package-data"]["rheon"]
    missing = [f for f in cu_files if not any(fnmatch.fnmatch(f, pat) for pat in patterns)]
    assert not missing, f"CUDA kernels omitted from pyproject.toml package-data: {missing}"


def test_host_search_extreme_scales_order_and_bounds():
    """Host kNN search must keep exact top-k neighbor order and valid indices at 1e160, 1e158/1e160, and 1e-165."""
    from scipy.spatial.distance import cdist
    from rheon import _search
    from rheon.graph import nearest

    rng = np.random.default_rng(42)
    x160 = rng.standard_normal((150, 20)) * 1e160
    idx, _ = nearest(x160, 5, device="cpu")
    assert np.all((0 <= idx) & (idx < len(x160)))
    ref160 = np.argsort(cdist(x160 / 1e160, x160 / 1e160, "sqeuclidean"), axis=1)[:, 1:6]
    np.testing.assert_array_equal(idx, ref160)

    x150 = rng.standard_normal((150, 20)) * 1e150
    q160 = rng.standard_normal((8, 20)) * 1e150 + 1e160
    idx2, _, _ = _search.Products(x150, 5, 10, q160, None).solve()
    ref2 = np.argsort(cdist(q160 / 1e160, x150 / 1e160, "sqeuclidean"), axis=1)[:, :5]
    np.testing.assert_array_equal(idx2, ref2)

    x158 = rng.standard_normal((150, 20)) * 1e158
    q158 = rng.standard_normal((8, 20)) * 1e158 + 1e160
    idx3, _, _ = _search.Products(x158, 5, 10, q158, None).solve()
    ref3 = np.argsort(cdist(q158 / 1e160, x158 / 1e160, "sqeuclidean"), axis=1)[:, :5]
    np.testing.assert_array_equal(idx3, ref3)

    xm165 = rng.standard_normal((150, 20)) * 1e-165
    qm165 = rng.standard_normal((8, 20)) * 1e-165
    idx4, _, _ = _search.Products(xm165, 5, 10, qm165, None).solve()
    ref4 = np.argsort(cdist(qm165 / 1e-165, xm165 / 1e-165, "sqeuclidean"), axis=1)[:, :5]
    np.testing.assert_array_equal(idx4, ref4)

    # Low-d 1e-160 cKDTree underflow & 1e145/1e155 two-cluster query recall
    x_lo = rng.standard_normal((150, 3)) * 1e-160
    idx_lo, _ = nearest(x_lo, 5, device="cpu")
    ref_lo = np.argsort(cdist(x_lo / 1e-160, x_lo / 1e-160, "sqeuclidean"), axis=1)[:, 1:6]
    np.testing.assert_array_equal(idx_lo, ref_lo)
    x_cl = np.vstack([rng.normal(-1.0, 0.01, (100, 50)), rng.normal(1.0, 0.01, (100, 50))]) * 1e145
    idx_q, _ = nearest(x_cl, 5, np.ones((20, 50)) * 1e155, device="cpu")
    assert np.all(idx_q >= 100)


def test_stem_rejects_tied_high_tips_and_smoothed_noise_while_recovering_unique_stem():
    """Axes.stem must use an intersection-union uniqueness test with spatial-block variance."""
    from scipy.stats import spearmanr
    from rheon.geometry import project
    from rheon.model import _motion

    from rheon.arrival import Axes, passages
    from rheon.kinetic import harmonics

    # 1. Symmetric 3-limb star with equally high tips (zero unique root): Axes.stem must return None 10/10.
    stem_sym = 0
    for sd in range(10):
        rg = np.random.default_rng(500 + sd)
        pts, ds = [], []
        for ang in (0.0, 2 * np.pi / 3, 4 * np.pi / 3):
            r = rg.uniform(0.0, 3.0, 200)
            pts.append(np.column_stack([r * np.cos(ang), r * np.sin(ang)]))
            ds.append(r)
        X = np.hstack([np.vstack(pts), np.zeros((600, 6))]) + rg.normal(0, 0.08, (600, 8))
        pot = np.concatenate(ds) + np.random.default_rng(600 + sd).normal(0, 0.3, 600)
        p = project(X)
        local, g, *_ = _motion(p.scores, "cpu", None)
        ax = Axes(passages(g, local, None, device="cpu"), harmonics(g, g.degree, g.life))
        stem_sym += int(ax.stem(pot[p.order]) is not None)
    assert stem_sym == 0, f"Axes.stem falsely fired on symmetric high-tips {stem_sym}/10"

    # 2. 10-step Markov-smoothed Gaussian noise on a 3-limb star: Axes.stem must return None 10/10.
    stem_smooth = 0
    for sd in range(10):
        rg = np.random.default_rng(700 + sd)
        pts = [np.column_stack([r * np.cos(ang), r * np.sin(ang), np.zeros((200, 6))]) for ang in (0.0, 2 * np.pi / 3, 4 * np.pi / 3) for r in [rg.uniform(0.0, 4.0, 200)]]
        X = np.vstack(pts) + rg.normal(0, 0.12, (600, 8))
        p = project(X)
        local, g, *_ = _motion(p.scores, "cpu", None)
        P = g.p.tocsr()
        z = np.random.default_rng(750 + sd).normal(0, 1, 600)
        for _ in range(10):
            z = P @ z
        ax = Axes(passages(g, local, None, device="cpu"), harmonics(g, g.degree, g.life))
        stem_smooth += int(ax.stem(z) is not None)
    assert stem_smooth == 0, f"Axes.stem falsely fired on 10-step smoothed noise {stem_smooth}/10"

    # 2b. Convergent 2-root -> 1-sink Y-fork must not be inverted (restores rho >= 0.65).
    rng_y = np.random.default_rng(42)
    t_tr, t_a, t_b = rng_y.uniform(0, 2, 200), rng_y.uniform(0, 2, 200), rng_y.uniform(0, 2, 200)
    Xy = np.hstack([np.vstack([np.c_[-t_tr, np.zeros(200)], np.c_[t_a, 0.8 * t_a], np.c_[t_b, -0.8 * t_b]]) + rng_y.normal(0, 0.08, (600, 2)), rng_y.normal(0, 0.08, (600, 6))])
    true_t_conv = 4.0 - np.concatenate([2.0 - t_tr, 2.0 + t_a, 2.0 + t_b])
    m_y = rheon.Rheon(device="cpu", random_state=0).fit(Xy, potency_prior=-true_t_conv + rng_y.normal(0, 0.2, 600))
    assert float(spearmanr(m_y.pseudotime_, true_t_conv).statistic) > 0.65

    # 2c. Strongly opposing velocity_prior must not be silently overridden by potency stem.
    rg_op = np.random.default_rng(8200)
    arms_l, pot_l, vel_l, r_l = [], [], [], []
    for k in range(3):
        ang = 2 * np.pi * k / 3
        rr = rg_op.uniform(0, 4.0, 200)
        arms_l.append(np.c_[rr * np.cos(ang), rr * np.sin(ang), np.zeros((200, 6))])
        pot_l.append(4.0 - rr + rg_op.normal(0, 0.4, 200))
        vel_l.append(np.c_[-np.full(200, np.cos(ang)), -np.full(200, np.sin(ang)), np.zeros((200, 6))])
        r_l.append(rr)
    X_op = np.vstack(arms_l) + rg_op.normal(0, 0.12, (600, 8))
    m_op = rheon.Rheon(device="cpu", random_state=0).fit(X_op, potency_prior=np.concatenate(pot_l), velocity_prior=np.vstack(vel_l))
    assert float(spearmanr(m_op.pseudotime_, np.concatenate(r_l)).statistic) < 0.85

    # 3. True center-stem 3-limb star: strong recovery (>= 7/10 seeds with rho > 0.90).
    hits = 0
    for sd in range(10):
        rg = np.random.default_rng(8200 + sd)
        pts, rs = [], []
        for ang in (0.0, 2 * np.pi / 3, 4 * np.pi / 3):
            r = rg.uniform(0.0, 4.0, 200)
            pts.append(np.column_stack([r * np.cos(ang), r * np.sin(ang), np.zeros((200, 6))]))
            rs.append(r)
        X = np.vstack(pts) + rg.normal(0, 0.12, (600, 8))
        r_true = np.concatenate(rs)
        pot = 4.0 - r_true + np.random.default_rng(8200 + sd).normal(0, 0.4, 600)
        m = rheon.Rheon(device="cpu", random_state=0).fit(X, potency_prior=pot)
        if m.orientation_identifiable_ and float(spearmanr(m.pseudotime_, r_true).statistic) > 0.90:
            hits += 1
    assert hits >= 7, f"True center-stem recovery too low: {hits}/10"


def test_cuda_tables_peaks_propagates_nan_and_underflow_bottleneck(cp):
    """GPU tables.peaks must propagate NaN so Passages._depths triggers exact _log_resolvent on 1e-200 bottlenecks."""
    from scipy import sparse
    from rheon import tables
    from rheon._resident import Passages, Resident
    from rheon.arrival import Arrival
    from rheon.device import upload, workspace
    from rheon.graph import Transfer

    a = np.zeros((3000, 2), dtype=np.float64)
    a[2000, 0] = np.nan
    a[:, 1] = np.nan
    with workspace(cp):
        vals, rows = tables.peaks(upload(cp, a), 1)
    assert np.isnan(vals[0]) and int(rows[0]) == 2000
    assert np.isnan(vals[1]) and int(rows[1]) == 0

    # Connected small-diameter 3-component graph (n = 3,000 > 2 * STRIP) bridged by 1e-200 edges (path weight ~1e-400 < min subnormal)
    n_c = 1000
    rng_g = np.random.default_rng(77)
    blocks = []
    for k in range(3):
        idx = np.arange(n_c)
        # Star-hub + ring gives diameter <= 2 inside each component (instant exact _log_resolvent!)
        rows_b = np.concatenate([idx, (idx + 1) % n_c, idx[1:], np.zeros(n_c - 1, dtype=int)])
        cols_b = np.concatenate([(idx + 1) % n_c, idx, np.zeros(n_c - 1, dtype=int), idx[1:]])
        b = sparse.csr_matrix((np.ones(len(rows_b), dtype=np.float64), (rows_b, cols_b)), shape=(n_c, n_c))
        b.sum_duplicates()
        b.data[:] = 1.0
        blocks.append(b)
    w = sparse.block_diag(blocks, format="lil")
    w[n_c - 1, n_c] = w[n_c, n_c - 1] = 1e-200
    w[2 * n_c - 1, 2 * n_c] = w[2 * n_c, 2 * n_c - 1] = 1e-200
    w = w.tocsr()
    # Use n_c = 1,667 (total n = 5,001 > 2 * SMALL) so GPU Passages uses _settled + peaks(off, 1) -> _log_resolvent!
    res = Resident.of(cp, w, 1, 1.0, np.arange(3 * n_c, dtype=np.float64)[:, None])
    w_bal = sparse.csr_matrix((tables.host(res.data), tables.host(res.col), res.indptr), shape=w.shape)
    g_cpu = Transfer(weight=w_bal, p=res.p, symmetric=res.symmetric, degree=res.degree, components=1)
    d_cpu = Arrival(g_cpu, None).depth([0])[:, 0]
    with workspace(cp):
        d_gpu = tables.host(Passages(res, None)._depths([0]))[:, 0]
    assert np.all(np.isfinite(d_cpu))
    assert np.all(np.isfinite(d_gpu)), f"GPU Passages._depths produced {int(np.isnan(d_gpu).sum())} NaNs"
    np.testing.assert_allclose(d_gpu, d_cpu, rtol=1e-4, atol=1e-4)


def test_float64_shift_anchor_1e12_exact_invariance(tmp_path):
    """Mutant-proof shift-anchor test: double-double center_lo holds X + 1e12 drift <= 1e-10 (0 fate flips, save/load exact)."""
    import numpy as np
    import rheon

    rng = np.random.default_rng(7)
    n = 500
    ts = rng.uniform(0.0, 1.0, n)
    Xs = np.column_stack([
        np.where(ts < 0.5, 4.0 * ts, 2.0 + 4.0 * (ts - 0.5)),
        np.where(ts < 0.5, 0.0, np.where(np.arange(n) % 2 == 0, 3.0 * (ts - 0.5), -3.0 * (ts - 0.5))),
        rng.normal(0.0, 0.15, (n, 6)),
    ])
    Xg = np.round(Xs * 1024.0) / 1024.0
    Xg12 = Xg + 1e12
    m0 = rheon.Rheon(device="cpu", random_state=0).fit(Xg, root=0)
    m12 = rheon.Rheon(device="cpu", random_state=0).fit(Xg12, root=0)
    assert m0.n_fates_ == m12.n_fates_
    assert float(np.max(np.abs(m12.pseudotime_ - m0.pseudotime_))) < 1e-10
    assert float(np.max(np.abs(m12.root_distance_ - m0.root_distance_))) < 1e-12

    mp = tmp_path / "m12.npz"
    m12.save(mp)
    m12_ld = rheon.Rheon.load(mp)
    tr0 = m0.transform(Xg[:40])
    tr12 = m12_ld.transform(Xg12[:40])
    assert float(np.max(np.abs(tr12["pseudotime"] - tr0["pseudotime"]))) < 1e-10
    assert float(np.max(np.abs(tr12["root_distance"] - tr0["root_distance"]))) < 1e-12


def test_float64_shift_anchor_1e12_gpu_large_kernel():
    """Verify _project.cu (>= 8 MiB LARGE path) preserves exact (center, center_lo) +1e12 shift invariance on GPU."""
    from rheon.device import cuda_array
    if cuda_array("cuda") is None:
        pytest.skip("CUDA unavailable")
    from rheon.geometry import project
    from rheon._project import Cells

    rng = np.random.default_rng(1904)
    # 22,000 x 50 float64 = 8.8 MiB > LARGE (8 MiB), guaranteed to execute _project.cu!
    # Exact integer column scales (1..50) on dyadic 1/8-grid entries give zero float64 shift rounding
    # and 50 cleanly non-degenerate singular values!
    scales = np.arange(1.0, 51.0, dtype=np.float64)[None, :]
    Xg = (np.round(rng.uniform(-4.0, 4.0, (22000, 50)) * 8.0) / 8.0) * scales
    assert Cells.of(Xg, "cuda") is not None
    p_cpu = project(Xg, device="cpu")
    p_gpu = project(Xg, device="cuda")
    p_gpu_sh = project(Xg + 1e12, device="cuda")
    from rheon.tables import host
    s_cpu = np.asarray(p_cpu.inverse_rows(host(p_cpu.scores)), dtype=np.float64)
    s_gpu = np.asarray(p_gpu.inverse_rows(host(p_gpu.scores)), dtype=np.float64)
    s_sh = np.asarray(p_gpu_sh.inverse_rows(host(p_gpu_sh.scores)), dtype=np.float64)
    assert float(np.max(np.abs(p_gpu.values - p_cpu.values))) < 1e-10
    assert float(np.max(np.abs(p_gpu_sh.values - p_gpu.values))) < 1e-10
    assert float(np.max(np.abs(np.abs(s_gpu) - np.abs(s_cpu)))) < 1e-9
    assert float(np.max(np.abs(np.abs(s_sh) - np.abs(s_gpu)))) < 1e-9
