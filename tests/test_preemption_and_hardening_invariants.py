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
        y=y, squared=np.zeros(20), axis=np.array([1.0]), along=y[:, 0], order=np.arange(20),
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
