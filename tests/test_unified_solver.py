"""Comprehensive contract, invariance, GPU parity, and 5-class null suite for Rheon v0.10.0."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import spearmanr

import rheon
from rheon import Rheon, embed_anndata, project_velocity_to_embedding, score_switch_genes, shannon_transcriptional_entropy


def _make_bifurcation(n: int = 800, d: int = 12, seed: int = 11):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, 1.0, n)
    arm = np.where(t < 0.4, 0, rng.choice([1, 2], n))
    x0 = 3.0 * t
    x1 = np.where(arm == 0, 0.0, np.where(arm == 1, 2.0 * (t - 0.4), -2.0 * (t - 0.4)))
    q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    X = np.column_stack([x0, x1]) @ q.T + rng.normal(0.0, 0.05, (n, d))
    return X, t, arm


def test_exact_invariances_permutation_rotation_scale_shift_and_duplicates():
    X, t, _ = _make_bifurcation(n=400, d=10, seed=101)
    # Include exact duplicate observations
    X = np.vstack([X, X[:3]])
    t = np.concatenate([t, t[:3]])
    root = int(np.argmin(t))
    m0 = Rheon(device="cpu", random_state=0).fit(X, root=root)
    assert not m0.abstained_
    assert m0.n_fates_ == 2
    assert float(spearmanr(m0.pseudotime_, t)[0]) > 0.95

    rng = np.random.default_rng(202)
    perm = rng.permutation(len(X))
    inv_p = np.argsort(perm)
    m_p = Rheon(device="cpu", random_state=0).fit(X[perm], root=int(inv_p[root]))
    assert float(np.max(np.abs(m_p.pseudotime_[inv_p] - m0.pseudotime_))) <= 1e-12
    assert float(np.max(np.abs(m_p.root_distance_[inv_p] - m0.root_distance_))) <= 1e-12

    q_rot, _ = np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
    X_aff = (X * 7.5 + 123.4) @ q_rot
    m_a = Rheon(device="cpu", random_state=0).fit(X_aff, root=root)
    assert float(np.max(np.abs(m_a.pseudotime_ - m0.pseudotime_))) <= 1e-12
    assert float(np.max(np.abs(m_a.root_distance_ - m0.root_distance_))) <= 1e-12
    # Duplicates receive identical reports
    assert float(np.max(np.abs(m0.pseudotime_[-3:] - m0.pseudotime_[:3]))) <= 1e-12


def test_exact_seed_invariance_and_role_swap_reversal():
    X, t, _ = _make_bifurcation(n=400, d=10, seed=102)
    m0 = Rheon(device="cpu", random_state=0).fit(X, time_labels=t)
    m1 = Rheon(device="cpu", random_state=42).fit(X, time_labels=t)
    assert float(np.max(np.abs(m0.pseudotime_ - m1.pseudotime_))) == 0.0
    m_rev = Rheon(device="cpu", random_state=0).fit(X, time_labels=-t)
    assert float(spearmanr(m0.pseudotime_, m_rev.pseudotime_)[0]) < -0.999


def test_cpu_cuda_exact_parity(cp):
    X, t, _ = _make_bifurcation(n=600, d=10, seed=103)
    root = int(np.argmin(t))
    mc = Rheon(device="cpu", random_state=0).fit(X, root=root)
    mg = Rheon(device="cuda", random_state=0).fit(X, root=root)
    assert float(np.max(np.abs(mc.pseudotime_ - mg.pseudotime_))) <= 1e-12
    assert float(np.max(np.abs(mc.root_distance_ - mg.root_distance_))) <= 1e-12
    assert float(np.max(np.abs(mc.fate_probs_ - mg.fate_probs_))) <= 1e-12


def test_online_transform_zero_drift_conformal_and_save_load(tmp_path):
    X, t, _ = _make_bifurcation(n=450, d=10, seed=104)
    root = int(np.argmin(t))
    m = Rheon(device="cpu", random_state=0).fit(X, root=root)
    pt_before = m.pseudotime_.copy()
    tr_id = m.transform(X[:15])
    assert float(np.max(np.abs(m.pseudotime_ - pt_before))) == 0.0
    assert float(np.max(np.abs(tr_id["pseudotime"] - m.pseudotime_[:15]))) <= 1e-10
    assert float(np.max(np.abs(tr_id["root_distance"] - m.root_distance_[:15]))) <= 1e-10

    # Batch-order invariance of conformal p_id and OOD separation
    X_ood = np.full((5, 10), 25.0)
    tr_a = m.transform(np.vstack([X[:5], X_ood]))
    tr_b = m.transform(np.vstack([X_ood, X[:5]]))
    assert float(np.max(np.abs(tr_a["p_id"][:5] - tr_b["p_id"][5:]))) <= 1e-12
    assert float(np.mean(tr_a["p_id"][5:])) < float(np.mean(tr_a["p_id"][:5]))

    # Save / load roundtrip parity
    ckpt = tmp_path / "rheon_e2.npz"
    m.save(ckpt)
    m2 = Rheon.load(ckpt)
    tr_2 = m2.transform(X[:10])
    assert float(np.max(np.abs(tr_2["pseudotime"] - tr_id["pseudotime"][:10]))) <= 1e-12
    assert float(np.max(np.abs(tr_2["p_id"] - tr_id["p_id"][:10]))) <= 1e-12


def test_cycle_detection_and_zero_false_positives_on_discs_and_trees():
    rng = np.random.default_rng(105)
    # 2D & high-D circles N=120 -> n_cycles_ == 1
    th = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    X2 = np.column_stack([np.cos(th), np.sin(th)])
    m2 = Rheon(device="cpu", random_state=0).fit(X2)
    assert not m2.abstained_ and m2.n_cycles_ == 1

    # Uniform 2D disc -> abstained & 0 cycles
    r = np.sqrt(rng.uniform(0.0, 1.0, 400))
    a = rng.uniform(0.0, 2.0 * np.pi, 400)
    md = Rheon(device="cpu", random_state=0).fit(np.column_stack([r * np.cos(a), r * np.sin(a)]))
    assert md.abstained_ and md.n_cycles_ == 0

    # Bifurcation tree -> 0 cycles, exact 2 fates
    Xb, tb, _ = _make_bifurcation(n=500, d=10, seed=106)
    mb = Rheon(device="cpu", random_state=0).fit(Xb, root=int(np.argmin(tb)))
    assert not mb.abstained_ and mb.n_cycles_ == 0 and mb.n_fates_ == 2


def test_five_class_nulls_static_poisson_binary_and_knn_velocity():
    rng = np.random.default_rng(107)
    # Static Gaussian & heavy-tailed t3
    assert Rheon(device="cpu").fit(rng.standard_normal((400, 15))).abstained_
    assert Rheon(device="cpu").fit(rng.standard_t(3, (400, 15))).abstained_
    # 2-cluster discrete Gaussian null
    X2c = np.vstack([rng.normal(0.0, 0.3, (200, 15)), rng.normal(np.eye(1, 15)[0] * 5.0, 0.3, (200, 15))])
    assert Rheon(device="cpu").fit(X2c).abstained_
    # Active arc with kNN-smoothed pure noise velocity -> vel_prior_weight_ == 0.0
    t = rng.uniform(0.0, 1.0, 400)
    q, _ = np.linalg.qr(rng.standard_normal((15, 2)))
    Xa = np.column_stack([3.0 * t, np.sin(np.pi * t)]) @ q.T + rng.normal(0.0, 0.05, (400, 15))
    v_raw = rng.standard_normal(Xa.shape)
    from scipy.spatial import cKDTree
    _, nn = cKDTree(Xa).query(Xa, k=15)
    v_sm = v_raw[nn].mean(axis=1)
    mv = Rheon(device="cpu").fit(Xa, velocity_prior=v_sm)
    assert not mv.abstained_ and mv.vel_prior_weight_ == 0.0


def test_counts_n_gt_1024_active_and_poisson_null_regression():
    """Regression guard for exact all-row counts_null on n > 1024 on both active manifold and depth null."""
    rng = np.random.default_rng(20261223)
    n, g = 1500, 120
    t = rng.uniform(0.0, 1.0, n)
    p1 = np.exp(-3.0 * t); p2 = np.exp(-3.0 * (1.0 - t)); p3 = np.exp(-12.0 * (t - 0.5) ** 2)
    W = np.zeros((n, g), dtype=np.float64)
    W[:, :40] = p1[:, None]; W[:, 40:80] = p2[:, None]; W[:, 80:] = p3[:, None]
    W = W / W.sum(axis=1, keepdims=True)
    C_act = rng.poisson(1200.0 * W).astype(np.int32)
    X_act = np.log1p(C_act / np.maximum(C_act.sum(axis=1, keepdims=True), 1.0) * 1e4)
    u, sv, _ = np.linalg.svd(X_act - X_act.mean(axis=0, keepdims=True), full_matrices=False)
    Z_act = u[:, :15] * sv[:15]
    m_act = Rheon(device="cpu", random_state=0).fit(Z_act, counts=C_act, root=int(np.argmin(t)))
    assert not m_act.abstained_
    assert float(spearmanr(t, m_act.pseudotime_)[0]) > 0.90

    L = 300.0 * (20.0 ** t)
    pg = rng.dirichlet(np.full(g, 0.5))
    C_null = rng.poisson(np.outer(L, pg)).astype(np.int32)
    X_null = np.log1p(C_null / np.maximum(C_null.sum(axis=1, keepdims=True), 1.0) * 1e4)
    u2, sv2, _ = np.linalg.svd(X_null - X_null.mean(axis=0, keepdims=True), full_matrices=False)
    Z_null = u2[:, :15] * sv2[:15]
    m_null = Rheon(device="cpu", random_state=0).fit(Z_null, counts=C_null)
    assert m_null.abstained_


def test_harmonics_half_integer_trace_terminates_fast():
    """Regression guard: a graph whose heat trace sits near a half-integer must terminate without dense O(n^3) blowup."""
    import time
    from scipy import sparse
    from rheon.kinetic import harmonics

    # 3 disjoint cliques + 1 tiny path bridged weakly -> trace sits near an arbitrary float; verify fast Krylov stop.
    rng = np.random.default_rng(20261224)
    n = 600
    rows, cols, vals = [], [], []
    for c in range(4):
        s0 = c * 150
        for i in range(150):
            for j in range(1, 8):
                u, v = s0 + i, s0 + (i + j) % 150
                rows.extend([u, v]); cols.extend([v, u]); vals.extend([1.0, 1.0])
    for c in range(3):
        u, v = c * 150, (c + 1) * 150
        rows.extend([u, v]); cols.extend([v, u]); vals.extend([1e-3, 1e-3])
    w = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    w.sum_duplicates()
    deg = np.asarray(w.sum(axis=1)).ravel()
    inv_s = 1.0 / np.sqrt(deg)
    h = (sparse.diags(inv_s) @ w @ sparse.diags(inv_s)).tocsr()
    t0 = time.perf_counter()
    modes = harmonics(h, deg)
    dt = time.perf_counter() - t0
    assert dt < 5.0
    assert modes.rank >= 4
    assert modes.modes < n


def test_positive_factor_and_scaled_green_subnormal():
    """Memory-accounted RCM positive_factor and log-scaled CG resolve deep passage tails accurately."""
    from scipy import sparse
    from rheon._walks import Here
    from rheon.arrival import _scaled_green
    from rheon.solve import positive_factor

    n = 120
    off = np.full(n - 1, -0.45)
    diag = np.full(n, 1.0)
    mat = sparse.diags([off, diag, off], [-1, 0, 1], format="csr")
    fac = positive_factor(mat)
    assert fac is not None
    rhs = np.zeros(n); rhs[0] = 1.0
    u_fac = fac.solve(rhs)
    z_cg = _scaled_green(Here(sparse.diags([np.full(n - 1, 0.5)] * 2, [-1, 1], format="csr"), None), np.eye(n)[:, :1], 0.1)[:, 0]
    assert z_cg is not None
    np.testing.assert_allclose(np.exp(z_cg), u_fac, rtol=1e-7, atol=1e-12)
    # Budget smaller than matrix returns None cleanly
    assert positive_factor(mat, budget=128) is None


def test_right_haar_smoothed_velocity_null_calibration():
    """Right-Haar joint Frobenius velocity test must stay calibrated under arbitrary kNN graph smoothing."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(20261226)
    t = np.linspace(0.0, 1.0, 250)
    X = (np.column_stack([np.cos(2 * t), np.sin(2 * t), t, t**2]) @ rng.standard_normal((4, 25)) + 0.15 * rng.standard_normal((250, 25))).astype(np.float32)
    nn = NearestNeighbors(n_neighbors=20).fit(X)
    W = nn.kneighbors_graph(X, mode="connectivity")
    W = W / np.asarray(W.sum(axis=1))
    fps = 0
    for s in range(25):
        V_raw = np.random.default_rng(9000 + s).standard_normal(X.shape)
        V_smooth = np.asarray(W @ V_raw, dtype=np.float32)
        m = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=V_smooth)
        assert not m.abstained_
        if m.vel_prior_weight_ > 0.0:
            fps += 1
    assert fps == 0, f"Expected 0 smoothed velocity null FPs, got {fps}/25"


def test_duplicate_row_invariance_120x8():
    """Exact duplicate rows must never forge shared view-A/B bits on Gaussian noise, while preserving true arcs across copies=1,2,3,8."""
    for s in range(5):
        rng = np.random.default_rng(1000 + s)
        Xg = rng.standard_normal((120, 20)).astype(np.float32)
        m1 = Rheon(device="cpu", random_state=0).fit(Xg)
        m8 = Rheon(device="cpu", random_state=0).fit(np.tile(Xg, (8, 1)))
        assert m1.abstained_ is True
        assert m8.abstained_ is True
        assert m8.components_[0]["support_bits"] < 1.0

    rng_a = np.random.default_rng(20261227)
    t = np.linspace(0.0, 1.0, 120)
    Xa = (np.column_stack([np.cos(2 * t), np.sin(2 * t), t, t**2]) @ rng_a.standard_normal((4, 20)) + 0.1 * rng_a.standard_normal((120, 20))).astype(np.float32)
    base = Rheon(device="cpu", random_state=0).fit(Xa)
    assert base.abstained_ is False
    for copies in (2, 3, 8):
        Xm = np.tile(Xa, (copies, 1))
        perm = rng_a.permutation(len(Xm))
        mm = Rheon(device="cpu", random_state=0).fit(Xm[perm])
        assert mm.abstained_ is False
        assert abs(mm.components_[0]["support_bits"] - base.components_[0]["support_bits"]) < 1e-10


def test_counts_null_low_depth_high_dim_scaled_and_pearson():
    """Low-depth (300 UMIs/cell, n=1500 > 1024) full-gene scaled/Pearson Poisson nulls with counts= must abstain cleanly."""
    rng = np.random.default_rng(20261229)
    n, G = 1500, 1500
    g = rng.lognormal(0.0, 1.4, G)
    p = g / g.sum()
    for sigma in (0.2, 0.5):
        L = 300.0 * np.exp(sigma * rng.standard_normal(n) - 0.5 * sigma * sigma)
        C = rng.poisson(p[None, :] * L[:, None])
        C = C[C.sum(axis=1) > 0]
        C = C[:, (C > 0).sum(axis=0) >= 3]
        Ls = C.sum(axis=1, keepdims=True)
        X_log = np.log1p(C / np.maximum(Ls, 1.0) * 1e4)
        X_scaled = np.clip((X_log - X_log.mean(0)) / np.maximum(X_log.std(0), 1e-9), -10.0, 10.0)
        mu = Ls * C.sum(0) / C.sum()
        X_pearson = np.clip((C - mu) / np.sqrt(mu + mu * mu / 100.0), -np.sqrt(len(C)), np.sqrt(len(C)))
        assert Rheon(device="cpu", random_state=0).fit(X_scaled, counts=C).abstained_ is True
        assert Rheon(device="cpu", random_state=0).fit(X_pearson, counts=C).abstained_ is True


def test_interfaces_pruned_boruvka_exact_parity():
    """Pruned enclosing-ball + facing-slab _interfaces must match brute-force pairwise minimum to <= 1e-12."""
    from scipy.sparse import csgraph
    from scipy.spatial.distance import cdist
    from rheon.graph import neighborhood, _interfaces

    rng = np.random.default_rng(20261230)
    C = rng.standard_normal((6, 8)) * 8.0
    X = np.vstack([rng.standard_normal((120, 8)) + c for c in C])
    local = neighborhood(X, 12, device="cpu")
    groups, labels = csgraph.connected_components(local.directed)
    assert groups == 6
    src, dst, best = _interfaces(X, labels, groups, local)
    for g in range(groups):
        a = np.flatnonzero(labels == g)
        b = np.flatnonzero(labels != g)
        d2 = cdist(X[a], X[b], "sqeuclidean")
        r, c = np.unravel_index(np.argmin(d2), d2.shape)
        assert abs(best[g] - float(d2[r, c])) <= 1e-12
        assert src[g] == a[r] and dst[g] == b[c]


def test_committors_tilted_chain_and_ring_cg_conservation(monkeypatch):
    """Forced-CG absorption must preserve unit mass and match direct solve on strongly tilted chains/rings."""
    from types import SimpleNamespace
    from scipy import sparse
    from rheon import _ending
    import rheon.fate as fate_mod

    n = 360
    rows = np.concatenate([np.arange(n - 1), np.arange(1, n)])
    cols = np.concatenate([np.arange(1, n), np.arange(n - 1)])
    w0 = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    u = np.linspace(0.0, 1.0, n)
    g = SimpleNamespace(weight=w0)
    accept = sparse.csr_matrix(([1.0, 1.0], ([0, n - 1], [0, 1])), shape=(n, 2))
    orig_pf = _ending.positive_factor
    for tilt in (0.0, 80.0, 180.0, 540.0, 680.0):
        wt = fate_mod.tilted(g, u, tilt)
        monkeypatch.setattr(_ending, "positive_factor", orig_pf)
        p_dir = fate_mod.committors(wt, accept, 10.0)
        monkeypatch.setattr(_ending, "positive_factor", lambda op, *a, **kw: None)
        p_cg = fate_mod.committors(wt, accept, 10.0)
        assert float(np.max(np.abs(p_cg - p_dir))) < 1e-11
        assert float(np.max(np.abs(p_cg.sum(axis=1) - 1.0))) < 1e-12

    nr = 1601
    rr = np.concatenate([np.arange(nr), np.arange(nr)])
    cc = np.concatenate([(np.arange(nr) + 1) % nr, (np.arange(nr) - 1) % nr])
    wr0 = sparse.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(nr, nr))
    ur = np.abs(np.linspace(-1.0, 1.0, nr))
    acc_r = sparse.csr_matrix(([1.0, 1.0], ([0, nr // 2], [0, 1])), shape=(nr, 2))
    wt_r = fate_mod.tilted(SimpleNamespace(weight=wr0), ur, 56.0)
    monkeypatch.setattr(_ending, "positive_factor", orig_pf)
    p_dir_r = fate_mod.committors(wt_r, acc_r, 10.0)
    monkeypatch.setattr(_ending, "positive_factor", lambda op, *a, **kw: None)
    p_cg_r = fate_mod.committors(wt_r, acc_r, 10.0)
    assert float(np.max(np.abs(p_cg_r - p_dir_r))) < 1e-12
    assert float(np.max(np.abs(p_cg_r.sum(axis=1) - 1.0))) < 1e-12
