"""Regression tests for v0.9.7: counts= drives compositional depth-null abstention only."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

import rheon
from rheon import Rheon, shannon_transcriptional_entropy


def test_counts_alone_does_not_auto_orient_and_matches_unrooted():
    """Passing counts= without root/potency_prior keeps orientation_identifiable_=False and matches fit(X)."""
    rng = np.random.default_rng(202607)
    n, g = 700, 300
    t = rng.uniform(0.0, 1.0, n)
    q_mat, _ = np.linalg.qr(rng.standard_normal((15, 2)))
    X = np.column_stack([3.0 * t, 0.8 * np.sin(np.pi * t)]) @ q_mat.T + rng.normal(0.0, 0.04, (n, 15))
    p = np.zeros((n, g), dtype=np.float64)
    for i in range(n):
        k_act = int(round(220 - 180 * t[i]))
        p[i, :k_act] = 1.0 / k_act
    C = sp.csr_matrix(rng.poisson(2000.0 * p).astype(np.float32))

    m_plain = Rheon(device="cpu", random_state=0).fit(X)
    m_cnt = Rheon(device="cpu", random_state=0).fit(X, counts=C)
    assert m_cnt.abstained_ is False
    assert m_cnt.orientation_identifiable_ is False
    assert all(not c.get("orientation_identifiable", False) for c in m_cnt.components_)
    assert float(np.nanmax(np.abs(m_cnt.pseudotime_ - m_plain.pseudotime_))) < 1e-12

    pot = shannon_transcriptional_entropy(C)
    assert rheon.shannon_transcriptional_entropy is shannon_transcriptional_entropy
    m_exp = Rheon(device="cpu", random_state=0).fit(X, counts=C, potency_prior=pot)
    assert m_exp.orientation_identifiable_ is True
    assert float(spearmanr(t, m_exp.pseudotime_)[0]) > 0.90


def test_counts_alone_still_abstains_on_poisson_and_binary_rising_depth_nulls():
    """counts= continues to reject 20x Poisson and 20x/50x binary 0/1 rising-depth nulls cleanly."""
    rng = np.random.default_rng(202608)
    n, g = 500, 300
    p_g = rng.dirichlet(np.full(g, 0.5))

    L20 = np.geomspace(500.0, 10000.0, n)
    C20 = rng.poisson(L20[:, None] * p_g[None, :]).astype(np.float64)
    Xc = np.log1p(1e4 * C20 / C20.sum(axis=1, keepdims=True))
    Xc -= Xc.mean(0, keepdims=True)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    X_pca = U[:, :20] * s[:20]
    assert Rheon(device="cpu", random_state=0).fit(X_pca, counts=C20).abstained_ is True

    for fold in (20.0, 50.0):
        Lb = np.geomspace(150.0, 150.0 * fold, n)
        B = (rng.poisson(Lb[:, None] * p_g[None, :]) > 0).astype(np.float32)
        Bc = B - B.mean(axis=0, keepdims=True)
        Ub, sb, _ = np.linalg.svd(Bc, full_matrices=False)
        Xb = (Ub[:, :20] * sb[:20]).astype(np.float64)
        assert Rheon(device="cpu", random_state=0).fit(Xb, counts=B).abstained_ is True


def test_potency_prior_roots_unrooted_multibranch_fork_at_stem_limb():
    """On a 3-limb Y-fork where the stem is shorter than the two mature arms, potency_prior starts pseudotime at the stem and recovers both fates."""
    rng = np.random.default_rng(202619)
    s_stem = np.linspace(0.0, 1.0, 120)
    s_a = np.linspace(0.0, 2.5, 180)
    s_b = np.linspace(0.0, 2.5, 180)
    X_2d = np.vstack([
        np.column_stack([-1.2 * (1.0 - s_stem), np.zeros_like(s_stem)]),
        np.column_stack([s_a, 0.8 * s_a]),
        np.column_stack([s_b, -0.8 * s_b]),
    ])
    q_mat, _ = np.linalg.qr(rng.standard_normal((12, 2)))
    X = X_2d @ q_mat.T + rng.normal(0.0, 0.08, (480, 12))
    true_prog = np.concatenate([s_stem, 1.0 + s_a, 1.0 + s_b])
    pot = 1.0 - true_prog / true_prog.max() + rng.normal(0.0, 0.05, 480)

    m = Rheon(device="cpu", random_state=0).fit(X, potency_prior=pot)
    assert m.abstained_ is False
    assert m.orientation_identifiable_ is True
    assert m.root_distance_ is None
    assert m.n_fates_ == 2
    assert float(spearmanr(true_prog, m.pseudotime_)[0]) > 0.88


def test_compositional_count_null_root_distance_depth_stabilized_and_equivariant():
    """On a 3x-thinned pure homogeneous count population, passing counts= stabilizes root_distance_
    against sequencing depth while preserving full score resolution, exact transform(X) parity,
    and exact row/column permutation + orthogonal rotation invariance."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(202620)
    n, g = 600, 400
    probs = rng.dirichlet(np.full(g, 0.4))
    base_lib = rng.lognormal(mean=7.5, sigma=0.2, size=n)
    C_full = rng.poisson(base_lib[:, None] * probs[None, :])
    half = n // 2
    y_thin = np.zeros(n, dtype=np.int64)
    y_thin[half:] = 1
    C_th = C_full.copy()
    C_th[half:] = rng.binomial(C_th[half:], 1.0 / 3.0)

    lib = np.maximum(C_th.sum(axis=1, keepdims=True).astype(np.float64), 1.0)
    X_log = np.log1p(C_th.astype(np.float64) / lib * 1e4)
    X_log -= X_log.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(X_log, full_matrices=False)
    X = u[:, :30] * s[:30]

    m_no_c = Rheon(device="cpu", random_state=0).fit(X, root=0)
    auc_raw = max(float(roc_auc_score(y_thin, m_no_c.root_distance_)), 1.0 - float(roc_auc_score(y_thin, m_no_c.root_distance_)))
    assert auc_raw > 0.75

    m = Rheon(device="cpu", random_state=0).fit(X, counts=C_th, root=0)
    assert m.abstained_
    auc_clean = max(float(roc_auc_score(y_thin, m.root_distance_)), 1.0 - float(roc_auc_score(y_thin, m.root_distance_)))
    assert auc_clean < 0.62, f"Expected stabilized depth AUROC < 0.62, got {auc_clean}"
    assert len(np.unique(m.root_distance_)) >= int(0.95 * n)

    tr = m.transform(X)
    np.testing.assert_allclose(tr["root_distance"], m.root_distance_, rtol=0, atol=1e-12)

    perm_r = rng.permutation(n)
    perm_c = rng.permutation(g)
    root_p = int(np.where(perm_r == 0)[0][0])
    m_perm = Rheon(device="cpu", random_state=0).fit(X[perm_r], counts=C_th[perm_r][:, perm_c], root=root_p)
    np.testing.assert_allclose(m.root_distance_[perm_r], m_perm.root_distance_, rtol=0, atol=1e-12)

    q_rot, _ = np.linalg.qr(rng.standard_normal((30, 30)))
    m_rot = Rheon(device="cpu", random_state=0).fit(X @ q_rot, counts=C_th, root=0)
    np.testing.assert_allclose(m.root_distance_, m_rot.root_distance_, rtol=0, atol=1e-11)


def test_multicluster_wide_depth_poisson_mixture_abstains_while_uncoupled_counts_preserve_signal():
    """A 5-cluster 2,000-gene Poisson mixture under wide log-normal depth variation (dv=1.0)
    abstains cleanly when paired with its counts, whereas passing uncoupled random Poisson counts
    alongside a genuine multi-branch trajectory never suppresses real signal."""
    rng = np.random.default_rng(700)
    n, g, k_clusters = 1200, 2000, 5
    base = rng.normal(0.0, 1.0, g) + rng.normal(0.0, 0.8, (k_clusters, g))
    lab = rng.integers(0, k_clusters, n)
    probs = np.exp(base[lab])
    probs /= probs.sum(axis=1, keepdims=True)
    C_mix = rng.poisson(probs * 2000.0 * np.exp(rng.standard_normal((n, 1))))
    keep = C_mix.sum(axis=1) > 0
    C_mix = C_mix[keep]
    X_log = np.log1p(C_mix / C_mix.sum(axis=1, keepdims=True) * 1e4)
    X_log -= X_log.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(X_log, full_matrices=False)
    Z_mix = u[:, :20] * s[:20]

    m_mix = Rheon(device="cpu", random_state=0).fit(Z_mix, counts=C_mix.astype(np.float64), root=0)
    m_mix_sp = Rheon(device="cpu", random_state=0).fit(Z_mix, counts=sp.csr_matrix(C_mix), root=0)
    assert m_mix.abstained_ and m_mix_sp.abstained_
    np.testing.assert_allclose(m_mix.root_distance_, m_mix_sp.root_distance_, rtol=0, atol=1e-12)

    # Uncoupled random counts passed alongside a genuine 2-branch fork MUST stay active!
    t = rng.random(len(Z_mix))
    br = rng.integers(0, 2, len(Z_mix))
    Z_fork = np.zeros((len(Z_mix), 12))
    Z_fork[:, 0] = 6.0 * np.minimum(t, 0.5)
    Z_fork[:, 1] = 6.0 * np.maximum(t - 0.5, 0.0) * np.where(br == 0, 1.0, -1.0)
    Z_fork += rng.normal(0.0, 0.15, Z_fork.shape)
    C_uncoupled = C_mix[rng.permutation(len(C_mix))]
    m_fork = Rheon(device="cpu", random_state=0).fit(Z_fork, counts=C_uncoupled.astype(np.float64))
    assert not m_fork.abstained_



def test_counts_null_and_resolved_audit_invariants():
    """Covers compositional count-null and spiked-covariance invariants: uncoupled counts, multi-group FACS RD preservation, L=0 outlier, nv=15 bio leaf, +1dup/4x parity, and d>n resolved()."""
    from sklearn.metrics import roc_auc_score
    from rheon.geometry import Projection, project

    rng = np.random.default_rng(2026)
    # 1. Uncoupled random counts on static 2-subcluster X preserve root_distance_ bit-for-bit
    y = np.r_[np.zeros(40, dtype=int), np.ones(40, dtype=int)]
    X_st = np.column_stack([
        np.r_[rng.normal(-1.2, 0.8, 40), rng.normal(1.2, 0.8, 40)],
        rng.normal(0.0, 0.8, 80),
        rng.normal(0.0, 0.08, (80, 38)),
    ])
    C_rand = rng.poisson(rng.lognormal(7.5, 0.8, (80, 1)) * rng.dirichlet(np.ones(200))[None, :]).astype(np.float64)
    rd_nc = Rheon(device="cpu", random_state=0).fit(X_st, root=0).root_distance_
    rd_wc = Rheon(device="cpu", random_state=0).fit(X_st, root=0, counts=C_rand).root_distance_
    np.testing.assert_allclose(rd_wc, rd_nc, rtol=0, atol=1e-12)
    assert float(roc_auc_score(y, rd_wc)) > 0.95

    # 2. Multi-cluster static mixture with counts preserves inter-cluster root_distance_ AND +1dup / 4x-copy abstention
    n, g, k_cl = 600, 500, 3
    base = rng.normal(0.0, 1.0, g) + rng.normal(0.0, 1.2, (k_cl, g))
    lab = np.repeat(np.arange(k_cl), n // k_cl)
    probs = np.exp(base[lab]); probs /= probs.sum(axis=1, keepdims=True)
    C_mix = rng.poisson(probs * 1500.0 * np.exp(0.9 * rng.standard_normal((n, 1)))).astype(np.float64)
    keep = C_mix.sum(axis=1) > 0; C_mix = C_mix[keep]; lab = lab[keep]
    Xl = np.log1p(1e4 * C_mix / C_mix.sum(axis=1, keepdims=True))
    Xl -= Xl.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(Xl, full_matrices=False)
    Z_mix = u[:, :15] * s[:15]
    m_mix = Rheon(device="cpu", random_state=0).fit(Z_mix, root=0, counts=C_mix)
    assert m_mix.abstained_
    assert float(roc_auc_score((lab != lab[0]).astype(int), m_mix.root_distance_)) > 0.98
    assert Rheon(device="cpu", random_state=0).fit(np.vstack([Z_mix, Z_mix[:1]]), counts=np.vstack([C_mix, C_mix[:1]])).abstained_
    assert Rheon(device="cpu", random_state=0).fit(np.tile(Z_mix, (4, 1)), counts=np.tile(C_mix, (4, 1))).abstained_

    # 3. 3x-thinning single-group null with 1 zero-count outlier + 4x-copy parity
    p_gene = rng.dirichlet(np.ones(400))
    C_full = rng.poisson(3000.0 * p_gene[None, :], size=(320, 400))
    y_th = np.r_[np.zeros(160, dtype=int), np.ones(160, dtype=int)]
    C_th = C_full.copy()
    C_th[160:] = rng.binomial(C_full[160:], 1.0 / 3.0)
    C_th[10] = 0
    X_th = np.log1p(1e4 * C_th / np.maximum(C_th.sum(axis=1, keepdims=True), 1.0))
    X_th -= X_th.mean(axis=0, keepdims=True)
    ut, st, _ = np.linalg.svd(X_th, full_matrices=False)
    Z_th = ut[:, :12] * st[:12]
    m1 = Rheon(device="cpu", random_state=0).fit(Z_th, root=0, counts=C_th.astype(np.float64))
    m4 = Rheon(device="cpu", random_state=0).fit(np.tile(Z_th, (4, 1)), root=0, counts=np.tile(C_th.astype(np.float64), (4, 1)))
    auc_th = max(float(roc_auc_score(y_th, m1.root_distance_)), 1.0 - float(roc_auc_score(y_th, m1.root_distance_)))
    assert m1.abstained_ and auc_th < 0.62
    np.testing.assert_allclose(m1.root_distance_, m4.root_distance_[:len(Z_th)], rtol=0, atol=1e-10)

    # 4. Projection.resolved() d > n dual aspect ratio, 4x-copy parity, and continuous BBP edge
    t_f = rng.uniform(0.0, 1.0, 180)
    sig_2 = np.column_stack([20.0 * (t_f - 0.5), 30.0 * (np.abs(t_f - 0.5) - 0.25)])
    q_dn, _ = np.linalg.qr(rng.standard_normal((1200, 2)), mode="reduced")
    X_dn = sig_2 @ q_dn.T + rng.standard_normal((180, 1200))
    res_dn = project(X_dn).resolved()
    res_dn4 = project(np.tile(X_dn, (4, 1))).resolved()
    assert res_dn.shape[1] == 2 and res_dn4.shape[1] == 2

    u0, _, _ = np.linalg.svd(rng.standard_normal((200, 10)), full_matrices=False)
    edge = (1.0 + np.sqrt(0.05)) ** 2
    vals_hi = np.array([5.0, edge + 1e-6] + [1.0] * 8)
    p_hi = Projection(np.zeros(10), 1.0, np.eye(10), vals_hi, u0 * np.sqrt(vals_hi * 200), np.arange(200), 1.0)
    assert p_hi.resolved().shape[1] == 2 and float(p_hi.resolved()[:, 1].std()) < 0.05

    # 5. Projection.resolved() d <= n zero-pad [X, 0..0] invariance & piecewise count-null fail-closed on nv = 15 leaf
    X_pad = np.hstack([X_st, np.zeros((len(X_st), 50), dtype=np.float64)])
    r_base = project(X_st).resolved()
    r_pad = project(X_pad).resolved()
    assert r_base.shape == r_pad.shape
    np.testing.assert_allclose(r_base, r_pad, rtol=0, atol=1e-12)

    from rheon.counts_null import _is_piecewise_compositional_null, resolve_counts_matrix

    class _LeafTree:
        def __init__(self, label):
            self.label = label
            self.leaves = int(len(np.unique(label)))

    lbl_small = np.r_[np.zeros(15, dtype=np.int64), np.ones(len(Z_mix) - 15, dtype=np.int64)]
    res_small = _is_piecewise_compositional_null(
        Z_mix, resolve_counts_matrix(C_mix, warn=False), _LeafTree(lbl_small), device="cpu", row_group=lbl_small
    )
    assert res_small["is_null"] is False

    # 6. Two distinct cell types with unequal mean library sizes (2x) must NOT be whitened onto each other
    b_p = rng.normal(0.0, 1.0, 400) + rng.normal(0.0, 1.3, (2, 400))
    p2 = np.exp(b_p); p2 /= p2.sum(axis=1, keepdims=True)
    y2 = np.r_[np.zeros(250, dtype=int), np.ones(250, dtype=int)]
    lib2 = np.where(y2 == 0, 2600.0, 1100.0) * np.exp(0.25 * rng.standard_normal(500))
    C2 = rng.poisson(p2[y2] * lib2[:, None]).astype(np.float64)
    X2l = np.log1p(1e4 * C2 / np.maximum(C2.sum(axis=1, keepdims=True), 1.0))
    X2l -= X2l.mean(axis=0, keepdims=True)
    u2, s2, _ = np.linalg.svd(X2l, full_matrices=False)
    Z2 = u2[:, :20] * s2[:20]
    m2_wc = Rheon(device="cpu", random_state=0).fit(Z2, root=0, counts=C2)
    assert m2_wc.abstained_ and float(roc_auc_score(y2, m2_wc.root_distance_)) > 0.98
    from rheon.counts_null import _is_depth_split_single_group
    C2_z = C2.copy(); C2_z[0] = 0.0; C2_z[250] = 0.0
    assert _is_depth_split_single_group(Z2, resolve_counts_matrix(C2_z, warn=False), row_group=y2) is False
    assert _is_depth_split_single_group(Z2, resolve_counts_matrix(sp.csr_matrix(C2_z), warn=False), row_group=y2) is False


def test_v0180_rc2_resolved_od_rotation_and_bbp_c_left2_exact():
    """Mutant-proof test for O(d)-invariant MP d_amb ([X, 0..0] @ Q) and true BBP left cell-score overlap c_left2."""
    from rheon.geometry import project

    rng = np.random.default_rng(77)
    t = rng.uniform(0.0, 1.0, 160)
    X_tall = np.column_stack([8.0 * (t - 0.5), 6.0 * np.sin(2.0 * np.pi * t), rng.standard_normal((160, 12))])
    Xp = np.hstack([X_tall, np.zeros((160, 100))])
    Q_tall, _ = np.linalg.qr(rng.standard_normal((114, 114)))
    r0 = project(X_tall).resolved()
    rr = project(Xp @ Q_tall).resolved()
    assert r0.shape == rr.shape
    assert float(np.max(np.abs(r0 @ r0.T - rr @ rr.T))) < 1e-11

    t_w = rng.uniform(0.0, 1.0, 120)
    sig_w = np.column_stack([20.0 * (t_w - 0.5), 30.0 * (np.abs(t_w - 0.5) - 0.25)])
    q_w, _ = np.linalg.qr(rng.standard_normal((800, 2)), mode="reduced")
    X_wide = sig_w @ q_w.T + rng.standard_normal((120, 800))
    Xwp = np.hstack([X_wide, np.zeros((120, 120))])
    Q_w, _ = np.linalg.qr(rng.standard_normal((920, 920)))
    rw0 = project(X_wide).resolved()
    rwr = project(Xwp @ Q_w).resolved()
    assert rw0.shape == (120, 2) and rwr.shape == (120, 2)
    assert float(np.max(np.abs(rw0 @ rw0.T - rwr @ rwr.T))) < 1e-11

    for n_s, d_s in ((1000, 40), (160, 900)):
        rg = np.random.default_rng(42)
        u_true = rg.standard_normal(n_s); u_true -= u_true.mean(); u_true /= np.linalg.norm(u_true)
        w_true = rg.standard_normal(d_s); w_true /= np.linalg.norm(w_true)
        ell_s = 2.0
        Y = np.sqrt(max(n_s, d_s) * ell_s) * np.outer(u_true, w_true) + rg.standard_normal((n_s, d_s))
        p_s = project(Y)
        res_s = p_s.resolved()
        assert res_s.shape[1] >= 1
        w_obs = float(np.var(res_s[:, 0]) / max(float(np.var(p_s.scores[:, 0])), 1e-30))
        emp_u2 = float((np.dot(p_s.scores[:, 0] / np.linalg.norm(p_s.scores[:, 0]), u_true[p_s.order])) ** 2)
        gamma_s = min(n_s, d_s) / max(n_s, d_s)
        va_s, s2_s = float(p_s.values[0]), float(p_s.noise)
        b_s = va_s - s2_s * (1.0 + gamma_s)
        ell_hat = 0.5 * (b_s + np.sqrt(max(b_s * b_s - 4.0 * gamma_s * s2_s * s2_s, 0.0)))
        r_s = s2_s / ell_hat
        c_left_true = (1.0 - gamma_s * r_s * r_s) / (1.0 + (1.0 if d_s <= n_s else gamma_s) * r_s)
        c_right_wrong = (1.0 - gamma_s * r_s * r_s) / (1.0 + (gamma_s if d_s <= n_s else 1.0) * r_s)
        w_true = (ell_hat / va_s) * c_left_true
        w_wrong = (ell_hat / va_s) * c_right_wrong
        assert abs(w_obs - w_true) < 0.05 and abs(w_obs - w_true) < 0.25 * abs(w_obs - w_wrong)
        assert abs(c_left_true - emp_u2) < 0.08


def test_v0180_rc2_homogeneity_preserves_multitype_poisson_binary_and_uncoupled():
    """Mutant-proof test for SNR<1 compositional homogeneity (Poisson + binary_01) and chi2 Welch-Satterthwaite tail."""
    from scipy import sparse as _sp
    from sklearn.decomposition import PCA
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    g = 500
    base = rng.gamma(1.0, 1.0, g); base /= base.sum()
    shift = rng.standard_normal(g)
    p1 = base * np.exp(0.10 * shift); p1 /= p1.sum()
    p2 = base * np.exp(-0.10 * shift); p2 /= p2.sum()
    L1 = rng.lognormal(np.log(2000.0), 0.25, 250)
    L2 = rng.lognormal(np.log(1000.0), 0.25, 250)
    C_p = _sp.csr_matrix(np.vstack([rng.poisson(L1[:, None] * p1[None, :]), rng.poisson(L2[:, None] * p2[None, :])]).astype(np.float64))
    rs = np.asarray(C_p.sum(axis=1)).ravel()
    X_p = PCA(n_components=20, random_state=0).fit_transform(np.log1p(C_p.multiply(1e4 / np.maximum(rs, 1.0)[:, None]).toarray()))
    y_p = np.r_[np.zeros(250), np.ones(250)]
    m_nc = Rheon(device="cpu", random_state=0).fit(X_p, root=0)
    m_wc = Rheon(device="cpu", random_state=0).fit(X_p, counts=C_p, root=0)
    assert float(np.max(np.abs(m_wc.root_distance_ - m_nc.root_distance_))) == 0.0
    au_p = roc_auc_score(y_p, m_wc.root_distance_)
    assert max(au_p, 1.0 - au_p) > 0.90

    rng2 = np.random.default_rng(0)
    g2 = 400
    b2 = rng2.gamma(1.0, 1.0, g2); b2 /= b2.sum()
    sh2 = rng2.standard_normal(g2)
    q1 = b2 * np.exp(0.35 * sh2); q1 /= q1.sum()
    q2 = b2 * np.exp(-0.35 * sh2); q2 /= q2.sum()
    Lb1 = rng2.lognormal(np.log(600.0), 0.2, 250)
    Lb2 = rng2.lognormal(np.log(200.0), 0.2, 250)
    C_b = _sp.csr_matrix((np.vstack([rng2.poisson(Lb1[:, None] * q1[None, :]), rng2.poisson(Lb2[:, None] * q2[None, :])]) > 0).astype(np.float64))
    X_b = PCA(n_components=20, random_state=0).fit_transform(C_b.toarray())
    m_bwc = Rheon(device="cpu", random_state=0).fit(X_b, counts=C_b, root=0)
    au_b = roc_auc_score(y_p, m_bwc.root_distance_)
    assert max(au_b, 1.0 - au_b) > 0.99

    for sd in (3002, 3145):
        rg_u = np.random.default_rng(sd)
        Xu = np.vstack([rg_u.normal(-3.0, 1.0, (120, 6)), rg_u.normal(3.0, 1.0, (120, 6))])
        Lu = rg_u.lognormal(np.log(1000.0), 0.8, 240)
        pu = rg_u.dirichlet(np.ones(80))
        Cu = _sp.csr_matrix(rg_u.poisson(Lu[:, None] * pu[None, :]).astype(np.float64))
        mu_nc = Rheon(device="cpu", random_state=0).fit(Xu, root=0)
        mu_wc = Rheon(device="cpu", random_state=0).fit(Xu, counts=Cu, root=0)
        assert float(np.max(np.abs(mu_wc.root_distance_ - mu_nc.root_distance_))) == 0.0


def test_v0180_rc3_homogeneity_skipped_on_active_unrooted_and_binary_bounded_ram(monkeypatch):
    """Mutant-proof test: 0 homogeneity calls on active/unrooted fits + <50 MB tracemalloc on 4000x3000 sparse binary CSR."""
    import tracemalloc
    from scipy import sparse as _sp
    from sklearn.decomposition import PCA
    import rheon.model as _rm
    from rheon.counts_null import _is_depth_split_single_group, resolve_counts_matrix

    calls = []
    orig = _rm._is_depth_split_single_group

    def _spy(*args, **kwargs):
        calls.append(1)
        return orig(*args, **kwargs)

    monkeypatch.setattr(_rm, "_is_depth_split_single_group", _spy)

    # 1. Active trajectory (both unrooted and rooted) with counts= must NEVER invoke _is_depth_split_single_group!
    rng = np.random.default_rng(17)
    n, g = 400, 120
    t = rng.uniform(0.0, 1.0, n)
    centers = np.linspace(0.0, 1.0, g)
    rates = 1.0 + 12.0 * np.exp(-((t[:, None] - centers[None, :]) / 0.20) ** 2)
    C_act = _sp.csr_matrix(rng.poisson(rates).astype(np.float64))
    rs = np.asarray(C_act.sum(axis=1)).ravel()
    X_act = PCA(n_components=12, random_state=0).fit_transform(np.log1p(C_act.multiply(1e4 / np.maximum(rs, 1.0)[:, None]).toarray()))
    m0 = Rheon(device="cpu", random_state=0).fit(X_act, counts=C_act)
    m1 = Rheon(device="cpu", random_state=0).fit(X_act, counts=C_act, root=int(np.argmin(t)))
    assert not m0.abstained_ and not m1.abstained_
    assert len(calls) == 0

    # 2. Unrooted static fit with counts= must NEVER invoke _is_depth_split_single_group!
    rng_u = np.random.default_rng(19)
    L_u = rng_u.lognormal(np.log(1000.0), 0.7, 300)
    p_u = rng_u.gamma(1.0, 1.0, 80); p_u /= p_u.sum()
    C_u = _sp.csr_matrix(rng_u.poisson(L_u[:, None] * p_u[None, :]).astype(np.float64))
    X_u = rng_u.standard_normal((300, 8))
    Rheon(device="cpu", random_state=0).fit(X_u, counts=C_u)
    assert len(calls) == 0

    # 3. Direct bounded-RAM streaming check on 4000 x 3000 sparse binary CSR (< 50 MB peak vs 502 MB dense blowup!)
    rng_b = np.random.default_rng(23)
    n_b, g_b = 4000, 3000
    nnz_b = 300000
    rr = rng_b.integers(0, n_b, size=nnz_b)
    cc = rng_b.integers(0, g_b, size=nnz_b)
    Cb = _sp.csr_matrix((np.ones(nnz_b, dtype=np.float64), (rr, cc)), shape=(n_b, g_b))
    Cb.sum_duplicates()
    Cb.data[:] = 1.0
    rc_b = resolve_counts_matrix(Cb, warn=False)
    Xb = rng_b.standard_normal((n_b, 8))
    tracemalloc.start()
    _is_depth_split_single_group(Xb, rc_b, device="cpu")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 50 * 1024 * 1024, f"Sparse binary homogeneity peak RAM too high: {peak / (1024 * 1024):.1f} MB"


def test_v0180_rc3_sparse_marker_two_type_mixtures_never_whitened():
    """Mutant-proof test: sparse-marker 2-cell-type mixtures (g=5k/20k, equal or unequal depth) keep AUROC >= 0.995 & rd_diff == 0."""
    from scipy import sparse as _sp
    from sklearn.decomposition import PCA
    from sklearn.metrics import roc_auc_score

    for g, L1_m, L2_m in ((5000, 3000.0, 1000.0), (20000, 3000.0, 1000.0), (20000, 2000.0, 2000.0)):
        rng = np.random.default_rng(123)
        base = rng.gamma(0.5, 1.0, g)
        base /= base.sum()
        p1 = base.copy(); p2 = base.copy()
        p1[:5] += 0.03 / 5.0; p1 /= p1.sum()
        p2[5:10] += 0.03 / 5.0; p2 /= p2.sum()
        L1 = rng.lognormal(np.log(L1_m), 0.20, 250)
        L2 = rng.lognormal(np.log(L2_m), 0.20, 250)
        C = _sp.csr_matrix(np.vstack([rng.poisson(L1[:, None] * p1[None, :]), rng.poisson(L2[:, None] * p2[None, :])]).astype(np.float64))
        rs = np.asarray(C.sum(axis=1)).ravel()
        X = PCA(n_components=20, random_state=0).fit_transform(np.log1p(C.multiply(1e4 / np.maximum(rs, 1.0)[:, None]).toarray()))
        y = np.r_[np.zeros(250), np.ones(250)]
        m_nc = Rheon(device="cpu", random_state=0).fit(X, root=0)
        m_wc = Rheon(device="cpu", random_state=0).fit(X, counts=C, root=0)
        rd_diff = float(np.max(np.abs(m_wc.root_distance_ - m_nc.root_distance_)))
        au = roc_auc_score(y, m_wc.root_distance_)
        au = max(au, 1.0 - au)
        assert rd_diff == 0.0, f"g={g}, L={L1_m}/{L2_m}: rd_diff={rd_diff}"
        assert au >= 0.995, f"g={g}, L={L1_m}/{L2_m}: au={au}"
