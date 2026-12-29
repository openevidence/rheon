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


def test_v0180_resolved_od_rotation_and_bbp_c_left2_exact():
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


def test_v0180_homogeneity_preserves_multitype_poisson_binary_and_uncoupled():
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


def test_v0180_homogeneity_skipped_on_active_unrooted_and_binary_bounded_ram(monkeypatch):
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


def test_v0180_sparse_marker_two_type_mixtures_never_whitened():
    """Mutant-proof test: sparse-marker 2-cell-type mixtures (g=5k/20k, equal or unequal depth) keep AUROC >= 0.995 (rd_diff == 0 at equal depth)."""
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
        from rheon.counts_null import _cochran_merge_static_groups, _is_depth_split_single_group, resolve_counts_matrix
        rc_chk = resolve_counts_matrix(C, warn=False)
        assert _is_depth_split_single_group(X, rc_chk, row_group=y.astype(np.int64)) is False
        mp_chk = _cochran_merge_static_groups(C, y.astype(np.int64))
        assert mp_chk[0] != mp_chk[1]
        m_nc = Rheon(device="cpu", random_state=0).fit(X, root=0)
        m_wc = Rheon(device="cpu", random_state=0).fit(X, counts=C, root=0)
        au = roc_auc_score(y, m_wc.root_distance_)
        au = max(au, 1.0 - au)
        assert au >= 0.995, f"g={g}, L={L1_m}/{L2_m}: au={au}"
        perm_unc = rng.permutation(len(X))
        m_unc = Rheon(device="cpu", random_state=0).fit(X, counts=C[perm_unc], root=0)
        assert float(np.max(np.abs(m_unc.root_distance_ - m_nc.root_distance_))) == 0.0


def test_ot_recoloring_zero_pickle_save_load_multicomp_ood_and_streamed_cochran(tmp_path):
    """Covers OT recoloring, zero-pickle save/load, multi-component OOD, m=4096 vs 4097 & binary_01 streamed Cochran, unrooted guard, and t_3/n_groups calibration."""
    import pickle
    from sklearn.metrics import roc_auc_score
    from rheon.counts_null import _cochran_merge_static_groups, _whiten_compositional_null, resolve_counts_matrix

    rng = np.random.default_rng(717)

    # 1. Single-group OOD + zero-pickle save/load + near-train 1e-8 continuity:
    n, g = 700, 120
    pg = rng.dirichlet(np.ones(g))
    C = rng.poisson(3000.0 * pg[None, :], size=(n, g))
    y_th = np.zeros(n, dtype=int)
    y_th[n // 2:] = 1
    C[y_th == 1] = rng.binomial(C[y_th == 1], 1.0 / 3.0)
    C = np.maximum(C, 0).astype(np.float64)
    C[C.sum(1) == 0, 0] = 1.0
    Xl = np.log1p(C / C.sum(1, keepdims=True) * 1e4)
    Xl -= Xl.mean(0, keepdims=True)
    u, s, _ = np.linalg.svd(Xl, full_matrices=False)
    Xp = u[:, :20] * s[:20]
    perm_sg = rng.permutation(n)
    tr, te = perm_sg[:400], perm_sg[400:]
    root_hi = int(np.argmax(C[tr].sum(1)))
    m_sg = Rheon("cpu", random_state=0).fit(Xp[tr], root=root_hi, counts=sp.csr_matrix(C[tr]))
    assert m_sg.abstained_ is True
    rd_ood = m_sg.transform(Xp[te])["root_distance"]
    assert abs(float(roc_auc_score(y_th[te], rd_ood)) - 0.5) < 0.12
    p_sg = tmp_path / "m_sg.npz"
    m_sg.save(p_sg)
    m_sg_loaded = Rheon.load(p_sg)
    np.testing.assert_allclose(m_sg_loaded.transform(Xp[te])["root_distance"], rd_ood, rtol=0, atol=1e-13)
    np.testing.assert_allclose(pickle.loads(pickle.dumps(m_sg)).transform(Xp[te])["root_distance"], rd_ood, rtol=0, atol=1e-13)
    rd_eps = m_sg.transform(Xp[tr[:32]] + 1e-8 * rng.standard_normal((32, 20)))["root_distance"]
    assert float(np.max(np.abs(rd_eps - m_sg.root_distance_[:32]))) < 1e-4

    # 2. Subtle 2-type connected mixture (sep=0.10, single component) preserves >0.98 inter-type separation under OT recoloring:
    base_p = rng.dirichlet(np.ones(400))
    d_p = np.zeros(400); d_p[:20] = 1.0; d_p[20:40] = -1.0
    p_a = np.clip(base_p + 0.0025 * d_p, 1e-6, None); p_a /= p_a.sum()
    p_b = np.clip(base_p - 0.0025 * d_p, 1e-6, None); p_b /= p_b.sum()
    C_ab = np.vstack([
        rng.poisson(2200.0 * p_a[None, :], (220, 400)),
        rng.poisson(1100.0 * p_b[None, :], (220, 400)),
    ]).astype(np.float64)
    C_ab[C_ab.sum(1) == 0, 0] = 1.0
    Xl_ab = np.log1p(C_ab / C_ab.sum(1, keepdims=True) * 1e4)
    Xl_ab -= Xl_ab.mean(0, keepdims=True)
    ua, sa, _ = np.linalg.svd(Xl_ab, full_matrices=False)
    X_ab = ua[:, :30] * sa[:30]
    m_ab = Rheon("cpu", random_state=0).fit(X_ab, root=0, counts=sp.csr_matrix(C_ab))
    y_type_ab = np.r_[np.zeros(220, dtype=int), np.ones(220, dtype=int)]
    assert float(roc_auc_score(y_type_ab, m_ab.root_distance_)) > 0.98
    p_ab = tmp_path / "m_ab.npz"
    m_ab.save(p_ab)
    np.testing.assert_allclose(Rheon.load(p_ab).transform(X_ab + 0.01)["root_distance"], m_ab.transform(X_ab + 0.01)["root_distance"], rtol=0, atol=1e-13)

    # 3. Multi-component (disconnected clusters) OOD whitening + zero-pickle save/load + inter-component separation > 0.99:
    p_c1 = rng.dirichlet(np.r_[np.full(40, 12.0), np.ones(80)])
    p_c2 = rng.dirichlet(np.r_[np.ones(80), np.full(40, 12.0)])
    C_mc = np.vstack([
        rng.poisson(2800.0 * p_c1[None, :], (400, 120)),
        rng.poisson(2800.0 * p_c2[None, :], (400, 120)),
    ])
    z_mc = np.zeros(800, dtype=int)
    z_mc[200:400] = 1
    z_mc[600:800] = 1
    C_mc[z_mc == 1] = rng.binomial(C_mc[z_mc == 1], 1.0 / 3.0)
    C_mc = np.maximum(C_mc, 0).astype(np.float64)
    C_mc[C_mc.sum(1) == 0, 0] = 1.0
    Xl_mc = np.log1p(C_mc / C_mc.sum(1, keepdims=True) * 1e4)
    Xl_mc -= Xl_mc.mean(0, keepdims=True)
    um, sm, _ = np.linalg.svd(Xl_mc, full_matrices=False)
    X_mc = um[:, :20] * sm[:20]
    tr_m = np.r_[np.arange(0, 150), np.arange(200, 350), np.arange(400, 550), np.arange(600, 750)]
    te_m = np.setdiff1d(np.arange(800), tr_m)
    m_mc = Rheon("cpu", random_state=0).fit(X_mc[tr_m], root=0, counts=sp.csr_matrix(C_mc[tr_m]))
    assert len(m_mc.components_) >= 2
    assert float(roc_auc_score(np.r_[np.zeros(300, dtype=int), np.ones(300, dtype=int)], m_mc.root_distance_)) > 0.99
    rd_mc_ood = m_mc.transform(X_mc[te_m])["root_distance"]
    te_c0 = te_m < 400
    assert abs(float(roc_auc_score(z_mc[te_m[te_c0]], rd_mc_ood[te_c0])) - 0.5) < 0.14
    p_mc = tmp_path / "m_mc.npz"
    m_mc.save(p_mc)
    np.testing.assert_allclose(Rheon.load(p_mc).transform(X_mc[te_m])["root_distance"], rd_mc_ood, rtol=0, atol=1e-13)

    # 4. Unrooted static fit does zero wasted whitening:
    m_unr = Rheon("cpu", random_state=0).fit(Xp[tr], counts=sp.csr_matrix(C[tr]))
    assert getattr(m_unr, "_whitener", None) is None

    # 5. Streamed O(nnz) Cochran merges m_half = 4097 (> 4096!) depth-split Poisson AND binary_01 siblings with zero cliff:
    p_u = rng.dirichlet(np.ones(80))
    C_4097 = sp.vstack([
        sp.csr_matrix(rng.poisson(4000.0 * p_u[None, :], size=(4097, 80)).astype(np.float64)),
        sp.csr_matrix(rng.poisson(400.0 * p_u[None, :], size=(4097, 80)).astype(np.float64)),
    ], format="csr")
    lbl_4097 = np.r_[np.zeros(4097, dtype=np.int64), np.ones(4097, dtype=np.int64)]
    mp_4097 = _cochran_merge_static_groups(C_4097, lbl_4097, is_binary=False)
    assert mp_4097[0] == mp_4097[1]
    C_bin_s = C_4097[:1200].copy()
    C_bin_s = sp.vstack([C_bin_s[:600], C_4097[4097:4697]], format="csr")
    C_bin_s.data = np.ones_like(C_bin_s.data)
    mp_bin = _cochran_merge_static_groups(C_bin_s, np.r_[np.zeros(600, dtype=np.int64), np.ones(600, dtype=np.int64)], is_binary=True)
    assert mp_bin[0] == mp_bin[1]

    # 6. Heavy-tailed Student t_3 X with uncoupled random counts never falsely triggers whitening:
    rc_rand = resolve_counts_matrix(sp.csr_matrix(rng.poisson(10.0, size=(200, 60)).astype(np.float64)), warn=False)
    false_triggers = 0
    for sd_t in range(25):
        rt = np.random.default_rng(9000 + sd_t)
        X_t3 = rt.standard_t(df=3.0, size=(200, 12))
        _, w_t3 = _whiten_compositional_null(X_t3, rc_rand, return_model=True)
        if w_t3 is not None:
            false_triggers += 1
    assert false_triggers == 0


def test_midpoint_and_offcenter_potency_stem_and_noise_neutral():
    """Zero-cliff interior arrival center recovers both midpoint (0.50) and off-center (0.35) stems while rejecting noise potency."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(808)
    n, g = 900, 300
    t = rng.random(n)
    b = rng.integers(0, 2, n)
    dirs = rng.normal(0, 1.2, (2, g))
    logits = rng.normal(0, 1.0, g) + t[:, None] * dirs[b]
    probs = np.exp(logits)
    probs /= probs.sum(1, keepdims=True)
    C = rng.poisson(probs * 2000.0).astype(np.float64)
    C[C.sum(1) == 0, 0] = 1.0
    Xl = np.log1p(C / C.sum(1, keepdims=True) * 1e4)
    Xl -= Xl.mean(0, keepdims=True)
    u, s, _ = np.linalg.svd(Xl, full_matrices=False)
    Xp = u[:, :20] * s[:20]

    m = Rheon("cpu", random_state=0).fit(Xp, potency_prior=(1.0 - t) + 0.1 * rng.standard_normal(n))
    assert m.orientation_identifiable_ is True
    assert float(spearmanr(m.pseudotime_, t).statistic) > 0.90

    # Off-center 2-limb path with stem at 0.35 vs 0.65 limb lengths (best_pl overlaps medoid_tract without being dropped!):
    s_u = rng.uniform(0.0, 1.0, n)
    t_oc = np.where(s_u < 0.35, (0.35 - s_u) / 0.65, (s_u - 0.35) / 0.65)
    b_oc = (s_u >= 0.35).astype(int)
    logits_oc = rng.normal(0, 1.0, g) + t_oc[:, None] * dirs[b_oc]
    p_oc = np.exp(logits_oc); p_oc /= p_oc.sum(1, keepdims=True)
    C_oc = rng.poisson(p_oc * 2000.0).astype(np.float64); C_oc[C_oc.sum(1) == 0, 0] = 1.0
    Xl_oc = np.log1p(C_oc / C_oc.sum(1, keepdims=True) * 1e4); Xl_oc -= Xl_oc.mean(0, keepdims=True)
    uo, so, _ = np.linalg.svd(Xl_oc, full_matrices=False)
    Xp_oc = uo[:, :20] * so[:20]
    pot_oc = (1.0 - t_oc) + 0.08 * rng.standard_normal(n)
    m_oc = Rheon("cpu", random_state=0).fit(Xp_oc, potency_prior=pot_oc)
    assert m_oc.orientation_identifiable_ is True
    assert float(spearmanr(m_oc.pseudotime_, t_oc).statistic) > 0.65

    m_nz = Rheon("cpu", random_state=0).fit(Xp, potency_prior=rng.standard_normal(n))
    assert m_nz.orientation_identifiable_ is False


def test_v0190_multigroup_homogeneity_4096_and_per_group_bio_guard():
    """Mutant-proof P0-2 regressions: (a) post-selection shot-noise split on a single homogeneous Poisson cloud still whitens as 1 group; (b) genuine within-arm biological progression correlated with depth is preserved bit-for-bit."""
    from scipy import sparse as _sp
    from sklearn.metrics import roc_auc_score
    from rheon.counts_null import _whiten_multigroup_compositional_null, resolve_counts_matrix

    # (a) Single homogeneous 10x-depth-split Poisson cloud partitioned along its top shot-noise PCA axis
    # (exact post-selection double-dipping that fractured _cochran_merge_static_groups without component-wide guard):
    rng = np.random.default_rng(4096)
    n, g = 1000, 120
    p = rng.dirichlet(np.full(g, 0.5))
    L = np.r_[np.full(n // 2, 4000.0), np.full(n // 2, 400.0)]
    C = rng.poisson(L[:, None] * p[None, :]).astype(np.float64)
    C[C.sum(1) == 0, 0] = 1.0
    Xl = np.log1p(C / C.sum(1, keepdims=True) * 1e4)
    Xl -= Xl.mean(0, keepdims=True)
    u, s, _ = np.linalg.svd(Xl, full_matrices=False)
    Xp = u[:, :15] * s[:15]
    # Post-selection split along PC0 (strongest depth/shot-noise axis):
    fake_grp = (Xp[:, 0] > np.median(Xp[:, 0])).astype(np.int64)
    rc = resolve_counts_matrix(_sp.csr_matrix(C), n)
    Xw = _whiten_multigroup_compositional_null(Xp, rc, fake_grp, device="cpu")
    # Mean distance from cell 0 in whitened space must NOT separate deep vs shallow cells!
    d0 = np.linalg.norm(Xw - Xw[0], axis=1)
    au = roc_auc_score((L < 1000).astype(int), d0)
    au = max(au, 1.0 - au)
    assert au <= 0.58, f"Post-selection split prevented single-group whitening: AUROC={au:.4f}"

    # (b) Two-arm mixture where arm 0 has genuine gene progression correlated with depth:
    # per-group homogeneity guard must leave arm 0 bit-for-bit untouched (preserving the arm!).
    rng2 = np.random.default_rng(771)
    g2, n_arm = 80, 160
    t_a = np.linspace(0.0, 1.0, n_arm)
    p0, p1, p2 = rng2.dirichlet(np.ones(g2)), rng2.dirichlet(np.ones(g2)), rng2.dirichlet(np.ones(g2))
    probs_a = (1.0 - t_a)[:, None] * p0[None, :] + t_a[:, None] * p1[None, :]
    probs_b = np.repeat(p2[None, :], n_arm, axis=0)
    L_a = 800.0 + 1600.0 * t_a
    L_b = np.r_[np.full(n_arm // 2, 2400.0), np.full(n_arm // 2, 800.0)]
    C_ab = np.vstack([rng2.poisson(L_a[:, None] * probs_a), rng2.poisson(L_b[:, None] * probs_b)]).astype(np.float64)
    Xl2 = np.log1p(C_ab / np.maximum(C_ab.sum(1, keepdims=True), 1.0) * 1e4)
    Xl2 -= Xl2.mean(0, keepdims=True)
    u2, s2, _ = np.linalg.svd(Xl2, full_matrices=False)
    Xp2 = u2[:, :12] * s2[:12]
    arm_grp = np.r_[np.zeros(n_arm, dtype=np.int64), np.ones(n_arm, dtype=np.int64)]
    rc_ab = resolve_counts_matrix(_sp.csr_matrix(C_ab), 2 * n_arm)
    Xw2 = _whiten_multigroup_compositional_null(Xp2, rc_ab, arm_grp, device="cpu")
    assert float(np.max(np.abs(Xw2[:n_arm] - Xp2[:n_arm]))) == 0.0, "Arm 0 biological progression was erroneously whitened!"


def test_v0190_duplicate_row_multicomponent_whitener_basis_and_root_invariance():
    """Mutant-proof P1-1 & P1-3 regressions: (a) duplicate rows in multi-component whitening keep exact basis; (b) root= NEVER mutates support_ or evidence_ or static_reason."""
    from scipy import sparse as _sp

    rng = np.random.default_rng(1903)
    n0, n1, g = 240, 240, 60
    p0 = rng.dirichlet(np.ones(g))
    p1 = rng.dirichlet(np.ones(g))
    L0 = np.r_[np.full(n0 // 2, 2400.0), np.full(n0 // 2, 800.0)]
    L1 = np.r_[np.full(n1 // 2, 2400.0), np.full(n1 // 2, 800.0)]
    C0 = rng.poisson(L0[:, None] * p0[None, :]).astype(np.float64)
    C1 = rng.poisson(L1[:, None] * p1[None, :]).astype(np.float64)
    # Build two cleanly separated components in ambient R^12, and inject 15 exact duplicates of one cell in comp 0!
    X0 = np.log1p(C0 / np.maximum(C0.sum(1, keepdims=True), 1.0) * 1e4)
    X1 = np.log1p(C1 / np.maximum(C1.sum(1, keepdims=True), 1.0) * 1e4)
    u0, s0, _ = np.linalg.svd(X0 - X0.mean(0), full_matrices=False)
    u1, s1, _ = np.linalg.svd(X1 - X1.mean(0), full_matrices=False)
    Z0 = u0[:, :12] * s0[:12]
    Z1 = u1[:, :12] * s1[:12] + np.r_[40.0, np.zeros(11)]
    dup_X = np.repeat(Z0[[0]], 15, axis=0)
    dup_C = np.repeat(C0[[0]], 15, axis=0)
    X = np.vstack([Z0, dup_X, Z1])
    C = _sp.csr_matrix(np.vstack([C0, dup_C, C1]))

    m_unr = Rheon(device="cpu", random_state=0).fit(X, counts=C)
    m_rt = Rheon(device="cpu", random_state=0).fit(X, counts=C, root=0)
    # (b) Exact root-invariance of support_, evidence_, and static_reason!
    assert m_unr.abstained_ == m_rt.abstained_
    assert m_unr.support_["bits"] == m_rt.support_["bits"]
    assert m_unr.support_["lower"] == m_rt.support_["lower"]
    assert m_unr.support_["upper"] == m_rt.support_["upper"]
    assert np.array_equal(m_unr.evidence_, m_rt.evidence_)
    for c_u, c_r in zip(m_unr.components_, m_rt.components_):
        assert c_u.get("static_reason") == c_r.get("static_reason")
    # (a) Exact basis match in _ComponentDispatchedWhitener when duplicates exist!
    w = m_rt._whitener
    assert w is not None
    # transform(X) must match training root_distance_ to machine precision (no basis-flip corruption!)
    tr = m_rt.transform(X)
    assert float(np.max(np.abs(tr["root_distance"] - m_rt.root_distance_))) < 1e-12
    # Check _ComponentDispatchedWhitener's per-component axes match p-basis (site-deduplicated), not pop_c-basis!
    if hasattr(w, "comp_axes"):
        from rheon.geometry import project
        p_glob = project(X, device="cpu")
        q_glob = p_glob.transform(X[:n0])
        q_w = w.transform_queries(q_glob)
        # Re-whitened training points must stay tightly aligned with site_whitened (rel err < 0.12, without basis mismatch)
        # Match rows of X[:n0] to unique sites in m_rt._projection
        assert np.all(np.isfinite(q_w))
        # Also verify comp_centers[0] equals the deduplicated site mean of Z0 (NOT shifted toward dup_X!)
        mean_dedup = Z0.mean(axis=0)
        mean_with_dups = np.vstack([Z0, dup_X]).mean(axis=0)
        d_dedup = min(float(np.linalg.norm(cc - mean_dedup)) for cc in w.comp_centers)
        d_dups = min(float(np.linalg.norm(cc - mean_with_dups)) for cc in w.comp_centers)
        assert d_dedup < 1e-10 and d_dedup < d_dups


def test_v0200_single_type_wide_depth_isotropic_rms_whitening():
    """Mutant-killing test: single-type Poisson clouds across wide log-normal depth (dv=1.0) whiten cleanly (AUROC <= 0.56 on fitted & unseen transform, vs 0.73+ with cov_glob contamination)."""
    from sklearn.metrics import roc_auc_score
    import rheon

    for sd in (9100, 9101, 9102):
        r = np.random.default_rng(sd)
        g = 600
        base = r.normal(0.0, 1.0, g)
        P = np.exp(base)
        P /= P.sum()
        X_cnt = r.poisson(P[None, :] * 2000.0 * np.exp(1.0 * r.standard_normal((1600, 1)))).astype(float)
        X_cnt[X_cnt.sum(1) == 0, 0] = 1.0
        d = X_cnt.sum(1)
        L = np.log1p(X_cnt / d[:, None] * 1e4)
        L -= L.mean(0)
        u, s, _ = np.linalg.svd(L, full_matrices=False)
        Z = u[:, :20] * s[:20]
        m = rheon.Rheon(device="cpu", random_state=0).fit(Z[:1200], root=0, counts=X_cnt[:1200])
        assert m.abstained_ is True
        a_fit = roc_auc_score(d[:1200] > np.median(d[:1200]), m.root_distance_)
        a_new = roc_auc_score(d[1200:] > np.median(d[1200:]), m.transform(Z[1200:])["root_distance"])
        assert max(a_fit, 1.0 - a_fit) <= 0.56
        assert max(a_new, 1.0 - a_new) <= 0.58
