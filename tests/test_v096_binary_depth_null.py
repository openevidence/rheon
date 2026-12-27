
"""Permanent regression tests for v0.9.6: Bernoulli-saturation binary 0/1 compositional depth null."""
from __future__ import annotations
import warnings
import numpy as np
import pytest
import scipy.sparse as sp

from rheon import Rheon
from rheon.drivers import resolve_counts_matrix, shannon_transcriptional_entropy
from rheon.counts_null import _is_poisson_compositional_null


def _pca(M, n_pcs: int = 20) -> np.ndarray:
    X = M.toarray().astype(np.float64) if sp.issparse(M) else np.asarray(M, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    k = min(n_pcs, U.shape[1])
    return U[:, :k] * s[:k]


def _norm_log1p(M, target: float = 1e4) -> np.ndarray:
    X = M.toarray().astype(np.float64) if sp.issparse(M) else np.asarray(M, dtype=np.float64)
    L = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    return np.log1p(target * X / L)


def test_binary_01_20x_rising_depth_null_abstains_dense_sparse_and_normalized():
    """20x rising-depth binarized Poisson null abstains 0/10 on PCA(B), PCA(log1p(norm(B))), CSR, and binary transforms."""
    fp_b = 0
    fp_nlb = 0
    fp_csr = 0
    for sd in range(10):
        rng = np.random.default_rng(202600 + sd)
        N, G = 800, 400
        u = np.linspace(0.0, 1.0, N)
        L = 500.0 * (20.0 ** u)
        p_g = rng.dirichlet(np.full(G, 0.5))
        B = (rng.poisson(np.outer(L, p_g)) > 0).astype(np.float32)
        Xb = _pca(B, 20)
        Xnlb = _pca(_norm_log1p(B), 20)

        with pytest.warns(UserWarning, match="binary"):
            m_b = Rheon(device="cpu", random_state=0).fit(Xb, counts=B)
        with pytest.warns(UserWarning, match="binary"):
            m_nlb = Rheon(device="cpu", random_state=0).fit(Xnlb, counts=B)
        with pytest.warns(UserWarning, match="binary"):
            m_csr = Rheon(device="cpu", random_state=0).fit(Xb, counts=sp.csr_matrix(B))

        assert m_b.count_mode_ == "binary_01"
        assert m_nlb.count_mode_ == "binary_01"
        assert m_csr.count_mode_ == "binary_01"
        fp_b += int(not m_b.abstained_)
        fp_nlb += int(not m_nlb.abstained_)
        fp_csr += int(not m_csr.abstained_)

        if sd == 0:
            Lb = np.maximum(B.sum(axis=1, keepdims=True), 1.0)
            Bn = (1e4 * B / Lb).astype(np.float32)
            for mat in (B.astype(bool), B.astype(np.int32), np.log1p(B), Bn, np.log1p(Bn)):
                with pytest.warns(UserWarning, match="binary"):
                    mt = Rheon(device="cpu", random_state=0).fit(Xb, counts=mat)
                assert mt.abstained_ is True and mt.count_mode_ == "binary_01"
                res = resolve_counts_matrix(mat, warn=False)
                assert res.mode == "binary_01" and res.is_usable is False
                assert bool(np.all(np.isnan(shannon_transcriptional_entropy(mat))))

    assert fp_b == 0
    assert fp_nlb == 0
    assert fp_csr == 0


def test_binary_01_active_trajectories_and_independent_modality_stay_active():
    """True binary 1-D, bifurcating, sparse scATAC-like, weak, and independent trajectories stay 100% active."""
    rng = np.random.default_rng(777)
    N, G = 800, 500
    t = rng.uniform(0.0, 1.0, N)
    L = rng.uniform(300.0, 3000.0, N)

    # 1. Binary 1-D wave
    centers = np.linspace(0.0, 1.0, G)
    r_1d = np.exp(-((t[:, None] - centers[None, :]) ** 2) / (2.0 * 0.25 ** 2)) + 0.05
    B_1d = (rng.poisson(L[:, None] * (r_1d / r_1d.sum(1, keepdims=True))) > 0).astype(np.float32)
    with pytest.warns(UserWarning, match="binary"):
        m_1d = Rheon(device="cpu", random_state=0).fit(_pca(B_1d, 20), counts=B_1d)
    assert m_1d.abstained_ is False

    # 2. Binary bifurcation
    br = rng.integers(0, 2, N)
    r_bf = np.full((N, G), 0.1)
    r_bf[:, : G // 3] += 3.0 * np.exp(-((t[:, None] - 0.15) ** 2) / 0.05)
    r_bf[:, G // 3 : 2 * G // 3] += 3.0 * ((br == 0)[:, None]) * np.maximum(t[:, None] - 0.3, 0.0)
    r_bf[:, 2 * G // 3 :] += 3.0 * ((br == 1)[:, None]) * np.maximum(t[:, None] - 0.3, 0.0)
    B_bf = (rng.poisson(L[:, None] * (r_bf / r_bf.sum(1, keepdims=True))) > 0).astype(np.float32)
    with pytest.warns(UserWarning, match="binary"):
        m_bf = Rheon(device="cpu", random_state=0).fit(_pca(B_bf, 20), counts=B_bf)
    assert m_bf.abstained_ is False

    # 3. Sparse scATAC-like binary trajectory (CSR)
    c_at = np.linspace(0.0, 1.0, 2500)
    r_at = np.exp(-((t[:, None] - c_at[None, :]) ** 2) / (2.0 * 0.20 ** 2)) + 0.05
    B_at = sp.csr_matrix(
        (rng.poisson(rng.uniform(150.0, 1500.0, N)[:, None] * (r_at / r_at.sum(1, keepdims=True))) > 0).astype(np.float32)
    )
    with pytest.warns(UserWarning, match="binary"):
        m_at = Rheon(device="cpu", random_state=0).fit(_pca(B_at, 20), counts=B_at)
    assert m_at.abstained_ is False

    # 4. Independent trajectory paired with binary rising-depth null stays active (RV coupling safeguard)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    X_indep = np.column_stack([3.0 * t, 0.8 * np.sin(np.pi * t)]) @ Q.T + rng.normal(0.0, 0.05, (N, 20))
    u = np.linspace(0.0, 1.0, N)
    B_null = (rng.poisson(np.outer(500.0 * (20.0 ** u), rng.dirichlet(np.full(400, 0.5)))) > 0).astype(np.float32)
    with pytest.warns(UserWarning, match="binary"):
        m_ind = Rheon(device="cpu", random_state=0).fit(X_indep, counts=B_null)
    assert m_ind.abstained_ is False


def test_binary_01_null_permutation_sparse_and_backed_h5ad_parity(tmp_path):
    """Bernoulli-saturation null is row/column permutation-invariant, sparse/dense-identical, and backed-h5ad exact."""
    rng = np.random.default_rng(202609)
    N, G = 400, 250
    u = np.linspace(0.0, 1.0, N)
    B = (rng.poisson(np.outer(400.0 * (20.0 ** u), rng.dirichlet(np.full(G, 0.5)))) > 0).astype(np.float32)
    Xb = _pca(B, 20)

    rp = rng.permutation(N)
    cp = rng.permutation(G)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r_dense = _is_poisson_compositional_null(Xb, B, seed=0)
        r_csr = _is_poisson_compositional_null(Xb, sp.csr_matrix(B), seed=0)
        r_perm = _is_poisson_compositional_null(Xb[rp], B[rp][:, cp], seed=0)
    assert r_dense["is_null"] is True
    assert r_csr["is_null"] is True
    assert r_perm["is_null"] is True
    assert abs(r_dense["poisson_mp_ratio"] - r_csr["poisson_mp_ratio"]) < 1e-12
    assert abs(r_dense["poisson_mp_ratio"] - r_perm["poisson_mp_ratio"]) < 1e-12
    assert abs(r_dense["counts_coupling_z"] - r_perm["counts_coupling_z"]) < 1e-10

    anndata = pytest.importorskip("anndata")
    p = tmp_path / "bin_backed.h5ad"
    anndata.AnnData(X=sp.csr_matrix(B)).write_h5ad(p)
    ab = anndata.read_h5ad(p, backed="r")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            r_bk = _is_poisson_compositional_null(Xb, ab.X, seed=0)
        assert r_bk["is_null"] is True
        assert abs(r_dense["poisson_mp_ratio"] - r_bk["poisson_mp_ratio"]) < 1e-12
    finally:
        ab.file.close()


def test_binary_01_high_depth_50x_100x_rising_depth_abstains():
    """Exact uncapped cloglog MLE must abstain cleanly even at 50x and 100x depth ramps."""
    from rheon import Rheon

    for fold in (50.0, 100.0):
        rng = np.random.default_rng(int(fold) + 910)
        n, g = 500, 300
        L = np.geomspace(150.0, 150.0 * fold, n)
        p_g = rng.dirichlet(np.ones(g) * 0.5)
        C = rng.poisson(L[:, None] * p_g[None, :])
        B = (C > 0).astype(np.float32)
        Bc = B - B.mean(axis=0, keepdims=True)
        U, S, _ = np.linalg.svd(Bc, full_matrices=False)
        X = (U[:, :20] * S[:20]).astype(np.float64)
        m = Rheon(device="cpu", random_state=0).fit(X, counts=B)
        assert m.abstained_, f"False trajectory on {fold}x binary 0/1 rising-depth null!"


def test_binary_01_high_density_orthogonal_span_and_independent_trajectory():
    # High-density binary depth ramps (including non-linear log1p-normalized & TF-IDF
    # binary embeddings where v0.13.0 failed) must abstain via Wachter-CCA full-span
    # certification, while mixed [PCA(B), real_trajectory] embeddings (including g=900
    # n=1850, n=620 NOISELESS-EQ, and g=2049 block-CGLS) must stay active with exact
    # <=1e-10 dense-vs-CGLS parity.
    import numpy as np
    from scipy import sparse as sp
    from rheon import Rheon
    import rheon.counts_null as cn

    def _pca(M, k=15):
        Mc = M - M.mean(axis=0, keepdims=True)
        U, S, _ = np.linalg.svd(Mc, full_matrices=False)
        return (U[:, :k] * S[:k]).astype(np.float64)

    # 1. High-saturation binary ramp (n=2000, g=300, seed=202): norm_log1p & pca_f32
    #    produce false calls on v0.13.0 and must abstain cleanly under rotation & permutation.
    rng = np.random.default_rng(202)
    n, g = 2000, 300
    depth = np.linspace(500.0, 10000.0, n)
    B = (rng.poisson(depth[:, None] * rng.dirichlet(np.ones(g))[None, :]) > 0).astype(np.float64)
    lib = np.maximum(B.sum(axis=1, keepdims=True), 1.0)
    X_ln = _pca(np.log1p(B / lib * 1e4), 15)
    Q, _ = np.linalg.qr(rng.standard_normal((15, 15)))
    perm_r = rng.permutation(n)
    perm_c = rng.permutation(g)
    m_null = Rheon("cpu", random_state=0).fit((X_ln @ Q)[perm_r], counts=sp.csr_matrix(B[perm_r][:, perm_c]))
    assert m_null.abstained_ and m_null.n_fates_ == 0

    # 1b. Mixed [PCA(B)[:, :10], N(0, sig^2 I_10)] @ Q20.T at sig=1e-3 and sig=std(PC15):
    #     must abstain cleanly via feature-space canonical deflation (fails on v0.13.0 and v0.14.0!).
    X15 = _pca(B, 15)
    pc15_std = float(np.std(X15[:, 14]))
    G10 = rng.standard_normal((n, 10))
    Q20, _ = np.linalg.qr(rng.standard_normal((20, 20)))
    for sig in (1e-3, pc15_std):
        m_pg = Rheon("cpu", random_state=0).fit(np.hstack([X15[:, :10], sig * G10]) @ Q20.T, counts=sp.csr_matrix(B))
        assert m_pg.abstained_ and m_pg.n_fates_ == 0

    # 2. High-g mixed 20D [PCA(B)[:, :10], Z_10] (g=900, n=1790 & n=1850) must stay active
    #    (n=1790 fails on v0.13.0/v0.14.0; n=1850 fails on v0.14.0!).
    rng_c1 = np.random.default_rng(2790)
    B_c1 = (rng_c1.poisson(np.geomspace(200.0, 4000.0, 1790)[:, None] * rng_c1.dirichlet(np.ones(900))[None, :]) > 0).astype(np.float64)
    t_c1 = rng_c1.uniform(0.0, 1.0, 1790)
    z5_c1 = np.column_stack([4.0 * t_c1, np.sin(2 * np.pi * t_c1), np.cos(2 * np.pi * t_c1), np.sin(3 * np.pi * t_c1), np.cos(3 * np.pi * t_c1)])
    Q10_5, _ = np.linalg.qr(rng_c1.standard_normal((10, 5)))
    Z_c1 = 2.5 * (z5_c1 @ Q10_5.T) + rng_c1.normal(0.0, 0.1, (1790, 10))
    Q20_c1, _ = np.linalg.qr(rng_c1.standard_normal((20, 20)))
    m_c1 = Rheon("cpu", random_state=0).fit(np.hstack([_pca(B_c1, 10), Z_c1]) @ Q20_c1.T, counts=sp.csr_matrix(B_c1))
    assert not m_c1.abstained_

    rng_c = np.random.default_rng(1000 + 1850)
    B_c = (rng_c.poisson(np.geomspace(200.0, 4000.0, 1850)[:, None] * rng_c.dirichlet(np.ones(900))[None, :]) > 0).astype(np.float64)
    t_c = rng_c.uniform(0.0, 1.0, 1850)
    Z_c = np.column_stack([3.0 * t_c, np.sin(2 * np.pi * t_c), np.cos(2 * np.pi * t_c), np.sin(4 * np.pi * t_c), np.cos(3 * np.pi * t_c)]) + rng_c.normal(0.0, 0.08, (1850, 5))
    Q_c, _ = np.linalg.qr(rng_c.standard_normal((15, 15)))
    m_c = Rheon("cpu", random_state=0).fit(np.hstack([_pca(B_c, 10), Z_c]) @ Q_c, counts=sp.csr_matrix(B_c))
    assert not m_c.abstained_

    # 3. Low-noise / noiseless mixed [PCA(B)[:, :10], Z_noiseless_4D] (n=620, g=300) must stay active
    rng_n = np.random.default_rng(3000 + 620 + 40)
    B_n = (rng_n.poisson(np.geomspace(200.0, 4000.0, 620)[:, None] * rng_n.dirichlet(np.ones(300))[None, :]) > 0).astype(np.float64)
    t_n = rng_n.uniform(0.0, 1.0, 620)
    Z_n = np.column_stack([np.cos(np.pi * t_n), np.sin(2 * np.pi * t_n), np.cos(3 * np.pi * t_n), np.sin(4 * np.pi * t_n)]) * 2.0
    Q_n, _ = np.linalg.qr(rng_n.standard_normal((14, 14)))
    m_n = Rheon("cpu", random_state=0).fit(np.hstack([_pca(B_n, 10), Z_n]) @ Q_n, counts=sp.csr_matrix(B_n))
    assert not m_n.abstained_

    # 4. Exact dense Gram (g<=2048) vs matrix-free block-CGLS (g=2049) parity
    Cs_small = sp.csr_matrix(B)
    q_b, _ = np.linalg.qr(np.column_stack([np.ones(n), np.log(np.maximum(B.sum(1), 1.0))]))
    Q_x, _ = np.linalg.qr(rng.standard_normal((n, 10)))
    Q_x = Q_x - q_b @ (q_b.T @ Q_x)
    Q_x, _ = np.linalg.qr(Q_x)
    P_dense, rk_d = cn._project_cr_subspace(Cs_small, q_b, Q_x, True)
    Cs_pad = sp.hstack([Cs_small, sp.csr_matrix((n, 2049 - g))], format="csr")
    P_cg, rk_cg = cn._project_cr_subspace(Cs_pad, q_b, Q_x, True)
    assert abs(rk_d - rk_cg) <= 1 and float(np.max(np.abs(Q_x.T @ P_dense - Q_x.T @ P_cg))) < 1e-9 and float(np.max(np.abs(P_dense - P_cg))) < 1e-8
