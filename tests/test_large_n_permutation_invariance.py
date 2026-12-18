"""Regression tests for deterministic row-permutation-invariant subsampling above N = 16,384."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import spearmanr

from rheon import Rheon
import rheon.geometry as geom


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float = 0.04) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return Z @ Q.T + rng.normal(0.0, noise, (Z.shape[0], D))


def test_large_n_deterministic_row_permutation_invariance():
    """Above N=16,384, denoising, static-null BIC, rooted fit, and unrooted fit must be row-permutation invariant."""
    rng = np.random.default_rng(77)
    N = 20_000
    s = rng.uniform(0.0, 1.0, N)
    Z = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)])
    X = _embed(Z, 20, rng, 0.04)
    perm = rng.permutation(N)
    r0 = int(np.argmin(s))
    rp = int(np.where(perm == r0)[0][0])

    # 1. Denoising projection must be row-permutation invariant
    gd0 = geom.gavish_donoho_denoise(X, seed=0, device="cpu")
    gdp = geom.gavish_donoho_denoise(X[perm], seed=0, device="cpu")
    assert gd0["r_gd"] == gdp["r_gd"]
    assert float(np.max(np.abs(gd0["X_den"][perm] - gdp["X_den"]))) < 1e-11

    # 2. Rooted fit must select identical landmarks and match pseudotime to < 1e-9
    m0 = Rheon(device="cpu", random_state=0).fit(X, root=r0)
    mp = Rheon(device="cpu", random_state=0).fit(X[perm], root=rp)
    assert np.array_equal(np.sort(perm[mp.sub_["lm_idx"]]), np.sort(m0.sub_["lm_idx"]))
    assert float(np.nanmax(np.abs(m0.pseudotime_[perm] - mp.pseudotime_))) < 1e-9

    # 3. Unrooted fit and TWO-NN d_c must remain row-permutation invariant
    m0_u = Rheon(device="cpu", random_state=0).fit(X)
    mp_u = Rheon(device="cpu", random_state=0).fit(X[perm])
    assert float(np.nanmax(np.abs(m0_u.pseudotime_[perm] - mp_u.pseudotime_))) < 1e-9
    assert abs(m0_u.sub_["components"][0]["d_c"] - mp_u.sub_["components"][0]["d_c"]) < 1e-9

    # 4. Static-null BIC above N=16,384 must be row-permutation invariant and still abstain on Gaussians
    X_g = rng.standard_normal((N, 10))
    perm_g = rng.permutation(N)
    st0 = geom.test_component_static_null(X_g, {"M_c": 100, "force_mp_static": False}, seed=0)
    stp = geom.test_component_static_null(X_g[perm_g], {"M_c": 100, "force_mp_static": False}, seed=0)
    assert st0["is_static"] is True and stp["is_static"] is True
    assert st0["delta_bic"] == stp["delta_bic"]


def test_large_n_sparse_float32_backed_shift_rotation_and_scale_invariance(tmp_path):
    """Symmetric controls: float32 CSR, backed h5ad, shift +1e3, orthogonal rotation, and 1e-5 scale stay invariant."""
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(77)
    N = 20_000
    s = rng.uniform(0.0, 1.0, N)
    X = _embed(np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]), 20, rng, 0.08)
    perm = rng.permutation(N)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 20)))
    r0 = int(np.argmin(s))
    rp = int(np.where(perm == r0)[0][0])

    # 1. Orthogonal rotation, 1e-5 scale, and permuted +1e3 shift
    m_base = Rheon(device="cpu", random_state=0).fit(X, root=r0)
    m_rot = Rheon(device="cpu", random_state=0).fit(X @ Q, root=r0)
    m_sc = Rheon(device="cpu", random_state=0).fit(X * 1e-5, root=r0)
    m_sh = Rheon(device="cpu", random_state=0).fit((X + 1e3)[perm], root=rp)
    assert float(np.nanmax(np.abs(m_base.pseudotime_ - m_rot.pseudotime_))) < 1e-9
    assert float(np.nanmax(np.abs(m_base.pseudotime_ - m_sc.pseudotime_))) < 1e-9
    assert float(np.nanmax(np.abs(m_base.pseudotime_[perm] - m_sh.pseudotime_))) < 1e-9
    assert float(spearmanr(s, m_base.pseudotime_)[0]) > 0.99

    # 2. float32 CSR/CSC sparse column-sum and denoising parity under permutation
    X_csr = sp.csr_matrix(X.astype(np.float32))
    X_csc = X_csr.tocsc()
    s_csr0 = geom._sparse_col_sum_f64(X_csr, X.shape[1])
    s_csrp = geom._sparse_col_sum_f64(X_csr[perm], X.shape[1])
    s_csc0 = geom._sparse_col_sum_f64(X_csc, X.shape[1])
    s_cscp = geom._sparse_col_sum_f64(X_csc[perm], X.shape[1])
    s_ref = X.astype(np.float32).astype(np.float64).sum(axis=0, keepdims=True)
    assert float(np.max(np.abs(s_csr0 - s_ref))) < 1e-10
    assert float(np.max(np.abs(s_csr0 - s_csrp))) < 1e-10
    assert float(np.max(np.abs(s_csc0 - s_cscp))) < 1e-10
    assert np.array_equal(geom._sparse_col_sum_f64(sp.csr_matrix((10, X.shape[1]), dtype=np.float32), X.shape[1]), np.zeros((1, X.shape[1])))

    gd_sp0 = geom.gavish_donoho_denoise(X_csr, seed=0, device="cpu")
    gd_spp = geom.gavish_donoho_denoise(X_csr[perm], seed=0, device="cpu")
    assert float(np.max(np.abs(gd_sp0["X_den"][perm] - gd_spp["X_den"]))) < 1e-11

    # 3. Backed read-only AnnData CSR parity under permutation
    p0 = tmp_path / "bk0.h5ad"
    pp = tmp_path / "bkp.h5ad"
    anndata.AnnData(X=X_csr).write_h5ad(p0)
    anndata.AnnData(X=X_csr[perm]).write_h5ad(pp)
    a0 = anndata.read_h5ad(p0, backed="r")
    ap = anndata.read_h5ad(pp, backed="r")
    try:
        gd_b0 = geom.gavish_donoho_denoise(a0.X, seed=0, device="cpu")
        gd_bp = geom.gavish_donoho_denoise(ap.X, seed=0, device="cpu")
        assert float(np.max(np.abs(gd_b0["X_den"][perm] - gd_bp["X_den"]))) < 1e-11
    finally:
        a0.file.close()
        ap.file.close()


def test_large_n_twonn_rank_seed_avoids_1d_lattice_bias_and_multicomponent_xden():
    """Fixed-seed norm-rank sampling avoids 1-D TWO-NN lattice bias at N=200k; multi-component >16k stays invariant."""
    rng = np.random.default_rng(79)
    # 1. Clean monotonic 1-D curve at N=200,000: mid-stratum quantiles bias TWO-NN d_c upward (~1.75),
    # whereas fixed-seed norm-rank selection keeps d_c near 1.0 and stays row-permutation invariant.
    N_big = 200_000
    t = rng.uniform(0.0, 10.0, N_big)
    X_1d = np.column_stack([t, 0.2 * np.sin(t)])
    perm_big = rng.permutation(N_big)
    sub0 = geom._canonical_norm_subsample(X_1d, None, max_rows=16384, rank_seed=0)
    subp = geom._canonical_norm_subsample(X_1d[perm_big], None, max_rows=16384, rank_seed=0)
    d0 = geom.twonn_intrinsic_dim(X_1d[sub0], seed=0)
    dp = geom.twonn_intrinsic_dim(X_1d[perm_big][subp], seed=0)
    assert 0.85 <= d0 <= 1.15, f"Expected d_c ~ 1.0 on 200k 1-D curve, got {d0:.3f}"
    assert abs(d0 - dp) < 1e-12

    # 2. Multi-component (len(cell_c) < N and > 16,384) exercises the X_den component subsample path
    N_c = 17_000
    s = rng.uniform(0.0, 1.0, N_c)
    Q, _ = np.linalg.qr(rng.standard_normal((15, 2)))
    X_tr = np.column_stack([3.0 * s, 0.5 * np.sin(np.pi * s)]) @ Q.T + rng.normal(0.0, 0.04, (N_c, 15))
    X_st = rng.standard_normal((N_c, 15)) * 0.3 + 12.0
    X_two = np.vstack([X_tr, X_st])
    perm_two = rng.permutation(len(X_two))
    r0 = int(np.argmin(s))
    rp = int(np.where(perm_two == r0)[0][0])

    m0 = Rheon(device="cpu", random_state=0).fit(X_two, root=r0)
    mp = Rheon(device="cpu", random_state=0).fit(X_two[perm_two], root=rp)
    assert m0.is_static_[N_c:].mean() > 0.95
    assert m0.is_static_[:N_c].mean() < 0.05
    assert float(spearmanr(s, m0.pseudotime_[:N_c])[0]) > 0.98
    assert np.array_equal(m0.is_static_[perm_two], mp.is_static_)
    valid = ~m0.is_static_[perm_two]
    assert float(np.nanmax(np.abs(m0.pseudotime_[perm_two][valid] - mp.pseudotime_[valid]))) < 1e-9
