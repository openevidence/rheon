"""Tests for exact all-row zero-subsampling counts_null certification."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh

from rheon.counts_null import _BinaryResidualOp, _PoissonResidualOp, _fit_bernoulli_cloglog_rank1, _is_poisson_compositional_null


def test_poisson_operator_matches_dense_reference_exactly():
    rng = np.random.default_rng(101)
    n, g = 280, 620
    L_t = 300.0 * (20.0 ** rng.uniform(0.0, 1.0, n))
    pg = rng.dirichlet(np.full(g, 0.5))
    C = rng.poisson(np.outer(L_t, pg)).astype(np.float64)
    L = C.sum(axis=1)
    gsum = C.sum(axis=0)
    keep = gsum > 0
    C = C[:, keep]
    gsum = gsum[keep]
    tot = float(L.sum())
    mu = np.outer(L, gsum) / tot
    R_raw = (C - mu) / np.sqrt(np.maximum(mu, 1.0))
    col_vsum = np.minimum(mu, 1.0).sum(axis=0)
    col_tau = np.maximum(1.0, np.sum(R_raw * R_raw, axis=0) / np.maximum(col_vsum, 1e-12))
    R = R_raw / np.sqrt(col_tau)[None, :]

    lz = (np.log(L) - np.mean(np.log(L))) / np.std(np.log(L))
    qb, _ = np.linalg.qr(np.column_stack([np.ones(n), lz, lz ** 2, lz ** 3]), mode="reduced")
    K_R = R @ R.T
    kq = K_R @ qb
    K_Rr = K_R - kq @ qb.T - qb @ kq.T + qb @ (qb.T @ kq) @ qb.T
    sv_ref = float(np.sqrt(eigh(K_R, eigvals_only=True)[-1]))
    tsq_ref = float(np.sum(K_Rr * K_Rr))

    for mat in (sp.csr_matrix(C), C):
        op = _PoissonResidualOp(mat, L, gsum, tot)
        np.testing.assert_allclose(op.row_vsum, np.minimum(mu, 1.0).sum(axis=1), rtol=1e-12, atol=1e-12)
        assert abs(op.col_vmax - float(np.max(np.minimum(mu, 1.0).sum(axis=0)))) < 1e-11
        assert abs(op.frob_sq - float(np.sum(R * R))) / float(np.sum(R * R)) < 1e-12
        v = rng.normal(size=(C.shape[1], 3))
        u = rng.normal(size=(n, 3))
        np.testing.assert_allclose(op.matmat(v), R @ v, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(op.rmatmat(u), R.T @ u, rtol=1e-12, atol=1e-12)
        assert abs(op.leading_sv() - sv_ref) < 1e-9
        tsq_op = op.trace_sq_residualized(op.rmatmat(qb))
        assert abs(tsq_op - tsq_ref) / tsq_ref < 1e-11


def test_binary_operator_matches_dense_reference_exactly():
    rng = np.random.default_rng(202)
    n, g = 220, 140
    a_t = 0.2 * (15.0 ** rng.uniform(0.0, 1.0, n))
    b_t = rng.gamma(1.0, 1.0, g)
    B = (rng.random((n, g)) < -np.expm1(-np.outer(a_t, b_t))).astype(np.float64)
    keep_r = (B.sum(1) > 0) & (B.sum(1) < g)
    keep_c = (B[keep_r].sum(0) > 0) & (B[keep_r].sum(0) < int(keep_r.sum()))
    B = B[keep_r][:, keep_c]
    alpha, beta = _fit_bernoulli_cloglog_rank1(sp.csr_matrix(B))
    op = _BinaryResidualOp(sp.csr_matrix(B), alpha, beta)
    eta = np.minimum(np.outer(alpha, beta), -float(np.log(np.finfo(np.float64).eps)))
    P = -np.expm1(-eta)
    V = P * np.exp(-eta)
    R = (B - P) / np.sqrt(float(np.max(V)))
    sv_ref = float(np.sqrt(eigh(R @ R.T, eigvals_only=True)[-1]))
    assert abs(op.leading_sv() - sv_ref) < 1e-8
    assert abs(op.frob_sq - float(np.sum(R * R))) / float(np.sum(R * R)) < 1e-12


def test_allrow_counts_null_permutation_invariance_above_1024():
    rng = np.random.default_rng(303)
    n, g = 1800, 120
    L = 300.0 * (20.0 ** rng.uniform(0.0, 1.0, n))
    C = rng.poisson(np.outer(L, rng.dirichlet(np.full(g, 0.5)))).astype(np.int32)
    X = np.log1p(C / np.maximum(C.sum(axis=1, keepdims=True), 1.0) * 1e4)
    u, sv, _ = np.linalg.svd(X - X.mean(axis=0, keepdims=True), full_matrices=False)
    Z = u[:, :15] * sv[:15]
    rp = rng.permutation(n)
    cp = rng.permutation(g)
    ra = _is_poisson_compositional_null(Z, sp.csr_matrix(C))
    rb = _is_poisson_compositional_null(Z[rp], sp.csr_matrix(C[rp][:, cp]))
    assert ra["is_null"] is True and rb["is_null"] is True
    assert abs(ra["poisson_mp_ratio"] - rb["poisson_mp_ratio"]) < 1e-10
    assert abs(ra["counts_coupling_z"] - rb["counts_coupling_z"]) < 1e-9
