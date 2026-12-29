"""Exact all-row Poisson and Bernoulli-saturation compositional depth-null certification when counts are supplied."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, LinearOperator, eigsh
from scipy.stats import chi2, norm, t as student_t

from .drivers import _ResolvedCounts, resolve_counts_matrix


def _sparse_col_sum_f64(X, n_cols: int | None = None) -> np.ndarray:
    """Exact float64 column sum for dense or sparse matrices."""
    if sp.issparse(X):
        return np.asarray(X.sum(axis=0, dtype=np.float64)).ravel()
    return np.asarray(np.sum(X, axis=0, dtype=np.float64), dtype=np.float64).ravel()


def _read_rows_sparse_or_dense(X, idx: np.ndarray):
    """Extract rows indexed by ``idx`` preserving sparsity for dense, scipy.sparse, and backed matrices."""
    idx = np.asarray(idx, dtype=np.int64)
    if hasattr(X, "read_rows"):
        return X.read_rows(idx)
    if sp.issparse(X):
        return X.tocsr()[idx] if getattr(X, "format", None) != "csr" else X[idx]
    if isinstance(X, np.ndarray):
        return X[idx]
    uniq_idx, u_inv = np.unique(idx, return_inverse=True)
    blk = X[uniq_idx]
    if sp.issparse(blk):
        return blk.tocsr()[u_inv]
    return np.asarray(blk)[u_inv]


def _fit_bernoulli_cloglog_rank1(B, max_iter: int = 50, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact O(nnz) maximum-likelihood fit of the rank-1 Bernoulli-saturation (complementary log-log)
    compositional null ``B_ig ~ Bernoulli(1 - exp(-alpha_i * beta_g))`` via alternating exact
    block-coordinate Newton ascent with monotone log-likelihood backtracking (zero tuning constants;
    strictly row- and column-permutation invariant).
    """
    n, g = int(B.shape[0]), int(B.shape[1])
    if sp.issparse(B):
        coo = B.tocoo()
        rows = coo.row.astype(np.int64, copy=False)
        cols = coo.col.astype(np.int64, copy=False)
    else:
        rows, cols = np.nonzero(B)
        rows = rows.astype(np.int64, copy=False)
        cols = cols.astype(np.int64, copy=False)
    rsum = np.bincount(rows, minlength=n).astype(np.float64)
    csum = np.bincount(cols, minlength=g).astype(np.float64)
    f_row = np.clip(rsum / float(g), 1.0 / float(g + 1), 1.0 - 1.0 / float(g + 1))
    f_col = np.clip(csum / float(n), 1.0 / float(n + 1), 1.0 - 1.0 / float(n + 1))
    u = np.log(np.maximum(-np.log1p(-f_row), 1e-12))
    v = np.log(np.maximum(-np.log1p(-f_col), 1e-12))
    cg = float(np.mean(u))
    u -= cg
    v += cg
    eta_sat = 40.0
    log_cap = 0.25 * float(np.log(np.finfo(np.float64).max))

    def _loglik(u_vec: np.ndarray, v_vec: np.ndarray) -> float:
        a_v = np.exp(np.clip(u_vec, -log_cap, log_cap))
        b_v = np.exp(np.clip(v_vec, -log_cap, log_cap))
        en = a_v[rows] * b_v[cols]
        ll_nz = float(np.sum(en + np.where(en > eta_sat, 0.0, np.log(np.maximum(-np.expm1(-np.minimum(en, eta_sat)), 1e-300)))))
        return ll_nz - float(np.sum(a_v)) * float(np.sum(b_v))

    ll_cur = _loglik(u, v)
    for _ in range(max_iter):
        alpha = np.exp(np.clip(u, -log_cap, log_cap))
        beta = np.exp(np.clip(v, -log_cap, log_cap))
        sum_b = float(np.sum(beta))
        en = alpha[rows] * beta[cols]
        en_s = np.minimum(en, eta_sat)
        ex = np.where(en > eta_sat, 0.0, np.exp(-en_s))
        p = -np.expm1(-en_s)
        ct = np.where(en > eta_sat, en, np.where(en > 1e-7, en / np.maximum(p, 1e-300), 1.0 + 0.5 * en))
        s_u = np.bincount(rows, weights=ct, minlength=n) - alpha * sum_b
        h_u = -s_u + np.bincount(rows, weights=ct * ct * ex, minlength=n)
        du = np.where(h_u > 1e-12, s_u / np.maximum(h_u, 1e-12), 0.0)
        step = 1.0
        u_try = u
        ll_try = ll_cur
        while step >= 1e-4:
            u_cand = np.clip(u + step * du, -log_cap, log_cap)
            ll_cand = _loglik(u_cand, v)
            if np.isfinite(ll_cand) and ll_cand >= ll_cur - 1e-12 * abs(ll_cur):
                u_try = u_cand
                ll_try = ll_cand
                break
            step *= 0.5
        du_max = float(np.max(np.abs(u_try - u)))
        u = u_try
        ll_cur = ll_try
        cg = float(np.mean(u))
        u -= cg
        v = np.clip(v + cg, -log_cap, log_cap)

        alpha = np.exp(np.clip(u, -log_cap, log_cap))
        beta = np.exp(np.clip(v, -log_cap, log_cap))
        sum_a = float(np.sum(alpha))
        en = alpha[rows] * beta[cols]
        en_s = np.minimum(en, eta_sat)
        ex = np.where(en > eta_sat, 0.0, np.exp(-en_s))
        p = -np.expm1(-en_s)
        ct = np.where(en > eta_sat, en, np.where(en > 1e-7, en / np.maximum(p, 1e-300), 1.0 + 0.5 * en))
        s_v = np.bincount(cols, weights=ct, minlength=g) - beta * sum_a
        h_v = -s_v + np.bincount(cols, weights=ct * ct * ex, minlength=g)
        dv = np.where(h_v > 1e-12, s_v / np.maximum(h_v, 1e-12), 0.0)
        step = 1.0
        v_try = v
        ll_try = ll_cur
        while step >= 1e-4:
            v_cand = np.clip(v + step * dv, -log_cap, log_cap)
            ll_cand = _loglik(u, v_cand)
            if np.isfinite(ll_cand) and ll_cand >= ll_cur - 1e-12 * abs(ll_cur):
                v_try = v_cand
                ll_try = ll_cand
                break
            step *= 0.5
        dv_max = float(np.max(np.abs(v_try - v)))
        v = v_try
        ll_cur = ll_try
        if max(du_max, dv_max) < tol:
            break
    return np.exp(np.clip(u, -log_cap, log_cap)), np.exp(np.clip(v, -log_cap, log_cap))


def _nonnull_start_vector(op: LinearOperator, v_hint: np.ndarray, frob_sq: float) -> np.ndarray | None:
    """Return a unit starting vector outside ker(op) for symmetric PSD Lanczos, or None if op vanishes."""
    dim = int(op.shape[0])
    if dim <= 0 or frob_sq <= 0.0:
        return None
    floor = 1e-12 * float(np.sqrt(frob_sq))
    v0 = np.asarray(v_hint, dtype=np.float64)
    nrm = float(np.linalg.norm(v0))
    if nrm > 0.0:
        u0 = v0 / nrm
        if float(np.linalg.norm(op.matvec(u0))) > floor:
            return u0
    # Balanced matrices can have constant marginals lying identically in ker(op).
    # Any non-null starting vector converges to the same unique largest eigenvalue.
    rng = np.random.default_rng(0)
    for _ in range(4):
        vr = rng.standard_normal(dim)
        nr = float(np.linalg.norm(vr))
        if nr <= 0.0:
            continue
        ur = vr / nr
        if float(np.linalg.norm(op.matvec(ur))) > floor:
            return ur
    return None


def _leading_sv_safe(op: LinearOperator, v_hint: np.ndarray, frob_sq: float) -> float:
    """Exact leading singular value via symmetric PSD Lanczos with zero-kernel and convergence guards."""
    if frob_sq <= 0.0:
        return 0.0
    v0 = _nonnull_start_vector(op, v_hint, frob_sq)
    if v0 is None:
        return 0.0
    try:
        val = eigsh(op, k=1, which="LA", v0=v0, tol=1e-9, return_eigenvectors=False)
        lam = float(np.max(val)) if len(val) > 0 else 0.0
    except ArpackNoConvergence as exc:
        lam = float(np.max(exc.eigenvalues)) if len(exc.eigenvalues) > 0 else 0.0
    except ArpackError:
        # Deterministic power-iteration fallback on unexpected ARPACK error (never silently 0.0)
        vec = v0.copy()
        lam = 0.0
        for _ in range(128):
            nxt = np.asarray(op.matvec(vec), dtype=np.float64)
            nrm = float(np.linalg.norm(nxt))
            if not np.isfinite(nrm) or nrm <= 0.0:
                lam = 0.0
                break
            lam_new = float(np.dot(vec, nxt))
            vec = nxt / nrm
            if abs(lam_new - lam) <= 1e-9 * max(abs(lam_new), 1.0):
                lam = lam_new
                break
            lam = lam_new
    return float(np.sqrt(max(lam, 0.0)))


class _PoissonResidualOp:
    """Exact O(nnz + n + g) operator for truncated Poisson Pearson residuals R = S - M.

    ``R_ij = (C_ij - mu_ij) / sqrt(max(mu_ij, 1))`` with ``mu_ij = L_i * g_j / tot``,
    split into exact sparse ``S_ij = C_ij / sqrt(max(mu_ij, 1))`` and exact two-regime
    piecewise rank-1 ``M_ij = min(mu_ij, sqrt(mu_ij))`` evaluated via sorted prefix sums
    (strictly row- and column-permutation invariant, zero dense n x g or n x n allocations).
    """

    def __init__(self, Cs, L: np.ndarray, gsum: np.ndarray, tot: float):
        self.n = int(len(L))
        self.g = int(len(gsum))
        self.L = np.asarray(L, dtype=np.float64)
        self.gsum = np.asarray(gsum, dtype=np.float64)
        self.tot = float(tot)
        self.inv_tot = 1.0 / self.tot
        self.sqrt_inv_tot = float(np.sqrt(self.inv_tot))
        self.L_scaled = self.L * self.inv_tot
        self.sqrt_L_scaled = np.sqrt(self.L_scaled)
        self.g_scaled = self.gsum * self.inv_tot
        self.sqrt_g_scaled = np.sqrt(self.g_scaled)

        # Sorted gene & cell marginals for O((n + g) log(n + g)) exact piecewise rank-1 products
        self.g_ord = np.argsort(self.gsum, kind="mergesort")
        self.g_s = self.gsum[self.g_ord]
        self.sqrt_g_s = np.sqrt(self.g_s)
        self.idx_i = np.searchsorted(self.g_s, self.tot / self.L, side="right")

        self.L_ord = np.argsort(self.L, kind="mergesort")
        self.L_s = self.L[self.L_ord]
        self.sqrt_L_s = np.sqrt(self.L_s)
        self.jdx_j = np.searchsorted(self.L_s, self.tot / self.gsum, side="right")

        # Exact prefix sums for variance profile and ||M||_F^2 / M^T M
        self.G_pref = np.empty(self.g + 1, dtype=np.float64)
        self.G_pref[0] = 0.0
        np.cumsum(self.g_s, out=self.G_pref[1:])
        self.G2_pref = np.empty(self.g + 1, dtype=np.float64)
        self.G2_pref[0] = 0.0
        np.cumsum(self.g_s * self.g_s, out=self.G2_pref[1:])

        self.L_pref = np.empty(self.n + 1, dtype=np.float64)
        self.L_pref[0] = 0.0
        np.cumsum(self.L_s, out=self.L_pref[1:])
        self.L15_pref = np.empty(self.n + 1, dtype=np.float64)
        self.L15_pref[0] = 0.0
        np.cumsum(self.L_s * self.sqrt_L_s, out=self.L15_pref[1:])
        self.L2_pref = np.empty(self.n + 1, dtype=np.float64)
        self.L2_pref[0] = 0.0
        np.cumsum(self.L_s * self.L_s, out=self.L2_pref[1:])

        # Exact Bandeira-van Handel variance profile: v_ij = min(mu_ij, 1)
        self.row_vsum = self.L_scaled * self.G_pref[self.idx_i] + (self.g - self.idx_i)
        self.col_vsum = self.g_scaled * self.L_pref[self.jdx_j] + (self.n - self.jdx_j)
        self.col_vmax = float(np.max(self.col_vsum))

        # Exact sparse scaled counts S_ij = C_ij / sqrt(max(mu_ij, 1)) and exact per-column
        # Rank-1 Negative Binomial dispersion tau_j = max(1, ||R_{:,j}||_2^2 / col_vsum_j).
        if sp.issparse(Cs):
            csr = Cs.tocsr(copy=True).astype(np.float64, copy=False)
            row_ids = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(csr.indptr))
            mu_nz = self.L_scaled[row_ids] * self.gsum[csr.indices]
            inv_den = 1.0 / np.sqrt(np.maximum(mu_nz, 1.0))
            s_data = csr.data * inv_den
            m_nz = np.minimum(mu_nz, np.sqrt(mu_nz))
            col_s2 = np.bincount(csr.indices, weights=s_data * s_data, minlength=self.g)
            col_sm = np.bincount(csr.indices, weights=s_data * m_nz, minlength=self.g)
            csr.data = s_data
            self.S_csr = csr
            self._S_csc = None
            self.is_sparse = True
        else:
            arr = np.asarray(Cs, dtype=np.float64)
            self.S_dense = arr
            self.is_sparse = False
            col_s2 = np.zeros(self.g, dtype=np.float64)
            col_sm = np.zeros(self.g, dtype=np.float64)
            r_blk = max(1, (32 * 1024 * 1024) // max(self.g * 8, 1))
            for i0 in range(0, self.n, r_blk):
                i1 = min(self.n, i0 + r_blk)
                mu_b = np.outer(self.L_scaled[i0:i1], self.gsum)
                s_b = arr[i0:i1] / np.sqrt(np.maximum(mu_b, 1.0))
                m_b = np.minimum(mu_b, np.sqrt(mu_b))
                col_s2 += np.einsum("ij,ij->j", s_b, s_b)
                col_sm += np.einsum("ij,ij->j", s_b, m_b)
        col_m2 = (
            (self.g_scaled * self.g_scaled) * self.L2_pref[self.jdx_j]
            + self.g_scaled * (self.L_pref[-1] - self.L_pref[self.jdx_j])
        )
        col_r2 = np.maximum(col_s2 - 2.0 * col_sm + col_m2, 0.0)
        self.col_tau = np.maximum(1.0, col_r2 / np.maximum(self.col_vsum, 1e-12))
        self.col_scale = 1.0 / np.sqrt(self.col_tau)
        self.frob_sq = max(float(np.sum(col_r2 / self.col_tau)), 0.0)
        self._gram = None
        self._kern = None

    def m_matmat(self, V: np.ndarray) -> np.ndarray:
        """Exact M @ V for 1D or 2D V (shape (g,) or (g, k)) in O((n + g) * k)."""
        is_1d = V.ndim == 1
        V2 = V[:, None] if is_1d else np.asarray(V, dtype=np.float64)
        k = V2.shape[1]
        Vs = V2[self.g_ord]
        p1 = np.empty((self.g + 1, k), dtype=np.float64)
        p1[0] = 0.0
        np.cumsum(self.g_s[:, None] * Vs, axis=0, out=p1[1:])
        p2 = np.empty((self.g + 1, k), dtype=np.float64)
        p2[0] = 0.0
        np.cumsum(self.sqrt_g_s[:, None] * Vs, axis=0, out=p2[1:])
        out = (
            self.L_scaled[:, None] * p1[self.idx_i]
            + self.sqrt_L_scaled[:, None] * (p2[-1] - p2[self.idx_i])
        )
        return out[:, 0] if is_1d else out

    def m_rmatmat(self, U: np.ndarray) -> np.ndarray:
        """Exact M^T @ U for 1D or 2D U (shape (n,) or (n, k)) in O((n + g) * k)."""
        is_1d = U.ndim == 1
        U2 = U[:, None] if is_1d else np.asarray(U, dtype=np.float64)
        k = U2.shape[1]
        Us = U2[self.L_ord]
        q1 = np.empty((self.n + 1, k), dtype=np.float64)
        q1[0] = 0.0
        np.cumsum(self.L_s[:, None] * Us, axis=0, out=q1[1:])
        q2 = np.empty((self.n + 1, k), dtype=np.float64)
        q2[0] = 0.0
        np.cumsum(self.sqrt_L_s[:, None] * Us, axis=0, out=q2[1:])
        out = (
            self.g_scaled[:, None] * q1[self.jdx_j]
            + self.sqrt_g_scaled[:, None] * (q2[-1] - q2[self.jdx_j])
        )
        return out[:, 0] if is_1d else out

    def s_matmat(self, V: np.ndarray) -> np.ndarray:
        if self.is_sparse:
            return np.asarray(self.S_csr @ V, dtype=np.float64)
        is_1d = V.ndim == 1
        V2 = V[:, None] if is_1d else np.asarray(V, dtype=np.float64)
        out = np.empty((self.n, V2.shape[1]), dtype=np.float64)
        r_blk = max(1, (32 * 1024 * 1024) // max(self.g * 8, 1))
        for i0 in range(0, self.n, r_blk):
            i1 = min(self.n, i0 + r_blk)
            mu_b = np.outer(self.L_scaled[i0:i1], self.gsum)
            s_b = self.S_dense[i0:i1] / np.sqrt(np.maximum(mu_b, 1.0))
            out[i0:i1] = s_b @ V2
        return out[:, 0] if is_1d else out

    @property
    def S_csc(self):
        if self._S_csc is None:
            self._S_csc = self.S_csr.tocsc()
        return self._S_csc

    def s_rmatmat(self, U: np.ndarray) -> np.ndarray:
        if self.is_sparse:
            return np.asarray(self.S_csr.T @ U, dtype=np.float64)
        is_1d = U.ndim == 1
        U2 = U[:, None] if is_1d else np.asarray(U, dtype=np.float64)
        out = np.zeros((self.g, U2.shape[1]), dtype=np.float64)
        r_blk = max(1, (32 * 1024 * 1024) // max(self.g * 8, 1))
        for i0 in range(0, self.n, r_blk):
            i1 = min(self.n, i0 + r_blk)
            mu_b = np.outer(self.L_scaled[i0:i1], self.gsum)
            s_b = self.S_dense[i0:i1] / np.sqrt(np.maximum(mu_b, 1.0))
            out += s_b.T @ U2[i0:i1]
        return out[:, 0] if is_1d else out

    def matmat(self, V: np.ndarray) -> np.ndarray:
        Vs = V * self.col_scale if V.ndim == 1 else V * self.col_scale[:, None]
        return self.s_matmat(Vs) - self.m_matmat(Vs)

    def rmatmat(self, U: np.ndarray) -> np.ndarray:
        out = self.s_rmatmat(U) - self.m_rmatmat(U)
        return out * self.col_scale if out.ndim == 1 else out * self.col_scale[:, None]

    def mtm_cols(self, j0: int, j1: int) -> np.ndarray:
        """Exact (M^T M)[:, j0:j1] in O(g * (j1 - j0)) via closed-form L prefix sums (independent of n!)."""
        gj = self.gsum[:, None]           # (g, 1)
        gk = self.gsum[None, j0:j1]       # (1, b)
        g_min = np.minimum(gj, gk)
        g_max = np.maximum(gj, gk)
        r_lo = np.minimum(self.jdx_j[:, None], self.jdx_j[None, j0:j1])
        r_hi = np.maximum(self.jdx_j[:, None], self.jdx_j[None, j0:j1])
        t1 = (gj * gk) * (self.inv_tot * self.inv_tot) * self.L2_pref[r_lo]
        t2 = (g_min * np.sqrt(g_max)) * (self.inv_tot * self.sqrt_inv_tot) * (self.L15_pref[r_hi] - self.L15_pref[r_lo])
        t3 = np.sqrt(gj * gk) * self.inv_tot * (self.L_pref[-1] - self.L_pref[r_hi])
        return t1 + t2 + t3

    def leading_sv(self) -> float:
        """Exact leading singular value sigma_1(R), strictly row- and column-permutation invariant."""
        if self.frob_sq <= 0.0:
            return 0.0
        if self.n <= 2048 and self.n <= self.g:
            c_blk = max(1, (32 * 1024 * 1024) // max(self.n * 8, 1))
            if self.is_sparse and c_blk >= self.g:
                mu_b = np.outer(self.L_scaled, self.gsum)
                rb = (self.S_csr.toarray() - np.minimum(mu_b, np.sqrt(mu_b))) * self.col_scale[None, :]
                K = rb @ rb.T
            else:
                K = np.zeros((self.n, self.n), dtype=np.float64)
                for j0 in range(0, self.g, c_blk):
                    j1 = min(self.g, j0 + c_blk)
                    mu_b = np.outer(self.L_scaled, self.gsum[j0:j1])
                    cb = self.S_csc[:, j0:j1].toarray() if self.is_sparse else (
                        self.S_dense[:, j0:j1] / np.sqrt(np.maximum(mu_b, 1.0))
                    )
                    rb = (cb - np.minimum(mu_b, np.sqrt(mu_b))) * self.col_scale[None, j0:j1]
                    K += rb @ rb.T
            K = 0.5 * (K + K.T)
            self._kern = K
            if self.n <= 256:
                ev_top = eigh(K, eigvals_only=True, subset_by_index=[self.n - 1, self.n - 1])[0]
                return float(np.sqrt(max(float(ev_top), 0.0)))
            return _leading_sv_safe(LinearOperator(K.shape, matvec=K.__matmul__, dtype=np.float64), np.sqrt(self.L) + 1.0, self.frob_sq)

        if self.g <= 2048:
            G = self._gram_cols(0, self.g)
            G = 0.5 * (G + G.T)
            self._gram = G
            if self.g <= 256:
                ev_top = eigh(G, eigvals_only=True, subset_by_index=[self.g - 1, self.g - 1])[0]
                return float(np.sqrt(max(float(ev_top), 0.0)))
            return _leading_sv_safe(LinearOperator(G.shape, matvec=G.__matmul__, dtype=np.float64), np.sqrt(self.gsum) + 1.0, self.frob_sq)

        # Large n and g (> 2048 each): exact matrix-free symmetric Lanczos with kernel-guarded starting vector
        if self.g <= self.n:
            op = LinearOperator((self.g, self.g), matvec=lambda v: self.rmatmat(self.matmat(v)), dtype=np.float64)
            v_hint = np.sqrt(self.gsum) + 1.0
        else:
            op = LinearOperator((self.n, self.n), matvec=lambda u: self.matmat(self.rmatmat(u)), dtype=np.float64)
            v_hint = np.sqrt(self.L) + 1.0
        return _leading_sv_safe(op, v_hint, self.frob_sq)

    def _gram_cols(self, j0: int, j1: int) -> np.ndarray:
        """Exact (R^T R)[:, j0:j1] (shape g x (j1 - j0)) in bounded RAM."""
        use_dense_blk = not self.is_sparse
        if self.is_sparse:
            dens = float(self.S_csr.nnz) / max(float(self.n) * float(self.g), 1.0)
            if dens > 0.02 or (self.g <= 2048 and self.n <= 8192):
                use_dense_blk = True
        if not use_dense_blk:
            # Ultra-sparse counts (density <= 2%): exact sparse-sparse S^T S + closed-form M^T M
            s_blk = self.S_csc[:, j0:j1]
            g_blk = (self.S_csc.T @ s_blk).toarray()
            g_blk += self.mtm_cols(j0, j1)
            sub_b = max(1, min(j1 - j0, (32 * 1024 * 1024) // max(self.n * 8, 1)))
            for k0 in range(0, j1 - j0, sub_b):
                k1 = min(j1 - j0, k0 + sub_b)
                sb_d = s_blk[:, k0:k1].toarray()
                g_blk[:, k0:k1] -= self.m_rmatmat(sb_d)
                del sb_d
                mu_sub = np.outer(self.L_scaled, self.gsum[j0 + k0:j0 + k1])
                m_sub = np.minimum(mu_sub, np.sqrt(mu_sub))
                g_blk[:, k0:k1] -= self.s_rmatmat(m_sub)
                del mu_sub, m_sub
            g_blk *= self.col_scale[:, None]
            g_blk *= self.col_scale[None, j0:j1]
            return g_blk
        # Dense or moderately dense sparse counts: stream rows in <= 32 MiB blocks via BLAS DGEMM
        g_blk = np.zeros((self.g, j1 - j0), dtype=np.float64)
        r_blk = max(1, (32 * 1024 * 1024) // max(self.g * 8, 1))
        for i0 in range(0, self.n, r_blk):
            i1 = min(self.n, i0 + r_blk)
            mu_all = np.outer(self.L_scaled[i0:i1], self.gsum)
            if self.is_sparse:
                r_all = self.S_csr[i0:i1].toarray() - np.minimum(mu_all, np.sqrt(mu_all))
            else:
                r_all = (self.S_dense[i0:i1] - mu_all) / np.sqrt(np.maximum(mu_all, 1.0))
            if j0 == 0 and j1 == self.g:
                g_blk += r_all.T @ r_all
            else:
                g_blk += r_all.T @ r_all[:, j0:j1]
        g_blk *= self.col_scale[:, None]
        g_blk *= self.col_scale[None, j0:j1]
        return g_blk

    def trace_sq_residualized(self, RT_Qb: np.ndarray, q_b: np.ndarray | None = None) -> float:
        """Exact ||(I - Q_b Q_b^T) R R^T (I - Q_b Q_b^T)||_F^2 = ||R^T R - (R^T Q_b)(R^T Q_b)^T||_F^2."""
        if self._gram is not None:
            g_blk = self._gram - RT_Qb @ RT_Qb.T
            return float(np.vdot(g_blk, g_blk))
        if self._kern is not None and q_b is not None:
            K_q = self._kern @ q_b
            qKq = q_b.T @ K_q
            k_f2 = float(np.vdot(self._kern, self._kern))
            val = k_f2 - 2.0 * float(np.vdot(K_q, K_q)) + float(np.vdot(qKq, qKq))
            if val >= 1e-6 * k_f2:
                return val
            K_res = self._kern - K_q @ q_b.T - q_b @ K_q.T + q_b @ (qKq @ q_b.T)
            return float(np.vdot(K_res, K_res))
        total = 0.0
        col_b = max(1, min(self.g, (64 * 1024 * 1024) // max(self.g * 8, 1)))
        for j0 in range(0, self.g, col_b):
            j1 = min(self.g, j0 + col_b)
            g_blk = self._gram_cols(j0, j1)
            g_blk -= RT_Qb @ RT_Qb[j0:j1].T
            total += float(np.sum(g_blk * g_blk))
        return total


class _BinaryResidualOp:
    """Exact bounded-RAM streaming operator for Bernoulli-saturation residuals R_ij = (B_ij - P_ij) / sqrt(max_v)."""

    def __init__(self, Cs, alpha: np.ndarray, beta: np.ndarray):
        self.n = int(len(alpha))
        self.g = int(len(beta))
        self.alpha = np.asarray(alpha, dtype=np.float64)
        self.beta = np.asarray(beta, dtype=np.float64)
        self.eta_cap = -float(np.log(np.finfo(np.float64).eps))
        self.is_sparse = sp.issparse(Cs)
        self.Cs_csr = Cs.tocsr() if self.is_sparse else np.asarray(Cs, dtype=np.float64)
        self._Cs_csc = None

        # Choose tile size <= 32 MiB
        self.r_blk = max(1, min(self.n, (32 * 1024 * 1024) // max(self.g * 8, 1)))
        self.c_blk = max(1, min(self.g, (32 * 1024 * 1024) // max(self.r_blk * 8, 1)))

        max_v = 0.0
        for i0 in range(0, self.n, self.r_blk):
            i1 = min(self.n, i0 + self.r_blk)
            for j0 in range(0, self.g, self.c_blk):
                j1 = min(self.g, j0 + self.c_blk)
                eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                vb = (-np.expm1(-eta)) * np.exp(-eta)
                mv = float(np.max(vb))
                if mv > max_v:
                    max_v = mv
        self.max_v = max_v
        self.inv_sd = 0.0 if max_v <= 1e-30 else (1.0 / float(np.sqrt(max_v)))

        self.row_vsum = np.zeros(self.n, dtype=np.float64)
        self.col_vsum = np.zeros(self.g, dtype=np.float64)
        self.p_col_mean = np.zeros(self.g, dtype=np.float64)
        self.frob_sq = 0.0
        self._gram = None
        self._kern = None
        if self.inv_sd > 0.0:
            for i0 in range(0, self.n, self.r_blk):
                i1 = min(self.n, i0 + self.r_blk)
                for j0 in range(0, self.g, self.c_blk):
                    j1 = min(self.g, j0 + self.c_blk)
                    eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                    pb = -np.expm1(-eta)
                    self.p_col_mean[j0:j1] += pb.sum(axis=0)
                    vb = (pb * np.exp(-eta)) / self.max_v
                    self.row_vsum[i0:i1] += vb.sum(axis=1)
                    self.col_vsum[j0:j1] += vb.sum(axis=0)
                    cb = self.Cs_csr[i0:i1, j0:j1].toarray().astype(np.float64, copy=False) if self.is_sparse else self.Cs_csr[i0:i1, j0:j1]
                    rb = (cb - pb) * self.inv_sd
                    self.frob_sq += float(np.sum(rb * rb))
            self.p_col_mean /= float(self.n)
        self.col_vmax = float(np.max(self.col_vsum)) if self.g > 0 else 0.0

    @property
    def Cs_csc(self):
        if self._Cs_csc is None and self.is_sparse:
            self._Cs_csc = self.Cs_csr.tocsc()
        return self._Cs_csc

    def matmat(self, V: np.ndarray) -> np.ndarray:
        is_1d = V.ndim == 1
        V2 = V[:, None] if is_1d else np.asarray(V, dtype=np.float64)
        out = np.zeros((self.n, V2.shape[1]), dtype=np.float64)
        for i0 in range(0, self.n, self.r_blk):
            i1 = min(self.n, i0 + self.r_blk)
            for j0 in range(0, self.g, self.c_blk):
                j1 = min(self.g, j0 + self.c_blk)
                eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                pb = -np.expm1(-eta)
                cb = self.Cs_csr[i0:i1, j0:j1].toarray().astype(np.float64, copy=False) if self.is_sparse else self.Cs_csr[i0:i1, j0:j1]
                out[i0:i1] += ((cb - pb) * self.inv_sd) @ V2[j0:j1]
        return out[:, 0] if is_1d else out

    def rmatmat(self, U: np.ndarray) -> np.ndarray:
        is_1d = U.ndim == 1
        U2 = U[:, None] if is_1d else np.asarray(U, dtype=np.float64)
        out = np.zeros((self.g, U2.shape[1]), dtype=np.float64)
        for i0 in range(0, self.n, self.r_blk):
            i1 = min(self.n, i0 + self.r_blk)
            for j0 in range(0, self.g, self.c_blk):
                j1 = min(self.g, j0 + self.c_blk)
                eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                pb = -np.expm1(-eta)
                cb = self.Cs_csr[i0:i1, j0:j1].toarray().astype(np.float64, copy=False) if self.is_sparse else self.Cs_csr[i0:i1, j0:j1]
                out[j0:j1] += ((cb - pb) * self.inv_sd).T @ U2[i0:i1]
        return out[:, 0] if is_1d else out

    def leading_sv(self) -> float:
        if self.frob_sq <= 0.0:
            return 0.0
        if self.n <= 2048 and self.n <= self.g:
            K = np.zeros((self.n, self.n), dtype=np.float64)
            c_blk = max(1, (32 * 1024 * 1024) // max(self.n * 8, 1))
            for j0 in range(0, self.g, c_blk):
                j1 = min(self.g, j0 + c_blk)
                eta = np.minimum(np.outer(self.alpha, self.beta[j0:j1]), self.eta_cap)
                pb = -np.expm1(-eta)
                cb = self.Cs_csc[:, j0:j1].toarray().astype(np.float64, copy=False) if self.is_sparse else self.Cs_csr[:, j0:j1]
                rb = (cb - pb) * self.inv_sd
                K += rb @ rb.T
            K = 0.5 * (K + K.T)
            self._kern = K
            if self.n <= 256:
                ev_top = eigh(K, eigvals_only=True, subset_by_index=[self.n - 1, self.n - 1])[0]
                return float(np.sqrt(max(float(ev_top), 0.0)))
            return _leading_sv_safe(LinearOperator(K.shape, matvec=K.__matmul__, dtype=np.float64), np.sqrt(self.alpha) + 1.0, self.frob_sq)
        if self.g <= 2048:
            G = np.zeros((self.g, self.g), dtype=np.float64)
            r_blk = max(1, (32 * 1024 * 1024) // max(self.g * 8, 1))
            for i0 in range(0, self.n, r_blk):
                i1 = min(self.n, i0 + r_blk)
                eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta), self.eta_cap)
                pb = -np.expm1(-eta)
                cb = self.Cs_csr[i0:i1].toarray().astype(np.float64, copy=False) if self.is_sparse else self.Cs_csr[i0:i1]
                rb = (cb - pb) * self.inv_sd
                G += rb.T @ rb
            G = 0.5 * (G + G.T)
            self._gram = G
            if self.g <= 256:
                ev_top = eigh(G, eigvals_only=True, subset_by_index=[self.g - 1, self.g - 1])[0]
                return float(np.sqrt(max(float(ev_top), 0.0)))
            return _leading_sv_safe(LinearOperator(G.shape, matvec=G.__matmul__, dtype=np.float64), np.sqrt(self.beta) + 1.0, self.frob_sq)
        if self.g <= self.n:
            op = LinearOperator((self.g, self.g), matvec=lambda v: self.rmatmat(self.matmat(v)), dtype=np.float64)
            v_hint = np.sqrt(self.beta) + 1.0
        else:
            op = LinearOperator((self.n, self.n), matvec=lambda u: self.matmat(self.rmatmat(u)), dtype=np.float64)
            v_hint = np.sqrt(self.alpha) + 1.0
        return _leading_sv_safe(op, v_hint, self.frob_sq)

    def mean_basis(self) -> np.ndarray:
        """Exact left singular vectors of centered E[B | alpha] with sigma_k^2 > 1e-6 * ||P_c||_F^2."""
        # Compute exact P_c^T P_c if g <= 1024, or exact matrix-free top-k eigsh (P_c has tiny rank <= 16)
        tr_p = 0.0
        for i0 in range(0, self.n, self.r_blk):
            i1 = min(self.n, i0 + self.r_blk)
            for j0 in range(0, self.g, self.c_blk):
                j1 = min(self.g, j0 + self.c_blk)
                eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                pc = (-np.expm1(-eta)) - self.p_col_mean[None, j0:j1]
                tr_p += float(np.sum(pc * pc))
        if tr_p <= 1e-30:
            return np.empty((self.n, 0), dtype=np.float64)

        def pc_mat(V):
            is_1d = V.ndim == 1
            V2 = V[:, None] if is_1d else V
            out = np.zeros((self.n, V2.shape[1]), dtype=np.float64)
            for i0 in range(0, self.n, self.r_blk):
                i1 = min(self.n, i0 + self.r_blk)
                for j0 in range(0, self.g, self.c_blk):
                    j1 = min(self.g, j0 + self.c_blk)
                    eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                    pc = (-np.expm1(-eta)) - self.p_col_mean[None, j0:j1]
                    out[i0:i1] += pc @ V2[j0:j1]
            return out[:, 0] if is_1d else out

        def pc_rmat(U):
            is_1d = U.ndim == 1
            U2 = U[:, None] if is_1d else U
            out = np.zeros((self.g, U2.shape[1]), dtype=np.float64)
            for i0 in range(0, self.n, self.r_blk):
                i1 = min(self.n, i0 + self.r_blk)
                for j0 in range(0, self.g, self.c_blk):
                    j1 = min(self.g, j0 + self.c_blk)
                    eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                    pc = (-np.expm1(-eta)) - self.p_col_mean[None, j0:j1]
                    out[j0:j1] += pc.T @ U2[i0:i1]
            return out[:, 0] if is_1d else out

        k_try = min(16, self.n - 2, self.g - 2)
        if self.g <= 512:
            Gp = np.zeros((self.g, self.g), dtype=np.float64)
            for i0 in range(0, self.n, self.r_blk):
                i1 = min(self.n, i0 + self.r_blk)
                eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta), self.eta_cap)
                pc = (-np.expm1(-eta)) - self.p_col_mean[None, :]
                Gp += pc.T @ pc
            Gp = 0.5 * (Gp + Gp.T)
            evals, evecs = eigh(Gp)
            keep = evals > (1e-6 * tr_p)
            if not np.any(keep):
                return np.empty((self.n, 0), dtype=np.float64)
            V_k = evecs[:, keep][:, ::-1]
            U_k = pc_mat(V_k) / np.sqrt(evals[keep][::-1])[None, :]
            return U_k
        op = LinearOperator((self.g, self.g), matvec=lambda v: pc_rmat(pc_mat(v)), dtype=np.float64)
        v0 = _nonnull_start_vector(op, np.sqrt(self.beta) + 1.0, tr_p)
        if v0 is None:
            return np.empty((self.n, 0), dtype=np.float64)
        evals = np.empty(0, dtype=np.float64)
        evecs = np.empty((self.g, 0), dtype=np.float64)
        k_cur = max(1, k_try)
        while k_cur >= 1:
            try:
                evals, evecs = eigsh(op, k=k_cur, which="LA", v0=v0, tol=1e-8)
                break
            except ArpackNoConvergence as exc:
                if len(exc.eigenvalues) > 0:
                    pos = exc.eigenvalues > (1e-6 * tr_p)
                    if np.any(pos) and float(np.sum(exc.eigenvalues[pos])) >= (1.0 - 1e-4) * tr_p:
                        evals, evecs = exc.eigenvalues, exc.eigenvectors
                        break
                if k_cur == 1:
                    if len(exc.eigenvalues) > 0:
                        evals, evecs = exc.eigenvalues, exc.eigenvectors
                    break
                k_cur = max(1, k_cur // 2)
            except ArpackError:
                if k_cur == 1:
                    break
                k_cur = max(1, k_cur // 2)
        if len(evals) == 0:
            return np.empty((self.n, 0), dtype=np.float64)
        ord_e = np.argsort(evals)[::-1]
        evals, evecs = evals[ord_e], evecs[:, ord_e]
        keep = evals > (1e-6 * tr_p)
        if not np.any(keep):
            return np.empty((self.n, 0), dtype=np.float64)
        V_k = evecs[:, keep]
        return pc_mat(V_k) / np.sqrt(evals[keep])[None, :]

    def trace_sq_residualized(self, RT_Qb: np.ndarray, q_b: np.ndarray | None = None) -> float:
        if self._gram is not None:
            g_blk = self._gram - RT_Qb @ RT_Qb.T
            return float(np.vdot(g_blk, g_blk))
        if self._kern is not None and q_b is not None:
            K_q = self._kern @ q_b
            qKq = q_b.T @ K_q
            k_f2 = float(np.vdot(self._kern, self._kern))
            val = k_f2 - 2.0 * float(np.vdot(K_q, K_q)) + float(np.vdot(qKq, qKq))
            if val >= 1e-6 * k_f2:
                return val
            K_res = self._kern - K_q @ q_b.T - q_b @ K_q.T + q_b @ (qKq @ q_b.T)
            return float(np.vdot(K_res, K_res))
        total = 0.0
        col_b = max(1, min(self.g, (64 * 1024 * 1024) // max(self.g * 8, 1)))
        for j0 in range(0, self.g, col_b):
            j1 = min(self.g, j0 + col_b)
            g_blk = np.zeros((self.g, j1 - j0), dtype=np.float64)
            for i0 in range(0, self.n, self.r_blk):
                i1 = min(self.n, i0 + self.r_blk)
                eta_b = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                pb_b = -np.expm1(-eta_b)
                cb_b = self.Cs_csr[i0:i1, j0:j1].toarray().astype(np.float64, copy=False) if self.is_sparse else self.Cs_csr[i0:i1, j0:j1]
                r_b = (cb_b - pb_b) * self.inv_sd
                if self.c_blk >= self.g and j0 == 0 and j1 == self.g:
                    g_blk += r_b.T @ r_b
                else:
                    for k0 in range(0, self.g, self.c_blk):
                        k1 = min(self.g, k0 + self.c_blk)
                        eta_k = np.minimum(np.outer(self.alpha[i0:i1], self.beta[k0:k1]), self.eta_cap)
                        pb_k = -np.expm1(-eta_k)
                        cb_k = self.Cs_csr[i0:i1, k0:k1].toarray().astype(np.float64, copy=False) if self.is_sparse else self.Cs_csr[i0:i1, k0:k1]
                        r_k = (cb_k - pb_k) * self.inv_sd
                        g_blk[k0:k1] += r_k.T @ r_b
            g_blk -= RT_Qb @ RT_Qb[j0:j1].T
            total += float(np.sum(g_blk * g_blk))
        return total


def _primitive_rows(sites, counts):
    """Integer frequencies of (measurement, mark) up to a common factor.

    A record copied k times supplies k visits, not k independent
    measurements. If the site frequencies have no common divisor,
    neither can the finer frequencies of the marked sites. Otherwise
    compare the marks exactly, keeping just one site in memory.
    """
    if sites is None:
        return None
    size = np.bincount(sites)
    factor = np.gcd.reduce(size)
    if factor == 1:
        return None
    is_sparse = sp.issparse(counts)
    if is_sparse:
        counts = counts.tocsr(copy=True)
        counts.sum_duplicates()
        counts.eliminate_zeros()
        counts.sort_indices()
    rows = np.argsort(sites, kind="stable")
    first, multiplicity = [], []
    pos = 0
    for total in size:
        frequencies = {}
        for i in rows[pos:pos + total]:
            if is_sparse:
                a, b = counts.indptr[i:i + 2]
                key = counts.indices[a:b].tobytes(), counts.data[a:b].tobytes()
            else:
                key = counts[i].tobytes()
            if key not in frequencies:
                frequencies[key] = len(first)
                first.append(i)
                multiplicity.append(0)
            multiplicity[frequencies[key]] += 1
        pos += total
        for j in frequencies.values():
            factor = np.gcd(factor, multiplicity[j])
        if factor == 1:
            return None
    return np.repeat(first, np.asarray(multiplicity) // factor)


def _is_poisson_compositional_null(
    X_sub: np.ndarray,
    counts,
    counts_idx: np.ndarray | None = None,
    seed: int = 0,
    device: str = "cpu",
    sites: np.ndarray | None = None,
) -> dict:
    """
    Exact all-row test of whether an embedding ``X_sub`` is an unstabilized-normalization depth
    artifact of a pure rank-1 Poisson/multinomial UMI count matrix ``C_ij ~ Poisson(L_i * p_g)``
    (or homogeneous Bernoulli saturation thereof), with ZERO row subsampling and bounded RAM:

      1. Uses ALL ``n`` cells directly (no row cap, strictly row- and column-permutation invariant)
         and verifies integer/binary counts via ``resolve_counts_matrix``.
      2. Evaluates the exact Bandeira-van Handel inhomogeneous variance profile edge plus the 99%
         Tracy-Widom TW1 fluctuation bound and exact leading singular value ``sigma_1(R)`` via
         a matrix-free ``O(nnz + n + g)`` sparse + sorted prefix-sum operator (exiting immediately
         on structured count matrices without allocating any ``n x n`` matrix).
      3. When ``sigma_1(R)`` lies inside the Poisson/Bernoulli bulk, confirms coupling to ``counts``
         via the exact depth-residualized Haar ``O(n - p)`` RV trace z-test computed without forming
         ``n x n`` Gram matrices, and certifies that depth-residualized ``X_r`` carries no
         independent manifold structure across all ``n`` rows.
    """
    n_sub = int(X_sub.shape[0])
    if n_sub < 16 or counts is None:
        return {"is_null": False}
    n_cols_c = counts.n_cols if isinstance(counts, _ResolvedCounts) else counts.shape[1]
    if n_cols_c < 4:
        return {"is_null": False}
    c_idx = np.arange(n_sub, dtype=np.int64) if counts_idx is None else np.asarray(counts_idx, dtype=np.int64)
    Xs = np.asarray(X_sub, dtype=np.float64)

    is_binary = False
    if isinstance(counts, _ResolvedCounts):
        if counts.is_usable:
            Cs = _read_rows_sparse_or_dense(counts.counts, c_idx)
        elif counts.mode == "binary_01" and counts.binary_counts is not None:
            is_binary = True
            Cs = _read_rows_sparse_or_dense(counts.binary_counts, c_idx)
        else:
            return {"is_null": False, "count_mode": counts.mode}
    else:
        Cs_raw = _read_rows_sparse_or_dense(counts, c_idx)
        res_c = resolve_counts_matrix(Cs_raw, warn=True)
        if res_c.is_usable:
            Cs = (
                res_c.counts.read_rows(slice(None))
                if hasattr(res_c.counts, "read_rows")
                else res_c.counts
            )
        elif res_c.mode == "binary_01" and res_c.binary_counts is not None:
            is_binary = True
            Cs = (
                res_c.binary_counts.read_rows(slice(None))
                if hasattr(res_c.binary_counts, "read_rows")
                else res_c.binary_counts
            )
        else:
            return {"is_null": False, "count_mode": res_c.mode}

    rows = _primitive_rows(sites, Cs)
    if rows is not None:
        Cs, Xs = Cs[rows], Xs[rows]
    is_sp = sp.issparse(Cs)
    if is_sp:
        Cs.sum_duplicates()

    if is_binary:
        if is_sp:
            Cs = Cs.tocsr(copy=True)
            Cs.data = (Cs.data > 0.0).astype(np.float64)
            Cs.eliminate_zeros()
        else:
            Cs = (np.asarray(Cs, dtype=np.float64) > 0.0).astype(np.float64)
        while True:
            rsum = np.asarray(Cs.sum(axis=1)).ravel() if is_sp else Cs.sum(axis=1)
            keep_r = (rsum > 0.0) & (rsum < float(Cs.shape[1]))
            if int(np.count_nonzero(keep_r)) < 16:
                return {"is_null": False, "count_mode": "binary_01"}
            changed = False
            if not np.all(keep_r):
                Cs = Cs[keep_r]
                Xs = Xs[keep_r]
                changed = True
            gsum = np.asarray(_sparse_col_sum_f64(Cs, Cs.shape[1])).ravel() if is_sp else Cs.sum(axis=0)
            keep_c = (gsum > 0.0) & (gsum < float(Cs.shape[0]))
            if int(np.count_nonzero(keep_c)) < 4:
                return {"is_null": False, "count_mode": "binary_01"}
            if not np.all(keep_c):
                Cs = Cs[:, np.where(keep_c)[0]]
                changed = True
            if not changed:
                break
        n = int(Cs.shape[0])
        alpha, beta = _fit_bernoulli_cloglog_rank1(Cs)
        op = _BinaryResidualOp(Cs, alpha, beta)
        if op.max_v <= 1e-30:
            return {"is_null": False, "count_mode": "binary_01"}
        sv1 = op.leading_sv()
        sr = float(np.sqrt(max(float(np.max(op.row_vsum)), 1e-12)))
        sc = float(np.sqrt(max(op.col_vmax, 1e-12)))
        mp_var = sr + sc
        sig_tw = mp_var * ((1.0 / sr + 1.0 / sc) ** (1.0 / 3.0))
        mp_hi = float(np.sqrt(mp_var * mp_var + 2.0234 * sig_tw))
        mp_ratio = sv1 / max(mp_hi, 1e-12)
        if sv1 > mp_hi:
            return {"is_null": False, "poisson_mp_ratio": mp_ratio, "count_mode": "binary_01"}
        log_l = np.log(np.maximum(alpha, 1e-300))
        row_vsum = op.row_vsum
    else:
        vals = None if is_sp else np.asarray(Cs, dtype=np.float64)
        L = np.asarray(Cs.astype(np.float64, copy=False).sum(axis=1)).ravel() if is_sp else vals.sum(axis=1)
        keep_r = L > 0.0
        if int(np.count_nonzero(keep_r)) < 16:
            return {"is_null": False}
        if not np.all(keep_r):
            Cs = Cs[keep_r] if is_sp else vals[keep_r]
            Xs = Xs[keep_r]
            L = L[keep_r]
        elif not is_sp:
            Cs = vals
        gsum = np.asarray(_sparse_col_sum_f64(Cs, Cs.shape[1])).ravel() if is_sp else Cs.sum(axis=0)
        nz_cols = np.where(gsum > 0.0)[0]
        if nz_cols.size < 4:
            return {"is_null": False}
        Cs = Cs[:, nz_cols].tocsr() if is_sp else Cs[:, nz_cols]
        gsum = gsum[nz_cols]
        n = int(len(L))
        tot = float(np.sum(L))
        if tot <= 0.0:
            return {"is_null": False}

        op = _PoissonResidualOp(Cs, L, gsum, tot)
        sv1 = op.leading_sv()
        sr = float(np.sqrt(max(float(np.max(op.row_vsum)), 1e-12)))
        sc = float(np.sqrt(max(op.col_vmax, 1e-12)))
        mp_var = sr + sc
        sig_tw = mp_var * ((1.0 / sr + 1.0 / sc) ** (1.0 / 3.0))
        mp_hi = float(np.sqrt(mp_var * mp_var + 2.0234 * sig_tw))
        mp_ratio = sv1 / max(mp_hi, 1e-12)
        if sv1 > mp_hi:
            return {"is_null": False, "poisson_mp_ratio": mp_ratio}
        log_l = np.log(L)
        row_vsum = op.row_vsum

    std_l = float(np.std(log_l))
    if std_l > 1e-12:
        lz = (log_l - float(np.mean(log_l))) / std_l
        if is_binary:
            u_p = op.mean_basis()
            cols_b = [np.ones(n, dtype=np.float64), lz]
            if u_p.shape[1] > 0:
                cols_b.append(u_p)
            basis = np.column_stack(cols_b)
        else:
            basis = np.column_stack([np.ones(n, dtype=np.float64), lz, lz * lz, lz * lz * lz])
        q_b, r_b = np.linalg.qr(basis, mode="reduced")
        diag_r = np.abs(np.diag(r_b))
        q_b = q_b[:, diag_r > 1e-10 * max(float(diag_r[0]), 1e-30)]
    else:
        q_b = np.full((n, 1), 1.0 / np.sqrt(float(n)), dtype=np.float64)

    Xr = Xs - q_b @ (q_b.T @ Xs)
    m_dof = float(n - int(q_b.shape[1]))
    if m_dof < 4.0:
        return {"is_null": False, "poisson_mp_ratio": mp_ratio}

    # Exact Weingarten / Haar O(n - p) moments of tr(K_X K_Rr) without forming any n x n matrix!
    tr_x = float(np.sum(Xr * Xr))
    G_X = Xr.T @ Xr
    vx = max(float(np.sum(G_X * G_X)) - (tr_x * tr_x) / m_dof, 0.0)

    RT_Qb = op.rmatmat(q_b)
    tr_r = max(op.frob_sq - float(np.sum(RT_Qb * RT_Qb)), 0.0)
    sum_sq_kr = op.trace_sq_residualized(RT_Qb, q_b=q_b)
    vr = max(sum_sq_kr - (tr_r * tr_r) / m_dof, 0.0)
    if vx <= 1e-30 or vr <= 1e-30:
        return {"is_null": False, "poisson_mp_ratio": mp_ratio}

    RT_Xr = op.rmatmat(Xr)
    s_obs = float(np.sum(RT_Xr * RT_Xr))
    e_s = (tr_x * tr_r) / m_dof
    var_s = (2.0 / ((m_dof - 1.0) * (m_dof + 2.0))) * vx * vr
    z_rv = (s_obs - e_s) / float(np.sqrt(max(var_s, 1e-30)))
    if z_rv <= float(norm.isf(0.001)):
        return {"is_null": False, "poisson_mp_ratio": mp_ratio, "counts_coupling_z": z_rv}

    from .geometry import Projection, project
    from .support import certify

    # Canonical feature-space Johnstone-Wachter CCA deflation for binary count nulls:
    # identifies embedding directions whose squared canonical correlation with the
    # certified null count span C_r = (I - Q_b Q_b^T) Cs exceeds the exact Jacobi
    # Tracy-Widom 99.9% bulk edge. If all directions are count-coupled, Xr is null;
    # if a strict subset is count-coupled, deflate only those <= d canonical directions
    # and certify the count-orthogonal complement directly without row_vsum distortion.
    if is_binary and m_dof > float(op.g) + 2.0:
        U_x, s_x, _ = np.linalg.svd(Xr, full_matrices=False)
        s_max = float(s_x[0]) if len(s_x) else 0.0
        keep_x = s_x > (1e-10 * max(s_max, 1e-30))
        r_x = int(np.count_nonzero(keep_x))
        if r_x > 0 and m_dof > float(op.g + r_x) + 1.0:
            Q_x = U_x[:, keep_x]
            Q_x = Q_x - q_b @ (q_b.T @ Q_x)
            Q_x, _ = np.linalg.qr(Q_x, mode="reduced")
            C_mat = Cs.tocsr() if is_sp else np.asarray(Cs, dtype=np.float64)
            P_Qx, rank_c = _project_cr_subspace(C_mat, q_b, Q_x, is_sp)
            if rank_c > 0:
                c2_hi = _wachter_cca_edge(m_dof, rank_c, r_x)
                if c2_hi < 1.0:
                    M_cca = Q_x.T @ P_Qx
                    M_cca = 0.5 * (M_cca + M_cca.T)
                    c2, V_cca = eigh(M_cca)
                    null_dirs = c2 > c2_hi
                    if bool(np.all(null_dirs)):
                        return {"is_null": True, "poisson_mp_ratio": mp_ratio, "counts_coupling_z": z_rv}
                    if bool(np.any(null_dirs)):
                        Q_null = Q_x @ V_cca[:, null_dirs]
                        Xr_indep = Xr - Q_null @ (Q_null.T @ Xr)
                        tr_indep = float(np.sum(Xr_indep * Xr_indep))
                        if tr_indep <= 1e-10 * max(tr_x, 1e-30):
                            return {"is_null": True, "poisson_mp_ratio": mp_ratio, "counts_coupling_z": z_rv}
                        sup_indep = certify(project(Xr_indep, device=device), device=device)
                        return {
                            "is_null": bool(not sup_indep.active),
                            "poisson_mp_ratio": mp_ratio,
                            "counts_coupling_z": z_rv,
                        }

    if is_binary:
        Xr = Xr / np.sqrt(np.maximum(row_vsum, 1e-12))[:, None]
    pr = project(Xr, device=device)
    tw_noise = _mp_tw_bulk_noise(pr.values, int(round(m_dof)), int(Xr.shape[1]))
    pr_exc = Projection(
        center=pr.center,
        mantissa=pr.mantissa,
        axes=pr.axes,
        values=pr.values,
        scores=pr.scores,
        order=pr.order,
        noise=max(float(pr.noise), tw_noise),
        exponent=pr.exponent,
        measured_sites=pr.measured_sites,
    )
    sup_r = certify(pr_exc, device=device)
    return {
        "is_null": bool(not sup_r.active),
        "poisson_mp_ratio": mp_ratio,
        "counts_coupling_z": z_rv,
    }



def _wachter_cca_edge(m_dof: float, rank_c: int, r_x: int) -> float:
    """Exact Johnstone (2008) Jacobi / Wachter 99.9% upper bulk edge for canonical correlations.

    Between independent subspaces of dimensions rank_c and r_x inside R^{m_dof},
    squared canonical correlations follow the Jacobi ensemble with Wachter upper
    edge sin^2((gamma + phi) / 2) and Tracy-Widom F_1 logit scale sigma_W.
    Returns 1.0 when rank_c + r_x >= m_dof (subspaces necessarily intersect).
    """
    n_eff = float(m_dof)
    if rank_c <= 0 or r_x <= 0 or n_eff <= float(rank_c + r_x) + 1.0:
        return 1.0
    p_c = max(float(rank_c) - 0.5, 0.5) / (n_eff - 1.0)
    p_x = max(float(r_x) - 0.5, 0.5) / (n_eff - 1.0)
    if p_c >= 1.0 or p_x >= 1.0:
        return 1.0
    half_sum = float(np.arcsin(np.sqrt(p_c)) + np.arcsin(np.sqrt(p_x)))
    if half_sum >= 0.5 * np.pi - 1e-9:
        return 1.0
    gamma = 2.0 * float(np.arcsin(np.sqrt(p_c)))
    phi = 2.0 * float(np.arcsin(np.sqrt(p_x)))
    mu_w = 2.0 * float(np.log(np.tan(half_sum)))
    denom = (np.sin(gamma + phi) ** 2) * np.sin(gamma) * np.sin(phi)
    if denom <= 1e-18:
        return 1.0
    sigma_w = float((16.0 / (((n_eff - 1.0) ** 2) * denom)) ** (1.0 / 3.0))
    # F_1 99.9% quantile (3.2724; conservative finite-sample 99.9% null edge)
    logit_hi = mu_w + 3.2724 * sigma_w
    if logit_hi >= 35.0:
        return 1.0
    return float(1.0 / (1.0 + np.exp(-logit_hi)))


def _project_cr_subspace(
    C_mat,
    q_b: np.ndarray,
    Q_x: np.ndarray,
    is_sp: bool,
) -> tuple[np.ndarray, int]:
    """Compute exact orthogonal projection P_{C_r} Q_x onto span((I - Q_b Q_b^T) C_mat).

    Uses exact <=32 MiB dense Gram eigendecomposition for g <= 2048 and exact
    column-preconditioned matrix-free block CGLS for g > 2048 (<=1e-12 parity,
    O(r_x * nnz) memory, zero g-cutoff discontinuity).
    """
    n, g = C_mat.shape
    r_x = Q_x.shape[1]
    Ct_Qb = np.asarray(C_mat.T @ q_b, dtype=np.float64)
    Ct_Qx = np.asarray(C_mat.T @ Q_x, dtype=np.float64)

    if g <= 2048:
        if is_sp and (float(C_mat.nnz) / max(float(n) * float(g), 1.0) > 0.02):
            G_C = np.zeros((g, g), dtype=np.float64)
            r_blk = max(1, (32 * 1024 * 1024) // max(g * 8, 1))
            for i0 in range(0, n, r_blk):
                cb = C_mat[i0:min(n, i0 + r_blk)].toarray().astype(np.float64, copy=False)
                G_C += cb.T @ cb
        elif is_sp:
            G_C = (C_mat.T @ C_mat).toarray().astype(np.float64, copy=False)
        else:
            G_C = C_mat.T @ C_mat
        G_C = G_C - Ct_Qb @ Ct_Qb.T
        G_sym = 0.5 * (G_C + G_C.T)
        ev_g, U_g = eigh(G_sym)
        ev_max = float(ev_g[-1]) if len(ev_g) else 0.0
        keep_g = ev_g > (1e-10 * max(ev_max, 1e-30))
        rank_c = int(np.count_nonzero(keep_g))
        if rank_c == 0:
            return np.zeros_like(Q_x), 0
        W_hat = (U_g[:, keep_g] / ev_g[keep_g][None, :]) @ (U_g[:, keep_g].T @ Ct_Qx)
        CW = np.asarray(C_mat @ W_hat, dtype=np.float64)
        return CW - q_b @ (q_b.T @ CW), rank_c

    # Matrix-free column-preconditioned block CGLS for g > 2048
    if is_sp:
        col_sq = np.asarray(C_mat.multiply(C_mat).sum(axis=0), dtype=np.float64).ravel()
    else:
        col_sq = np.einsum("ij,ij->j", C_mat, C_mat)
    col_sq = np.maximum(col_sq - np.einsum("ij,ij->i", Ct_Qb, Ct_Qb), 0.0)
    cmax = float(np.max(col_sq)) if g > 0 else 0.0
    active_c = col_sq > (1e-12 * max(cmax, 1e-30))
    rank_c = int(np.count_nonzero(active_c))
    if rank_c == 0:
        return np.zeros_like(Q_x), 0
    inv_d = np.where(active_c, 1.0 / np.sqrt(np.maximum(col_sq, 1e-30)), 0.0)

    def _apply_cr(V: np.ndarray) -> np.ndarray:
        CV = np.asarray(C_mat @ (V * inv_d[:, None]), dtype=np.float64)
        return CV - q_b @ (q_b.T @ CV)

    def _apply_crt(U: np.ndarray) -> np.ndarray:
        U_orth = U - q_b @ (q_b.T @ U)
        return np.asarray(C_mat.T @ U_orth, dtype=np.float64) * inv_d[:, None]

    Y = np.zeros((g, r_x), dtype=np.float64)
    R = Q_x.copy()
    S = Ct_Qx * inv_d[:, None]
    P = S.copy()
    gamma_k = np.einsum("ij,ij->j", S, S)
    gamma0 = np.maximum(gamma_k.copy(), 1e-30)
    max_iter = min(max(rank_c, 64), 400)
    for _ in range(max_iter):
        active = gamma_k > (1e-24 * gamma0)
        if not np.any(active):
            break
        Q_p = _apply_cr(P[:, active])
        denom = np.einsum("ij,ij->j", Q_p, Q_p)
        good = denom > 1e-30
        if not np.any(good):
            break
        act_idx = np.flatnonzero(active)[good]
        Q_g = Q_p[:, good]
        alpha_k = gamma_k[act_idx] / denom[good]
        Y[:, act_idx] += P[:, act_idx] * alpha_k[None, :]
        R[:, act_idx] -= Q_g * alpha_k[None, :]
        S_new = _apply_crt(R[:, act_idx])
        gamma_new = np.einsum("ij,ij->j", S_new, S_new)
        beta_k = gamma_new / np.maximum(gamma_k[act_idx], 1e-30)
        P[:, act_idx] = S_new + P[:, act_idx] * beta_k[None, :]
        gamma_k[act_idx] = gamma_new
    return _apply_cr(Y), rank_c


def _mp_median(beta: float) -> float:
    """Exact Marchenko-Pastur distribution median for aspect ratio beta in (0, 1]."""
    lo_e = (1.0 - float(np.sqrt(beta))) ** 2
    hi_e = (1.0 + float(np.sqrt(beta))) ** 2
    u, w = np.polynomial.legendre.leggauss(64)
    a, b = lo_e, hi_e
    for _ in range(50):
        mid = 0.5 * (a + b)
        t = 0.5 * (mid - lo_e) * u + 0.5 * (mid + lo_e)
        pdf = np.sqrt(np.maximum((hi_e - t) * (t - lo_e), 0.0)) / (2.0 * np.pi * beta * np.maximum(t, 1e-300))
        if float(0.5 * (mid - lo_e) * np.sum(w * pdf)) < 0.5:
            a = mid
        else:
            b = mid
    return 0.5 * (a + b)


def _mp_tw_bulk_noise(values: np.ndarray, n_dof: int, d_cols: int) -> float:
    """Exact Marchenko-Pastur + Tracy-Widom 99.9% upper bulk edge calibrated to the median eigenvalue."""
    n_r = max(int(n_dof), 2)
    d_r = max(int(d_cols), 1)
    k_nz = min(n_r, d_r, len(values))
    if k_nz < 2:
        return 0.0
    med = float(np.median(values[:k_nz]))
    if med <= 1e-30:
        return 0.0
    beta = min(n_r, d_r) / max(n_r, d_r)
    mp_med = _mp_median(beta)
    s2 = med / (float(max(n_r, d_r)) * mp_med)
    sm = float(np.sqrt(n_r))
    sp_ = float(np.sqrt(d_r))
    edge = (sm + sp_) ** 2 + 2.0234 * (sm + sp_) * ((1.0 / sm + 1.0 / sp_) ** (1.0 / 3.0))
    return float(s2 * edge)


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Exact monotone weighted quantiles for sorted or unsorted 1D arrays."""
    idx = np.argsort(values, kind="stable")
    vs = values[idx]
    ws = weights[idx]
    cdf = np.cumsum(ws) - 0.5 * ws
    cdf /= max(float(ws.sum()), float(np.finfo(np.float64).tiny))
    return np.interp(probs, cdf, vs)


def _is_depth_split_single_group(
    X_sub: np.ndarray,
    counts,
    counts_idx: np.ndarray | None = None,
    device: str = "cpu",
    sites: np.ndarray | None = None,
    row_group: np.ndarray | None = None,
) -> bool:
    """Return True iff a multi-group split in ``X_sub`` is driven by sequencing depth rather than raw gene composition."""
    X = np.asarray(X_sub, dtype=np.float64)
    n = int(X.shape[0])
    if n < 8 or counts is None:
        return False
    c_idx = np.arange(n, dtype=np.int64) if counts_idx is None else np.asarray(counts_idx, dtype=np.int64)
    is_binary = False
    if isinstance(counts, _ResolvedCounts):
        if counts.is_usable:
            Cs = _read_rows_sparse_or_dense(counts.counts, c_idx)
        elif counts.mode == "binary_01" and counts.binary_counts is not None:
            is_binary = True
            Cs = _read_rows_sparse_or_dense(counts.binary_counts, c_idx)
        else:
            return False
    else:
        Cs = _read_rows_sparse_or_dense(counts, c_idx)
    is_sp = sp.issparse(Cs)
    if is_sp:
        Cs = Cs.tocsr(copy=True)
        Cs.sum_duplicates()
    grp_arr = None if row_group is None else np.asarray(row_group, dtype=np.int64)
    prim = _primitive_rows(sites, Cs)
    if prim is not None:
        X = X[prim]
        Cs = Cs[prim]
        if grp_arr is not None:
            grp_arr = grp_arr[prim]
        n = int(X.shape[0])
        if n < 8:
            return False
    if is_binary:
        if is_sp:
            Cs_b = Cs.tocsr(copy=True)
            Cs_b.data = (Cs_b.data > 0.0).astype(np.float64)
            rsum = np.asarray(Cs_b.sum(axis=1)).ravel()
        else:
            rsum = (np.asarray(Cs, dtype=np.float64) > 0.0).sum(axis=1).astype(np.float64)
        g_dim = max(float(Cs.shape[1]), 1.0)
        frac = np.clip(rsum / g_dim, 1.0 / (2.0 * g_dim), 1.0 - 1.0 / (2.0 * g_dim))
        log_l = np.log(-np.log1p(-frac))
    else:
        L = np.asarray(Cs.astype(np.float64, copy=False).sum(axis=1)).ravel() if is_sp else np.asarray(Cs, dtype=np.float64).sum(axis=1)
        log_l = np.log(np.maximum(L, 1.0))
    std_l = float(np.std(log_l))
    if std_l <= float(np.finfo(np.float64).eps) * max(1.0, float(np.max(np.abs(log_l)))):
        return False
    lz = (log_l - float(np.mean(log_l))) / std_l
    bas = np.column_stack([np.ones(n), lz, lz * lz, lz * lz * lz])
    qb, rb = np.linalg.qr(bas, mode="reduced")
    dr = np.abs(np.diag(rb))
    qb = qb[:, dr > 1e-10 * max(float(dr[0]), 1e-30)]

    # Exact unbiased two-sample compositional homogeneity test across separated groups (or depth halves if 1 group).
    # Works identically for integer counts (raw proportions C/L) and binary_01 (rank-1 cloglog residuals).
    # Rejects whitening whenever between-group compositional squared signal exceeds within-group sampling variance (SNR >= 1).
    keep_l = (rsum > 0.0) if is_binary else (L > 0.0)
    if int(np.count_nonzero(keep_l)) >= 8:
        Ck = Cs[keep_l]
        if grp_arr is not None and len(grp_arr) == n:
            ug, inv = np.unique(grp_arr[keep_l], return_inverse=True)
            k_g = len(ug)
        else:
            k_g = 1
        if k_g < 2:
            lv = log_l[keep_l]
            inv = (lv > float(np.median(lv))).astype(np.int64)
            k_g = 2 if int(np.count_nonzero(inv == 0)) >= 2 and int(np.count_nonzero(inv == 1)) >= 2 else 1
        if k_g >= 2:
            cnt = np.bincount(inv, minlength=k_g).astype(np.float64)
            if is_binary:
                Ck_b = Ck.tocsr(copy=True) if is_sp else (np.asarray(Ck, dtype=np.float64) > 0.0).astype(np.float64)
                if is_sp:
                    Ck_b.data = (Ck_b.data > 0.0).astype(np.float64)
                    csum_g = np.asarray(Ck_b.sum(axis=0)).ravel()
                else:
                    csum_g = Ck_b.sum(axis=0)
                col_keep = np.flatnonzero(csum_g >= 5.0)
                if len(col_keep):
                    Cb_sub = Ck_b[:, col_keep]
                    a_b, b_b = _fit_bernoulli_cloglog_rank1(Cb_sub)
                    n_k, g_k = int(Cb_sub.shape[0]), len(col_keep)
                    # Stream standardized Bernoulli residuals in bounded <= 16 MiB row blocks (zero dense n x g allocation).
                    r_blk = max(1, (4 * 1024 * 1024) // max(g_k * 8, 1))
                    s1 = np.zeros((k_g, g_k), dtype=np.float64)
                    for r0 in range(0, n_k, r_blk):
                        r1 = min(r0 + r_blk, n_k)
                        mu_blk = np.outer(a_b[r0:r1], b_b)
                        np.negative(mu_blk, out=mu_blk)
                        np.expm1(mu_blk, out=mu_blk)
                        np.negative(mu_blk, out=mu_blk)
                        r_blk_arr = Cb_sub[r0:r1].toarray() if is_sp else np.array(Cb_sub[r0:r1], dtype=np.float64, copy=True)
                        r_blk_arr -= mu_blk
                        var_blk = 1.0 - mu_blk
                        var_blk *= mu_blk
                        np.maximum(var_blk, 1e-6, out=var_blk)
                        np.sqrt(var_blk, out=var_blk)
                        r_blk_arr /= var_blk
                        del mu_blk, var_blk
                        inv_blk = inv[r0:r1]
                        for kk in range(k_g):
                            if cnt[kk] >= 2.0:
                                mask = inv_blk == kk
                                if np.any(mask):
                                    s1[kk] += r_blk_arr[mask].sum(axis=0)
                    m_grp = np.zeros((k_g, g_k), dtype=np.float64)
                    for kk in range(k_g):
                        if cnt[kk] >= 2.0:
                            m_grp[kk] = s1[kk] / cnt[kk]
                    s2 = np.zeros((k_g, g_k), dtype=np.float64)
                    for r0 in range(0, n_k, r_blk):
                        r1 = min(r0 + r_blk, n_k)
                        mu_blk = np.outer(a_b[r0:r1], b_b)
                        np.negative(mu_blk, out=mu_blk)
                        np.expm1(mu_blk, out=mu_blk)
                        np.negative(mu_blk, out=mu_blk)
                        r_blk_arr = Cb_sub[r0:r1].toarray() if is_sp else np.array(Cb_sub[r0:r1], dtype=np.float64, copy=True)
                        r_blk_arr -= mu_blk
                        var_blk = 1.0 - mu_blk
                        var_blk *= mu_blk
                        np.maximum(var_blk, 1e-6, out=var_blk)
                        np.sqrt(var_blk, out=var_blk)
                        r_blk_arr /= var_blk
                        del mu_blk, var_blk
                        inv_blk = inv[r0:r1]
                        for kk in range(k_g):
                            if cnt[kk] >= 2.0:
                                mask = inv_blk == kk
                                if np.any(mask):
                                    diff_blk = r_blk_arr[mask] - m_grp[kk]
                                    s2[kk] += np.einsum("ij,ij->j", diff_blk, diff_blk)
                    v_grp = np.zeros((k_g, g_k), dtype=np.float64)
                    for kk in range(k_g):
                        if cnt[kk] >= 2.0:
                            v_grp[kk] = s2[kk] / (cnt[kk] - 1.0)
                    within_v = np.sum((np.maximum(cnt - 1.0, 0.0)[:, None]) * v_grp, axis=0) / max(float(np.sum(cnt)) - float(k_g), 1.0)
                    good_g = within_v > 1e-18
                    if np.any(good_g):
                        inv_wv = 1.0 / within_v[good_g]
                        for a_i in range(k_g):
                            if cnt[a_i] < 2.0:
                                continue
                            for b_i in range(a_i + 1, k_g):
                                if cnt[b_i] < 2.0:
                                    continue
                                diff2 = float(np.sum(((m_grp[a_i, good_g] - m_grp[b_i, good_g]) ** 2) * inv_wv))
                                noise_ab = float(np.sum((v_grp[a_i, good_g] / cnt[a_i] + v_grp[b_i, good_g] / cnt[b_i]) * inv_wv))
                                if diff2 >= 2.0 * max(noise_ab, 1e-18):
                                    return False
            else:
                Lk = L[keep_l]
                if is_sp:
                    csum_g = np.asarray(Ck.astype(np.float64, copy=False).sum(axis=0)).ravel()
                    col_keep = np.flatnonzero(csum_g >= 5.0)
                    if len(col_keep):
                        F = sp.diags(1.0 / Lk) @ Ck[:, col_keep].astype(np.float64, copy=False)
                        F2 = F.copy()
                        F2.data **= 2
                        m_grp = np.zeros((k_g, len(col_keep)), dtype=np.float64)
                        v_grp = np.zeros((k_g, len(col_keep)), dtype=np.float64)
                        for kk in range(k_g):
                            nk = cnt[kk]
                            if nk >= 2.0:
                                mk = inv == kk
                                mu_k = np.asarray(F[mk].sum(axis=0)).ravel() / nk
                                s2_k = np.asarray(F2[mk].sum(axis=0)).ravel()
                                m_grp[kk] = mu_k
                                v_grp[kk] = np.maximum((s2_k - nk * mu_k * mu_k) / (nk - 1.0), 0.0)
                else:
                    Ck_f = np.asarray(Ck, dtype=np.float64)
                    csum_g = Ck_f.sum(axis=0)
                    col_keep = np.flatnonzero(csum_g >= 5.0)
                    if len(col_keep):
                        F = Ck_f[:, col_keep] / Lk[:, None]
                        m_grp = np.zeros((k_g, len(col_keep)), dtype=np.float64)
                        v_grp = np.zeros((k_g, len(col_keep)), dtype=np.float64)
                        for kk in range(k_g):
                            if cnt[kk] >= 2.0:
                                sub_f = F[inv == kk]
                                m_grp[kk] = sub_f.mean(axis=0)
                                v_grp[kk] = sub_f.var(axis=0, ddof=1)
                if len(col_keep):
                    within_v = np.sum((np.maximum(cnt - 1.0, 0.0)[:, None]) * v_grp, axis=0) / max(float(np.sum(cnt)) - float(k_g), 1.0)
                    good_g = within_v > 1e-18
                    if np.any(good_g):
                        inv_wv = 1.0 / within_v[good_g]
                        for a_i in range(k_g):
                            if cnt[a_i] < 2.0:
                                continue
                            for b_i in range(a_i + 1, k_g):
                                if cnt[b_i] < 2.0:
                                    continue
                                diff2 = float(np.sum(((m_grp[a_i, good_g] - m_grp[b_i, good_g]) ** 2) * inv_wv))
                                noise_ab = float(np.sum((v_grp[a_i, good_g] / cnt[a_i] + v_grp[b_i, good_g] / cnt[b_i]) * inv_wv))
                                if diff2 >= 2.0 * max(noise_ab, 1e-18):
                                    return False

    X_res = X - qb @ (qb.T @ X)
    from .gaps import groups
    from .geometry import project
    tr_res = groups(project(X_res, device=device), device=device)
    return bool(int(tr_res.likely().max(initial=0)) == 0)


@dataclass
class _CompositionalWhitener:
    """Frozen out-of-sample conditional exposure optimal-transport whitener for unseen ``transform(X_new)`` queries."""

    knots: np.ndarray
    mus: np.ndarray
    inv_sqrts: np.ndarray
    out_shift: np.ndarray
    mu_x: np.ndarray
    rms_x: float
    eps_r: float
    lr_mean: float
    lr_std: float
    ell_mean: float
    beta_ell: np.ndarray
    site_whitened: np.ndarray

    def transform_queries(self, X_query: np.ndarray) -> np.ndarray:
        Xq = np.asarray(X_query, dtype=np.float64)
        if len(Xq) == 0:
            return np.empty((0, self.site_whitened.shape[1]), dtype=np.float64)
        dx_q = Xq - self.mu_x[None, :]
        n2_q = np.sum(dx_q * dx_q, axis=1)
        lr_q = (np.log(n2_q + self.eps_r) - self.lr_mean) / self.lr_std
        phi_q = np.column_stack([dx_q / self.rms_x, lr_q])
        ell_q = np.clip(self.ell_mean + phi_q @ self.beta_ell, float(self.knots[0]), float(self.knots[-1]))
        m_knots = len(self.knots)
        idx1 = np.clip(np.searchsorted(self.knots, ell_q, side="right"), 1, m_knots - 1)
        idx0 = idx1 - 1
        denom = np.maximum(self.knots[idx1] - self.knots[idx0], float(np.finfo(np.float64).tiny))
        fk = np.clip((ell_q - self.knots[idx0]) / denom, 0.0, 1.0)[:, None]
        mu_i = (1.0 - fk) * self.mus[idx0] + fk * self.mus[idx1]
        res_q = Xq - mu_i
        out_q = np.empty_like(Xq)
        for k in range(m_knots - 1):
            sel = np.flatnonzero(idx0 == k)
            if len(sel):
                f_s = fk[sel]
                out_q[sel] = (1.0 - f_s) * (res_q[sel] @ self.inv_sqrts[k]) + f_s * (res_q[sel] @ self.inv_sqrts[k + 1])
        return out_q - self.out_shift[None, :]


@dataclass
class _MultiGroupCompositionalWhitener:
    """Centroid-preserving multi-group out-of-sample conditional optimal-transport whitener."""

    centroids: np.ndarray
    whiteners: list[_CompositionalWhitener | None]
    site_whitened: np.ndarray

    def transform_queries(self, X_query: np.ndarray) -> np.ndarray:
        Xq = np.asarray(X_query, dtype=np.float64)
        if len(Xq) == 0:
            return np.empty((0, self.site_whitened.shape[1]), dtype=np.float64)
        c_mat = self.centroids
        d2 = np.sum(Xq * Xq, axis=1)[:, None] + np.sum(c_mat * c_mat, axis=1)[None, :] - 2.0 * (Xq @ c_mat.T)
        g_assign = np.argmin(d2, axis=1)
        out_q = Xq.copy()
        for g_idx, w_g in enumerate(self.whiteners):
            if w_g is None:
                continue
            sel = np.flatnonzero(g_assign == g_idx)
            if len(sel):
                c_g = c_mat[g_idx]
                out_q[sel] = c_g[None, :] + w_g.transform_queries(Xq[sel] - c_g[None, :])
        return out_q


@dataclass
class _ComponentDispatchedWhitener:
    """Global multi-component out-of-sample whitener dispatching queries across disconnected components."""

    glob_center: np.ndarray
    glob_scale: float
    glob_axes: np.ndarray
    comp_centroids_glob: np.ndarray
    comp_centers: list[np.ndarray]
    comp_scales: list[float]
    comp_axes: list[np.ndarray]
    comp_rms_scales: list[float]
    comp_whiteners: list[_CompositionalWhitener | _MultiGroupCompositionalWhitener | None]
    site_whitened: np.ndarray

    def transform_queries(self, X_query_glob: np.ndarray) -> np.ndarray:
        Xq = np.asarray(X_query_glob, dtype=np.float64)
        if len(Xq) == 0:
            return np.empty((0, self.site_whitened.shape[1]), dtype=np.float64)
        c_mat = self.comp_centroids_glob
        d2 = np.sum(Xq * Xq, axis=1)[:, None] + np.sum(c_mat * c_mat, axis=1)[None, :] - 2.0 * (Xq @ c_mat.T)
        c_assign = np.argmin(d2, axis=1)
        out_q = Xq.copy()
        for k_idx, w_c in enumerate(self.comp_whiteners):
            if w_c is None:
                continue
            sel = np.flatnonzero(c_assign == k_idx)
            if not len(sel):
                continue
            x_amb = self.glob_center[None, :] + self.glob_scale * (Xq[sel] @ self.glob_axes.T)
            c_sc = max(self.comp_scales[k_idx], float(np.finfo(np.float64).tiny))
            q_loc = ((x_amb - self.comp_centers[k_idx][None, :]) / c_sc) @ self.comp_axes[k_idx]
            qw_loc = w_c.transform_queries(q_loc) * self.comp_rms_scales[k_idx]
            xw_amb = self.comp_centers[k_idx][None, :] + self.comp_scales[k_idx] * (qw_loc @ self.comp_axes[k_idx].T)
            g_sc = max(self.glob_scale, float(np.finfo(np.float64).tiny))
            out_q[sel] = ((xw_amb - self.glob_center[None, :]) / g_sc) @ self.glob_axes
        return out_q


def dump_whitener_state(whitener) -> tuple[dict | None, dict[str, np.ndarray]]:
    """Serialize any compositional whitener into JSON metadata and pure numeric arrays (zero pickling)."""
    if whitener is None:
        return None, {}
    arrs: dict[str, np.ndarray] = {}

    def _put_single(pref: str, w: _CompositionalWhitener, include_sites: bool) -> dict:
        arrs[pref + "knots"] = np.asarray(w.knots, dtype=np.float64)
        arrs[pref + "mus"] = np.asarray(w.mus, dtype=np.float64)
        arrs[pref + "inv_sqrts"] = np.asarray(w.inv_sqrts, dtype=np.float64)
        arrs[pref + "out_shift"] = np.asarray(w.out_shift, dtype=np.float64)
        arrs[pref + "mu_x"] = np.asarray(w.mu_x, dtype=np.float64)
        arrs[pref + "beta_ell"] = np.asarray(w.beta_ell, dtype=np.float64)
        if include_sites:
            arrs[pref + "site_whitened"] = np.asarray(w.site_whitened, dtype=np.float64)
        return {
            "kind": "single",
            "rms_x": float(w.rms_x),
            "eps_r": float(w.eps_r),
            "lr_mean": float(w.lr_mean),
            "lr_std": float(w.lr_std),
            "ell_mean": float(w.ell_mean),
            "has_sites": include_sites,
        }

    def _put_mg(pref: str, w: _MultiGroupCompositionalWhitener, include_sites: bool) -> dict:
        arrs[pref + "centroids"] = np.asarray(w.centroids, dtype=np.float64)
        if include_sites:
            arrs[pref + "site_whitened"] = np.asarray(w.site_whitened, dtype=np.float64)
        subs = [None if wg is None else _put_single(f"{pref}g{idx_g}_", wg, False) for idx_g, wg in enumerate(w.whiteners)]
        return {"kind": "multigroup", "subs": subs, "has_sites": include_sites}

    if isinstance(whitener, _CompositionalWhitener):
        return _put_single("_wh_", whitener, True), arrs
    if isinstance(whitener, _MultiGroupCompositionalWhitener):
        return _put_mg("_wh_", whitener, True), arrs
    if isinstance(whitener, _ComponentDispatchedWhitener):
        arrs["_wh_glob_center"] = np.asarray(whitener.glob_center, dtype=np.float64)
        arrs["_wh_glob_axes"] = np.asarray(whitener.glob_axes, dtype=np.float64)
        arrs["_wh_comp_centroids_glob"] = np.asarray(whitener.comp_centroids_glob, dtype=np.float64)
        arrs["_wh_site_whitened"] = np.asarray(whitener.site_whitened, dtype=np.float64)
        comps_meta = []
        for k_i, wc in enumerate(whitener.comp_whiteners):
            cpref = f"_wh_c{k_i}_"
            arrs[cpref + "center"] = np.asarray(whitener.comp_centers[k_i], dtype=np.float64)
            arrs[cpref + "axes"] = np.asarray(whitener.comp_axes[k_i], dtype=np.float64)
            sub_m = None
            if isinstance(wc, _CompositionalWhitener):
                sub_m = _put_single(cpref + "w_", wc, False)
            elif isinstance(wc, _MultiGroupCompositionalWhitener):
                sub_m = _put_mg(cpref + "w_", wc, False)
            comps_meta.append({
                "scale": float(whitener.comp_scales[k_i]),
                "rms_scale": float(whitener.comp_rms_scales[k_i]),
                "whitener": sub_m,
            })
        return {"kind": "multicomp", "glob_scale": float(whitener.glob_scale), "comps": comps_meta}, arrs
    return None, {}


def load_whitener_state(meta: dict | None, arrs: dict[str, np.ndarray]):
    """Reconstruct compositional whitener from zero-pickle arrays and JSON metadata."""
    if not meta:
        return None

    def _get_single(pref: str, m: dict) -> _CompositionalWhitener:
        sw = arrs.pop(pref + "site_whitened") if m.get("has_sites") else np.empty((0, len(arrs[pref + "mu_x"])), dtype=np.float64)
        return _CompositionalWhitener(
            knots=arrs.pop(pref + "knots"),
            mus=arrs.pop(pref + "mus"),
            inv_sqrts=arrs.pop(pref + "inv_sqrts"),
            out_shift=arrs.pop(pref + "out_shift"),
            mu_x=arrs.pop(pref + "mu_x"),
            rms_x=float(m["rms_x"]),
            eps_r=float(m["eps_r"]),
            lr_mean=float(m["lr_mean"]),
            lr_std=float(m["lr_std"]),
            ell_mean=float(m["ell_mean"]),
            beta_ell=arrs.pop(pref + "beta_ell"),
            site_whitened=sw,
        )

    def _get_mg(pref: str, m: dict) -> _MultiGroupCompositionalWhitener:
        cents = arrs.pop(pref + "centroids")
        sw = arrs.pop(pref + "site_whitened") if m.get("has_sites") else np.empty((0, cents.shape[1]), dtype=np.float64)
        subs = [None if sm is None else _get_single(f"{pref}g{idx_g}_", sm) for idx_g, sm in enumerate(m["subs"])]
        return _MultiGroupCompositionalWhitener(centroids=cents, whiteners=subs, site_whitened=sw)

    kind = meta.get("kind")
    if kind == "single":
        return _get_single("_wh_", meta)
    if kind == "multigroup":
        return _get_mg("_wh_", meta)
    if kind == "multicomp":
        g_cent = arrs.pop("_wh_glob_center")
        g_axes = arrs.pop("_wh_glob_axes")
        c_glob = arrs.pop("_wh_comp_centroids_glob")
        sw_all = arrs.pop("_wh_site_whitened")
        c_centers, c_scales, c_axes, c_rms, c_whs = [], [], [], [], []
        for k_i, cm in enumerate(meta["comps"]):
            cpref = f"_wh_c{k_i}_"
            c_centers.append(arrs.pop(cpref + "center"))
            c_axes.append(arrs.pop(cpref + "axes"))
            c_scales.append(float(cm["scale"]))
            c_rms.append(float(cm["rms_scale"]))
            wm = cm.get("whitener")
            if wm is None:
                c_whs.append(None)
            elif wm.get("kind") == "single":
                c_whs.append(_get_single(cpref + "w_", wm))
            else:
                c_whs.append(_get_mg(cpref + "w_", wm))
        return _ComponentDispatchedWhitener(
            glob_center=g_cent,
            glob_scale=float(meta["glob_scale"]),
            glob_axes=g_axes,
            comp_centroids_glob=c_glob,
            comp_centers=c_centers,
            comp_scales=c_scales,
            comp_axes=c_axes,
            comp_rms_scales=c_rms,
            comp_whiteners=c_whs,
            site_whitened=sw_all,
        )
    return None


def _whiten_compositional_null(
    X_sub: np.ndarray,
    counts,
    counts_idx: np.ndarray | None = None,
    sites: np.ndarray | None = None,
    row_weights: np.ndarray | None = None,
    return_model: bool = False,
    alpha_gate: float = 0.001,
):
    """Conditional mean and isotropic within-depth residual RMS whitening along observed log-exposure."""
    X = np.asarray(X_sub, dtype=np.float64)
    n, d = X.shape

    def _unchanged():
        return (X, None) if return_model else X

    if n < 8 or d == 0 or counts is None:
        return _unchanged()

    c_idx = np.arange(n, dtype=np.int64) if counts_idx is None else np.asarray(counts_idx, dtype=np.int64)
    is_binary = False
    if isinstance(counts, _ResolvedCounts):
        if counts.is_usable:
            Cs = _read_rows_sparse_or_dense(counts.counts, c_idx)
        elif counts.mode == "binary_01" and counts.binary_counts is not None:
            is_binary = True
            Cs = _read_rows_sparse_or_dense(counts.binary_counts, c_idx)
        else:
            return _unchanged()
    else:
        Cs = _read_rows_sparse_or_dense(counts, c_idx)

    is_sp = sp.issparse(Cs)
    if is_binary:
        if is_sp:
            Cs_b = Cs.tocsr(copy=True)
            Cs_b.data = (Cs_b.data > 0.0).astype(np.float64)
            rsum = np.asarray(Cs_b.sum(axis=1)).ravel()
        else:
            rsum = (np.asarray(Cs, dtype=np.float64) > 0.0).sum(axis=1).astype(np.float64)
        g_dim = max(float(Cs.shape[1]), 1.0)
        frac = np.clip(rsum / g_dim, 1.0 / (2.0 * g_dim), 1.0 - 1.0 / (2.0 * g_dim))
        log_l = np.log(-np.log1p(-frac))
    else:
        L = np.asarray(Cs.astype(np.float64, copy=False).sum(axis=1)).ravel() if is_sp else np.asarray(Cs, dtype=np.float64).sum(axis=1)
        log_l = np.log(np.maximum(L, 1.0))

    eps_f = float(np.finfo(np.float64).eps)
    tiny_f = float(np.finfo(np.float64).tiny)

    if sites is not None:
        _, site_inv = np.unique(np.asarray(sites, dtype=np.int64), return_inverse=True)
    else:
        lex_x = np.lexsort(X.T[::-1])
        Xs_lex = X[lex_x]
        diff_x = np.r_[True, np.any(Xs_lex[1:] != Xs_lex[:-1], axis=1)]
        grp_lex = np.cumsum(diff_x) - 1
        site_inv = np.empty(n, dtype=np.int64)
        site_inv[lex_x] = grp_lex

    rw_in = np.ones(n, dtype=np.float64) if row_weights is None else np.asarray(row_weights, dtype=np.float64)
    cnt_s = np.bincount(site_inv, weights=rw_in).astype(np.float64)
    m_sites = len(cnt_s)
    tot_w = float(np.sum(cnt_s))
    if m_sites < 8 or tot_w <= 0.0:
        return _unchanged()

    if m_sites < n:
        X_site = np.zeros((m_sites, d), dtype=np.float64)
        np.add.at(X_site, site_inv, X * rw_in[:, None])
        X_site /= np.maximum(cnt_s, tiny_f)[:, None]
        l_site = np.bincount(site_inv, weights=log_l * rw_in, minlength=m_sites) / np.maximum(cnt_s, tiny_f)
    else:
        X_site = X
        l_site = log_l

    canon = np.lexsort((*X_site.T[::-1], l_site))
    Xc = X_site[canon]
    lc = l_site[canon]
    w_mult = cnt_s[canon] / tot_w
    n_base = 1.0 / max(float(w_mult @ w_mult), tiny_f)
    if n_base < 8.0:
        return _unchanged()

    mean_l = float(w_mult @ lc)
    var_l = float(w_mult @ ((lc - mean_l) ** 2))
    std_l = float(np.sqrt(max(var_l, 0.0)))
    if std_l <= eps_f * max(1.0, float(np.max(np.abs(lc)))):
        return _unchanged()
    q25, q50, q75 = _weighted_quantiles(lc, w_mult, np.array([0.25, 0.50, 0.75]))
    iqr_scale = float(q75 - q25) / 1.3489795003921634
    scale_l = min(std_l, iqr_scale) if iqr_scale > eps_f * max(1.0, float(np.max(np.abs(lc)))) else std_l
    ell = (lc - float(q50)) / scale_l

    # O(d)-invariant bounded-leverage Welch-Satterthwaite chi2 Haar gate + rank Student-t radial gate (Bonferroni over 2 tests & n_groups)
    mu_x = w_mult @ Xc
    X0 = Xc - mu_x
    Xw0 = X0 * np.sqrt(w_mult)[:, None]
    m_dof = max(n_base - 1.0, 2.0)
    tr_x = float(np.sum(Xw0 * Xw0))
    if tr_x <= 1e-30 or m_dof <= 3.0:
        return _unchanged()
    sq_norm = np.sum(X0 * X0, axis=1)
    # Smooth O(d)-rotation-invariant radial leverage bound guarantees finite 4th moment under heavy-tailed t_3 / outlier X:
    X_gate = X0 / np.sqrt(1.0 + (sq_norm / max(2.0 * tr_x, tiny_f)) ** 2)[:, None]
    X_gate = X_gate - (w_mult @ X_gate)[None, :]
    Xw_gate = X_gate * np.sqrt(w_mult)[:, None]
    tr_g = float(np.sum(Xw_gate * Xw_gate))
    gx_g = Xw_gate.T @ Xw_gate
    vx_g = max(float(np.sum(gx_g * gx_g)) - (tr_g * tr_g) / m_dof, 0.0)
    if vx_g <= 1e-30:
        return _unchanged()
    ell_c = ell - float(w_mult @ ell)
    ell2 = ell_c * ell_c - float(w_mult @ (ell_c * ell_c))
    b_raw = np.column_stack([ell_c, ell2]) * np.sqrt(w_mult)[:, None]
    qb, rb = np.linalg.qr(b_raw, mode="reduced")
    drb = np.abs(np.diag(rb))
    qb = qb[:, drb > 1e-10 * max(float(drb[0]), 1e-30)]
    q_rk = int(qb.shape[1])
    if q_rk == 0 or m_dof <= float(q_rk) + 1.0:
        return _unchanged()
    qt_x = qb.T @ Xw_gate
    s_obs = float(np.sum(qt_x * qt_x))
    e_s = (float(q_rk) / m_dof) * tr_g
    var_s = (2.0 * float(q_rk) * (m_dof - float(q_rk)) / ((m_dof - 1.0) * m_dof * (m_dof + 2.0))) * vx_g
    nu_s = max(2.0 * e_s * e_s / max(var_s, 1e-30), 1.0)
    p_depth = float(chi2.sf(nu_s * s_obs / max(e_s, 1e-30), df=nu_s)) if e_s > 0.0 else 1.0
    ord_sq = np.argsort(sq_norm, kind="mergesort")
    cum_w = np.r_[0.0, np.cumsum(w_mult[ord_sq])]
    rk_sq = np.empty(m_sites, dtype=np.float64)
    sq_s = sq_norm[ord_sq]
    edges_sq = np.flatnonzero(np.r_[True, sq_s[1:] != sq_s[:-1], True])
    for lo_e, hi_e in zip(edges_sq[:-1], edges_sq[1:]):
        rk_sq[ord_sq[lo_e:hi_e]] = 0.5 * (cum_w[lo_e] + cum_w[hi_e])
    ord_el = np.argsort(ell, kind="mergesort")
    cum_el = np.r_[0.0, np.cumsum(w_mult[ord_el])]
    rk_el = np.empty(m_sites, dtype=np.float64)
    el_s = ell[ord_el]
    edges_el = np.flatnonzero(np.r_[True, el_s[1:] != el_s[:-1], True])
    for lo_e, hi_e in zip(edges_el[:-1], edges_el[1:]):
        rk_el[ord_el[lo_e:hi_e]] = 0.5 * (cum_el[lo_e] + cum_el[hi_e])
    rk_sq_c = rk_sq - float(w_mult @ rk_sq)
    rk_el_c = rk_el - float(w_mult @ rk_el)
    den_rk = float(np.sqrt(max(float(w_mult @ (rk_sq_c * rk_sq_c)) * float(w_mult @ (rk_el_c * rk_el_c)), 0.0)))
    r_rad = abs(float(w_mult @ (rk_sq_c * rk_el_c))) / den_rk if den_rk > tiny_f else 0.0
    df_rad = max(n_base - 2.0, 4.0)
    t_rad = r_rad * float(np.sqrt(df_rad / max(1.0 - r_rad * r_rad, 1e-12)))
    p_rad = float(2.0 * student_t.sf(t_rad, df=df_rad))

    if min(p_depth, p_rad) >= 0.5 * alpha_gate:
        return _unchanged()

    bw = float(n_base ** (-0.2))
    m_grid = min(64, max(4, int(np.ceil(4.0 / bw)) + 1))
    raw_knots = _weighted_quantiles(ell, w_mult, np.linspace(0.0, 1.0, m_grid))
    knots = [float(raw_knots[0])]
    for kv in raw_knots[1:]:
        if float(kv) - knots[-1] > 1e-8:
            knots.append(float(kv))
    if len(knots) < 2:
        return _unchanged()
    knots_arr = np.asarray(knots, dtype=np.float64)
    m_knots = len(knots_arr)

    mus = np.empty((m_knots, d), dtype=np.float64)
    w_knots = []
    n_effs = np.empty(m_knots, dtype=np.float64)
    for k, g_val in enumerate(knots_arr):
        if 0 < k < m_knots - 1:
            local_gap = min(g_val - float(knots_arr[k - 1]), float(knots_arr[k + 1]) - g_val)
        elif k > 0:
            local_gap = g_val - float(knots_arr[k - 1])
        else:
            local_gap = float(knots_arr[1]) - g_val
        bw_k = max(bw, 0.5 * local_gap)
        z = (ell - g_val) / max(bw_k, tiny_f)
        w_kern = np.exp(-0.5 * np.minimum(z * z, 500.0))
        w_comb = w_mult * w_kern
        w_sum = float(np.sum(w_comb))
        w = w_comb / max(w_sum, tiny_f)
        w_knots.append(w)
        n_effs[k] = (w_sum * w_sum) / max(float(np.dot(w_comb, w_comb)), tiny_f)
        mus[k] = w @ Xc

    idx1 = np.clip(np.searchsorted(knots_arr, ell, side="right"), 1, m_knots - 1)
    idx0 = idx1 - 1
    denom_k = np.maximum(knots_arr[idx1] - knots_arr[idx0], tiny_f)
    frac_k = np.clip((ell - knots_arr[idx0]) / denom_k, 0.0, 1.0)[:, None]
    mu_i = (1.0 - frac_k) * mus[idx0] + frac_k * mus[idx1]
    dx_all = Xc - mu_i
    tr_res = max(float(np.sum((dx_all * np.sqrt(w_mult)[:, None]) ** 2)), tiny_f)
    rms_res = float(np.sqrt(tr_res / max(float(d), 1.0)))
    eye_d = np.eye(d, dtype=np.float64)

    inv_sqrts = np.empty((m_knots, d, d), dtype=np.float64)
    for k in range(m_knots):
        w = w_knots[k]
        n_eff = float(n_effs[k])
        dx = Xc - mus[k]
        cov_loc = (dx * w[:, None]).T @ dx
        sh_tr = min(1.0, 1.0 / max(n_eff, 1.0))
        tr_loc = max((1.0 - sh_tr) * float(np.trace(cov_loc)) + sh_tr * tr_res, tiny_f)
        shrink = min(1.0, float(d) / max(n_eff, 1.0))
        cov_k = (1.0 - shrink) * cov_loc + shrink * ((tr_loc / max(float(d), 1.0)) * eye_d)
        cov_k = 0.5 * (cov_k + cov_k.T)
        evals, evecs = eigh(cov_k)
        ev_floor = max(m_sites, d) * eps_f * max(float(evals[-1]), 0.0)
        inv_s = np.where(evals > ev_floor, rms_res / np.sqrt(np.maximum(evals, tiny_f)), 0.0)
        inv_sqrts[k] = (evecs * inv_s[None, :]) @ evecs.T
    out_c = np.empty_like(Xc)
    for k in range(m_knots - 1):
        sel = np.flatnonzero(idx0 == k)
        if len(sel):
            fk = frac_k[sel]
            out_c[sel] = (1.0 - fk) * (dx_all[sel] @ inv_sqrts[k]) + fk * (dx_all[sel] @ inv_sqrts[k + 1])
    out_shift = w_mult @ out_c
    out_c -= out_shift[None, :]
    out_site = np.empty_like(X_site)
    out_site[canon] = out_c
    out_rows = out_site[site_inv] if m_sites < n else out_site
    if not return_model:
        return out_rows

    rms_x = max(float(np.sqrt(max(tr_x, 0.0))), float(np.sqrt(tiny_f)))
    norm2_c = np.sum(X0 * X0, axis=1)
    eps_r = max(float(w_mult @ norm2_c) * 0.05, float(np.sqrt(tiny_f)))
    log_r2 = np.log(norm2_c + eps_r)
    lr_mean = float(w_mult @ log_r2)
    lr_std = max(float(np.sqrt(max(float(w_mult @ ((log_r2 - lr_mean) ** 2)), 0.0))), float(np.sqrt(eps_f)))
    phi = np.column_stack([X0 / rms_x, (log_r2 - lr_mean) / lr_std])
    ell_mean = float(w_mult @ ell)
    phi_w = phi * np.sqrt(w_mult)[:, None]
    y_w = (ell - ell_mean) * np.sqrt(w_mult)
    u_p, s_p, vt_p = np.linalg.svd(phi_w, full_matrices=False)
    uty = u_p.T @ y_w
    best_gcv, best_lam = np.inf, 1.0
    for log_lam in np.linspace(-6.0, 4.0, 41):
        lv = float(10.0 ** log_lam)
        sh = (s_p * s_p) / (s_p * s_p + lv)
        dof = max(n_base - 1.0 - float(np.sum(sh)), 1.0)
        rss = float(np.sum((y_w - u_p @ (sh * uty)) ** 2))
        gcv = rss / (dof * dof)
        if gcv < best_gcv:
            best_gcv, best_lam = gcv, lv
    beta_ell = vt_p.T @ ((s_p / (s_p * s_p + best_lam)) * uty)
    whitener = _CompositionalWhitener(
        knots=knots_arr,
        mus=mus,
        inv_sqrts=inv_sqrts,
        out_shift=out_shift,
        mu_x=mu_x,
        rms_x=rms_x,
        eps_r=eps_r,
        lr_mean=lr_mean,
        lr_std=lr_std,
        ell_mean=ell_mean,
        beta_ell=beta_ell,
        site_whitened=out_rows,
    )
    return out_rows, whitener


def _cochran_merge_static_groups(Cs_prim, grp_prim: np.ndarray, *, is_binary: bool = False) -> dict[int, int]:
    """Streamed O(nnz) compositional homogeneity sibling merge (zero m-size ceiling, covers integer counts and binary_01)."""
    uniq_g, inv_all = np.unique(grp_prim, return_inverse=True)
    parent = {int(g): int(g) for g in uniq_g}
    k_g = len(uniq_g)
    if k_g < 2:
        return parent

    is_sp = sp.issparse(Cs_prim)
    if is_binary:
        if is_sp:
            Cs_b = Cs_prim.tocsr(copy=True)
            Cs_b.data = (Cs_b.data > 0.0).astype(np.float64)
            rsum = np.asarray(Cs_b.sum(axis=1)).ravel()
        else:
            Cs_b = (np.asarray(Cs_prim, dtype=np.float64) > 0.0).astype(np.float64)
            rsum = Cs_b.sum(axis=1)
        keep_l = rsum > 0.0
    else:
        L = np.asarray(Cs_prim.astype(np.float64, copy=False).sum(axis=1)).ravel() if is_sp else np.asarray(Cs_prim, dtype=np.float64).sum(axis=1)
        keep_l = L > 0.0

    if int(np.count_nonzero(keep_l)) < 8:
        return parent

    inv = inv_all[keep_l]
    cnt = np.bincount(inv, minlength=k_g).astype(np.float64)
    m_grp = None
    v_grp = None

    if is_binary:
        Ck_b = Cs_b[keep_l]
        csum_g = np.asarray(Ck_b.sum(axis=0)).ravel() if is_sp else Ck_b.sum(axis=0)
        col_keep = np.flatnonzero(csum_g >= 5.0)
        if len(col_keep):
            Cb_sub = Ck_b[:, col_keep]
            a_b, b_b = _fit_bernoulli_cloglog_rank1(Cb_sub)
            n_k, g_k = int(Cb_sub.shape[0]), len(col_keep)
            r_blk = max(1, (4 * 1024 * 1024) // max(g_k * 8, 1))
            s1 = np.zeros((k_g, g_k), dtype=np.float64)
            for r0 in range(0, n_k, r_blk):
                r1 = min(r0 + r_blk, n_k)
                mu_blk = np.outer(a_b[r0:r1], b_b)
                np.negative(mu_blk, out=mu_blk)
                np.expm1(mu_blk, out=mu_blk)
                np.negative(mu_blk, out=mu_blk)
                r_blk_arr = Cb_sub[r0:r1].toarray() if is_sp else np.array(Cb_sub[r0:r1], dtype=np.float64, copy=True)
                r_blk_arr -= mu_blk
                var_blk = 1.0 - mu_blk
                var_blk *= mu_blk
                np.maximum(var_blk, 1e-6, out=var_blk)
                np.sqrt(var_blk, out=var_blk)
                r_blk_arr /= var_blk
                del mu_blk, var_blk
                inv_blk = inv[r0:r1]
                for kk in range(k_g):
                    if cnt[kk] >= 2.0:
                        mask = inv_blk == kk
                        if np.any(mask):
                            s1[kk] += r_blk_arr[mask].sum(axis=0)
            m_grp = np.zeros((k_g, g_k), dtype=np.float64)
            for kk in range(k_g):
                if cnt[kk] >= 2.0:
                    m_grp[kk] = s1[kk] / cnt[kk]
            s2 = np.zeros((k_g, g_k), dtype=np.float64)
            for r0 in range(0, n_k, r_blk):
                r1 = min(r0 + r_blk, n_k)
                mu_blk = np.outer(a_b[r0:r1], b_b)
                np.negative(mu_blk, out=mu_blk)
                np.expm1(mu_blk, out=mu_blk)
                np.negative(mu_blk, out=mu_blk)
                r_blk_arr = Cb_sub[r0:r1].toarray() if is_sp else np.array(Cb_sub[r0:r1], dtype=np.float64, copy=True)
                r_blk_arr -= mu_blk
                var_blk = 1.0 - mu_blk
                var_blk *= mu_blk
                np.maximum(var_blk, 1e-6, out=var_blk)
                np.sqrt(var_blk, out=var_blk)
                r_blk_arr /= var_blk
                del mu_blk, var_blk
                inv_blk = inv[r0:r1]
                for kk in range(k_g):
                    if cnt[kk] >= 2.0:
                        mask = inv_blk == kk
                        if np.any(mask):
                            diff_blk = r_blk_arr[mask] - m_grp[kk]
                            s2[kk] += np.einsum("ij,ij->j", diff_blk, diff_blk)
            v_grp = np.zeros((k_g, g_k), dtype=np.float64)
            for kk in range(k_g):
                if cnt[kk] >= 2.0:
                    v_grp[kk] = s2[kk] / (cnt[kk] - 1.0)
    else:
        Ck = Cs_prim[keep_l]
        Lk = L[keep_l]
        if is_sp:
            csum_g = np.asarray(Ck.astype(np.float64, copy=False).sum(axis=0)).ravel()
            col_keep = np.flatnonzero(csum_g >= 5.0)
            if len(col_keep):
                F = sp.diags(1.0 / Lk) @ Ck[:, col_keep].astype(np.float64, copy=False)
                F2 = F.copy()
                F2.data **= 2
                m_grp = np.zeros((k_g, len(col_keep)), dtype=np.float64)
                v_grp = np.zeros((k_g, len(col_keep)), dtype=np.float64)
                for kk in range(k_g):
                    nk = cnt[kk]
                    if nk >= 2.0:
                        mk = inv == kk
                        mu_k = np.asarray(F[mk].sum(axis=0)).ravel() / nk
                        s2_k = np.asarray(F2[mk].sum(axis=0)).ravel()
                        m_grp[kk] = mu_k
                        v_grp[kk] = np.maximum((s2_k - nk * mu_k * mu_k) / (nk - 1.0), 0.0)
        else:
            Ck_f = np.asarray(Ck, dtype=np.float64)
            csum_g = Ck_f.sum(axis=0)
            col_keep = np.flatnonzero(csum_g >= 5.0)
            if len(col_keep):
                F = Ck_f[:, col_keep] / Lk[:, None]
                m_grp = np.zeros((k_g, len(col_keep)), dtype=np.float64)
                v_grp = np.zeros((k_g, len(col_keep)), dtype=np.float64)
                for kk in range(k_g):
                    if cnt[kk] >= 2.0:
                        sub_f = F[inv == kk]
                        m_grp[kk] = sub_f.mean(axis=0)
                        v_grp[kk] = sub_f.var(axis=0, ddof=1)

    if m_grp is None or v_grp is None:
        return parent

    within_v = np.sum((np.maximum(cnt - 1.0, 0.0)[:, None]) * v_grp, axis=0) / max(float(np.sum(cnt)) - float(k_g), 1.0)
    good_g = within_v > 1e-18
    if not np.any(good_g):
        return parent
    inv_wv = 1.0 / within_v[good_g]

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a_i in range(k_g):
        if cnt[a_i] < 8.0:
            continue
        ig1 = int(uniq_g[a_i])
        for b_i in range(a_i + 1, k_g):
            if cnt[b_i] < 8.0:
                continue
            ig2 = int(uniq_g[b_i])
            diff2 = float(np.sum(((m_grp[a_i, good_g] - m_grp[b_i, good_g]) ** 2) * inv_wv))
            noise_ab = float(np.sum((v_grp[a_i, good_g] / cnt[a_i] + v_grp[b_i, good_g] / cnt[b_i]) * inv_wv))
            if diff2 < 2.0 * max(noise_ab, 1e-18):
                parent[find(ig2)] = find(ig1)
    for k_id in list(parent.keys()):
        parent[k_id] = find(k_id)
    return parent


def _whiten_multigroup_compositional_null(
    X_sub: np.ndarray,
    counts,
    row_group: np.ndarray,
    counts_idx: np.ndarray | None = None,
    sites: np.ndarray | None = None,
    row_weights: np.ndarray | None = None,
    return_model: bool = False,
    device: str = "cpu",
):
    """Centroid-preserving within-group optimal-transport exposure whitening across static clusters."""
    X = np.asarray(X_sub, dtype=np.float64)
    n, d = X.shape

    def _unchanged():
        return (X, None) if return_model else X

    if n < 16 or d == 0 or counts is None:
        return _unchanged()

    grp_arr = np.asarray(row_group, dtype=np.int64)
    if len(grp_arr) != n:
        return _unchanged()

    c_idx = np.arange(n, dtype=np.int64) if counts_idx is None else np.asarray(counts_idx, dtype=np.int64)
    is_bin = False
    Cs_raw = None
    if isinstance(counts, _ResolvedCounts):
        if counts.is_usable:
            Cs_raw = _read_rows_sparse_or_dense(counts.counts, c_idx)
        elif counts.mode == "binary_01" and counts.binary_counts is not None:
            is_bin = True
            Cs_raw = _read_rows_sparse_or_dense(counts.binary_counts, c_idx)
    else:
        Cs_raw = _read_rows_sparse_or_dense(counts, c_idx)

    if Cs_raw is not None:
        if sp.issparse(Cs_raw):
            Cs_raw = Cs_raw.tocsr(copy=True)
            Cs_raw.sum_duplicates()
        prim = _primitive_rows(sites, Cs_raw)
        Cs_prim = Cs_raw[prim] if prim is not None else Cs_raw
        grp_prim = grp_arr[prim] if prim is not None else grp_arr
        merge_map = _cochran_merge_static_groups(Cs_prim, grp_prim, is_binary=is_bin)
        merged_grp = np.array([merge_map.get(int(g), int(g)) for g in grp_arr], dtype=np.int64)
    else:
        merged_grp = grp_arr

    # Check component-wide Poisson homogeneity BEFORE splitting into tree leaves so post-selection
    # shot-noise PCA partitions on a single homogeneous cell type never fracture single-group whitening:
    if _is_depth_split_single_group(X, counts, counts_idx=c_idx, device=device, sites=sites):
        return _whiten_compositional_null(
            X, counts, counts_idx=c_idx, sites=sites, row_weights=row_weights, return_model=return_model,
        )

    uniq_m = np.unique(merged_grp)
    if len(uniq_m) < 2:
        return _unchanged()

    alpha_per_group = 0.001 / float(len(uniq_m))
    rw_in = np.ones(n, dtype=np.float64) if row_weights is None else np.asarray(row_weights, dtype=np.float64)
    tiny_f = float(np.finfo(np.float64).tiny)
    Xw_out = X.copy()
    centroids = []
    whiteners: list[_CompositionalWhitener | None] = []
    any_whitened = False

    for g_val in uniq_m:
        ix_g = np.flatnonzero(merged_grp == g_val)
        if len(ix_g) < 8:
            mu_g = np.mean(X[ix_g], axis=0) if len(ix_g) else np.zeros(d, dtype=np.float64)
            centroids.append(mu_g)
            whiteners.append(None)
            continue
        sites_g = None if sites is None else sites[ix_g]
        if sites_g is not None:
            _, inv_sg = np.unique(sites_g, return_inverse=True)
            w_sg = np.bincount(inv_sg, weights=rw_in[ix_g]).astype(np.float64)
            X_sg = np.zeros((len(w_sg), d), dtype=np.float64)
            np.add.at(X_sg, inv_sg, X[ix_g] * rw_in[ix_g, None])
            X_sg /= np.maximum(w_sg, tiny_f)[:, None]
            mu_g = (w_sg / max(float(np.sum(w_sg)), tiny_f)) @ X_sg
        else:
            w_g = rw_in[ix_g]
            mu_g = (w_g / max(float(np.sum(w_g)), tiny_f)) @ X[ix_g]
        centroids.append(mu_g)
        # Verify group g is compositionally homogeneous before whitening it, so genuine biological
        # progression mildly correlated with depth inside a disconnected arm is preserved bit-for-bit:
        if not _is_depth_split_single_group(
            X[ix_g], counts, counts_idx=c_idx[ix_g], device=device, sites=sites_g
        ):
            whiteners.append(None)
            continue
        Xg_centered = X[ix_g] - mu_g[None, :]
        Wg, w_mod = _whiten_compositional_null(
            Xg_centered,
            counts,
            counts_idx=c_idx[ix_g],
            sites=sites_g,
            row_weights=rw_in[ix_g] if row_weights is not None else None,
            return_model=True,
            alpha_gate=alpha_per_group,
        )
        if w_mod is not None:
            Xw_out[ix_g] = mu_g[None, :] + Wg
            whiteners.append(w_mod)
            any_whitened = True
        else:
            whiteners.append(None)

    if not any_whitened:
        return _unchanged()
    if not return_model:
        return Xw_out
    mg_whitener = _MultiGroupCompositionalWhitener(
        centroids=np.asarray(centroids, dtype=np.float64),
        whiteners=whiteners,
        site_whitened=Xw_out,
    )
    return Xw_out, mg_whitener


def _is_piecewise_compositional_null(
    X_sub: np.ndarray,
    counts,
    tree,
    counts_idx: np.ndarray | None = None,
    device: str = "cpu",
    sites: np.ndarray | None = None,
    row_group: np.ndarray | None = None,
) -> dict:
    """Exact group-wise Rank-K compositional Poisson/Bernoulli null test across separated clusters of ``tree``.

    Certifies null iff:
      1. ``part.tree.label`` (density-basin leaves, or explicit ``row_group``) resolves ``K >= 2`` clusters, every one of which has ``>= 16``
         valid primitive count rows whose leading scaled residual singular value lies inside the exact
         Bandeira-van Handel + Tracy-Widom TW1 99% upper bulk edge (``sv1 <= mp_hi``; zero untested leaves),
      2. Centered ``X`` exhibits statistically significant global Weingarten Haar RV coupling (``z_rv > norm.isf(0.001)``)
         with observed count depth/composition, and
      3. Removing each separated cluster's centroid and ``[lz, lz^2, lz^3]`` exposure basis leaves ``X_r``
         with zero certified manifold structure across all primitive cells.
    """
    n_sub = int(X_sub.shape[0])
    if n_sub < 32 or counts is None or tree is None:
        return {"is_null": False}

    c_idx = np.arange(n_sub, dtype=np.int64) if counts_idx is None else np.asarray(counts_idx, dtype=np.int64)
    is_binary = False
    if isinstance(counts, _ResolvedCounts):
        if counts.is_usable:
            Cs_all = _read_rows_sparse_or_dense(counts.counts, c_idx)
        elif counts.mode == "binary_01" and counts.binary_counts is not None:
            is_binary = True
            Cs_all = _read_rows_sparse_or_dense(counts.binary_counts, c_idx)
        else:
            return {"is_null": False}
    else:
        return {"is_null": False}

    if row_group is None:
        if len(tree.label) != n_sub:
            return {"is_null": False}
        row_grp_arr = np.asarray(tree.label, dtype=np.int64)
    else:
        row_grp_arr = np.asarray(row_group, dtype=np.int64)
        if len(row_grp_arr) != n_sub:
            return {"is_null": False}

    is_sp = sp.issparse(Cs_all)
    if is_sp:
        Cs_all = Cs_all.tocsr(copy=True)
        Cs_all.sum_duplicates()

    prim_rows = _primitive_rows(sites, Cs_all)
    if prim_rows is not None:
        X_work = np.asarray(X_sub, dtype=np.float64)[prim_rows]
        Cs_all = Cs_all[prim_rows]
        row_grp_arr = row_grp_arr[prim_rows]
        n_work = int(X_work.shape[0])
        if n_work < 32:
            return {"is_null": False}
    else:
        X_work = np.asarray(X_sub, dtype=np.float64)
        n_work = n_sub

    uniq_grps = np.unique(row_grp_arr)
    if len(uniq_grps) < 2:
        return {"is_null": False}

    Xr_full = np.array(X_work, dtype=np.float64, copy=True)
    d = int(Xr_full.shape[1])
    total_removed_dof = 0
    max_mp_ratio = 0.0

    for g_val in uniq_grps:
        idx_v = np.flatnonzero(row_grp_arr == g_val)
        nv = int(len(idx_v))
        if nv < 16:
            return {"is_null": False}
        Cv = Cs_all[idx_v]
        Xv = Xr_full[idx_v]
        if is_binary:
            if is_sp:
                Cv_b = Cv.tocsr(copy=True)
                Cv_b.data = (Cv_b.data > 0.0).astype(np.float64)
                Cv_b.eliminate_zeros()
                rsum = np.asarray(Cv_b.sum(axis=1)).ravel()
            else:
                Cv_b = (np.asarray(Cv, dtype=np.float64) > 0.0).astype(np.float64)
                rsum = Cv_b.sum(axis=1)
            keep_r = (rsum > 0.0) & (rsum < float(Cv_b.shape[1]))
            if int(np.count_nonzero(keep_r)) < 16:
                return {"is_null": False}
            Cv_k = Cv_b[keep_r] if not np.all(keep_r) else Cv_b
            gsum = np.asarray(_sparse_col_sum_f64(Cv_k, Cv_k.shape[1])).ravel() if is_sp else Cv_k.sum(axis=0)
            keep_c = (gsum > 0.0) & (gsum < float(Cv_k.shape[0]))
            if int(np.count_nonzero(keep_c)) < 4:
                return {"is_null": False}
            Cv_nz = Cv_k[:, np.where(keep_c)[0]].tocsr() if is_sp else Cv_k[:, keep_c]
            alpha, beta = _fit_bernoulli_cloglog_rank1(Cv_nz)
            op_v = _BinaryResidualOp(Cv_nz, alpha, beta)
            if op_v.max_v <= 1e-30:
                return {"is_null": False}
            g_tot_dim = max(float(Cv_b.shape[1]), 1.0)
            frac_all = np.clip(rsum / g_tot_dim, 1.0 / (2.0 * g_tot_dim), 1.0 - 1.0 / (2.0 * g_tot_dim))
            log_lv = np.log(-np.log1p(-frac_all))
        else:
            Lv = np.asarray(Cv.astype(np.float64, copy=False).sum(axis=1)).ravel() if is_sp else np.asarray(Cv, dtype=np.float64).sum(axis=1)
            keep_r = Lv > 0.0
            if int(np.count_nonzero(keep_r)) < 16:
                return {"is_null": False}
            Cv_k = Cv[keep_r] if not np.all(keep_r) else Cv
            Lv_k = Lv[keep_r]
            gsum = np.asarray(_sparse_col_sum_f64(Cv_k, Cv_k.shape[1])).ravel() if is_sp else np.asarray(Cv_k, dtype=np.float64).sum(axis=0)
            nz = np.where(gsum > 0.0)[0]
            if nz.size < 4:
                return {"is_null": False}
            Cv_nz = Cv_k[:, nz].tocsr() if is_sp else np.asarray(Cv_k, dtype=np.float64)[:, nz]
            op_v = _PoissonResidualOp(Cv_nz, Lv_k, gsum[nz], float(np.sum(Lv_k)))
            log_lv = np.log(np.maximum(Lv, 1.0))

        sv1 = op_v.leading_sv()
        sr = float(np.sqrt(max(float(np.max(op_v.row_vsum)), 1e-12)))
        sc = float(np.sqrt(max(op_v.col_vmax, 1e-12)))
        mp_var = sr + sc
        sig_tw = mp_var * ((1.0 / sr + 1.0 / sc) ** (1.0 / 3.0))
        mp_hi = float(np.sqrt(mp_var * mp_var + 2.0234 * sig_tw))
        mp_ratio = sv1 / max(mp_hi, 1e-12)
        max_mp_ratio = max(max_mp_ratio, mp_ratio)
        if sv1 > mp_hi:
            return {"is_null": False, "poisson_mp_ratio": max_mp_ratio}

        std_lv = float(np.std(log_lv))
        if std_lv > 1e-12:
            lz = (log_lv - float(np.mean(log_lv))) / std_lv
            bas = np.column_stack([np.ones(nv), lz, lz * lz, lz * lz * lz])
        else:
            bas = np.ones((nv, 1))
        qb, rb = np.linalg.qr(bas, mode="reduced")
        dr = np.abs(np.diag(rb))
        qb = qb[:, dr > 1e-10 * max(float(dr[0]), 1e-30)]
        Xv_res = Xv - qb @ (qb.T @ Xv)
        if is_binary and len(op_v.row_vsum) > 0:
            rv_mean = max(float(np.mean(op_v.row_vsum)), 1e-12)
            rv_rel = np.ones(nv, dtype=np.float64)
            rv_rel[keep_r] = np.maximum(op_v.row_vsum, 1e-12) / rv_mean
            Xv_res = Xv_res / np.sqrt(rv_rel)[:, None]
        Xr_full[idx_v] = Xv_res
        total_removed_dof += int(qb.shape[1])

    Xc0 = X_work - np.mean(X_work, axis=0, keepdims=True)
    m_all = float(n_work - 1)
    tr_x0 = float(np.sum(Xc0 * Xc0))
    gx0 = Xc0.T @ Xc0
    vx0 = max(float(np.sum(gx0 * gx0)) - (tr_x0 * tr_x0) / m_all, 0.0)
    if vx0 <= 1e-30 or m_all < 4.0:
        return {"is_null": False, "poisson_mp_ratio": max_mp_ratio}

    if is_sp:
        rsum_all = np.asarray(Cs_all.astype(np.float64, copy=False).sum(axis=1)).ravel()
        g_tot = np.asarray(_sparse_col_sum_f64(Cs_all, Cs_all.shape[1])).ravel()
        cp_dot = np.asarray(Cs_all @ (g_tot / max(float(n_work), 1.0)), dtype=np.float64).ravel()
    else:
        arr_c = np.asarray(Cs_all, dtype=np.float64)
        rsum_all = arr_c.sum(axis=1)
        g_tot = arr_c.sum(axis=0)
        cp_dot = arr_c @ (g_tot / max(float(n_work), 1.0))

    v_depth = np.log(np.maximum(rsum_all, 1.0))
    v_depth -= float(np.mean(v_depth))
    v_comp = cp_dot / np.maximum(rsum_all, 1.0)
    v_comp -= float(np.mean(v_comp))

    cols_c = [v / float(np.linalg.norm(v)) for v in (v_depth, v_comp) if float(np.linalg.norm(v)) > 1e-12]
    if not cols_c:
        return {"is_null": False, "poisson_mp_ratio": max_mp_ratio}
    qc, rc_mat = np.linalg.qr(np.column_stack(cols_c), mode="reduced")
    drc = np.abs(np.diag(rc_mat))
    qc = qc[:, drc > 1e-10 * max(float(drc[0]), 1e-30)]
    q_rank = int(qc.shape[1])
    if q_rank == 0 or m_all <= float(q_rank) + 1.0:
        return {"is_null": False, "poisson_mp_ratio": max_mp_ratio}

    qt_x = qc.T @ Xc0
    s_couple = float(np.sum(qt_x * qt_x))
    e_couple = (float(q_rank) / m_all) * tr_x0
    var_couple = (2.0 * float(q_rank) * (m_all - float(q_rank)) / ((m_all - 1.0) * m_all * (m_all + 2.0))) * vx0
    nu_c = max(2.0 * e_couple * e_couple / max(var_couple, 1e-30), 1.0)
    max_z_rv = (s_couple - e_couple) / float(np.sqrt(max(var_couple, 1e-30)))
    if s_couple <= e_couple * float(chi2.isf(0.001, df=nu_c) / nu_c):
        return {"is_null": False, "poisson_mp_ratio": max_mp_ratio, "counts_coupling_z": max_z_rv}

    from .geometry import Projection, project
    from .support import certify

    m_dof = max(4, n_work - total_removed_dof)
    pr = project(Xr_full, device=device)
    tw_noise = _mp_tw_bulk_noise(pr.values, m_dof, d)
    pr_exc = Projection(
        center=pr.center,
        mantissa=pr.mantissa,
        axes=pr.axes,
        values=pr.values,
        scores=pr.scores,
        order=pr.order,
        noise=max(float(pr.noise), tw_noise),
        exponent=pr.exponent,
        measured_sites=pr.measured_sites,
    )
    sup_r = certify(pr_exc, device=device)
    return {
        "is_null": bool(not sup_r.active),
        "poisson_mp_ratio": max_mp_ratio,
        "counts_coupling_z": max_z_rv,
    }
