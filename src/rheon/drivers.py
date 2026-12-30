"""
Decision-Zone Pseudotime-Orthogonal Bifurcation-Switch Driver Gene Inference and
Streaming Depth-Unbiased Transcriptional Diversity for Rheon.

Separates true early fate-biasing switch genes at bifurcation saddles from both:
  1. Generic pan-lineage pseudotime maturation genes (eliminated via exact Silverman-bandwidth
     Nadaraya-Watson conditional expectation subtraction E[g | Phi]), and
  2. Late post-commitment terminal markers (eliminated via the exact Bernoulli Fisher-information
     / TPT reactive-density weighting q_k (1 - q_k), which peaks at the bifurcation saddle and
     vanishes smoothly on committed terminal arms with zero tuning constants).
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Optional, Sequence
import warnings
import numpy as np
import scipy.sparse as sp
import operator
from .geometry import EPS, blocks, dense, observations
from .graph import tract_size
from .variance import Noise, observable
from scipy.stats import t as student_t


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR adjustment along axis 0 (each fate column)."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.ones_like(p)
    if p.ndim == 1:
        fin = np.isfinite(p)
        m = int(np.sum(fin))
        if m == 0:
            return q
        pf = p[fin]
        order = np.argsort(pf, kind="stable")
        ranked = pf[order] * (float(m) / np.arange(1, m + 1, dtype=np.float64))
        q_ord = np.minimum.accumulate(ranked[::-1])[::-1]
        qf = np.empty(m, dtype=np.float64)
        qf[order] = np.clip(q_ord, 0.0, 1.0)
        q[fin] = qf
        return q
    for k in range(p.shape[1]):
        q[:, k] = _benjamini_hochberg(p[:, k])
    return q


def _ensure_row_sliceable_sparse(mat):
    """Convert non-CSR/CSC 2D sparse formats (COO, DIA, BSR, LIL, DOK) to CSR once; keep CSR/CSC/backed untouched."""
    if sp.issparse(mat) and getattr(mat, "ndim", 2) == 2 and getattr(mat, "format", None) not in ("csr", "csc"):
        return mat.tocsr()
    return mat


DRIVER_LANDMARKS = 512      # trajectory metacell resolution budget for O(nnz) driver_genes scaling


def _trajectory_landmarks(
    phi: np.ndarray,
    fate_probs: np.ndarray,
    max_landmarks: int = DRIVER_LANDMARKS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition active cells into at most `max_landmarks` equal-mass trajectory landmarks in (phi, fate_probs).

    Uses a deterministic, row-permutation-invariant recursive median-split KD-tree over affine-normalized
    pseudotime and terminal fate probabilities so every landmark has near-equal cell mass and minimal
    within-landmark variance in both pseudotime and fate probabilities. When active cell count <= max_landmarks,
    every active cell is its own landmark with zero aggregation.
    """
    phi = np.asarray(phi, dtype=np.float64)
    fate_probs = np.asarray(fate_probs, dtype=np.float64)
    n = len(phi)
    k = fate_probs.shape[1]
    valid = np.isfinite(phi) & np.all(np.isfinite(fate_probs), axis=1)
    valid_idx = np.flatnonzero(valid)
    n_val = len(valid_idx)
    argmax_lm = np.full(n, -1, dtype=np.int64)
    if n_val == 0:
        return argmax_lm, np.empty(0, dtype=np.float64), np.empty((0, k), dtype=np.float64)
    if n_val <= max_landmarks:
        argmax_lm[valid_idx] = np.arange(n_val, dtype=np.int64)
        return argmax_lm, phi[valid_idx].copy(), fate_probs[valid_idx].copy()

    phi_v = phi[valid_idx]
    p_lo, p_hi = float(np.min(phi_v)), float(np.max(phi_v))
    phi_norm = (phi_v - p_lo) / (p_hi - p_lo) if p_hi > p_lo else np.zeros(n_val, dtype=np.float64)
    q_v = np.clip(fate_probs[valid_idx], 0.0, 1.0)
    z = np.column_stack([phi_norm, q_v])

    depth = max(1, int(math.floor(math.log2(max_landmarks))))
    leaves: list[np.ndarray] = [np.arange(n_val, dtype=np.int64)]
    for _ in range(depth):
        next_leaves: list[np.ndarray] = []
        for idx in leaves:
            if len(idx) < 2:
                next_leaves.append(idx)
                continue
            sub = z[idx]
            var = sub.var(axis=0)
            v_max = float(var.max())
            if not (v_max > 0.0):
                next_leaves.append(idx)
                continue
            # Tie-stable column selection so mathematically identical variances (e.g. q0 vs 1-q0) are permutation-invariant
            col = int(np.flatnonzero(var >= v_max * (1.0 - 1e-10))[0])
            vals = sub[:, col]
            med = float(np.median(vals))
            left = vals < med
            if np.any(left) and not np.all(left):
                next_leaves.append(idx[left])
                next_leaves.append(idx[~left])
            else:
                left = vals <= med
                if np.any(left) and not np.all(left):
                    next_leaves.append(idx[left])
                    next_leaves.append(idx[~left])
                else:
                    next_leaves.append(idx)
        leaves = next_leaves

    m = len(leaves)
    lm_valid = np.empty(n_val, dtype=np.int64)
    for lm_id, leaf in enumerate(leaves):
        lm_valid[leaf] = lm_id
    argmax_lm[valid_idx] = lm_valid
    counts = np.bincount(lm_valid, minlength=m).astype(np.float64)
    denom = np.maximum(counts, 1.0)
    phi_lm = np.bincount(lm_valid, weights=phi_v, minlength=m) / denom
    fate_lm = np.column_stack(
        [np.bincount(lm_valid, weights=fate_probs[valid_idx, j], minlength=m) / denom for j in range(k)]
    )
    return argmax_lm, phi_lm, fate_lm


def _aggregate_expr_to_landmarks(
    expr,
    argmax_lm: np.ndarray,
    M: int,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Streaming row-chunked O(nnz) aggregation of dense, scipy.sparse, or backed h5py/AnnData
    expression matrix (N, G) onto M landmarks with O(chunk * G_sparse + M * G) peak RAM
    with int64 indexing to handle matrices exceeding 2^31 nonzeros.
    Rows with `argmax_lm < 0` are skipped.
    """
    expr = _ensure_row_sliceable_sparse(expr)
    N, G = expr.shape
    argmax_lm = np.asarray(argmax_lm, dtype=np.int64)
    pos_mask = argmax_lm >= 0
    counts = np.bincount(argmax_lm[pos_mask], minlength=M).astype(np.float64)
    G_sum = np.zeros((M, G), dtype=np.float64)
    for s0 in range(0, N, chunk_size):
        s1 = min(N, s0 + chunk_size)
        lm_b = argmax_lm[s0:s1]
        act_local = np.flatnonzero(lm_b >= 0)
        if act_local.size == 0:
            continue
        n_b = s1 - s0
        S_b = sp.csr_matrix(
            (np.ones(act_local.size, dtype=np.float64), (lm_b[act_local], act_local.astype(np.int64))),
            shape=(M, n_b),
        )
        blk = expr[s0:s1]
        if sp.issparse(blk):
            G_sum += (S_b @ blk.astype(np.float64, copy=False)).toarray()
        else:
            G_sum += np.asarray(S_b @ np.asarray(blk, dtype=np.float64), dtype=np.float64)
    G_lm = G_sum / np.maximum(counts[:, None], 1.0)
    mass_lm = counts / max(counts.sum(), 1.0)
    return G_lm, mass_lm


def score_switch_genes(
    expr,
    argmax_lm: np.ndarray,
    pseudotime_lm: np.ndarray,
    fate_probs_lm: np.ndarray,
    return_stats: bool = False,
):
    """
    Score every gene g for bifurcation-switch driver activity toward each terminal fate k.
    Returns scores of shape (G, K), or (scores, p_values, q_values) if return_stats=True.
    """
    M = len(pseudotime_lm)
    G = expr.shape[1]
    K = fate_probs_lm.shape[1]
    if K < 2:
        z = np.zeros((G, K), dtype=np.float64)
        return (z, np.ones_like(z), np.ones_like(z)) if return_stats else z

    G_lm, mass_lm = _aggregate_expr_to_landmarks(expr, argmax_lm, M)
    valid = np.isfinite(pseudotime_lm) & (mass_lm > 0)
    if valid.sum() < 3:
        z = np.zeros((G, K), dtype=np.float64)
        return (z, np.ones_like(z), np.ones_like(z)) if return_stats else z

    Gv = G_lm[valid]
    bad_g = ~np.all(np.isfinite(Gv), axis=0)
    if np.any(bad_g):
        Gv = Gv.copy()
        Gv[:, bad_g] = 0.0
    Gv = (Gv - Gv.mean(axis=0, keepdims=True)) / (np.std(Gv, axis=0, keepdims=True) + 1e-8)
    phi = pseudotime_lm[valid]
    qv = np.clip(fate_probs_lm[valid], 0.0, 1.0)
    mv = mass_lm[valid]
    mv = mv / mv.sum()

    # Exact Bernoulli Fisher-information / TPT reactive-density weighting q_k (1 - q_k), zero constants.
    dz = qv * (1.0 - qv)
    w_dz = mv[:, None] * dz
    w_sums = w_dz.sum(axis=0, keepdims=True)
    w_dz = np.divide(w_dz, w_sums, out=np.zeros_like(w_dz), where=w_sums > 1e-12)

    m_val = len(phi)
    # Block-wise O(m_val) memory cap (~4 MB per in-place kernel tile) avoiding O(m_val^2) dense allocation.
    blk = min(m_val, max(1, (4 * 1024 * 1024) // (8 * max(m_val, 1))))
    scores = np.zeros((G, K), dtype=np.float64)
    pvals = np.ones((G, K), dtype=np.float64)
    for k in range(K):
        wk = w_dz[:, k]
        if float(wk.sum()) <= 0.0:
            continue
        n_eff = float((np.sum(wk) ** 2) / max(float(np.sum(wk ** 2)), 1e-12))
        phi_mu_k = float(np.sum(wk * phi))
        phi_std_k = np.sqrt(max(float(np.sum(wk * ((phi - phi_mu_k) ** 2))), 0.0))
        # Per-fate decision-zone-conditioned Silverman Nadaraya-Watson smoother E[. | Phi, dz_k]
        # prevents unrelated already-committed lineages at the same Phi from contaminating late forks.
        h_phi_k = max(1.06 * phi_std_k * (max(n_eff, 1.0) ** (-0.2)), 1e-6)
        inv_2h2 = -0.5 / (h_phi_k * h_phi_k)
        qk = qv[:, k]
        gp_k = np.empty_like(Gv)
        q_sm = np.empty(m_val, dtype=np.float64)
        diag_k = np.empty(m_val, dtype=np.float64) if return_stats else None
        row_sq = np.empty(m_val, dtype=np.float64) if return_stats else None
        for i0 in range(0, m_val, blk):
            i1 = min(i0 + blk, m_val)
            K_blk = phi[i0:i1, None] - phi[None, :]
            K_blk *= K_blk
            K_blk *= inv_2h2
            np.exp(K_blk, out=K_blk)
            K_blk *= wk[None, :]
            K_blk /= np.maximum(K_blk.sum(axis=1, keepdims=True), 1e-30)
            np.subtract(Gv[i0:i1], K_blk @ Gv, out=gp_k[i0:i1])
            q_sm[i0:i1] = K_blk @ qk
            if return_stats:
                diag_k[i0:i1] = K_blk[np.arange(i1 - i0), np.arange(i0, i1)]
                row_sq[i0:i1] = np.einsum("ij,ij->i", K_blk, K_blk)
        q_perp_k = qk - q_sm
        gp_k -= np.sum(wk[:, None] * gp_k, axis=0, keepdims=True)
        qp_k = q_perp_k - float(np.sum(wk * q_perp_k))
        q_var = float(np.sum(wk * (qp_k ** 2)))
        if q_var <= 1e-12:
            continue
        cov_k = (wk * qp_k) @ gp_k
        q_std = np.sqrt(q_var + 1e-12)
        scores[:, k] = cov_k / q_std
        if return_stats:
            # Exact heteroscedasticity-robust (HC3-style) sandwich variance for cov_k = sum_i a_i * gp_{i,g}
            # with Satterthwaite effective degrees of freedom (immune to unequal variance across pseudotime/fates).
            a_k = wk * qp_k
            # Fit per-gene slope beta_g = cov_k / q_var and compute orthogonalized residuals e_{i,g} = gp_{i,g} - beta_g * qp_i
            beta_g = cov_k / q_var
            # Leverage of the 1-DOF contrast h_i = a_i * qp_i / q_var (bounded strictly below 1)
            lev_k = np.clip((a_k * qp_k) / q_var, 0.0, 1.0 - 1e-6)
            hc_scale = a_k / (1.0 - lev_k)
            # Compute sandwich variance V_g = sum_i (hc_scale_i * e_{i,g})^2 and fourth-moment Satterthwaite df in <=8 MiB tiles
            sand_v = np.zeros(G, dtype=np.float64)
            sand_4 = np.zeros(G, dtype=np.float64)
            sand_blk = min(m_val, max(1, (8 * 1024 * 1024) // (8 * max(G, 1))))
            for i0 in range(0, m_val, sand_blk):
                i1 = min(i0 + sand_blk, m_val)
                res_b = gp_k[i0:i1] - qp_k[i0:i1, None] * beta_g[None, :]
                term2 = (hc_scale[i0:i1, None] * res_b) ** 2
                sand_v += term2.sum(axis=0)
                sand_4 += (term2 * term2).sum(axis=0)
            # Subtract smoother degrees of freedom on the homoscedastic effective sample size
            dof_sm = max(1.0, float(np.sum(wk * (2.0 * diag_k - row_sq)) * n_eff))
            df_hom = max(1.0, n_eff - dof_sm - 1.0)
            # Satterthwaite df for the sandwich variance estimator (bounded above by df_hom)
            df_sw = np.divide(sand_v * sand_v, sand_4, out=np.full(G, df_hom), where=sand_4 > 1e-30)
            df_eff = np.clip(np.minimum(df_sw, df_hom), 1.0, df_hom)
            se_k = np.sqrt(np.maximum(sand_v, 0.0))
            valid_se = se_k > 1e-15
            exact_fit = (~valid_se) & (np.abs(cov_k) > 1e-15)
            t_stat = np.zeros(G, dtype=np.float64)
            t_stat[valid_se] = np.abs(cov_k[valid_se]) / se_k[valid_se]
            pvals[:, k] = np.where(
                valid_se,
                np.clip(2.0 * student_t.sf(t_stat, df=df_eff), 0.0, 1.0),
                np.where(exact_fit, 0.0, 1.0),
            )

    if return_stats:
        if np.any(bad_g):
            p_bh = pvals.copy()
            p_bh[bad_g, :] = np.nan
            qvals = _benjamini_hochberg(p_bh)
        else:
            qvals = _benjamini_hochberg(pvals)
        return scores, pvals, qvals
    return scores


def rank_driver_genes(
    scores: np.ndarray,
    gene_names: Optional[Sequence[str]] = None,
    top_n: int = 20,
) -> dict[int, list[tuple[str, float]]]:
    """Return top_n positively associated switch driver genes per terminal fate k."""
    G, K = scores.shape
    names = [str(g) for g in gene_names] if gene_names is not None else [f"gene_{i}" for i in range(G)]
    ranked = {}
    for k in range(K):
        col = np.asarray(scores[:, k], dtype=np.float64)
        pos = np.flatnonzero(np.isfinite(col) & (col > 0.0))
        order = pos[np.argsort(-col[pos], kind="stable")][:top_n]
        ranked[k] = [(names[int(i)], float(col[i])) for i in order]
    return ranked


# IEEE-754 rounding guard (2^4 = 16 ULPs): covers up to 4 faithfully rounded operations
# (sum, divide, multiply, log1p/expm1) at both x_ig and x_min_i with a 2x factor.
_IEEE_ROUND_ULPS = 16.0
_EPS_F32 = float(np.finfo(np.float32).eps)
_F32_MAX = float(np.finfo(np.float32).max)
_F32_TINY = float(np.finfo(np.float32).tiny)
_LOG_F64_MAX = float(np.log(np.finfo(np.float64).max))
_SKIP_SUFFIX = (
    "so molecule depth is unrecoverable; Poisson compositional depth-null abstention is skipped. "
    "Pass raw integer UMI counts (or exact unsubsetted normalize_total + log1p counts) for depth protection."
)
_BINARY_SKIP_SUFFIX = (
    "so molecule depth is unrecoverable for Poisson depth testing; "
    "Bernoulli-saturation depth-null abstention remains active. "
    "Pass raw integer UMI counts (or exact unsubsetted normalize_total + log1p counts) for Poisson depth protection."
)


class _DeclaredTotalCounts:
    """Internal wrapper pairing a matrix with a declared per-cell total count vector from AnnData.obs."""

    def __init__(self, matrix, total_counts: np.ndarray, key: str = "total_counts"):
        self.matrix = matrix
        self.total_counts = np.asarray(total_counts, dtype=np.float64)
        self.key = str(key)
        self.shape = tuple(matrix.shape)
        self.ndim = 2
        self.dtype = getattr(matrix, "dtype", np.float64)

    def to_memory(self):
        return self


class _RecoveredCountsView:
    """Lazy O(N)-RAM view yielding exact recovered integer UMI counts without copying the matrix."""

    def __init__(self, raw, is_log: bool, row_alpha: Optional[np.ndarray] = None):
        self._raw = raw
        self._is_log = bool(is_log)
        self._row_alpha = row_alpha
        self.shape = tuple(raw.shape)
        self.ndim = 2
        self.dtype = np.dtype(np.float64)

    def to_memory(self):
        return self

    def _invert_sparse(self, indptr: np.ndarray, data: np.ndarray, alpha: Optional[np.ndarray]) -> np.ndarray:
        if len(data) == 0:
            return np.empty(0, dtype=np.float64)
        d = np.asarray(data, dtype=np.float64)
        u = np.expm1(d) if self._is_log else d
        if alpha is None:
            return np.rint(u)
        ai = alpha[np.repeat(np.arange(len(indptr) - 1, dtype=np.int64), np.diff(indptr))]
        return np.where(ai > 0.0, np.rint(u / np.where(ai > 0.0, ai, 1.0)), 0.0)

    def _invert_dense(self, blk: np.ndarray, alpha: Optional[np.ndarray]) -> np.ndarray:
        d = np.asarray(blk, dtype=np.float64)
        u = np.expm1(d) if self._is_log else d
        if alpha is None:
            return np.rint(u)
        ai = alpha[:, None]
        return np.where(ai > 0.0, np.rint(u / np.where(ai > 0.0, ai, 1.0)), 0.0)

    def read_rows(self, idx):
        if isinstance(idx, slice):
            self._raw = _ensure_row_sliceable_sparse(self._raw)
            blk = self._raw[idx]
            alpha = None if self._row_alpha is None else self._row_alpha[idx]
        else:
            idx_arr = np.asarray(idx, dtype=np.int64)
            alpha = None if self._row_alpha is None else self._row_alpha[idx_arr]
            if sp.issparse(self._raw):
                blk = self._raw.tocsr()[idx_arr] if getattr(self._raw, "format", None) != "csr" else self._raw[idx_arr]
            elif isinstance(self._raw, np.ndarray):
                blk = self._raw[idx_arr]
            else:
                uniq_idx, u_inv = np.unique(idx_arr, return_inverse=True)
                raw_blk = self._raw[uniq_idx]
                blk = raw_blk.tocsr()[u_inv] if sp.issparse(raw_blk) else np.asarray(raw_blk)[u_inv]
        if sp.issparse(blk):
            csr = blk.tocsr(copy=True)
            if not getattr(csr, "has_canonical_format", True):
                csr.sum_duplicates()
            csr.data = self._invert_sparse(csr.indptr, csr.data, alpha)
            return csr
        return self._invert_dense(np.asarray(blk), alpha)


@dataclass(frozen=True)
class _ResolvedCounts:
    """Result of exact, deterministic, permutation-invariant count provenance resolution."""

    mode: str
    counts: object
    is_usable: bool
    warning_msg: str
    n_rows: int
    n_cols: int
    binary_counts: object = None


def _iter_count_chunks(counts, chunk_size: int):
    """
    Yield streaming row blocks without full-matrix copies (zero-copy slices on canonical CSR).
    Preserves original element dtypes and sums duplicate entries per chunk on non-canonical CSR.
    """
    if isinstance(counts, _RecoveredCountsView):
        for is_sp, s0, s1, a, b, c in _iter_count_chunks(counts._raw, chunk_size):
            alpha = None if counts._row_alpha is None else counts._row_alpha[s0:s1]
            if is_sp:
                yield True, s0, s1, a, b, counts._invert_sparse(a, c, alpha)
            else:
                yield False, s0, s1, counts._invert_dense(a, alpha), None, None
        return

    counts = _ensure_row_sliceable_sparse(counts)
    n_rows = counts.shape[0]
    if sp.issparse(counts) and getattr(counts, "format", None) == "csr":
        has_canon = bool(getattr(counts, "has_canonical_format", True))
        indptr, indices, data = counts.indptr, counts.indices, counts.data
        for s0 in range(0, n_rows, chunk_size):
            s1 = min(n_rows, s0 + chunk_size)
            if has_canon:
                p0 = int(indptr[s0])
                p1 = int(indptr[s1])
                yield True, s0, s1, indptr[s0 : s1 + 1] - p0, indices[p0:p1], data[p0:p1]
            else:
                p0 = int(indptr[s0])
                p1 = int(indptr[s1])
                blk = sp.csr_matrix(
                    (data[p0:p1].copy(), indices[p0:p1].copy(), indptr[s0 : s1 + 1] - p0),
                    shape=(s1 - s0, counts.shape[1]),
                    copy=False,
                )
                blk.sum_duplicates()
                yield True, s0, s1, blk.indptr, blk.indices, blk.data
    else:
        is_inmem_sp = sp.issparse(counts)
        for s0 in range(0, n_rows, chunk_size):
            s1 = min(n_rows, s0 + chunk_size)
            blk = counts if (is_inmem_sp and s0 == 0 and s1 == n_rows) else counts[s0:s1]
            if sp.issparse(blk):
                X_csr = blk.tocsr()
                if not getattr(X_csr, "has_canonical_format", True):
                    X_csr.sum_duplicates()
                yield True, s0, s1, X_csr.indptr, X_csr.indices, X_csr.data
            else:
                yield False, s0, s1, np.asarray(blk), None, None


def _extract_pos_csr(is_sp: bool, a, c, n_b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return strictly positive entries of a sparse or dense chunk as (indptr, row_ids, vals_f64)."""
    if is_sp:
        vals = np.asarray(c, dtype=np.float64)
        row_lens = np.diff(a)
        row_ids = np.repeat(np.arange(n_b, dtype=np.int64), row_lens)
        pos = vals > 0.0
        if np.all(pos):
            return a, row_ids, vals
        vals = vals[pos]
        row_ids = row_ids[pos]
        row_lens = np.bincount(row_ids, minlength=n_b)
        indptr = np.empty(n_b + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(row_lens, out=indptr[1:])
        return indptr, row_ids, vals
    arr = np.asarray(a, dtype=np.float64)
    pos = arr > 0.0
    row_ids, _ = np.nonzero(pos)
    row_ids = row_ids.astype(np.int64, copy=False)
    vals = arr[pos]
    row_lens = np.bincount(row_ids, minlength=n_b)
    indptr = np.empty(n_b + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(row_lens, out=indptr[1:])
    return indptr, row_ids, vals


def _find_cmin_euclidean(
    u_i: np.ndarray,
    xd_i: np.ndarray,
    u_min: float,
    is_log: bool,
    eps_row: float,
    tol_rel: float,
) -> Optional[tuple[float, np.ndarray, np.ndarray]]:
    """
    Recover the integer minimum nonzero count k = u_min / alpha_i for a row where k >= 2
    via floating-point Euclidean GCD on consecutive distinct sorted values of u_i.
    Because it acts solely on sorted unique entries of row i and terminates strictly at the
    IEEE-754 distinguishability scale g_min = u_min * sqrt(eps_row), it is row- and
    column-permutation invariant and self-stopping (centered remainder halves b each step).
    """
    u_uniq, u_idx = np.unique(u_i, return_index=True)
    if len(u_uniq) < 2:
        return None
    x_uniq = xd_i[u_idx]
    du = np.diff(u_uniq)
    amp = (1.0 + x_uniq[1:]) if is_log else 1.0
    du_tol = _IEEE_ROUND_ULPS * eps_row * u_uniq[1:] * amp
    keep = du > du_tol
    if not np.any(keep):
        return None
    du_pos = du[keep]
    tol_pos = du_tol[keep]
    order = np.argsort(du_pos, kind="stable")
    g = float(du_pos[order[0]])
    g_tol = float(tol_pos[order[0]])
    k_max = max(2, int(round(1.0 / math.sqrt(eps_row))))
    g_min = u_min / float(k_max)
    u_min_tol = float(_IEEE_ROUND_ULPS * eps_row * u_min * ((1.0 + math.log1p(u_min)) if is_log else 1.0))

    candidates = [(u_min, u_min_tol)] + [(float(du_pos[j]), float(tol_pos[j])) for j in order[1:]]
    for val, vt in candidates:
        a, ta = val, vt
        b, tb = g, g_tol
        if b > a:
            a, ta, b, tb = b, tb, a, ta
        while b > max(tb, g_min):
            ratio = a / b
            if not math.isfinite(ratio) or ratio > float(k_max) * 1e6:
                return None
            q = round(ratio)
            rem = abs(a - q * b)
            tr = ta + abs(q) * tb
            if rem <= tr:
                a, ta = b, tb
                break
            a, ta, b, tb = b, tb, rem, tr
        if b > tb and b < g_min:
            return None
        g, g_tol = a, ta
        if g < g_min:
            return None

    k0_f = u_min / g
    if not math.isfinite(k0_f) or k0_f < 1.5 or k0_f > float(k_max) + 1.0:
        return None
    k0 = int(round(k0_f))
    for k in (k0, k0 - 1, k0 + 1):
        if k < 2 or k > k_max:
            continue
        a_k = u_min / float(k)
        with np.errstate(over="ignore", invalid="ignore"):
            ch_i = np.rint(u_i / a_k)
            if not np.all(np.isfinite(ch_i)):
                continue
            sc_i = a_k * ch_i
            xrt_i = np.log1p(sc_i) if is_log else sc_i
            rel_i = np.abs(xrt_i - xd_i) / xd_i
        if np.all(np.isfinite(rel_i)) and float(np.max(rel_i)) <= tol_rel:
            return a_k, ch_i, rel_i
    return None


def _frexp_const_check(sm: np.ndarray, se: np.ndarray, amp: Optional[np.ndarray], tol: float) -> bool:
    """Check whether S_i = sm_i * 2**se_i is constant within relative tol (overflow- and cancellation-free)."""
    se_min = int(np.min(se))
    se_max = int(np.max(se))
    if se_max - se_min > 1:
        return False
    s_sc = np.where(se == se_min, sm, 2.0 * sm)
    s_med = float(np.median(s_sc))
    if amp is None:
        return bool(np.all(np.abs(s_sc - s_med) <= 4.0 * tol * s_med))
    amp_med = float(np.median(amp))
    return bool(np.all(np.abs(s_sc - s_med) <= tol * (amp + amp_med) * s_med))


def _check_rescaled_pos(
    indptr: np.ndarray,
    row_ids: np.ndarray,
    xd: np.ndarray,
    u: np.ndarray,
    is_log: bool,
    tol_rel: float,
    eps_dt: float,
    is_f64: bool,
    n_b: int,
) -> tuple[bool, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], float, float]:
    """
    Verify whether every non-empty row satisfies x_ig = f(alpha_i * c_ig) for positive integers c_ig
    (with f = log1p if is_log else identity) within relative IEEE-754 rounding tolerance tol_rel.
    Resolves cells whose minimum nonzero count k_i >= 2 via Euclidean GCD on sorted differences.
    Returns implied cell scale S_i = alpha_i * sum(c_hat_i) as exact frexp (mantissa, exponent).
    """
    starts = indptr[:-1]
    nz_r = indptr[1:] > starts
    alpha = np.zeros(n_b, dtype=np.float64)
    s_mant = np.zeros(n_b, dtype=np.float64)
    s_exp = np.zeros(n_b, dtype=np.int32)
    amp = np.ones(n_b, dtype=np.float64)
    if not np.any(nz_r):
        return True, alpha, s_mant, s_exp, amp, 0.0, 0.0

    u_min = np.zeros(n_b, dtype=np.float64)
    u_min[nz_r] = np.minimum.reduceat(u, starts[nz_r])
    if np.any(u_min[nz_r] <= 0.0) or not np.all(np.isfinite(u_min[nz_r])):
        return False, None, None, None, None, np.inf, 0.0

    alpha[:] = u_min
    with np.errstate(over="ignore", invalid="ignore"):
        r = u / u_min[row_ids]
        if not np.all(np.isfinite(r)):
            return False, None, None, None, None, np.inf, 0.0
        c_hat = np.rint(r)
        scaled = u_min[row_ids] * c_hat
        x_rt = np.log1p(scaled) if is_log else scaled
        rel = np.abs(x_rt - xd) / xd

    bad = (~np.isfinite(rel)) | (rel > tol_rel)
    if np.any(bad):
        for ri in np.unique(row_ids[bad]):
            p0, p1 = int(indptr[ri]), int(indptr[ri + 1])
            xd_i = xd[p0:p1]
            u_i = u[p0:p1]
            eps_row = eps_dt
            if is_f64 and float(np.max(xd_i)) <= _F32_MAX and float(np.min(xd_i)) >= _F32_TINY:
                with np.errstate(over="ignore", under="ignore"):
                    if np.all(xd_i == xd_i.astype(np.float32)):
                        eps_row = _EPS_F32
            found = _find_cmin_euclidean(u_i, xd_i, float(u_min[ri]), is_log, eps_row, tol_rel)
            if found is None:
                return False, None, None, None, None, np.inf, 0.0
            a_k, ch_i, rel_i = found
            alpha[ri] = a_k
            c_hat[p0:p1] = ch_i
            rel[p0:p1] = rel_i

    l_hat = np.zeros(n_b, dtype=np.float64)
    l_hat[nz_r] = np.add.reduceat(c_hat, starts[nz_r])
    ma, ea = np.frexp(alpha[nz_r])
    ml, el = np.frexp(l_hat[nz_r])
    pm, pe = np.frexp(ma * ml)
    s_mant[nz_r] = pm
    s_exp[nz_r] = (ea + el + pe).astype(np.int32)
    if is_log:
        um_nz = u_min[nz_r]
        amp[nz_r] = 1.0 + np.where(um_nz > 1e-12, np.log1p(um_nz) * (1.0 + um_nz) / um_nz, 1.0)
    else:
        amp[nz_r] = 2.0
    return True, alpha, s_mant, s_exp, amp, float(np.max(rel)), float(np.max(c_hat))


def _resolve_with_obs_totals(
    matrix,
    l_obs: np.ndarray,
    is_log: bool,
    chunk_size: int,
) -> Optional[tuple[_RecoveredCountsView, float]]:
    """Verify exact recovery c_ig = rint(L_obs_i * u_ig / sum_g u_ig) against declared integer cell totals."""
    n_rows = int(matrix.shape[0])
    if l_obs.shape != (n_rows,) or not np.all(np.isfinite(l_obs)):
        return None
    if float(np.min(l_obs)) < 0.0 or not np.all(l_obs == np.rint(l_obs)) or float(np.max(l_obs)) <= 1.0:
        return None

    alpha = np.zeros(n_rows, dtype=np.float64)
    orig_dtype = getattr(matrix, "dtype", None)
    is_f64 = orig_dtype == np.float64
    f32_exact = is_f64
    max_norm_rel = 0.0
    max_c = 0.0
    eps_probe = _EPS_F32 if is_f64 else float(np.finfo(orig_dtype).eps) if (
        orig_dtype is not None and np.issubdtype(orig_dtype, np.floating)
    ) else _EPS_F32

    for is_sp, s0, s1, a, _, c in _iter_count_chunks(matrix, chunk_size):
        n_b = s1 - s0
        raw_vals = c if is_sp else a
        if orig_dtype is None:
            orig_dtype = raw_vals.dtype
            if not np.issubdtype(orig_dtype, np.floating):
                return None
            is_f64 = orig_dtype == np.float64
            f32_exact = is_f64
            eps_probe = _EPS_F32 if is_f64 else float(np.finfo(orig_dtype).eps)
        if not np.issubdtype(raw_vals.dtype, np.floating):
            return None
        if raw_vals.size == 0:
            if np.any(l_obs[s0:s1] > 0.0):
                return None
            continue
        vf = np.asarray(raw_vals, dtype=np.float64)
        if not np.all(np.isfinite(vf)) or float(np.min(vf)) < 0.0:
            return None
        if is_log and float(np.max(vf)) >= _LOG_F64_MAX:
            return None
        indptr, row_ids, xd = _extract_pos_csr(is_sp, a, c, n_b)
        starts = indptr[:-1]
        nz_r = indptr[1:] > starts
        lb = l_obs[s0:s1]
        if not np.array_equal(nz_r, lb > 0.0):
            return None
        if xd.size == 0:
            continue
        if f32_exact:
            if float(np.max(xd)) <= _F32_MAX and float(np.min(xd)) >= _F32_TINY:
                with np.errstate(over="ignore", under="ignore"):
                    if not np.all(xd == xd.astype(np.float32)):
                        f32_exact = False
                        eps_probe = float(np.finfo(np.float64).eps)
            else:
                f32_exact = False
                eps_probe = float(np.finfo(np.float64).eps)
        u = np.expm1(xd) if is_log else xd
        u_sum = np.zeros(n_b, dtype=np.float64)
        u_sum[nz_r] = np.add.reduceat(u, starts[nz_r])
        ab = np.zeros(n_b, dtype=np.float64)
        ab[nz_r] = u_sum[nz_r] / lb[nz_r]
        if np.any(ab[nz_r] <= 0.0) or not np.all(np.isfinite(ab[nz_r])):
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            c_hat = np.rint(u / ab[row_ids])
            if not np.all(np.isfinite(c_hat)) or np.any(c_hat < 1.0):
                return None
            sc = ab[row_ids] * c_hat
            x_rt = np.log1p(sc) if is_log else sc
            rel = np.abs(x_rt - xd) / xd
        if is_log:
            x_max_r = np.zeros(n_b, dtype=np.float64)
            x_max_r[nz_r] = np.maximum.reduceat(xd, starts[nz_r])
            amp_e = 1.0 + x_max_r[row_ids]
        else:
            amp_e = 2.0
        norm_rel = rel / amp_e
        if not np.all(np.isfinite(norm_rel)):
            return None
        mr = float(np.max(norm_rel))
        if mr > _IEEE_ROUND_ULPS * eps_probe:
            return None
        if mr > max_norm_rel:
            max_norm_rel = mr
        l_hat = np.zeros(n_b, dtype=np.float64)
        l_hat[nz_r] = np.add.reduceat(c_hat, starts[nz_r])
        if not np.array_equal(l_hat[nz_r], lb[nz_r]):
            return None
        mc = float(np.max(c_hat))
        if mc > max_c:
            max_c = mc
        alpha[s0:s1] = ab

    if orig_dtype is None:
        return None
    eff_eps = _EPS_F32 if (is_f64 and f32_exact) else float(np.finfo(orig_dtype).eps)
    if max_norm_rel > _IEEE_ROUND_ULPS * eff_eps or max_c <= 1.0:
        return None
    return _RecoveredCountsView(matrix, is_log=is_log, row_alpha=alpha), max_c


def _emit_counts_warning(res: _ResolvedCounts, warn: bool) -> _ResolvedCounts:
    if warn and res.warning_msg:
        warnings.warn(res.warning_msg, UserWarning, stacklevel=3)
    return res


def resolve_counts_matrix(counts, chunk_size: int = 16384, warn: bool = True) -> _ResolvedCounts:
    """
    Resolve a supplied counts matrix strictly without silent heuristic value-sniffing.

    Streaming O(nnz) single pass across all rows (exact row- and column-permutation invariant):
      - Declared AnnData.obs total counts (when passed via _DeclaredTotalCounts) are verified
        by exact round-trip reconstruction before falling back to self-contained resolution.
      - Exact non-negative integers with max > 1 -> mode ``"raw_int"``.
      - Exact log1p(c), log1p(S * c / L_i), or S * c / L_i (constant S across all non-empty cells,
        verified within 16 * eps_mach of dtype precision, supporting float32/float64 and float32
        upcast to float64) -> lazy ``_RecoveredCountsView``. Without declared ``total_counts``,
        row-wise inversion of normalized matrices recovers counts up to each cell's integer GCD
        (cells whose raw counts share a common factor > 1 are mathematically indistinguishable from
        their primitive vector in C / L_i alone; extreme float32 dynamic ranges are subject to the
        16 * eps_dtype round-trip tolerance).
      - Binary {0, 1} (or exact rescaling/log1p thereof, max recovered count == 1) -> ``"binary_01"``
        with an explicit UserWarning (not usable).
      - All other matrices (negative, non-finite, z-scored, arbitrary fractional, subsetted/perturbed)
        -> ``"unrecoverable"`` with an explicit UserWarning naming the reason (not usable).
    """
    if counts is None:
        return _ResolvedCounts("none", None, False, "", 0, 0)
    if isinstance(counts, _ResolvedCounts):
        return counts
    if isinstance(counts, _DeclaredTotalCounts):
        n_rows, n_cols = int(counts.shape[0]), int(counts.shape[1])
        if n_rows == 0 or n_cols == 0:
            return _ResolvedCounts("empty", None, False, "", n_rows, n_cols)
        mat = _ensure_row_sliceable_sparse(counts.matrix)
        base = resolve_counts_matrix(mat, chunk_size=chunk_size, warn=False)
        if base.mode == "empty":
            return base
        if base.mode == "raw_int":
            # Only short-circuit to raw_int when row sums match declared total_counts
            # (otherwise e.g. integer-valued S * C / L_i must be reconstructed via total_counts).
            L_decl = np.asarray(counts.total_counts, dtype=np.float64)
            sums_match = True
            for is_sp, s0, s1, a, _, c in _iter_count_chunks(mat, chunk_size):
                if is_sp:
                    rsums = np.zeros(s1 - s0, dtype=np.float64)
                    counts_per_row = np.diff(a)
                    nonempty = counts_per_row > 0
                    if np.any(nonempty):
                        rsums[nonempty] = np.add.reduceat(np.asarray(c, dtype=np.float64), a[:-1][nonempty])
                else:
                    rsums = np.asarray(a, dtype=np.float64).sum(axis=1)
                if not np.all(np.abs(rsums - L_decl[s0:s1]) <= 1e-6 * np.maximum(L_decl[s0:s1], 1.0)):
                    sums_match = False
                    break
            if sums_match:
                return base
        for is_log in (True, False):
            rec = _resolve_with_obs_totals(mat, counts.total_counts, is_log=is_log, chunk_size=chunk_size)
            if rec is not None:
                view, _ = rec
                return _ResolvedCounts("inverted_obs_total", view, True, "", n_rows, n_cols)
        if base.is_usable:
            return base
        msg = f"{base.warning_msg} (Declared obs[{counts.key!r}] could not verify exact integer count reconstruction.)"
        return _emit_counts_warning(_ResolvedCounts(base.mode, None, False, msg, n_rows, n_cols, binary_counts=base.binary_counts), warn)

    n_rows, n_cols = int(counts.shape[0]), int(counts.shape[1])
    if n_rows == 0 or n_cols == 0:
        return _ResolvedCounts("empty", None, False, "", n_rows, n_cols)
    counts = _ensure_row_sliceable_sparse(counts)

    orig_dtype = getattr(counts, "dtype", None)
    if orig_dtype is not None:
        orig_dtype = np.dtype(orig_dtype)
    if orig_dtype is not None and np.issubdtype(orig_dtype, np.complexfloating):
        msg = f"counts has complex dtype {orig_dtype}, {_SKIP_SUFFIX}"
        return _emit_counts_warning(_ResolvedCounts("unrecoverable", None, False, msg, n_rows, n_cols), warn)

    # Fast path for integer and boolean dtypes (no floating-point inversion possible)
    if orig_dtype is not None and (np.issubdtype(orig_dtype, np.integer) or orig_dtype == np.bool_):
        is_unsigned = orig_dtype == np.bool_ or np.issubdtype(orig_dtype, np.unsignedinteger)
        has_neg = False
        has_pos = False
        max_gt1 = False
        for is_sp, _, _, a, _, c in _iter_count_chunks(counts, chunk_size):
            vals = c if is_sp else a
            if vals.size == 0:
                continue
            if not is_unsigned and int(np.min(vals)) < 0:
                has_neg = True
                break
            mv = int(np.max(vals))
            if mv > 0:
                has_pos = True
            if mv > 1:
                max_gt1 = True
        if has_neg:
            msg = f"counts contains negative values, {_SKIP_SUFFIX}"
            return _emit_counts_warning(_ResolvedCounts("unrecoverable", None, False, msg, n_rows, n_cols), warn)
        if not has_pos:
            return _ResolvedCounts("empty", None, False, "", n_rows, n_cols)
        if not max_gt1:
            msg = f"counts contains only binary {{0, 1}} presence/absence values, {_BINARY_SKIP_SUFFIX}"
            return _emit_counts_warning(_ResolvedCounts("binary_01", None, False, msg, n_rows, n_cols, binary_counts=counts), warn)
        return _ResolvedCounts("raw_int", counts, True, "", n_rows, n_cols)

    # Floating-point single-pass exact verification
    eps_dt = float(np.finfo(orig_dtype).eps) if (orig_dtype is not None and np.issubdtype(orig_dtype, np.floating)) else float(np.finfo(np.float64).eps)
    is_f64 = orig_dtype is None or orig_dtype == np.float64
    f32_exact = is_f64
    eps_probe = _EPS_F32 if is_f64 else eps_dt

    has_nonfinite = False
    has_negative = False
    n_pos = 0
    max_val = 0.0
    min_val = np.inf
    nz_rows = np.zeros(n_rows, dtype=bool)

    cand_int = True
    cand_log1p = True
    max_rel_l1p = 0.0
    max_c_l1p = 0.0

    cand_nl1p = True
    alpha_nl1p: Optional[np.ndarray] = None
    sm_nl1p: Optional[np.ndarray] = None
    se_nl1p: Optional[np.ndarray] = None
    amp_nl1p: Optional[np.ndarray] = None
    se_lo_nl1p: Optional[int] = None
    se_hi_nl1p: Optional[int] = None
    max_rel_nl1p = 0.0
    max_c_nl1p = 0.0

    cand_norm = True
    alpha_norm: Optional[np.ndarray] = None
    sm_norm: Optional[np.ndarray] = None
    se_norm: Optional[np.ndarray] = None
    se_lo_norm: Optional[int] = None
    se_hi_norm: Optional[int] = None
    max_rel_norm = 0.0
    max_c_norm = 0.0

    for is_sp, s0, s1, a, _, c in _iter_count_chunks(counts, chunk_size):
        n_b = s1 - s0
        raw_vals = c if is_sp else a
        if raw_vals.size == 0:
            continue
        if np.iscomplexobj(raw_vals):
            msg = f"counts has complex values, {_SKIP_SUFFIX}"
            return _emit_counts_warning(_ResolvedCounts("unrecoverable", None, False, msg, n_rows, n_cols), warn)
        if orig_dtype is None:
            orig_dtype = np.dtype(raw_vals.dtype)
            if np.issubdtype(orig_dtype, np.floating):
                eps_dt = float(np.finfo(orig_dtype).eps)
                is_f64 = orig_dtype == np.float64
                f32_exact = is_f64
                eps_probe = _EPS_F32 if is_f64 else eps_dt
            else:
                cand_log1p = cand_nl1p = cand_norm = False

        vf = np.asarray(raw_vals, dtype=np.float64)
        if not np.all(np.isfinite(vf)):
            has_nonfinite = True
            cand_int = cand_log1p = cand_nl1p = cand_norm = False
            continue
        if float(np.min(vf)) < 0.0:
            has_negative = True
            cand_int = cand_log1p = cand_nl1p = cand_norm = False
            continue
        if not (cand_int or cand_log1p or cand_nl1p or cand_norm):
            continue

        indptr, row_ids, xd = _extract_pos_csr(is_sp, a, c, n_b)
        if xd.size == 0:
            continue
        n_pos += int(xd.size)
        nz_b = indptr[1:] > indptr[:-1]
        nz_rows[s0:s1] = nz_b
        mv = float(np.max(xd))
        mn = float(np.min(xd))
        if mv > max_val:
            max_val = mv
        if mn < min_val:
            min_val = mn

        if cand_int and (mv >= (1.0 / eps_dt) or not np.all(xd == np.rint(xd))):
            cand_int = False

        if f32_exact and (cand_log1p or cand_nl1p or cand_norm):
            if mv <= _F32_MAX and mn >= _F32_TINY:
                with np.errstate(over="ignore", under="ignore"):
                    if not np.all(xd == xd.astype(np.float32)):
                        f32_exact = False
                        eps_probe = eps_dt
            else:
                f32_exact = False
                eps_probe = eps_dt

        tol_probe = _IEEE_ROUND_ULPS * eps_probe
        if (cand_log1p or cand_nl1p) and mv >= _LOG_F64_MAX:
            cand_log1p = cand_nl1p = False
            alpha_nl1p = sm_nl1p = se_nl1p = amp_nl1p = None

        if cand_log1p and mv >= -math.log(eps_probe):
            cand_log1p = False
        u_exp = np.expm1(xd) if (cand_log1p or cand_nl1p) else None
        if cand_log1p and u_exp is not None:
            ch_l1p = np.rint(u_exp)
            if np.any(ch_l1p < 1.0):
                cand_log1p = False
            else:
                rel_l1p = np.abs(np.log1p(ch_l1p) - xd) / xd
                mr = float(np.max(rel_l1p))
                if not np.isfinite(mr) or mr > tol_probe:
                    cand_log1p = False
                else:
                    if mr > max_rel_l1p:
                        max_rel_l1p = mr
                    mc = float(np.max(ch_l1p))
                    if mc > max_c_l1p:
                        max_c_l1p = mc

        if cand_nl1p and u_exp is not None:
            ok, ab, smb, seb, ampb, mr, mc = _check_rescaled_pos(indptr, row_ids, xd, u_exp, True, tol_probe, eps_dt, is_f64, n_b)
            if ok:
                se_nz = seb[nz_b]
                c_lo, c_hi = int(np.min(se_nz)), int(np.max(se_nz))
                se_lo_nl1p = c_lo if se_lo_nl1p is None else min(se_lo_nl1p, c_lo)
                se_hi_nl1p = c_hi if se_hi_nl1p is None else max(se_hi_nl1p, c_hi)
                if (se_hi_nl1p - se_lo_nl1p) > 1 or not _frexp_const_check(smb[nz_b], se_nz, ampb[nz_b], 2.0 * tol_probe):
                    ok = False
            if ok:
                if alpha_nl1p is None:
                    alpha_nl1p = np.zeros(n_rows, dtype=np.float64)
                    sm_nl1p = np.zeros(n_rows, dtype=np.float64)
                    se_nl1p = np.zeros(n_rows, dtype=np.int32)
                    amp_nl1p = np.ones(n_rows, dtype=np.float64)
                alpha_nl1p[s0:s1] = ab
                sm_nl1p[s0:s1] = smb
                se_nl1p[s0:s1] = seb
                amp_nl1p[s0:s1] = ampb
                max_rel_nl1p = max(max_rel_nl1p, mr)
                max_c_nl1p = max(max_c_nl1p, mc)
            else:
                cand_nl1p = False
                alpha_nl1p = sm_nl1p = se_nl1p = amp_nl1p = None

        if cand_norm:
            ok, ab, smb, seb, _, mr, mc = _check_rescaled_pos(indptr, row_ids, xd, xd, False, tol_probe, eps_dt, is_f64, n_b)
            if ok:
                se_nz = seb[nz_b]
                c_lo, c_hi = int(np.min(se_nz)), int(np.max(se_nz))
                se_lo_norm = c_lo if se_lo_norm is None else min(se_lo_norm, c_lo)
                se_hi_norm = c_hi if se_hi_norm is None else max(se_hi_norm, c_hi)
                if (se_hi_norm - se_lo_norm) > 1 or not _frexp_const_check(smb[nz_b], se_nz, None, 2.0 * tol_probe):
                    ok = False
            if ok:
                if alpha_norm is None:
                    alpha_norm = np.zeros(n_rows, dtype=np.float64)
                    sm_norm = np.zeros(n_rows, dtype=np.float64)
                    se_norm = np.zeros(n_rows, dtype=np.int32)
                alpha_norm[s0:s1] = ab
                sm_norm[s0:s1] = smb
                se_norm[s0:s1] = seb
                max_rel_norm = max(max_rel_norm, mr)
                max_c_norm = max(max_c_norm, mc)
            else:
                cand_norm = False
                alpha_norm = sm_norm = se_norm = None

    if has_nonfinite:
        msg = f"counts contains non-finite (NaN or Inf) values, {_SKIP_SUFFIX}"
        return _emit_counts_warning(_ResolvedCounts("unrecoverable", None, False, msg, n_rows, n_cols), warn)
    if has_negative:
        msg = f"counts contains negative values (e.g. scaled or z-scored expression), {_SKIP_SUFFIX}"
        return _emit_counts_warning(_ResolvedCounts("unrecoverable", None, False, msg, n_rows, n_cols), warn)
    if n_pos == 0:
        return _ResolvedCounts("empty", None, False, "", n_rows, n_cols)

    bin_msg = (
        f"counts contains only binary {{0, 1}} presence/absence values "
        f"(or an exact rescaling/log1p thereof), {_BINARY_SKIP_SUFFIX}"
    )
    if cand_int:
        if max_val > 1.0:
            return _ResolvedCounts("raw_int", counts, True, "", n_rows, n_cols)
        return _emit_counts_warning(_ResolvedCounts("binary_01", None, False, bin_msg, n_rows, n_cols, binary_counts=counts), warn)

    eff_eps = _EPS_F32 if (is_f64 and f32_exact) else eps_dt
    tol = _IEEE_ROUND_ULPS * eff_eps

    if (
        cand_log1p
        and max_rel_l1p <= tol
        and max_val < -math.log(eff_eps)
        and (1.0 / (max(math.expm1(min_val), 1.0) * max(min_val, 1.0))) > 2.0 * tol
    ):
        if max_c_l1p > 1.0:
            return _ResolvedCounts("inverted_log1p", _RecoveredCountsView(counts, is_log=True), True, "", n_rows, n_cols)
        return _emit_counts_warning(_ResolvedCounts("binary_01", None, False, bin_msg, n_rows, n_cols, binary_counts=_RecoveredCountsView(counts, is_log=True)), warn)

    if cand_norm and alpha_norm is not None and sm_norm is not None and se_norm is not None and max_rel_norm <= tol:
        if _frexp_const_check(sm_norm[nz_rows], se_norm[nz_rows], None, tol):
            if max_c_norm > 1.0:
                return _ResolvedCounts(
                    "inverted_norm",
                    _RecoveredCountsView(counts, is_log=False, row_alpha=alpha_norm),
                    True,
                    "",
                    n_rows,
                    n_cols,
                )
            return _emit_counts_warning(_ResolvedCounts("binary_01", None, False, bin_msg, n_rows, n_cols, binary_counts=_RecoveredCountsView(counts, is_log=False, row_alpha=alpha_norm)), warn)

    if cand_nl1p and alpha_nl1p is not None and sm_nl1p is not None and se_nl1p is not None and amp_nl1p is not None and max_rel_nl1p <= tol:
        if _frexp_const_check(sm_nl1p[nz_rows], se_nl1p[nz_rows], amp_nl1p[nz_rows], tol):
            if max_c_nl1p > 1.0:
                return _ResolvedCounts(
                    "inverted_norm_log1p",
                    _RecoveredCountsView(counts, is_log=True, row_alpha=alpha_nl1p),
                    True,
                    "",
                    n_rows,
                    n_cols,
                )
            return _emit_counts_warning(_ResolvedCounts("binary_01", None, False, bin_msg, n_rows, n_cols, binary_counts=_RecoveredCountsView(counts, is_log=True, row_alpha=alpha_nl1p)), warn)

    msg = (
        "counts contains non-integer values that are not an exact invertible normalize_total, "
        f"log1p(normalize_total), or log1p(counts) transform of integer UMI counts, {_SKIP_SUFFIX}"
    )
    return _emit_counts_warning(_ResolvedCounts("unrecoverable", None, False, msg, n_rows, n_cols), warn)


def _csr_row_sums(indptr: np.ndarray, vals: np.ndarray, n_rows: int) -> np.ndarray:
    """Compute exact per-row sums of a CSR slice via add.reduceat (handles empty rows safely)."""
    out = np.zeros(n_rows, dtype=np.float64)
    if len(vals) == 0:
        return out
    starts = indptr[:-1]
    nz = indptr[1:] > starts
    if np.any(nz):
        out[nz] = np.add.reduceat(vals, starts[nz])
    return out


def _equal_collision_gene_weights(mean_p: np.ndarray) -> np.ndarray:
    """
    Self-consistent equal-Simpson-contribution Gaussian gene damping weights w_g in [0, 1].

    Solves the fixed point w_g = exp(-N_{1/2}(q) * mean_p_g^2) with q_g proportional to w_g * mean_p_g,
    where N_{1/2}(q) = (sum_g sqrt(q_g))^2 is the Hill diversity of order 1/2. At the natural scale
    mean_p_g = 1 / sqrt(N_{1/2}), a single gene's squared collision term matches the entire background
    1 / N_{1/2}: typical genes (mean_p_g ~ 1 / N_{1/2}) stay near w_g ~ 1, while extreme dominant
    genes (e.g. MALAT1, HBB, MT-*) are smoothly attenuated to zero with no hard cutoffs.
    """
    w = np.ones_like(mean_p, dtype=np.float64)
    for _ in range(64):
        q = w * mean_p
        qs = float(q.sum())
        if qs <= 0.0:
            break
        inv_tau = float(np.sum(np.sqrt(q / qs)))
        scaled = inv_tau * mean_p
        with np.errstate(under="ignore"):
            w_new = np.exp(-(scaled * scaled))
        if float(np.max(np.abs(w_new - w))) <= 1e-12:
            return w_new
        w = w_new
    return w


def shannon_transcriptional_entropy(counts, chunk_size: int = 16384) -> np.ndarray:
    """
    Streaming O(nnz), O(chunk + G)-RAM, outlier-gene-immune weighted Gini-Simpson transcriptional diversity.

    Resolves exact integer UMI counts via ``resolve_counts_matrix`` (accepting raw integers or exact
    algebraically invertible ``normalize_total``, ``log1p(normalize_total)``, or ``log1p(counts)``).
    For binary ``{0, 1}`` or unrecoverable continuous matrices where molecule depth is lost, emits
    an explicit ``UserWarning`` and returns ``NaN`` rather than silently switching to a depth-biased
    plug-in estimator.

    Uses two row-chunked passes on the exact integer counts:
      1. Accumulates exact row/column-permutation-invariant corpus mean per-cell gene shares
         mean_p_g = (1 / N_pos) sum_i c_ig / L_i, then solves the self-consistent
         equal-Simpson-contribution weights w_g = exp(-N_{1/2}(q) mean_p_g^2).
      2. Computes the ratio of unbiased distinct-molecule pair sums
         1 - sum_g w_g^2 c_ig (c_ig - 1) / ((sum_g w_g c_ig)^2 - sum_g w_g^2 c_ig) in [0, 1]
         (exact at equal weights; finite-depth ratio bias is possible on very small or strongly
         skewed libraries where a single gene dominates, avoiding the O(1 / L_i) plug-in Shannon
         bias and Jensen bias of -ln(D_2)).
    """
    res = resolve_counts_matrix(counts, chunk_size=chunk_size, warn=True)
    if not res.is_usable:
        if res.mode in ("empty", "none"):
            return np.zeros(res.n_rows, dtype=np.float64)
        return np.full(res.n_rows, np.nan, dtype=np.float64)

    c_use = res.counts
    n_rows, n_cols = res.n_rows, res.n_cols
    out = np.zeros(n_rows, dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out

    # Pass 1: exact permutation-invariant corpus mean per-cell gene share
    sum_p = np.zeros(n_cols, dtype=np.float64)
    n_pos_rows = 0
    for is_sp, s0, s1, a, b, c in _iter_count_chunks(c_use, chunk_size):
        n_b = s1 - s0
        if is_sp:
            indptr, indices, data = a, b, c
            if len(data) == 0:
                continue
            d = np.asarray(data, dtype=np.float64)
            rs = _csr_row_sums(indptr, d, n_b)
            pos_r = rs > 0.0
            if not np.any(pos_r):
                continue
            n_pos_rows += int(np.count_nonzero(pos_r))
            inv_rs = np.divide(1.0, rs, out=np.zeros_like(rs), where=pos_r)
            sum_p += np.bincount(indices, weights=d * np.repeat(inv_rs, np.diff(indptr)), minlength=n_cols)
        else:
            X_b = np.asarray(a, dtype=np.float64)
            rs = X_b.sum(axis=1)
            pos_r = rs > 0.0
            if not np.any(pos_r):
                continue
            n_pos_rows += int(np.count_nonzero(pos_r))
            inv_rs = np.divide(1.0, rs, out=np.zeros_like(rs), where=pos_r)
            sum_p += (X_b * inv_rs[:, None]).sum(axis=0)

    if n_pos_rows == 0:
        return out

    w = _equal_collision_gene_weights(sum_p / float(n_pos_rows))
    with np.errstate(under="ignore"):
        w2 = w * w

    # Pass 2: streaming exact unbiased weighted Gini-Simpson diversity
    for is_sp, s0, s1, a, b, c in _iter_count_chunks(c_use, chunk_size):
        n_b = s1 - s0
        if is_sp:
            indptr, indices, data = a, b, c
            if len(data) == 0:
                continue
            d = np.asarray(data, dtype=np.float64)
            with np.errstate(under="ignore"):
                wd = w[indices] * d
                sw = _csr_row_sums(indptr, wd, n_b)
                w2d = w2[indices] * d
                sw2 = _csr_row_sums(indptr, w2d, n_b)
                num = _csr_row_sums(indptr, w2d * np.maximum(d - 1.0, 0.0), n_b)
                den = sw * sw - sw2
                valid = den > 0.0
                if np.any(valid):
                    out[s0:s1][valid] = np.clip(1.0 - num[valid] / den[valid], 0.0, 1.0)
        else:
            X_b = np.asarray(a, dtype=np.float64)
            with np.errstate(under="ignore"):
                wd = X_b * w[None, :]
                sw = wd.sum(axis=1)
                w2d = X_b * w2[None, :]
                sw2 = w2d.sum(axis=1)
                num = (w2d * np.maximum(X_b - 1.0, 0.0)).sum(axis=1)
                den = sw * sw - sw2
                valid = den > 0.0
                if np.any(valid):
                    out[s0:s1][valid] = np.clip(1.0 - num[valid] / den[valid], 0.0, 1.0)
    return out


def _span(matrix, scale, against=None, *, observations=None):
    """Orthonormal complement with a backward-error rank test."""
    if against is not None:
        matrix = matrix - against @ (against.T @ matrix)
    u, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    dimension = max(*matrix.shape, observations or 0)
    basis = u[:, singular > EPS * dimension * scale]
    if against is None or not basis.shape[1]:
        return basis
    # Normalizing a weak residual amplifies its component in the old
    # span by the reciprocal singular value. Remove that tilt as well.
    basis -= against @ (against.T @ basis)
    return np.linalg.qr(basis, mode="reduced")[0]


def _center(y):
    """Remove a common offset before estimating a small contrast."""
    z = y.astype(np.longdouble)
    z -= z[0].copy()
    z -= z.mean(axis=0)
    return z


def _register(t, p):
    """Use a common sign, row order and simplex coordinates for both models.

    Nothing depends on which direction of the clock is called forward.
    The first asymmetric group in |t-1/2| and fate profile fixes a sign
    for arithmetic. If there is none, reflection is a row permutation.
    """
    columns = np.lexsort(np.sort(p, axis=0))
    p = p[:, columns]
    x = np.copysign(np.maximum(t, 1 - t) - 0.5, t - 0.5)
    order = np.lexsort((x, *p.T, abs(x)))
    x, p = x[order], p[order]
    same = (abs(x[1:]) == abs(x[:-1])) & np.all(p[1:] == p[:-1], axis=1)
    starts = np.flatnonzero(np.r_[True, ~same])
    imbalance = np.add.reduceat(np.sign(x), starts)
    active = np.flatnonzero(imbalance)
    if len(active) and imbalance[active[0]] < 0:
        x = -x
        index = np.lexsort((x, *p.T, abs(x)))
        x, p, order = x[index], p[index], order[index]
    # A signed zero can change the pivot sign of a Householder reflector.
    x[x == 0] = 0.0
    p[p == 0] = 0.0
    same &= x[1:] == x[:-1]
    starts = np.flatnonzero(np.r_[True, ~same, True])
    ties = np.flatnonzero(np.diff(starts) > 1)
    return x, p, order, [slice(starts[i], starts[i+1]) for i in ties]


def _contrasts(p):
    """Helmert coordinates of the k-1 dimensional simplex contrast."""
    z = _center(p)
    k = np.arange(1, p.shape[1])
    differences = np.cumsum(z[:, :-1], axis=1) - z[:, 1:] * k
    return np.asarray(differences / np.sqrt(k * (k + 1)), float)


def _model(x, probs):
    """Time-by-fate slopes orthogonal to smooth time and fate main effects."""
    n = len(x)
    # One mode per resolved mass tract. Moving the origin to 1/2 turns
    # odd cosines into sines, so reversal changes only column signs.
    k = tract_size(n)
    frequencies = np.arange((n + k - 1) // k)
    # Identical design rows must have identical contrasts. Work in their
    # isometric image (sqrt multiplicity), not a nearly repeated SVD
    # whose roundoff can turn into spurious modes after deflation.
    changed = (x[1:] != x[:-1]) | np.any(probs[1:] != probs[:-1], axis=1)
    starts = np.flatnonzero(np.r_[True, changed])
    counts = np.diff(np.r_[starts, n])
    root = np.sqrt(counts[:, None])
    x = x[starts]
    angle = np.pi * x[:, None] * frequencies
    waves = np.cos(angle)
    waves[:, 1::2] = np.sin(angle[:, 1::2])
    design = root * np.column_stack((waves, x))
    scale = np.hypot(np.linalg.norm(design), np.linalg.norm(probs))
    trend = _span(design, scale, observations=n)
    # Centering each probability leaves both models unchanged: the
    # intercept and x are present even when all fates are constant.
    fate = root * _contrasts(probs)[starts]
    main = np.column_stack((trend, _span(fate, scale, trend, observations=n)))
    # Coefficients of the minimum-norm fit in the *measured* design.
    # Testability depends on the backward error in both y and design.
    original = np.column_stack((design, fate))
    left, values, right = np.linalg.svd(main.T @ original, full_matrices=False)
    inverse = left.T / values[:, None]
    interaction = fate * x[:, None]
    coeff = right.T @ (inverse @ (main.T @ interaction))
    # An interaction can be very close to an existing smooth trend.
    # Subtract its measured least-squares fit in extended precision;
    # projecting again then acts only on the small remaining contrast.
    residual = interaction - original.astype(np.longdouble) @ coeff
    switches = _span(np.asarray(residual, float), scale, main, observations=n)
    if len(starts) < n:
        main = np.repeat(main / root, counts, axis=0)
        switches = np.repeat(switches / root, counts, axis=0)
    return observable(main, switches, scale * inverse)


def interaction_space(u, probs):
    """Orthonormal nuisance and switch spaces in the input observation order."""
    x, p, order, _ = _register(u, probs)
    main, shift, _ = _model(x, p)
    restore = np.argsort(order, kind="stable")
    return main[restore], shift[restore]


def _adjust(p):
    order = np.argsort(p, kind="stable")
    raw = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty_like(p)
    q[order] = np.minimum.accumulate(raw[::-1])[::-1]
    return np.minimum(q, 1.0)


def driver_table(expr, names, top_n, pseudotime, fate):
    """Partial R-squared, approximate unequal-variance p-values and BH q-values.

    The score tests for time-by-fate slopes beyond smooth clock trends
    and fate main effects. It assumes independent errors, using fitted
    row variances and a moment-matched reference. There is no exact
    guarantee for unsupported slopes, arbitrary skew or rare counts.

    The clock, probabilities and rows in the design are held fixed.
    Reusing expression that helped infer these fields makes the p-values
    descriptive, not valid post-selection tests or causal effects.
    """
    try:
        import pandas as pd
    except ImportError:
        pd = None

    expr = observations(expr)
    n, d = expr.shape
    if n != len(pseudotime):
        raise ValueError("Expression rows must be aligned with fitted observations")
    if names is None:
        names = np.arange(d)
    elif len(names) != d:
        raise ValueError("Expected one name per expression column")
    if top_n is not None:
        top_n = operator.index(top_n)
        if top_n < 0:
            raise ValueError("top_n must be nonnegative or None")
    score = np.zeros(d)
    p = np.ones(d)
    valid = np.isfinite(pseudotime) & np.isfinite(fate).all(axis=1)
    m = int(valid.sum())
    if m > 1 and fate.shape[1] > 1:
        x, probs, order, ties = _register(pseudotime[valid], fate[valid])
        base, shift, inverse = _model(x, probs)
        numerator = shift.shape[1]
        denominator = m - numerator - base.shape[1]
    else:
        numerator = denominator = 0
    # Estimating disagreement of squared residuals with their spherical
    # reference requires more than one residual degree of freedom.
    noise = Noise(base, shift) if numerator and denominator > 1 else None
    for sl in blocks(d, max(n, (3 * numerator)**2)):
        y = dense(expr[:, sl])[valid]
        if noise is not None:
            # The score statistic is invariant to a separate change
            # of units and origin in each response. Normalize in extended
            # range before the least-squares products; constant columns
            # have exactly zero centered response.
            y = y[order]
            for interval in ties:
                y[interval].sort(axis=0)
            z = _center(y)
            scale = np.max(abs(z), axis=0)
            y = np.asarray(z / np.where(scale > 0, scale, 1), dtype=float)
            total = np.einsum("ij,ij->j", y, y)
            weights = base.T @ y
            condition = np.linalg.norm(inverse @ weights, axis=0)
            y -= base @ weights
            effects = shift.T @ y
            fitted = np.einsum("ij,ij->j", effects, effects)
            residual = y - shift @ effects
            error = np.einsum("ij,ij->j", residual, residual)
            gamma = EPS * m / (1.0 - EPS * m)
            # If the main-model residual is compatible with errors of
            # size gamma in y and A, there is no resolved response to test.
            backward = gamma * (np.sqrt(total) + condition)
            testable = fitted + error > backward**2
            error = np.where(error > gamma**2 * total, error, 0.0)
            signal = fitted + error
            effect = np.divide(fitted, signal, out=np.zeros_like(signal), where=testable)
            # A resolved exact fit is the zero-noise limit. Do not fit
            # an error distribution to machine roundoff in either model.
            measured = testable & (error > 0.)
            probability = np.where(testable, 0., 1.)
            if np.any(measured):
                probability[measured] = noise.probability(y[:, measured], residual[:, measured])
            p[sl] = probability
            score[sl] = effect
    qvals = _adjust(p)
    # Correct over every column before returning the requested head.
    order = np.lexsort((-score, p))
    sel = order[:top_n]
    names_arr = np.asarray(names)
    if pd is not None:
        return pd.DataFrame({
            "gene": names_arr[sel],
            "score": score[sel],
            "pvalue": p[sel],
            "qvalue": qvals[sel],
        })
    return {
        "gene": names_arr[sel],
        "score": score[sel],
        "pvalue": p[sel],
        "qvalue": qvals[sel],
    }
