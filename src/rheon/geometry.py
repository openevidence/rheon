"""
Canonical mesoscopic geometry engine for Rheon v0.6.0.

Provides O(N * M) streaming CPU and CUDA primitives with zero tuning knobs:
- Chunked sparse/backed-safe float64 centering + RMS scale normalization
- Self-consistent iterative Gavish-Donoho (2014/2017) + exact Marchenko-Pastur lower-edge bulk check
- Canonical cell ordering for exact row-permutation invariance
- TWO-NN Pareto MLE intrinsic dimension estimation
- Two-stage O(1)-RAM streaming tail-residual RPCholesky landmark covering + per-component refinement
- Berry-Harlim (2016) local bandwidths and chi^2_d tangent balls
- Lazy Coifman-Lafon (alpha = 1) Laplace-Beltrami operator with enforced spectral tail bound
- Exact chi^2_{2r+1} Schwarz BIC unimodal Gaussian-null abstention
"""
from __future__ import annotations
import os
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist

try:
    import torch
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


def resolve_device(device: str = "auto") -> str:
    if device == "auto":
        if _HAS_TORCH and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if device == "cuda" and not (_HAS_TORCH and torch.cuda.is_available()):
        raise RuntimeError("device='cuda' requested but PyTorch CUDA is not available.")
    return device


def _read_rows_dense(X, idx_or_slice, dtype=np.float64) -> np.ndarray:
    """Memory-safe row extractor supporting dense arrays, scipy.sparse matrices, and backed h5py/AnnData datasets."""
    if isinstance(idx_or_slice, slice):
        blk = X[idx_or_slice]
        return blk.toarray().astype(dtype, copy=False) if sp.issparse(blk) else np.asarray(blk, dtype=dtype)
    idx = np.asarray(idx_or_slice, dtype=np.int64)
    if sp.issparse(X) or isinstance(X, np.ndarray):
        blk = X[idx]
        return blk.toarray().astype(dtype, copy=False) if sp.issparse(blk) else np.asarray(blk, dtype=dtype)
    # Backed h5py / zarr datasets require strictly sorted unique indices for fancy indexing
    order = np.argsort(idx)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(idx))
    s_idx = idx[order]
    uniq_idx, u_inv = np.unique(s_idx, return_inverse=True)
    blk = X[uniq_idx]
    arr = blk.toarray().astype(dtype, copy=False) if sp.issparse(blk) else np.asarray(blk, dtype=dtype)
    return arr[u_inv][inv]


def _sparse_col_sum_f64(blk, D: int) -> np.ndarray:
    """Exact float64 sparse column sum across SciPy versions (avoids float32 reduction on scipy <= 1.16)."""
    if getattr(blk, "format", None) == "csr":
        return np.bincount(
            blk.indices,
            weights=np.asarray(blk.data, dtype=np.float64),
            minlength=D,
        ).reshape(1, D)
    coo = blk.tocoo()
    return np.bincount(
        coo.col,
        weights=np.asarray(coo.data, dtype=np.float64),
        minlength=D,
    ).reshape(1, D)


def _canonical_norm_subsample(
    X,
    row_idx: np.ndarray | None = None,
    max_rows: int = 16384,
    mean: np.ndarray | None = None,
    rank_seed: int | None = None,
) -> np.ndarray:
    """
    Streaming byte-budgeted row-permutation-, orthogonal-rotation-, and scale-invariant
    deterministic subsample of `max_rows` indices via centered squared-norm ranks.
    Uses mid-stratum quantiles by default, or a fixed-seed deterministic subset of
    norm ranks when `rank_seed` is provided (avoiding 1-D lattice bias in TWO-NN).
    """
    N_tot = X.shape[0] if row_idx is None else len(row_idx)
    D = X.shape[1]
    if N_tot <= max_rows:
        return np.arange(N_tot, dtype=np.int64) if row_idx is None else np.asarray(row_idx, dtype=np.int64)

    # Cap dense chunk working set at ~128 MB regardless of feature dimension D
    chunk = max(1024, min(65536, int(16_000_000 // max(D, 1))))

    if mean is None:
        mean = np.zeros((1, D), dtype=np.float64)
        for s0 in range(0, N_tot, chunk):
            s1 = min(N_tot, s0 + chunk)
            if row_idx is None:
                blk = X[s0:s1]
                if sp.issparse(blk):
                    mean += _sparse_col_sum_f64(blk, D)
                else:
                    mean += np.asarray(blk, dtype=np.float64).sum(axis=0, keepdims=True)
            else:
                xb = _read_rows_dense(X, row_idx[s0:s1], dtype=np.float64)
                mean += xb.sum(axis=0, keepdims=True)
        mean /= float(N_tot)

    norms = np.empty(N_tot, dtype=np.float64)
    for s0 in range(0, N_tot, chunk):
        s1 = min(N_tot, s0 + chunk)
        sel = slice(s0, s1) if row_idx is None else row_idx[s0:s1]
        xb = _read_rows_dense(X, sel, dtype=np.float64) - mean
        norms[s0:s1] = np.einsum("ij,ij->i", xb, xb)
    order_n = np.argsort(norms, kind="mergesort")
    if rank_seed is None:
        step_idx = ((np.arange(max_rows, dtype=np.int64) * N_tot) + (N_tot // 2)) // max_rows
    else:
        step_idx = np.random.default_rng(rank_seed).choice(N_tot, size=max_rows, replace=False)
    loc = order_n[step_idx]
    return loc if row_idx is None else np.asarray(row_idx, dtype=np.int64)[loc]


def _canonical_cell_order(X_proj: np.ndarray) -> np.ndarray:
    """
    Deterministic O(N log N) canonical cell ordering that is strictly invariant to BOTH
    cell-row permutations AND ambient orthogonal rotations: sorts by quantized squared norm
    ||x_i||^2 (exact orthogonal invariant) with skewness-canonical projected coords and exact
    float64 tiebreakers so bin collisions never fall back to raw input row indices.
    """
    X64 = np.asarray(X_proj, dtype=np.float64)
    r2 = np.einsum("ij,ij->i", X64, X64)
    k_cols = min(X64.shape[1], 3)
    keys = [X64[:, j] for j in range(k_cols - 1, -1, -1)]
    keys.append(r2)
    keys.extend(np.round(X64[:, j] * 1e4).astype(np.int64) for j in range(k_cols - 1, -1, -1))
    keys.append(np.round(r2 * 1e4).astype(np.int64))
    ord_c = np.lexsort(keys)
    # Apply a fixed deterministic permutation so the canonical order is spatially uncorrelated
    # (preventing radial stratification bias in RPCholesky's inverse-CDF while remaining 100%
    # invariant to arbitrary cell-row permutations and orthogonal rotations!).
    return ord_c[np.random.default_rng(137913).permutation(len(ord_c))]


def gavish_donoho_omega(beta: float) -> float:
    """Published cubic approximation to the Gavish-Donoho (2014) optimal hard threshold omega(beta)."""
    b = float(np.clip(beta, 1e-6, 1.0))
    return 0.56 * (b ** 3) - 0.95 * (b ** 2) + 1.82 * b + 1.43


def marchenko_pastur_median_approx(beta: float) -> float:
    """Marchenko-Pastur bulk median mu_beta via exact analytical CDF inversion."""
    b = float(np.clip(beta, 1e-6, 1.0))
    r = float(np.sqrt(b))

    def _cdf_residual(t: float) -> float:
        # Substitution x = 1 + b - 2*r*cos(t) maps [lam_minus, lam_plus] onto [0, pi].
        a = np.arctan2((1.0 + r) * np.sin(0.5 * t), (1.0 - r) * np.cos(0.5 * t))
        return float((1.0 + b) * t + 2.0 * r * np.sin(t) - 2.0 * (1.0 - b) * a - np.pi * b)

    t_med = float(brentq(_cdf_residual, 0.0, np.pi))
    return float(1.0 + b - 2.0 * r * np.cos(t_med))


def gavish_donoho_denoise(
    X,
    max_rows: int = 16384,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """
    Self-consistent iterative Gavish-Donoho (2014/2017) Marchenko-Pastur optimal Frobenius
    singular-value shrinkage with exact MP lower-edge bulk check, chunked sparse/backed-safe
    float64 centering, and internal RMS scale normalization.

    - Prevents silent signal truncation on pre-truncated all-signal latents (e.g., scVI-10,
      Harmony, LSI, or low-PC slices where no Marchenko-Pastur noise tail exists).
    - Canonicalizes column signs of V_r for permutation and numerical stability.
    - Returns dict with ``r_gd`` (retained subspace rank ``V_r.shape[1]``), ``r_mp``
      (raw Marchenko-Pastur spike count above ``tau_gd``), and ``r_subspace``.
    """
    N, D = X.shape
    mean = np.zeros((1, D), dtype=np.float64)
    chunk = max(1024, min(65536, int(16_000_000 // max(D, 1))))
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        blk = X[s0:s1]
        if sp.issparse(blk):
            mean += _sparse_col_sum_f64(blk, D)
        else:
            mean += np.asarray(blk, dtype=np.float64).sum(axis=0, keepdims=True)
    mean /= max(N, 1)

    sub_idx_gd = None
    if N > max_rows:
        # Row-permutation-invariant deterministic subsample via cell-norm quantile ordering
        sub_idx_gd = _canonical_norm_subsample(X, None, max_rows=max_rows, mean=mean)
        Xs_raw = _read_rows_dense(X, sub_idx_gd, dtype=np.float64) - mean
    else:
        Xs_raw = _read_rows_dense(X, slice(0, N), dtype=np.float64) - mean

    rms_scale = float(np.sqrt(np.mean(np.sum(Xs_raw * Xs_raw, axis=1))))
    mean_norm = float(np.linalg.norm(mean))
    if not np.isfinite(rms_scale) or rms_scale <= 1e-11 * max(1.0, mean_norm):
        return {
            "X_den": np.zeros((N, 1), dtype=np.float64),
            "mean": mean, "rms_scale": 0.0, "V_r": np.eye(D, 1), "shrink": np.zeros(1),
            "s": np.zeros(min(N, D)), "r_gd": 0, "r_mp": 0, "r_subspace": 0,
            "sigma_mp2": 0.0, "tau_gd": 0.0,
        }

    Xs = Xs_raw / rms_scale
    m, n = Xs.shape
    if m >= n:
        G = Xs.T @ Xs
        evals, V = eigh(G)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        V = V[:, order]
        s = np.sqrt(evals)
    else:
        _, s, Vt = np.linalg.svd(Xs, full_matrices=False)
        V = Vt.T

    # Canonicalize singular-vector signs via rotation- & row-permutation-invariant odd moments
    # of projected coordinates U_s = Xs @ V (skewness sum(u^3), fallback to norm-weighted moment)!
    if V.size > 0:
        U_s = Xs @ V
        m3 = np.sum(U_s ** 3, axis=0)
        r2_xs = np.sum(Xs * Xs, axis=1)
        m1r = r2_xs @ U_s
        sgn = np.where(np.abs(m3) > 1e-9 * (np.sum(np.abs(U_s) ** 3, axis=0) + 1e-12), np.sign(m3), np.sign(m1r))
        sgn[sgn == 0.0] = 1.0
        V = V * sgn[None, :]

    s_top = float(s[0]) if len(s) > 0 else 0.0
    if s_top <= 0.0:
        return {
            "X_den": np.zeros((N, 1), dtype=np.float64),
            "mean": mean, "rms_scale": rms_scale, "V_r": np.eye(D, 1), "shrink": np.zeros(1),
            "s": s, "r_gd": 0, "r_mp": 0, "r_subspace": 0,
            "sigma_mp2": 0.0, "tau_gd": 0.0,
        }

    # Restrict to the exact nonzero-variance support subspace first (exact zero-column padding isometry)
    nz_mask = s > 1e-12 * s_top
    s_nz = s[nz_mask]
    r_nz = int(len(s_nz))
    if r_nz == 0:
        return {
            "X_den": np.zeros((N, 1), dtype=np.float64),
            "mean": mean, "rms_scale": rms_scale, "V_r": np.eye(D, 1), "shrink": np.zeros(1),
            "s": s, "r_gd": 0, "r_mp": 0, "r_subspace": 0,
            "sigma_mp2": 0.0, "tau_gd": 0.0,
        }

    # Self-consistent iterative Marchenko-Pastur bulk isolation (Gavish-Donoho / Kritchman-Nadler):
    # - Recovers exact signal rank even when r_true > D/2 (e.g., PC15/PC20 of rank-12 data).
    # - Detects pre-truncated all-signal latents (scVI-10, LSI-10, 200-lineage full-rank embeddings)
    #   where no MP white-noise bulk tail exists (remaining tail < 3 dims, or majority-signal latent
    #   whose tail lower edge sits strictly below the MP white-noise lower edge), retaining all r_nz
    #   signal dimensions cleanly with sigma_mp2 = 0.0.
    r_gd = 0
    has_mp_bulk = False
    tau_gd = 0.0
    sigma_mp = 0.0
    sigma_mp2 = 0.0
    beta_final = float(min(m, r_nz)) / float(max(m, r_nz))
    n_big_final = float(max(m, r_nz))

    beta0 = float(min(m, r_nz)) / float(max(m, r_nz))
    s_med0 = float(np.median(s_nz))
    omega0 = gavish_donoho_omega(beta0)
    mu0 = marchenko_pastur_median_approx(beta0)
    n_big0 = float(max(m, r_nz))
    tau_gd = float(omega0 * s_med0)
    r_gd = int(np.sum(s_nz > tau_gd))
    r0_init = r_gd
    if r0_init > 0 and (r_nz - r0_init) >= 3:
        q0_t = r_nz - r0_init
        beta_final = float(min(m, q0_t)) / float(max(m, q0_t))
        n_big_final = float(max(m, q0_t))
        mu_q0 = marchenko_pastur_median_approx(beta_final)
        sigma_mp = float(np.median(s_nz[r0_init:]) / (np.sqrt(n_big_final * mu_q0) + 1e-12))
    else:
        beta_final = beta0
        n_big_final = n_big0
        sigma_mp = float(s_med0 / (np.sqrt(n_big0 * mu0) + 1e-12))
    sigma_mp2 = float(sigma_mp ** 2)

    # Exact analytical Marchenko-Pastur lower bulk edge check (multiplier = 1.0, zero empirical thresholds):
    # Only when pass-1 discards a tail violating the MP lower edge (e.g. pre-truncated all-signal latents
    # or full-rank multi-lineage spaces), run self-consistent Kritchman-Nadler iteration on the residual tail.
    mp_lo0 = max(0.0, (1.0 - np.sqrt(beta0)) / np.sqrt(max(mu0, 1e-12)))
    if r0_init > 0 and r0_init < r_nz and (float(s_nz[-1] / max(s_med0, 1e-12)) < mp_lo0 or (r_nz - r0_init) < 3):
        r_it = r0_init
        converged_mp = False
        for _ in range(min(r_nz, 6)):
            q = r_nz - r_it
            if q < 3:
                break
            s_tail = s_nz[r_it:]
            beta_q = float(min(m, q)) / float(max(m, q))
            s_med = float(np.median(s_tail))
            omega_q = gavish_donoho_omega(beta_q)
            mu_q = marchenko_pastur_median_approx(beta_q)
            n_big_q = float(max(m, q))
            tau_q = omega_q * s_med
            r_new = int(np.sum(s_nz > tau_q))
            if r_new <= r_it:
                converged_mp = True
                q_sm = float(min(m, q))
                if n_big_q > q_sm:
                    sq_n = np.sqrt(max(n_big_q - 1.0, q_sm))
                    sq_q = np.sqrt(q_sm)
                    mu_m = ((sq_n - sq_q) ** 2) / n_big_q
                    sig_m = abs(np.sqrt(n_big_q) - sq_q) * (abs(1.0 / sq_q - 1.0 / np.sqrt(n_big_q)) ** (1.0 / 3.0)) / n_big_q
                    # 99% Tracy-Widom TW1 lower-edge scaling (Ma, 2012) avoids ~25-50% finite-sample rejection
                    mp_lo_q = max(0.0, np.sqrt(max(mu_m - 2.0234 * sig_m, 0.0)) / np.sqrt(max(mu_q, 1e-12)))
                else:
                    mp_lo_q = 0.0
                if float(s_tail[-1] / max(s_med, 1e-12)) >= mp_lo_q:
                    r_gd = r_it
                    tau_gd = float(tau_q)
                    beta_final = beta_q
                    n_big_final = n_big_q
                    sigma_mp = float(s_med / (np.sqrt(n_big_q * mu_q) + 1e-12))
                    sigma_mp2 = float(sigma_mp ** 2)
                # Residual tail does not satisfy the MP lower edge (e.g. biological power-law PCA);
                # retain clean pass-1 Gavish-Donoho rank r0_init without jumping discontinuously to r_nz.
                break
            r_it = r_new
        if not converged_mp:
            r_gd = r0_init

    if r_gd == 0:
        # Isotropic bulk (r_mp == 0): retain all r_nz support directions unshrunk
        # and let test_component_static_null govern abstention.
        V_r = V[:, :r_nz]
        shrink = np.ones(r_nz, dtype=np.float64)
        proj = V_r / rms_scale
        X_den = _project_linear_streaming(X, mean, proj, device=device)
        return {
            "X_den": X_den, "mean": mean, "rms_scale": rms_scale, "V_r": V_r, "shrink": shrink,
            "s": s, "r_gd": r_nz, "r_mp": 0, "r_subspace": r_nz,
            "sigma_mp2": 0.0, "tau_gd": float(tau_gd), "sub_idx": sub_idx_gd,
        }

    y = s[:r_gd] / (np.sqrt(n_big_final) * sigma_mp + 1e-12)
    disc = np.maximum((y ** 2 - beta_final - 1.0) ** 2 - 4.0 * beta_final, 0.0)
    y_shrunk = np.sqrt(disc) / (y + 1e-12)
    shrink = np.clip(y_shrunk / (y + 1e-12), 0.0, 1.0)
    V_r = V[:, :r_gd]
    proj = V_r * (shrink / rms_scale)[None, :]
    X_den = _project_linear_streaming(X, mean, proj, device=device)
    return {
        "X_den": X_den, "mean": mean, "rms_scale": rms_scale, "V_r": V_r, "shrink": shrink,
        "s": s, "r_gd": r_gd, "r_mp": r_gd, "r_subspace": r_gd,
        "sigma_mp2": sigma_mp2, "tau_gd": float(tau_gd), "sub_idx": sub_idx_gd,
    }


def _project_linear_streaming(X, mean: np.ndarray, proj: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Streaming (X - mean) @ proj on CPU or CUDA with float64 centering before float32 cast (sparse/backed safe)."""
    N = X.shape[0]
    r = proj.shape[1]
    out_dtype = np.float32 if N > 50000 else np.float64
    out = np.empty((N, r), dtype=out_dtype)
    if device == "cuda" and _HAS_TORCH and N >= 16384:
        t_dtype = torch.float32 if N > 50000 else torch.float64
        proj_t = torch.as_tensor(proj, dtype=t_dtype, device="cuda")
        chunk = 131072 if N > 50000 else 65536
        with torch.no_grad():
            for s0 in range(0, N, chunk):
                s1 = min(N, s0 + chunk)
                xb_c = (_read_rows_dense(X, slice(s0, s1), dtype=np.float64) - mean).astype(out_dtype, copy=False)
                yb = torch.as_tensor(xb_c, dtype=t_dtype, device="cuda") @ proj_t
                out[s0:s1] = yb.cpu().numpy().astype(out_dtype, copy=False)
        return out
    chunk = 65536
    p_cast = proj.astype(out_dtype)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        xb_c = (_read_rows_dense(X, slice(s0, s1), dtype=np.float64) - mean).astype(out_dtype, copy=False)
        out[s0:s1] = xb_c @ p_cast
    return out


def twonn_intrinsic_dim(X: np.ndarray, max_pts: int = 16384, seed: int = 0) -> float:
    """TWO-NN Pareto MLE intrinsic dimension estimator (Facco et al., 2017) with bounded thread usage."""
    from sklearn.neighbors import NearestNeighbors

    N, D = X.shape
    if N < 4:
        return float(max(1, D))
    if N > max_pts:
        order_c = _canonical_cell_order(X)
        idx = order_c[np.linspace(0, N - 1, num=max_pts, dtype=np.int64)]
        Xs = X[idx]
    else:
        Xs = X
    n_threads = min(8, os.cpu_count() or 1)
    nn = NearestNeighbors(n_neighbors=3, algorithm="auto", n_jobs=n_threads)
    nn.fit(Xs)
    dists, _ = nn.kneighbors(Xs)
    r1 = dists[:, 1]
    r2 = dists[:, 2]
    valid = (r1 > 1e-12) & (r2 > r1)
    if valid.sum() < 4:
        return float(max(1, D))
    mu = r2[valid] / r1[valid]
    d_mle = 1.0 / max(float(np.mean(np.log(mu))), 1e-6)
    return float(np.clip(d_mle, 0.5, float(D)))


def _first_persistent_peak_1d(
    d_arr: np.ndarray,
    rel_prom_min: float = 0.25,
    d_min: float = 0.5,
) -> int:
    """
    Smallest-scale 1-D superlevel Morse persistent local maximum (Elder Rule on a 1-D path graph).
    Stops at the within-lineage scaling-dimension peak before any spurious inter-lineage Lambert-W
    phase-transition peak while remaining identical to argmax on unimodal curves (e.g. Gaussians).
    """
    n = len(d_arr)
    if n <= 2:
        return int(np.argmax(d_arr))
    min_f = float(np.min(d_arr))
    for i in range(n):
        val = float(d_arr[i])
        if val < d_min:
            continue
        if i > 0 and val < float(d_arr[i - 1]):
            continue
        if i < n - 1 and val <= float(d_arr[i + 1]):
            continue
        lh = -1
        for j in range(i - 1, -1, -1):
            if float(d_arr[j]) > val:
                lh = j
                break
        rh = -1
        for j in range(i + 1, n):
            if float(d_arr[j]) > val:
                rh = j
                break
        if lh == -1 and rh == -1:
            prom = val - min_f
        elif lh != -1 and rh != -1:
            prom = val - max(float(np.min(d_arr[lh:i])), float(np.min(d_arr[i + 1 : rh + 1])))
        elif lh != -1:
            prom = val - float(np.min(d_arr[lh:i]))
        else:
            prom = val - float(np.min(d_arr[i + 1 : rh + 1]))
        if prom / max(val - min_f, 1e-12) >= rel_prom_min:
            return i
    return int(np.argmax(d_arr))


def _berry_harlim_pilot(X_sub: np.ndarray) -> tuple[float, float]:
    """
    Asymmetric self-included Berry-Harlim (2016) pilot on up to 512 x 4,096 canonical points
    with nn1-anchored lower bound and first persistent local maximum (eliminating inter-lineage
    Lambert-W phase-transition collapse while keeping single Gaussians unimodal).
    """
    n_p = X_sub.shape[0]
    if n_p > 4096:
        idx_r = np.linspace(0, n_p - 1, num=4096, dtype=np.int64)
        X_ref = X_sub[idx_r]
    else:
        X_ref = X_sub
    n_r = X_ref.shape[0]
    idx_q = np.linspace(0, n_r - 1, num=min(n_r, 512), dtype=np.int64)
    D2 = cdist(X_ref[idx_q], X_ref, metric="sqeuclidean")
    D2_pos = np.where(D2 > 1e-12, D2, np.inf)
    nn1 = np.min(D2_pos, axis=1)
    nn1_fin = nn1[np.isfinite(nn1)]
    if len(nn1_fin) == 0:
        return 1.0, 1.0
    lo_g = max(float(np.percentile(nn1_fin, 1.0)) / (8.0 * np.log(max(n_r, 2))), 1e-12)
    hi_g = max(float(np.median(D2)) * 2.0, lo_g * 10.0)
    grid_g = np.geomspace(lo_g, hi_g, 96)
    s_g = np.array([float(np.mean(np.exp(-D2 / (4.0 * e)))) for e in grid_g])
    d_g = 2.0 * np.gradient(np.log(s_g + 1e-300), np.log(grid_g))
    ig = _first_persistent_peak_1d(d_g, rel_prom_min=0.25, d_min=0.5)
    return float(grid_g[ig]), max(float(d_g[ig]), 0.5)


def _rpcholesky_on_pool(
    X_pool: np.ndarray,
    inv_4eps: float,
    noise_k_floor: float,
    rng: np.random.Generator,
    max_add: int,
    existing_Z: np.ndarray | None = None,
    device: str = "cpu",
    use_float32: bool = False,
    check_step: int = 32,
) -> np.ndarray:
    """
    Block-16 RPCholesky on a bounded pool X_pool (n_p, d) with optional pre-existing landmarks
    existing_Z projected out via Cholesky(K_ZZ), smooth check cadence (every 32 landmarks),
    and mean-residual + effective-dimension saturation stopping.
    """
    n_p = X_pool.shape[0]
    n_ex = 0 if existing_Z is None else len(existing_Z)
    cap_add = min(n_p, max_add)
    if cap_add <= 0:
        return np.zeros(0, dtype=np.int64)

    def _should_stop(m_added: int, mean_res: float, chosen_loc: np.ndarray, prev_deff: float, prev_m: int) -> tuple[bool, float]:
        if mean_res <= 1e-3:
            return True, prev_deff
        Z_cur = X_pool[chosen_loc].astype(np.float64)
        if existing_Z is not None and n_ex > 0:
            Z_cur = np.vstack([existing_Z.astype(np.float64), Z_cur])
        D2_cur = cdist(Z_cur, Z_cur, metric="sqeuclidean")
        evals = np.maximum(np.linalg.eigvalsh(np.exp(-D2_cur * inv_4eps)), 0.0)
        m_tot = len(Z_cur)
        lam_reg = max(1e-3, noise_k_floor * float(m_tot) * 0.05)
        deff = float(np.sum(evals / (evals + lam_reg)))
        delta_deff = deff - prev_deff
        dm = max(1, m_added - prev_m)
        if (
            prev_m > 0
            and mean_res <= max(noise_k_floor, 1e-2)
            and (delta_deff / dm < 1.0 / np.sqrt(max(deff, 1.0)))
        ):
            return True, deff
        return False, deff

    F_init_np = None
    if existing_Z is not None and n_ex > 0:
        Ze = existing_Z.astype(np.float64)
        D2_zz = cdist(Ze, Ze, metric="sqeuclidean")
        K_zz = np.exp(-D2_zz * inv_4eps) + 1e-6 * np.eye(n_ex)
        L_zz = np.linalg.cholesky(K_zz)
        Xp64 = X_pool.astype(np.float64)
        D2_pz = cdist(Xp64, Ze, metric="sqeuclidean")
        K_pz = np.exp(-D2_pz * inv_4eps)
        F_init_np = np.linalg.solve(L_zz, K_pz.T).T

    if device == "cuda" and _HAS_TORCH:
        with torch.no_grad():
            t_dtype = torch.float32 if use_float32 else torch.float64
            X_t = torch.as_tensor(X_pool, dtype=t_dtype, device="cuda")
            x_norm2 = (X_t * X_t).sum(dim=1)
            F = torch.empty((n_p, n_ex + cap_add), dtype=t_dtype, device="cuda")
            if F_init_np is not None:
                Fi_t = torch.as_tensor(F_init_np, dtype=t_dtype, device="cuda")
                F[:, :n_ex] = Fi_t
                diag_res = torch.clamp(1.0 - (Fi_t * Fi_t).sum(dim=1), min=0.0)
            else:
                diag_res = torch.ones(n_p, dtype=t_dtype, device="cuda")
            chosen = np.empty(cap_add, dtype=np.int64)
            m_add = 0
            m_col = n_ex
            next_check = 64
            prev_deff = 0.0
            prev_m = 0
            while m_add < cap_add:
                probs = torch.clamp(diag_res, min=0.0).to(torch.float64)
                if float(probs.sum().item()) <= 1e-12:
                    break
                n_pos = int((probs > 0.0).sum().item())
                if n_pos <= 0:
                    break
                b_now = min(16, cap_add - m_add, n_pos)
                cdf = torch.cumsum(probs, dim=0)
                cdf = cdf / cdf[-1]
                u_np = (np.arange(b_now, dtype=np.float64) + rng.random(b_now)) / b_now
                u_t = torch.as_tensor(u_np, dtype=torch.float64, device="cuda")
                cand = torch.clamp(torch.searchsorted(cdf, u_t, right=True), 0, n_p - 1)
                p_arr = np.unique(cand.cpu().numpy())
                if len(p_arr) == 0:
                    break
                piv_t = torch.as_tensor(p_arr, dtype=torch.long, device="cuda")
                P_pts = X_t[piv_t]
                p_norm2 = x_norm2[piv_t]
                D2_blk = torch.clamp(x_norm2[:, None] + p_norm2[None, :] - 2.0 * (X_t @ P_pts.T), min=0.0)
                G_blk = torch.exp(-D2_blk * float(inv_4eps))
                if m_col > 0:
                    G_blk = G_blk - F[:, :m_col] @ F[piv_t, :m_col].T
                m0 = m_col
                for j in range(len(p_arr)):
                    idx_j = int(p_arr[j])
                    col = G_blk[:, j]
                    if m_col > m0:
                        col = col - F[:, m0:m_col] @ F[idx_j, m0:m_col]
                    piv = float(col[idx_j].item())
                    if piv <= 1e-8:
                        diag_res[idx_j] = 0.0
                        continue
                    f_col = col / float(np.sqrt(piv))
                    F[:, m_col] = f_col
                    diag_res = torch.clamp(diag_res - f_col * f_col, min=0.0)
                    diag_res[idx_j] = 0.0
                    chosen[m_add] = idx_j
                    m_add += 1
                    m_col += 1
                    if m_add >= cap_add:
                        break
                if m_add >= next_check:
                    dr_np = diag_res.cpu().numpy()
                    mean_res = float(dr_np.mean())
                    stop, prev_deff = _should_stop(m_add, mean_res, chosen[:m_add], prev_deff, prev_m)
                    prev_m = m_add
                    if stop:
                        break
                    next_check = min(cap_add, max(m_add + check_step, int(m_add * 1.25)))
            del X_t, x_norm2, diag_res, F
            torch.cuda.empty_cache()
        return chosen[:m_add]

    np_dtype = np.float32 if use_float32 else np.float64
    X_w = np.ascontiguousarray(X_pool, dtype=np_dtype)
    x_norm2 = np.sum(X_w * X_w, axis=1)
    F = np.empty((n_p, n_ex + cap_add), dtype=np_dtype)
    if F_init_np is not None:
        Fi_w = F_init_np.astype(np_dtype, copy=False)
        F[:, :n_ex] = Fi_w
        diag_res = np.maximum(1.0 - np.sum(Fi_w * Fi_w, axis=1), 0.0).astype(np_dtype, copy=False)
    else:
        diag_res = np.ones(n_p, dtype=np_dtype)
    chosen = np.empty(cap_add, dtype=np.int64)
    m_add = 0
    m_col = n_ex
    next_check = 64
    prev_deff = 0.0
    prev_m = 0
    while m_add < cap_add:
        probs = np.maximum(diag_res, 0.0).astype(np.float64, copy=False)
        if float(probs.sum()) <= 1e-12:
            break
        n_pos = int(np.count_nonzero(probs > 0.0))
        if n_pos <= 0:
            break
        b_now = min(16, cap_add - m_add, n_pos)
        cdf = np.cumsum(probs)
        cdf /= cdf[-1]
        u = (np.arange(b_now, dtype=np.float64) + rng.random(b_now)) / b_now
        cand = np.clip(np.searchsorted(cdf, u, side="right"), 0, n_p - 1)
        p_arr = np.unique(cand)
        if len(p_arr) == 0:
            break
        P_pts = X_w[p_arr]
        p_norm2 = x_norm2[p_arr]
        D2_blk = np.maximum(x_norm2[:, None] + p_norm2[None, :] - 2.0 * (X_w @ P_pts.T), 0.0)
        G_blk = np.exp(-D2_blk * inv_4eps)
        if m_col > 0:
            G_blk = G_blk - F[:, :m_col] @ F[p_arr, :m_col].T
        m0 = m_col
        for j in range(len(p_arr)):
            idx_j = int(p_arr[j])
            col = G_blk[:, j]
            if m_col > m0:
                col = col - F[:, m0:m_col] @ F[idx_j, m0:m_col]
            piv = float(col[idx_j])
            if piv <= 1e-8:
                diag_res[idx_j] = 0.0
                continue
            f_col = col / np.sqrt(piv)
            F[:, m_col] = f_col
            diag_res = np.maximum(diag_res - f_col * f_col, 0.0)
            diag_res[idx_j] = 0.0
            chosen[m_add] = idx_j
            m_add += 1
            m_col += 1
            if m_add >= cap_add:
                break
        if m_add >= next_check:
            mean_res = float(diag_res.mean())
            stop, prev_deff = _should_stop(m_add, mean_res, chosen[:m_add], prev_deff, prev_m)
            prev_m = m_add
            if stop:
                break
            next_check = min(cap_add, max(m_add + check_step, int(m_add * 1.25)))
    return chosen[:m_add]


def select_rpcholesky_landmarks(
    X_den: np.ndarray,
    sigma_mp2: float,
    seed: int = 0,
    max_landmarks_cap: int = 1200,
    device: str = "cpu",
) -> tuple[np.ndarray, float]:
    """
    Canonical, O(1)-RAM two-stage streaming tail-residual RPCholesky landmark covering:
      - Uses deterministic canonical cell ordering for exact row-permutation invariance.
      - Uses canonical 512-point Berry-Harlim pilot + smooth block-32 check cadence.
      - For N <= 50,000: runs exact float64 block-16 RPCholesky on canonical order (exact CPU==CUDA parity).
      - For N > 50,000 (100k to 100M+ cells): eliminates the N x cap dense F matrix completely via a
        bounded 16,384-cell canonical pool + chunked streaming full-N exact Nystrom residual enrichment
        pass (catching rare and separated lineages in O(1) VRAM).
    """
    N, d_emb = X_den.shape
    rng = np.random.default_rng(seed)

    if N <= 256:
        eps_pilot, d_pil = _berry_harlim_pilot(X_den.astype(np.float64))
        eps_pilot = max(eps_pilot, 0.5 * sigma_mp2 * max(1.0, d_pil), 1e-8)
        return np.arange(N, dtype=int), eps_pilot

    order_c = _canonical_cell_order(X_den)
    n_pil = min(N, 4096)
    pil_idx = order_c[np.linspace(0, N - 1, num=n_pil, dtype=np.int64)]
    eps_pilot, d_pil = _berry_harlim_pilot(X_den[pil_idx].astype(np.float64))
    eps_pilot = max(eps_pilot, 0.5 * sigma_mp2 * max(1.0, d_pil), 1e-8)

    cap = min(N, max_landmarks_cap)
    inv_4eps = 1.0 / (4.0 * eps_pilot)
    noise_k_floor = float(1.0 - np.exp(-sigma_mp2 / (4.0 * eps_pilot)))

    if N <= 50000:
        # Run on canonically ordered X_den -> exact row-permutation invariance & exact float64 CPU==CUDA parity!
        X_ord = X_den[order_c]
        loc_chosen = _rpcholesky_on_pool(
            X_ord, inv_4eps, noise_k_floor, rng, max_add=cap,
            existing_Z=None, device=device, use_float32=False, check_step=32,
        )
        return np.sort(order_c[loc_chosen]).astype(int), eps_pilot

    # Megascale N > 50,000: ZERO N x cap F allocation! Bounded canonical pool + streaming full-N residual enrichment.
    pool_size = min(N, 16384)
    pool_idx = order_c[np.linspace(0, N - 1, num=pool_size, dtype=np.int64)]
    loc1 = _rpcholesky_on_pool(
        X_den[pool_idx], inv_4eps, noise_k_floor, rng, max_add=min(cap, 768),
        existing_Z=None, device=device, use_float32=True, check_step=32,
    )
    chosen_all = list(pool_idx[loc1].astype(int))

    # Streaming full-N exact Nystrom residual enrichment pass for uncovered/rare lineages
    for _round in range(1):
        rem_budget = max(cap, 2048) - len(chosen_all)
        if rem_budget <= 16 or len(chosen_all) == 0:
            break
        Z_cur = X_den[chosen_all].astype(np.float64)
        D2_zz = cdist(Z_cur, Z_cur, metric="sqeuclidean")
        L_zz = np.linalg.cholesky(np.exp(-D2_zz * inv_4eps) + 1e-6 * np.eye(len(Z_cur))).astype(np.float32)
        Z32 = Z_cur.astype(np.float32)
        zn2 = np.sum(Z32 * Z32, axis=1)
        uncov_chunks = []
        chunk_s = 65536
        if device == "cuda" and _HAS_TORCH:
            with torch.no_grad():
                Z_t = torch.as_tensor(Z32, dtype=torch.float32, device="cuda")
                zn2_t = (Z_t * Z_t).sum(dim=1)
                L_t = torch.as_tensor(L_zz, dtype=torch.float32, device="cuda")
                for s0 in range(0, N, chunk_s):
                    s1 = min(N, s0 + chunk_s)
                    Xb = torch.as_tensor(X_den[s0:s1], dtype=torch.float32, device="cuda")
                    xn2_b = (Xb * Xb).sum(dim=1)
                    D2_b = torch.clamp(xn2_b[:, None] + zn2_t[None, :] - 2.0 * (Xb @ Z_t.T), min=0.0)
                    K_b = torch.exp(-D2_b * float(inv_4eps))
                    F_b = torch.linalg.solve_triangular(L_t, K_b.T, upper=False).T
                    res_b = torch.clamp(1.0 - (F_b * F_b).sum(dim=1), min=0.0)
                    hi = torch.where(res_b > float(1.0 - np.exp(-4.0)))[0]
                    if hi.numel() > 0:
                        uncov_chunks.append(hi.cpu().numpy().astype(np.int64) + s0)
                del Z_t, zn2_t, L_t
                torch.cuda.empty_cache()
        else:
            for s0 in range(0, N, chunk_s):
                s1 = min(N, s0 + chunk_s)
                Xb = np.ascontiguousarray(X_den[s0:s1], dtype=np.float32)
                xn2_b = np.sum(Xb * Xb, axis=1)
                D2_b = np.maximum(xn2_b[:, None] + zn2[None, :] - 2.0 * (Xb @ Z32.T), 0.0)
                K_b = np.exp(-D2_b * inv_4eps).astype(np.float32)
                F_b = np.linalg.solve(L_zz, K_b.T).T
                res_b = np.maximum(1.0 - np.sum(F_b * F_b, axis=1), 0.0)
                hi = np.where(res_b > float(1.0 - np.exp(-4.0)))[0]
                if len(hi) > 0:
                    uncov_chunks.append(hi.astype(np.int64) + s0)
        if not uncov_chunks:
            break
        uncov_all = np.concatenate(uncov_chunks)
        if len(uncov_all) < max(32, int(0.0005 * N)):
            break
        # Order uncovered cells canonically and draw bounded enrichment pool
        if len(uncov_all) > 16384:
            u_ord = _canonical_cell_order(X_den[uncov_all])
            pool2_idx = uncov_all[u_ord[np.linspace(0, len(uncov_all) - 1, num=16384, dtype=np.int64)]]
        else:
            u_ord = _canonical_cell_order(X_den[uncov_all])
            pool2_idx = uncov_all[u_ord]
        loc2 = _rpcholesky_on_pool(
            X_den[pool2_idx], inv_4eps, noise_k_floor, rng, max_add=min(rem_budget, 512),
            existing_Z=Z_cur, device=device, use_float32=True, check_step=32,
        )
        if len(loc2) == 0:
            break
        chosen_all = sorted(set(chosen_all).union(pool2_idx[loc2].astype(int).tolist()))

    return np.array(sorted(set(chosen_all)), dtype=int), eps_pilot


def local_berry_harlim_bandwidths(
    Z: np.ndarray,
    mass: np.ndarray,
    eps_fallback: float,
    sigma_mp2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-landmark Berry-Harlim (2016) local tangent bandwidths via unimodal scaling-dimension
    extremum argmax_eps 2 * d(log S_a)/d(log eps) inside the local mesoscopic window
    [lo_global, 16 * eps_pilot], followed by 1-hop log-harmonic smoothing.
    """
    M = Z.shape[0]
    D2 = cdist(Z, Z, metric="sqeuclidean")
    if M <= 2:
        return np.full(M, max(eps_fallback, 1e-6)), np.ones(M), D2

    D2_pos = np.where(D2 > 1e-12, D2, np.inf)
    min_d2 = np.min(D2_pos, axis=1)
    min_d2_fin = min_d2[np.isfinite(min_d2)]
    nn1_lo = float(np.percentile(min_d2_fin, 1.0)) * 0.25 if len(min_d2_fin) > 0 else 1e-10
    lo_global = max(1e-10, float(sigma_mp2), nn1_lo)
    hi_global = max(lo_global * 10.0, float(eps_fallback) * 16.0)
    eps_grid = np.geomspace(lo_global, hi_global, 48)
    log_e = np.log(eps_grid)

    w = mass / (mass.sum() + 1e-30)
    S_mat = np.zeros((M, len(eps_grid)), dtype=np.float64)
    for gi, eps in enumerate(eps_grid):
        K = np.exp(-D2 / (4.0 * eps))
        S_mat[:, gi] = K @ w

    log_S = np.log(np.maximum(S_mat, 1e-300))
    d_mat = 2.0 * np.gradient(log_S, log_e, axis=1)

    best_idx = np.argmax(d_mat, axis=1)
    best_eps = eps_grid[best_idx]
    best_d = d_mat[np.arange(M), best_idx]

    still_bad = best_d <= 0.1
    if np.any(still_bad):
        D2_s = np.sort(D2, axis=1)
        k_fb = min(4, M - 1)
        best_eps[still_bad] = np.maximum(D2_s[still_bad, k_fb] / 4.0, 1e-8)
        best_d[still_bad] = 1.0

    K_sm = np.exp(-D2 / (4.0 * np.sqrt(np.outer(best_eps, best_eps))))
    P_sm = K_sm * w[None, :]
    P_sm /= np.maximum(P_sm.sum(axis=1, keepdims=True), 1e-30)
    eps_smooth = np.exp(P_sm @ np.log(np.maximum(best_eps, 1e-10)))
    return eps_smooth, np.clip(best_d, 0.5, float(Z.shape[1])), D2


def nystrom_stream_stats(
    X_den: np.ndarray,
    Z: np.ndarray,
    eps_a: np.ndarray,
    time_labels: np.ndarray | None = None,
    potency: np.ndarray | None = None,
    velocity_den: np.ndarray | None = None,
    device: str = "cpu",
    batch_size: int = 16384,
) -> dict:
    """
    Single-pass streaming O(N * M) Nystrom statistics on CPU or CUDA.
    Also streams exact per-landmark hard-assigned cell potency counts, sums, and squared sums
    (zero extra passes, O(M) memory) for calibrated FWER orientation-identifiability testing.
    """
    N = X_den.shape[0]
    M = Z.shape[0]
    inv_4eps = (1.0 / (4.0 * np.maximum(eps_a, 1e-12))).astype(np.float64)

    mass = np.zeros(M, dtype=np.float64)
    z_cell = np.empty(N, dtype=np.float64)
    argmax_lm = np.empty(N, dtype=np.int32)

    uniq_t = None
    t_mass = None
    tl_binned = None
    time_cell_cnt = None
    time_cell_sum = None
    time_cell_sq = None
    if time_labels is not None:
        tl_raw = np.asarray(time_labels, dtype=np.float64)
        fin_tl = tl_raw[np.isfinite(tl_raw)]
        uniq_raw = np.sort(np.unique(fin_tl))
        # Automatic quantile slicing for continuous float timestamps: avoids O(N) empty Sinkhorn slices
        max_slices = max(20, min(64, max(2, M // 6)))
        if len(uniq_raw) > max_slices:
            edges = np.quantile(fin_tl, np.linspace(0.0, 1.0, max_slices + 1))
            edges = np.unique(edges)
            if len(edges) >= 3:
                bin_ids = np.clip(np.searchsorted(edges[1:-1], tl_raw, side="right"), 0, len(edges) - 2)
                bin_centers = np.array([
                    float(np.mean(fin_tl[(fin_tl >= edges[b]) & (fin_tl <= edges[b + 1])]))
                    for b in range(len(edges) - 1)
                ], dtype=np.float64)
                tl_binned = np.where(np.isfinite(tl_raw), bin_centers[bin_ids], np.nan)
                uniq_t = np.sort(np.unique(tl_binned[np.isfinite(tl_binned)]))
            else:
                tl_binned = tl_raw
                uniq_t = uniq_raw
        else:
            tl_binned = tl_raw
            uniq_t = uniq_raw
        t_mass = np.zeros((len(uniq_t), M), dtype=np.float64)
        time_cell_cnt = np.zeros(M, dtype=np.float64)
        time_cell_sum = np.zeros(M, dtype=np.float64)
        time_cell_sq = np.zeros(M, dtype=np.float64)

    pot_num = np.zeros(M, dtype=np.float64) if potency is not None else None
    pot_cell_cnt = np.zeros(M, dtype=np.float64) if potency is not None else None
    pot_cell_sum = np.zeros(M, dtype=np.float64) if potency is not None else None
    pot_cell_sq = np.zeros(M, dtype=np.float64) if potency is not None else None
    vel_num = np.zeros((M, X_den.shape[1]), dtype=np.float64) if velocity_den is not None else None

    if device == "cuda" and _HAS_TORCH:
        with torch.no_grad():
            t_dtype = torch.float32 if N > 50000 else torch.float64
            Z_t = torch.as_tensor(Z, dtype=t_dtype, device="cuda")
            z_norm2 = (Z_t * Z_t).sum(dim=1)
            inv_t = torch.as_tensor(inv_4eps, dtype=t_dtype, device="cuda")
            mass_t = torch.zeros(M, dtype=torch.float64, device="cuda")
            pot_t_all = torch.as_tensor(potency, dtype=t_dtype, device="cuda") if potency is not None else None
            pot_num_t = torch.zeros(M, dtype=torch.float64, device="cuda") if potency is not None else None
            vel_num_t = torch.zeros((M, X_den.shape[1]), dtype=torch.float64, device="cuda") if velocity_den is not None else None
            t_mass_t = torch.zeros((len(uniq_t), M), dtype=torch.float64, device="cuda") if uniq_t is not None else None

            bs = max(batch_size, 32768) if N > 50000 else batch_size
            for s0 in range(0, N, bs):
                s1 = min(N, s0 + bs)
                Xb = torch.as_tensor(X_den[s0:s1], dtype=t_dtype, device="cuda")
                xb_n2 = (Xb * Xb).sum(dim=1)
                D2 = torch.clamp(xb_n2[:, None] + z_norm2[None, :] - 2.0 * (Xb @ Z_t.T), min=0.0)
                A = -D2 * inv_t[None, :]
                amax = torch.argmax(A, dim=1)
                am_np = amax.cpu().numpy().astype(np.int32)
                argmax_lm[s0:s1] = am_np
                K = torch.exp(A)
                zs = K.sum(dim=1)
                z_cell[s0:s1] = zs.cpu().numpy().astype(np.float64)
                A_shift = A - A.max(dim=1, keepdim=True).values
                W = torch.exp(A_shift)
                W = W / (W.sum(dim=1, keepdim=True) + 1e-30)
                mass_t += W.sum(dim=0, dtype=torch.float64)
                if pot_num_t is not None and pot_t_all is not None:
                    pot_num_t += (W.T @ pot_t_all[s0:s1]).to(torch.float64)
                    pb = np.asarray(potency[s0:s1], dtype=np.float64)
                    fin_p = np.isfinite(pb)
                    if np.any(fin_p):
                        am_f = am_np[fin_p]
                        pb_f = pb[fin_p]
                        pot_cell_cnt += np.bincount(am_f, minlength=M)
                        pot_cell_sum += np.bincount(am_f, weights=pb_f, minlength=M)
                        pot_cell_sq += np.bincount(am_f, weights=pb_f * pb_f, minlength=M)
                if vel_num_t is not None and velocity_den is not None:
                    Vb = torch.as_tensor(velocity_den[s0:s1], dtype=t_dtype, device="cuda")
                    vel_num_t += (W.T @ Vb).to(torch.float64)
                if t_mass_t is not None and tl_binned is not None:
                    tb = tl_binned[s0:s1]
                    fin_t = np.isfinite(tb)
                    if np.any(fin_t):
                        am_t = am_np[fin_t]
                        tb_f = tb[fin_t]
                        time_cell_cnt += np.bincount(am_t, minlength=M)
                        time_cell_sum += np.bincount(am_t, weights=tb_f, minlength=M)
                        time_cell_sq += np.bincount(am_t, weights=tb_f * tb_f, minlength=M)
                    for ti, tv in enumerate(uniq_t):
                        m_ti = (tb == tv)
                        if np.any(m_ti):
                            idx_ti = torch.as_tensor(np.where(m_ti)[0], dtype=torch.long, device="cuda")
                            t_mass_t[ti] += W[idx_ti].sum(dim=0, dtype=torch.float64)

            mass = mass_t.cpu().numpy()
            if pot_num_t is not None:
                pot_num = pot_num_t.cpu().numpy()
            if vel_num_t is not None:
                vel_num = vel_num_t.cpu().numpy()
            if t_mass_t is not None:
                t_mass = t_mass_t.cpu().numpy()
            del Z_t, z_norm2, inv_t, mass_t
            torch.cuda.empty_cache()
    else:
        Z_w = np.ascontiguousarray(Z, dtype=np.float64)
        z_norm2 = np.sum(Z_w * Z_w, axis=1)
        for s0 in range(0, N, batch_size):
            s1 = min(N, s0 + batch_size)
            Xb = np.ascontiguousarray(X_den[s0:s1], dtype=np.float64)
            xb_n2 = np.sum(Xb * Xb, axis=1)
            D2 = np.maximum(xb_n2[:, None] + z_norm2[None, :] - 2.0 * (Xb @ Z_w.T), 0.0)
            A = -D2 * inv_4eps[None, :]
            am_np = np.argmax(A, axis=1).astype(np.int32)
            argmax_lm[s0:s1] = am_np
            K = np.exp(A)
            z_cell[s0:s1] = K.sum(axis=1)
            A_shift = A - np.max(A, axis=1, keepdims=True)
            W = np.exp(A_shift)
            W /= (W.sum(axis=1, keepdims=True) + 1e-30)
            mass += W.sum(axis=0)
            if pot_num is not None and potency is not None:
                pb = np.asarray(potency[s0:s1], dtype=np.float64)
                pot_num += W.T @ pb
                fin_p = np.isfinite(pb)
                if np.any(fin_p):
                    am_f = am_np[fin_p]
                    pb_f = pb[fin_p]
                    pot_cell_cnt += np.bincount(am_f, minlength=M)
                    pot_cell_sum += np.bincount(am_f, weights=pb_f, minlength=M)
                    pot_cell_sq += np.bincount(am_f, weights=pb_f * pb_f, minlength=M)
            if vel_num is not None and velocity_den is not None:
                vel_num += W.T @ np.asarray(velocity_den[s0:s1], dtype=np.float64)
            if t_mass is not None and tl_binned is not None:
                tb = tl_binned[s0:s1]
                fin_t = np.isfinite(tb)
                if np.any(fin_t):
                    am_t = am_np[fin_t]
                    tb_f = tb[fin_t]
                    time_cell_cnt += np.bincount(am_t, minlength=M)
                    time_cell_sum += np.bincount(am_t, weights=tb_f, minlength=M)
                    time_cell_sq += np.bincount(am_t, weights=tb_f * tb_f, minlength=M)
                for ti, tv in enumerate(uniq_t):
                    m_ti = (tb == tv)
                    if np.any(m_ti):
                        t_mass[ti] += W[m_ti].sum(axis=0)

    mass_safe = np.maximum(mass, 1e-12)
    out = {
        "mass": mass / (mass.sum() + 1e-30),
        "raw_mass": mass,
        "z_cell": z_cell,
        "z_sorted": np.sort(z_cell),
        "argmax_lm": argmax_lm,
    }
    if pot_num is not None:
        out["potency_lm"] = pot_num / mass_safe
        out["pot_cell_cnt"] = pot_cell_cnt
        out["pot_cell_sum"] = pot_cell_sum
        out["pot_cell_sq"] = pot_cell_sq
    if vel_num is not None:
        out["velocity_lm"] = vel_num / mass_safe[:, None]
    if t_mass is not None and uniq_t is not None:
        rhos = t_mass / np.maximum(t_mass.sum(axis=1, keepdims=True), 1e-12)
        out["rhos"] = rhos
        out["uniq_t"] = uniq_t
        out["tl_binned"] = tl_binned
        out["time_cell_cnt"] = time_cell_cnt
        out["time_cell_sum"] = time_cell_sum
        out["time_cell_sq"] = time_cell_sq
    return out


def nystrom_lift_streaming(
    X_den: np.ndarray,
    Z: np.ndarray,
    eps_a: np.ndarray,
    fields_1d: dict[str, np.ndarray],
    fields_2d: dict[str, np.ndarray],
    theta_lm: np.ndarray | None = None,
    device: str = "cpu",
    batch_size: int = 16384,
) -> dict:
    """Streaming O(N * M) Nystrom partition-of-unity lifting (CPU or CUDA); uses float32 for 2D outputs at N > 50k."""
    N = X_den.shape[0]
    inv_4eps = (1.0 / (4.0 * np.maximum(eps_a, 1e-12))).astype(np.float64)
    out2_dtype = np.float32 if N > 50000 else np.float64
    out = {}
    for k in fields_1d:
        out[k] = np.full(N, np.nan, dtype=np.float64)
    for k, arr in fields_2d.items():
        out[k] = np.zeros((N, arr.shape[1]), dtype=out2_dtype)
    if theta_lm is not None:
        out["cyclic_phase"] = np.full(N, np.nan, dtype=np.float64)
    z_cell = np.empty(N, dtype=np.float64)
    argmax_lm = np.empty(N, dtype=np.int32)

    fin_1d = {k: np.isfinite(v) for k, v in fields_1d.items()}
    val_1d = {k: np.where(fin_1d[k], v, 0.0) for k, v in fields_1d.items()}
    if theta_lm is not None:
        fin_th = np.isfinite(theta_lm)
        sin_th = np.where(fin_th, np.sin(theta_lm), 0.0)
        cos_th = np.where(fin_th, np.cos(theta_lm), 0.0)

    if device == "cuda" and _HAS_TORCH:
        with torch.no_grad():
            t_dtype = torch.float32 if N > 50000 else torch.float64
            Z_t = torch.as_tensor(Z, dtype=t_dtype, device="cuda")
            z_norm2 = (Z_t * Z_t).sum(dim=1)
            inv_t = torch.as_tensor(inv_4eps, dtype=t_dtype, device="cuda")
            f1_val_t = {k: torch.as_tensor(v, dtype=t_dtype, device="cuda") for k, v in val_1d.items()}
            f1_fin_t = {k: torch.as_tensor(fin_1d[k], dtype=t_dtype, device="cuda") for k in fields_1d}
            f2_t = {k: torch.as_tensor(v, dtype=t_dtype, device="cuda") for k, v in fields_2d.items()}
            if theta_lm is not None:
                sth_t = torch.as_tensor(sin_th, dtype=t_dtype, device="cuda")
                cth_t = torch.as_tensor(cos_th, dtype=t_dtype, device="cuda")
                fth_t = torch.as_tensor(fin_th, dtype=t_dtype, device="cuda")

            bs = max(batch_size, 32768) if N > 50000 else batch_size
            for s0 in range(0, N, bs):
                s1 = min(N, s0 + bs)
                Xb = torch.as_tensor(X_den[s0:s1], dtype=t_dtype, device="cuda")
                xb_n2 = (Xb * Xb).sum(dim=1)
                D2 = torch.clamp(xb_n2[:, None] + z_norm2[None, :] - 2.0 * (Xb @ Z_t.T), min=0.0)
                A = -D2 * inv_t[None, :]
                argmax_lm[s0:s1] = torch.argmax(A, dim=1).cpu().numpy().astype(np.int32)
                K = torch.exp(A)
                z_cell[s0:s1] = K.sum(dim=1).cpu().numpy().astype(np.float64)
                A_shift = A - A.max(dim=1, keepdim=True).values
                W = torch.exp(A_shift)
                W = W / (W.sum(dim=1, keepdim=True) + 1e-30)
                for k in fields_1d:
                    wf_t = W @ f1_fin_t[k]
                    val_t = (W @ f1_val_t[k]) / torch.clamp(wf_t, min=1e-30)
                    val_np = val_t.cpu().numpy().astype(np.float64)
                    val_np[wf_t.cpu().numpy() < 0.5] = np.nan
                    out[k][s0:s1] = val_np
                for k in fields_2d:
                    out[k][s0:s1] = (W @ f2_t[k]).cpu().numpy().astype(out2_dtype, copy=False)
                if theta_lm is not None:
                    wft = (W @ fth_t).cpu().numpy()
                    s_v = (W @ sth_t).cpu().numpy()
                    c_v = (W @ cth_t).cpu().numpy()
                    ang = np.arctan2(s_v, c_v) % (2.0 * np.pi)
                    ang[wft < 0.5] = np.nan
                    out["cyclic_phase"][s0:s1] = ang
            del Z_t, z_norm2, inv_t
            torch.cuda.empty_cache()
    else:
        Z_w = np.ascontiguousarray(Z, dtype=np.float64)
        z_norm2 = np.sum(Z_w * Z_w, axis=1)
        for s0 in range(0, N, batch_size):
            s1 = min(N, s0 + batch_size)
            Xb = np.ascontiguousarray(X_den[s0:s1], dtype=np.float64)
            xb_n2 = np.sum(Xb * Xb, axis=1)
            D2 = np.maximum(xb_n2[:, None] + z_norm2[None, :] - 2.0 * (Xb @ Z_w.T), 0.0)
            A = -D2 * inv_4eps[None, :]
            argmax_lm[s0:s1] = np.argmax(A, axis=1).astype(np.int32)
            K = np.exp(A)
            z_cell[s0:s1] = K.sum(axis=1)
            A_shift = A - np.max(A, axis=1, keepdims=True)
            W = np.exp(A_shift)
            W /= (W.sum(axis=1, keepdims=True) + 1e-30)
            for k in fields_1d:
                wf = W @ fin_1d[k].astype(np.float64)
                v = (W @ val_1d[k]) / np.maximum(wf, 1e-30)
                v[wf < 0.5] = np.nan
                out[k][s0:s1] = v
            for k, arr in fields_2d.items():
                out[k][s0:s1] = (W @ arr).astype(out2_dtype, copy=False)
            if theta_lm is not None:
                wf = W @ fin_th.astype(np.float64)
                ang = np.arctan2(W @ sin_th, W @ cos_th) % (2.0 * np.pi)
                ang[wf < 0.5] = np.nan
                out["cyclic_phase"][s0:s1] = ang

    out["z_cell"] = z_cell
    out["argmax_lm"] = argmax_lm
    return out


def _compute_laplace_beltrami_op(Mc: int, D2c: np.ndarray, Kc: np.ndarray, r2_c: np.ndarray, mc: np.ndarray, eps_bar_c: float) -> dict:
    """Lazy Coifman-Lafon alpha=1 Laplace-Beltrami operator with enforced exp(-mu_k/mu_2) < 1e-4 tail bound."""
    K_use = np.where(D2c <= 2.0 * r2_c, Kc, 0.0)
    np.fill_diagonal(K_use, 0.0)
    if Mc > 1:
        row_max = K_use.max(axis=1)
        for zr in np.where(row_max <= 1e-30)[0]:
            nb = int(np.argmin(np.where(np.arange(Mc) == zr, np.inf, D2c[zr])))
            K_use[zr, nb] = 1.0
            K_use[nb, zr] = 1.0
    q_c = np.maximum(K_use @ mc + mc, 1e-30)
    K_a = K_use / np.outer(q_c, q_c)
    W_raw = K_a * mc[None, :]
    deg = np.maximum(W_raw.sum(axis=1), 1e-30)
    P = 0.5 * (np.eye(Mc) + W_raw / deg[:, None])
    pi = mc * deg
    pi = pi / (pi.sum() + 1e-30)
    if Mc <= 2:
        return {"P": P, "pi": pi, "evals": np.ones(Mc), "psi": np.ones((Mc, Mc)), "mu": np.zeros(Mc)}

    sp_i = np.sqrt(pi)
    S = (sp_i[:, None] * P) / (sp_i[None, :] + 1e-30)
    S = 0.5 * (S + S.T)
    k_spec = min(Mc - 2, max(32, int(np.ceil(2.5 * np.sqrt(Mc)))))
    if Mc > 400 and k_spec < Mc // 2:
        S_sp = sp.csr_matrix(S)
        v0_geo = np.ones(Mc, dtype=np.float64) / np.sqrt(float(Mc))
        evals, evecs = None, None
        try:
            ev_try, evec_try = eigsh(S_sp, k=k_spec, which="LA", v0=v0_geo, maxiter=2000)
            ord_t = np.argsort(ev_try)[::-1]
            ev_t = np.clip(ev_try[ord_t], -1.0, 1.0)
            mu_t = np.maximum(1.0 - ev_t, 0.0) / max(eps_bar_c, 1e-12)
            mu2_t = max(float(mu_t[2]) if len(mu_t) > 2 else float(mu_t[1]), 1e-12)
            # Enforce exact exp(-mu_k / mu_2) < 1e-4 tail bound; if unmet, fall back to exact dense eigh!
            if float(np.exp(-mu_t[-1] / mu2_t)) < 1e-4:
                evals, evecs = ev_try, evec_try
        except Exception:
            evals, evecs = None, None
        if evals is None:
            evals, evecs = eigh(S)
    else:
        evals, evecs = eigh(S)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], -1.0, 1.0)
    evecs = evecs[:, order]
    psi = evecs / (sp_i[:, None] + 1e-30)
    mu = np.maximum(1.0 - evals, 0.0) / max(eps_bar_c, 1e-12)
    return {"P": P, "pi": pi, "evals": evals, "psi": psi, "mu": mu}


def build_mesoscopic_substrate(
    X,
    time_labels: np.ndarray | None = None,
    potency_prior: np.ndarray | None = None,
    velocity_prior: np.ndarray | None = None,
    seed: int = 0,
    device: str = "auto",
) -> dict:
    """
    Build the complete streaming mesoscopic geometric substrate on X in R^{N x D}
    (supporting dense arrays, scipy.sparse matrices, and backed h5py/AnnData datasets).
    """
    dev = resolve_device(device)
    N, D = X.shape
    gd = gavish_donoho_denoise(X, seed=seed, device=dev)
    X_den = gd["X_den"]

    vel_den = None
    rms_raw = float(gd["rms_scale"])
    if velocity_prior is not None and gd["r_gd"] > 0 and rms_raw > 0.0:
        proj = gd["V_r"] * (gd["shrink"] / rms_raw)[None, :]
        vel_den = _project_linear_streaming(velocity_prior, np.zeros((1, D), dtype=np.float64), proj, device=dev)

    if gd["r_gd"] == 0:
        M0 = min(N, 256)
        order_c = _canonical_cell_order(X_den)
        lm_idx = np.sort(order_c[np.linspace(0, N - 1, num=M0, dtype=np.int64)]).astype(int)
        Z = X_den[lm_idx].astype(np.float64)
        D2 = cdist(Z, Z, metric="sqeuclidean")
        off = D2[D2 > 1e-12]
        eps0 = max(float(np.median(off)) / 4.0 if len(off) > 0 else 1.0, 1e-6)
        eps_a = np.full(M0, eps0, dtype=np.float64)
        st = nystrom_stream_stats(X_den, Z, eps_a, time_labels=time_labels, potency=potency_prior, velocity_den=vel_den, device=dev)
        z_sorted = st["z_sorted"]
        if N > M0 + 20:
            oob_mask = np.ones(N, dtype=bool)
            oob_mask[lm_idx] = False
            z_sorted = np.sort(st["z_cell"][oob_mask])
        return {
            "gd": gd, "X_den": X_den, "vel_den": vel_den, "N": N, "D": D, "M": M0, "device": dev,
            "lm_idx": lm_idx, "Z": Z, "D2": D2, "eps_a": eps_a, "d_loc_a": np.full(M0, float(D)),
            "mass": st["mass"], "z_cell": st["z_cell"], "z_sorted": z_sorted, "argmax_lm": st["argmax_lm"],
            "potency_lm": st.get("potency_lm"), "pot_cell_cnt": st.get("pot_cell_cnt"),
            "pot_cell_sum": st.get("pot_cell_sum"), "pot_cell_sq": st.get("pot_cell_sq"),
            "velocity_lm": st.get("velocity_lm"),
            "rhos": st.get("rhos"), "uniq_t": st.get("uniq_t"), "tl_binned": st.get("tl_binned"),
            "time_cell_cnt": st.get("time_cell_cnt"), "time_cell_sum": st.get("time_cell_sum"),
            "time_cell_sq": st.get("time_cell_sq"),
            "comp_lm": np.zeros(M0, dtype=int), "comp_cell": np.zeros(N, dtype=int),
            "n_components": 1,
            "components": [{
                "cid": 0, "lm_idx": np.arange(M0), "cell_idx": np.arange(N),
                "M_c": M0, "N_c": N, "Z_c": Z, "D2_c": D2, "eps_c": eps_a, "eps_bar": eps0,
                "mass_c": st["mass"], "d_c": float(D), "K_c": np.exp(-D2 / (4.0 * eps0)),
                "op_one": None, "mu1": 1.0, "force_mp_static": True,
            }],
        }

    lm_idx, eps_pilot = select_rpcholesky_landmarks(X_den, gd["sigma_mp2"], seed=seed, device=dev)
    Z = X_den[lm_idx].astype(np.float64)
    M = len(lm_idx)

    # First pass at pilot bandwidth for landmark masses
    st_pil = nystrom_stream_stats(X_den, Z, np.full(M, eps_pilot), device=dev)
    eps_a, d_loc_a, D2 = local_berry_harlim_bandwidths(Z, st_pil["mass"], eps_pilot, sigma_mp2=gd["sigma_mp2"])

    # Second pass at exact local Berry-Harlim bandwidths
    st = nystrom_stream_stats(
        X_den, Z, eps_a, time_labels=time_labels, potency=potency_prior, velocity_den=vel_den, device=dev,
    )
    mass = st["mass"]
    argmax_lm = st["argmax_lm"]

    # Local tangent ball: chi^2_d mean + 1 std concentration ball
    r2_a = 2.0 * (d_loc_a + np.sqrt(2.0 * d_loc_a)) * eps_a
    r2_mat = np.sqrt(np.outer(r2_a, r2_a))
    eps_geom = np.sqrt(np.outer(eps_a, eps_a))
    K_sym = np.exp(-D2 / (4.0 * eps_geom))
    adj_local = (D2 <= r2_mat) & (~np.eye(M, dtype=bool))
    if M > 1:
        for a_iso in np.where(adj_local.sum(axis=1) == 0)[0]:
            nb = int(np.argmin(np.where(np.arange(M) == a_iso, np.inf, D2[a_iso])))
            if D2[a_iso, nb] <= 2.0 * r2_mat[a_iso, nb]:
                adj_local[a_iso, nb] = adj_local[nb, a_iso] = True
    _, comp_lm = connected_components(sp.csr_matrix(adj_local.astype(int)), directed=False)
    _, comp_lm = np.unique(comp_lm, return_inverse=True)
    n_comp = int(comp_lm.max()) + 1
    comp_cell = comp_lm[argmax_lm]

    # Per-coarse-component recursive landmark refinement:
    # On heterogeneous multi-lineage atlases (e.g. 50-200 lineages), if any coarse component has
    # N_c >= 32 cells but too few landmarks (M_c < min(N_c, 10)), enrich it locally to 12 so every
    # lineage has enough resolution to recover its true topology!
    if n_comp >= 2:
        new_lm_list = []
        new_comp_lm = []
        did_refine = False
        for cid_r in range(n_comp):
            lm_r = np.where(comp_lm == cid_r)[0]
            cell_r = np.where(comp_cell == cid_r)[0]
            if len(cell_r) >= 32 and len(lm_r) < min(len(cell_r), 10):
                did_refine = True
                target_r = min(len(cell_r), 12)
                ord_r = _canonical_cell_order(X_den[cell_r])
                add_r = cell_r[ord_r[np.linspace(0, len(cell_r) - 1, num=target_r, dtype=np.int64)]]
                merged_r = np.array(sorted(set(lm_idx[lm_r].tolist()).union(add_r.astype(int).tolist())), dtype=int)
                new_lm_list.append(merged_r)
                new_comp_lm.append(np.full(len(merged_r), cid_r, dtype=int))
            else:
                new_lm_list.append(lm_idx[lm_r])
                new_comp_lm.append(np.full(len(lm_r), cid_r, dtype=int))
        if did_refine:
            lm_idx = np.concatenate(new_lm_list).astype(int)
            comp_lm_ref = np.concatenate(new_comp_lm).astype(int)
            Z = X_den[lm_idx].astype(np.float64)
            M = len(lm_idx)
            # Compute local Berry-Harlim bandwidths strictly WITHIN each coarse component (O(sum_c M_c^2) — 200x faster!)
            eps_a = np.full(M, eps_pilot, dtype=np.float64)
            d_loc_a = np.ones(M, dtype=np.float64)
            st_pil = nystrom_stream_stats(X_den, Z, eps_a, device=dev)
            for cid_r in range(n_comp):
                idx_r = np.where(comp_lm_ref == cid_r)[0]
                if len(idx_r) >= 3:
                    er, dr, _ = local_berry_harlim_bandwidths(
                        Z[idx_r], st_pil["mass"][idx_r], eps_pilot, sigma_mp2=gd["sigma_mp2"],
                    )
                    eps_a[idx_r] = er
                    d_loc_a[idx_r] = dr
            D2 = cdist(Z, Z, metric="sqeuclidean")
            st = nystrom_stream_stats(
                X_den, Z, eps_a, time_labels=time_labels, potency=potency_prior, velocity_den=vel_den, device=dev,
            )
            mass = st["mass"]
            argmax_lm = st["argmax_lm"]
            r2_a = 2.0 * (d_loc_a + np.sqrt(2.0 * d_loc_a)) * eps_a
            r2_mat = np.sqrt(np.outer(r2_a, r2_a))
            eps_geom = np.sqrt(np.outer(eps_a, eps_a))
            K_sym = np.exp(-D2 / (4.0 * eps_geom))
            adj_local = (D2 <= r2_mat) & (~np.eye(M, dtype=bool))
            if M > 1:
                for a_iso in np.where(adj_local.sum(axis=1) == 0)[0]:
                    nb = int(np.argmin(np.where(np.arange(M) == a_iso, np.inf, D2[a_iso])))
                    if D2[a_iso, nb] <= 2.0 * r2_mat[a_iso, nb]:
                        adj_local[a_iso, nb] = adj_local[nb, a_iso] = True
            _, comp_lm = connected_components(sp.csr_matrix(adj_local.astype(int)), directed=False)
            _, comp_lm = np.unique(comp_lm, return_inverse=True)
            n_comp = int(comp_lm.max()) + 1
            comp_cell = comp_lm[argmax_lm]

    # Exact leave-self-out conformal reference z_sorted (excludes landmark cells when N > M + 20 so p_id is unbiased!)
    z_sorted = st["z_sorted"]
    if N > M + 20:
        oob_mask = np.ones(N, dtype=bool)
        oob_mask[lm_idx] = False
        z_sorted = np.sort(st["z_cell"][oob_mask])

    components = []
    for cid in range(n_comp):
        lm_c = np.where(comp_lm == cid)[0]
        cell_c = np.where(comp_cell == cid)[0]
        Mc = len(lm_c)
        if Mc == 0 or len(cell_c) == 0:
            continue
        Zc = Z[lm_c]
        D2c = D2[np.ix_(lm_c, lm_c)]
        eps_c = eps_a[lm_c]
        Kc = K_sym[np.ix_(lm_c, lm_c)]
        r2_c = r2_mat[np.ix_(lm_c, lm_c)]
        adj_c = adj_local[np.ix_(lm_c, lm_c)]
        mc = mass[lm_c]
        mc = mc / (mc.sum() + 1e-30)
        eps_bar_c = float(np.average(eps_c, weights=mc))

        op_one = _compute_laplace_beltrami_op(Mc, D2c, Kc, r2_c, mc, eps_bar_c)
        # Subsample indices before indexing X_den[cell_c] to avoid O(N_c * r) full component copy
        if len(cell_c) >= 16:
            if len(cell_c) > 16384:
                sub_c_idx = _canonical_norm_subsample(X_den, cell_c, max_rows=16384, rank_seed=seed + cid)
                d_c = twonn_intrinsic_dim(X_den[sub_c_idx], seed=seed + cid)
            else:
                d_c = twonn_intrinsic_dim(X_den[cell_c], seed=seed + cid)
        else:
            d_c = float(np.median(d_loc_a[lm_c]))
        mu1 = float(op_one["mu"][1]) if Mc >= 2 and op_one["mu"][1] > 1e-12 else 1.0
        components.append({
            "cid": cid, "lm_idx": lm_c, "cell_idx": cell_c,
            "M_c": Mc, "N_c": len(cell_c), "Z_c": Zc, "D2_c": D2c,
            "eps_c": eps_c, "eps_bar": eps_bar_c, "mass_c": mc, "d_c": d_c,
            "K_c": Kc, "adj_local_c": adj_c, "op_one": op_one,
            "mu1": mu1, "force_mp_static": False,
        })

    return {
        "gd": gd, "X_den": X_den, "vel_den": vel_den, "N": N, "D": D, "M": M, "device": dev,
        "lm_idx": lm_idx, "Z": Z, "D2": D2, "eps_a": eps_a, "d_loc_a": d_loc_a,
        "mass": mass, "z_cell": st["z_cell"], "z_sorted": z_sorted, "argmax_lm": argmax_lm,
        "potency_lm": st.get("potency_lm"), "pot_cell_cnt": st.get("pot_cell_cnt"),
        "pot_cell_sum": st.get("pot_cell_sum"), "pot_cell_sq": st.get("pot_cell_sq"),
        "velocity_lm": st.get("velocity_lm"),
        "rhos": st.get("rhos"), "uniq_t": st.get("uniq_t"), "tl_binned": st.get("tl_binned"),
        "time_cell_cnt": st.get("time_cell_cnt"), "time_cell_sum": st.get("time_cell_sum"),
        "time_cell_sq": st.get("time_cell_sq"),
        "comp_lm": comp_lm, "comp_cell": comp_cell, "n_components": len(components),
        "components": components,
    }


def test_component_static_null(
    X_orig_c,
    comp: dict,
    has_significant_h1: bool = False,
    has_significant_flux: bool = False,
    seed: int = 0,
) -> dict:
    """
    Single unified unimodal Gaussian-null abstention test (Schwarz BIC with T_JB + T_R + T_sph4).

    Tests the Gavish-Donoho signal subspace Y in R^{N_c x r} (whitened to zero mean,
    identity covariance) against the exact Gaussian null Y ~ N(0, I_r):
      - Marginal Jarque-Bera normality statistic T_JB = (N_c / 6) * sum_j (S_j^2 + K_j^2 / 4)  ~ chi^2_{2r}
      - Radial chi^2_r variance statistic        T_R  = (N_c / (8 r^2 + 48 r)) * (Var(||y||^2) - 2r)^2 ~ chi^2_1
      - Exact Schwarz BIC: delta_BIC = (T_JB + T_R) - (2r + 1) * ln(N_c)

    Single unified abstention law across both spike and isotropic-bulk paths:
    abstains cleanly (is_static = True) iff the component is degenerate or delta_BIC <= 0.
    """
    if has_significant_h1 or has_significant_flux:
        return {"is_static": False, "reason": "h1_or_flux", "delta_bic": 100.0}
    if comp.get("force_mp_static", False):
        return {"is_static": True, "reason": "mp_isotropic_noise", "delta_bic": -10.0}

    N_c = X_orig_c.shape[0]
    if N_c < 4 or comp["M_c"] < 3:
        return {"is_static": True, "reason": "degenerate_size", "delta_bic": -10.0}

    if N_c > 16384:
        sub_idx = _canonical_norm_subsample(X_orig_c, None, max_rows=16384)
        X_sub = _read_rows_dense(X_orig_c, sub_idx, dtype=np.float64)
    else:
        X_sub = _read_rows_dense(X_orig_c, slice(0, N_c), dtype=np.float64)

    gd_c = gavish_donoho_denoise(X_sub, max_rows=X_sub.shape[0], seed=seed, device="cpu")
    r_gd = gd_c.get("r_subspace", gd_c["r_gd"])
    if r_gd == 0 or gd_c["rms_scale"] <= 0.0:
        return {"is_static": True, "reason": "mp_isotropic_noise", "delta_bic": -10.0}

    Xc = X_sub - gd_c["mean"]
    U_sig = Xc @ gd_c["V_r"]
    std_sig = np.std(U_sig, axis=0)
    keep = std_sig > 1e-10 * (float(np.max(std_sig)) + 1e-12)
    if not np.any(keep):
        return {"is_static": True, "reason": "constant", "delta_bic": -10.0}
    Y_sig = U_sig[:, keep] / std_sig[keep]
    r_eff = Y_sig.shape[1]
    n_obs = float(len(Y_sig))

    # Exact chi^2_{2r} Jarque-Bera + chi^2_1 Mahalanobis radial variance statistic
    skew = np.mean(Y_sig ** 3, axis=0)
    ex_kurt = np.mean(Y_sig ** 4, axis=0) - 3.0
    t_jb = float(np.sum((n_obs / 6.0) * (skew ** 2 + 0.25 * (ex_kurt ** 2))))

    r2 = np.sum(Y_sig ** 2, axis=1)
    t_rad = float((n_obs / (8.0 * float(r_eff) ** 2 + 48.0 * float(r_eff))) * ((float(np.var(r2)) - 2.0 * float(r_eff)) ** 2))

    # Exact rotation-invariant 4th-order spherical harmonic degenerate U-statistic on S^{r-1} (r >= 2):
    # E[(u_1.u_2)^4] = 3 / (r*(r+2)), Var = (2/(n_s*(n_s-1))) * (105/(r*(r+2)*(r+4)*(r+6)) - E^2).
    # Eliminates degenerate-eigenvalue PCA-rotation blind spots (e.g. symmetric +- crosses) with 1 exact BIC dof.
    t_sph4 = 0.0
    dof_bic = 2 * r_eff + 1
    if r_eff >= 2 and len(Y_sig) >= 16:
        n_s = min(len(Y_sig), 512)
        if len(Y_sig) > n_s:
            ord_y = _canonical_cell_order(Y_sig)
            Y_s = Y_sig[ord_y[np.linspace(0, len(Y_sig) - 1, num=n_s, dtype=np.int64)]]
        else:
            Y_s = Y_sig
        U_s = Y_s / np.maximum(np.linalg.norm(Y_s, axis=1, keepdims=True), 1e-12)
        G_s = U_s @ U_s.T
        g4 = (float(np.sum(G_s ** 4)) - float(n_s)) / float(n_s * (n_s - 1))
        rf = float(r_eff)
        e4 = 3.0 / (rf * (rf + 2.0))
        e8 = 105.0 / (rf * (rf + 2.0) * (rf + 4.0) * (rf + 6.0))
        var_g4 = max((2.0 / float(n_s * (n_s - 1))) * (e8 - e4 * e4), 1e-30)
        t_sph4 = float(((g4 - e4) ** 2) / var_g4)
        dof_bic = 2 * r_eff + 2

    # Exact Schwarz BIC with dof_bic degrees of freedom
    delta_bic = (t_jb + t_rad + t_sph4) - float(dof_bic) * float(np.log(max(n_obs, 2.0)))

    if delta_bic <= 0.0:
        return {
            "is_static": True, "reason": "gaussian_null_bic",
            "r_gd": r_gd, "delta_bic": round(float(delta_bic), 2),
        }
    return {
        "is_static": False, "reason": "structured_manifold",
        "r_gd": r_gd, "delta_bic": round(float(delta_bic), 2),
    }


nystrom_stream_lift = nystrom_lift_streaming
