"""
Drop-in AnnData integration and distortion-free 2D embedding velocity projection for Rheon.
"""
from __future__ import annotations

import hashlib
import json
from typing import Optional
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.special import xlogy

from .drivers import _DeclaredTotalCounts, _RecoveredCountsView, resolve_counts_matrix
from .field import Velocity
from .model import Rheon, _is_lazy_matrix
from .orientation import circular_step_stats, circular_tangent, tangent

_OBS_TOTAL_COUNT_KEYS = ("total_counts", "n_counts", "nCount_RNA", "n_umi", "n_umis", "total_umis")




def _fate_entropy_from_probs(fp: np.ndarray, is_static: np.ndarray) -> np.ndarray:
    """Unnormalized natural-log Shannon fate entropy matching Absorption.entropy (NaN on static / 0-fate cells)."""
    n_q = int(len(fp))
    if fp.shape[1] == 0:
        return np.full(n_q, np.nan, dtype=np.float64)
    fe = -xlogy(fp, fp).sum(axis=1)
    return np.where(is_static | (fp.sum(axis=1) <= 0.0), np.nan, fe)


def _obs_to_float64(col) -> np.ndarray:
    """Convert an AnnData.obs Series (including nullable/object columns with pd.NA) to float64."""
    return np.asarray(col.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)


def _is_numeric_obs_column(col) -> bool:
    """Return True for numeric obs columns (including nullable and numeric Categorical), excluding booleans."""
    import pandas as pd

    dtype = col.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        dtype = dtype.categories.dtype
    return bool(pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype))


def _to_hdf5_safe_uns(obj):
    """Convert nested metadata (e.g., list[dict] component summaries) to HDF5-native AnnData uns values."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj
    if isinstance(obj, dict):
        return {str(k): _to_hdf5_safe_uns(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if any(isinstance(v, (dict, list, tuple, np.ndarray)) for v in obj):
            return {str(i): _to_hdf5_safe_uns(v) for i, v in enumerate(obj)}
        items = [_to_hdf5_safe_uns(v) for v in obj]
        if items and len({type(v) for v in items}) > 1:
            return {str(i): v for i, v in enumerate(items)}
        return items
    return str(obj)


def _hdf5_safe_summary(summary: dict) -> dict:
    """Return an HDF5-serializable copy of model.summary() with component-keyed dict components."""
    out = _to_hdf5_safe_uns(summary)
    comps = summary.get("components", [])
    out["components"] = {str(i): _to_hdf5_safe_uns(c) for i, c in enumerate(comps)}
    return out


def project_velocity_to_embedding(model: Rheon, X_emb: np.ndarray) -> np.ndarray:
    """
    Project Rheon's directed continuity current cleanly onto any 2D/3D visualization
    embedding X_emb (N, d_emb) (e.g., MERIDIAN/UMAP) without ambient vector distortion.
    """
    X_emb = np.asarray(X_emb, dtype=np.float64)
    if model.abstained_:
        return np.zeros_like(X_emb, dtype=np.float64)
    vel_graphs = getattr(model, "_vel_graphs", None)
    if vel_graphs:
        v_out = np.zeros_like(X_emb, dtype=np.float64)
        for vg in vel_graphs:
            orig_idx = vg["orig_idx"]
            order = vg["order"]
            site_map = vg.get("site_index_map")
            p_mat = vg["p"]
            clock = vg["clock"]
            beta = float(vg["beta"])
            if site_map is None:
                emb_sites = X_emb[orig_idx]
            else:
                n_s = int(len(order))
                emb_sites = np.zeros((n_s, X_emb.shape[1]), dtype=np.float64)
                counts = np.bincount(site_map, minlength=n_s).astype(np.float64)
                np.add.at(emb_sites, site_map, X_emb[orig_idx])
                emb_sites /= np.maximum(counts[:, None], 1.0)
            emb_ord = emb_sites[order]
            from .graph import Transfer
            g_tmp = Transfer(None, p_mat, None, None, None)
            if vg.get("is_circular", False):
                cyc_ph = vg["cyc_phase"]
                _, e2, rms_dth, w_step = circular_step_stats(g_tmp, cyc_ph)
                lw = vg.get("loop_weight")
                w_loop = w_step if lw is None else np.asarray(lw, dtype=np.float64)
                w_sum = float(np.sum(w_loop))
                if w_sum > 0.0:
                    rms_dth = float(np.sqrt(max(float(np.dot(w_loop, e2)) / w_sum, 0.0)))
                c_disp, _ = circular_tangent(g_tmp, cyc_ph, emb_ord)
                v_circ_emb = (c_disp / rms_dth) if rms_dth > 0.0 else np.zeros_like(c_disp)
                if clock is not None and np.any(w_loop < 1.0):
                    g_disp, _ = tangent(g_tmp, clock, emb_ord)
                    v_grad_emb = 0.5 * beta * g_disp
                    disp_comb = w_loop[:, None] * v_circ_emb + (1.0 - w_loop)[:, None] * v_grad_emb
                else:
                    disp_comb = v_circ_emb
                v_site = np.empty_like(disp_comb)
                v_site[order] = disp_comb
            else:
                disp, _ = tangent(g_tmp, clock, emb_ord)
                v_site = np.empty_like(disp)
                v_site[order] = 0.5 * beta * disp
            v_comp = v_site if site_map is None else v_site[site_map]
            v_out[orig_idx] = v_comp
        v_out[model.is_static_] = 0.0
        return v_out
    if getattr(model, "_graph", None) is None or getattr(model, "_clock", None) is None:
        return np.zeros_like(X_emb, dtype=np.float64)
    p = model._projection
    emb_ord = X_emb[p.order]
    disp, _ = tangent(model._graph, model._clock, emb_ord)
    v_emb = p.inverse_rows(0.5 * float(getattr(model, "_beta", 1.0)) * disp)
    v_emb[model.is_static_] = 0.0
    return v_emb


def _materialize_x(mat):
    """Convert backed AnnData datasets (e.g., CSRDataset/CSCDataset/HDF5) into in-memory CSR or ndarray."""
    if mat is None or sp.issparse(mat) or isinstance(mat, np.ndarray):
        return mat
    if hasattr(mat, "to_memory"):
        return mat.to_memory()
    try:
        loaded = mat[:]
        if sp.issparse(loaded) or isinstance(loaded, np.ndarray):
            return loaded
        return np.asarray(loaded, dtype=np.float64)
    except Exception:
        return np.asarray(mat, dtype=np.float64)


def _require_finite_matrix(mat, *, label: str = "adata.X") -> None:
    if mat is None:
        return
    if sp.issparse(mat):
        if mat.nnz > 0 and not np.all(np.isfinite(mat.data)):
            raise ValueError(f"{label} contains NaN or Inf values.")
    else:
        arr = np.asarray(mat, dtype=np.float64)
        if arr.size > 0 and not np.all(np.isfinite(arr)):
            raise ValueError(f"{label} contains NaN or Inf values.")


def _matrix_has_negative(mat) -> bool:
    """Return True if a sparse or dense matrix contains any negative entry."""
    if mat is None:
        return False
    if sp.issparse(mat):
        if mat.nnz == 0:
            return False
        d = np.asarray(mat.data)
        fin = np.isfinite(d)
        return bool(np.any(fin) and float(np.min(d[fin])) < 0.0)
    arr = np.asarray(mat)
    if arr.size == 0:
        return False
    fin = np.isfinite(arr)
    return bool(np.any(fin) and float(np.min(arr[fin])) < 0.0)


def _matrix_is_all_zero(mat) -> bool:
    """Return True if a sparse or dense matrix has zero non-zero finite entries."""
    if mat is None:
        return True
    if sp.issparse(mat):
        if mat.nnz == 0:
            return True
        d = np.asarray(mat.data, dtype=np.float64)
        return bool(np.all(d == 0.0))
    arr = np.asarray(mat, dtype=np.float64)
    return bool(arr.size == 0 or np.all(arr == 0.0))


def _select_top_variance_cols(mat, n_top: int) -> np.ndarray:
    """Select top-variance column indices without assuming non-negative log-count scale."""
    if sp.issparse(mat):
        mu = np.asarray(mat.mean(axis=0)).ravel()
        sq = mat.copy()
        sq.data = np.asarray(sq.data, dtype=np.float64) ** 2
        var = np.maximum(np.asarray(sq.mean(axis=0)).ravel() - mu * mu, 0.0)
    else:
        arr = np.asarray(mat, dtype=np.float64)
        var = np.nanvar(arr, axis=0)
    var = np.where(np.isfinite(var), var, -1.0)
    return np.sort(np.argsort(-var, kind="mergesort")[:n_top])


def _normalize_and_log(mat, *, needs_norm: bool, needs_log: bool, target_sum: float = 1e4):
    """Apply row-wise library-size normalization and/or log1p in pure NumPy/SciPy (no scanpy)."""
    if sp.issparse(mat):
        out = mat.tocsr().astype(np.float64, copy=True)
        if needs_norm and out.nnz > 0:
            rs = np.asarray(out.sum(axis=1)).ravel()
            scale = np.where(rs > 0.0, target_sum / np.maximum(rs, 1e-300), 1.0)
            row_lens = np.diff(out.indptr)
            out.data *= np.repeat(scale, row_lens)
        if needs_log and out.nnz > 0:
            np.log1p(out.data, out=out.data)
        return out
    arr = np.asarray(mat, dtype=np.float64).copy()
    if needs_norm and arr.size > 0:
        rs = arr.sum(axis=1, keepdims=True)
        scale = np.where(rs > 0.0, target_sum / np.maximum(rs, 1e-300), 1.0)
        arr *= scale
    if needs_log and arr.size > 0:
        np.log1p(arr, out=arr)
    return arr


def _fit_anndata_pca(ad, *, use_rep: str, random_state: int = 0) -> tuple[np.ndarray, dict]:
    """Compute deterministic pure-NumPy/SciPy PCA on ad.X without importing scanpy or sklearn."""
    n_obs, n_vars = int(ad.n_obs), int(ad.n_vars)
    if n_obs < 1:
        raise ValueError("AnnData contains 0 cells.")
    if ad.X is None:
        raise ValueError(
            f"AnnData.X is None and representation {use_rep!r} is not present in adata.obsm."
        )
    X_raw = _materialize_x(ad.X)
    _require_finite_matrix(X_raw, label="adata.X")
    already_logged = "log1p" in ad.uns
    has_neg = _matrix_has_negative(X_raw)
    needs_norm = False
    needs_log = False
    if not already_logged and not has_neg and not _matrix_is_all_zero(X_raw):
        _rc = resolve_counts_matrix(X_raw, warn=False)
        if _rc.mode == "raw_int":
            needs_norm = True
            needs_log = True
        elif _rc.mode == "inverted_norm":
            needs_log = True
        elif _rc.mode == "binary_01":
            if not (isinstance(_rc.binary_counts, _RecoveredCountsView) and _rc.binary_counts._is_log):
                needs_norm = True
                needs_log = True

    if n_obs < 2 or n_vars < 1:
        return np.empty((n_obs, 0), dtype=np.float64), {
            "mode": "pca",
            "use_rep": str(use_rep),
            "needs_norm": bool(needs_norm),
            "needs_log": bool(needs_log),
            "var_names": [str(v) for v in ad.var_names],
            "mean": np.empty(0, dtype=np.float64),
            "components": np.empty((0, 0), dtype=np.float64),
        }

    X_work = _normalize_and_log(X_raw, needs_norm=needs_norm, needs_log=needs_log)
    n_hvg = min(2000, n_vars)
    if n_vars > n_hvg:
        sel = _select_top_variance_cols(X_work, n_hvg)
        X_sub = X_work[:, sel]
    else:
        sel = np.arange(n_vars, dtype=np.int64)
        X_sub = X_work

    var_names_sel = [str(ad.var_names[int(j)]) for j in sel]
    n_sel = int(len(sel))
    n_pcs = min(50, n_obs - 1, n_sel)
    if n_pcs < 1 or _matrix_is_all_zero(X_sub):
        mu_z = np.zeros(n_sel, dtype=np.float64)
        comps_z = np.zeros((n_sel, max(n_pcs, 0)), dtype=np.float64)
        return np.zeros((n_obs, max(n_pcs, 0)), dtype=np.float64), {
            "mode": "pca",
            "use_rep": str(use_rep),
            "needs_norm": bool(needs_norm),
            "needs_log": bool(needs_log),
            "var_names": var_names_sel,
            "mean": mu_z,
            "components": comps_z,
        }

    if sp.issparse(X_sub):
        mu = np.asarray(X_sub.mean(axis=0)).ravel().astype(np.float64)
    else:
        X_dense = np.asarray(X_sub, dtype=np.float64)
        mu = np.mean(X_dense, axis=0)

    if sp.issparse(X_sub):
        _sq = X_sub.copy()
        _sq.data = np.asarray(_sq.data, dtype=np.float64) ** 2
        _col_var = np.maximum(np.asarray(_sq.mean(axis=0)).ravel() - mu * mu, 0.0)
    else:
        _col_var = np.var(np.asarray(X_sub, dtype=np.float64), axis=0)
    _n_pos_var = int(np.sum(_col_var > 0.0))
    if _n_pos_var == 0:
        scores = np.zeros((n_obs, n_pcs), dtype=np.float64)
        comps = np.zeros((n_sel, n_pcs), dtype=np.float64)
    elif min(n_obs, n_sel) <= 500 or n_pcs >= min(n_obs, n_sel) - 1 or n_pcs >= _n_pos_var:
        Xc = (X_sub.toarray() if sp.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)) - mu[None, :]
        if not np.any(Xc):
            scores = np.zeros((n_obs, n_pcs), dtype=np.float64)
            comps = np.zeros((n_sel, n_pcs), dtype=np.float64)
        else:
            u, s, vt = np.linalg.svd(Xc, full_matrices=False)
            comps = vt[:n_pcs].T.copy()
            scores = u[:, :n_pcs] * s[:n_pcs]
    else:
        from scipy.sparse.linalg import LinearOperator, svds

        X_op = X_sub.tocsr() if sp.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)

        def _matvec(v):
            v = np.asarray(v, dtype=np.float64)
            return np.asarray(X_op @ v, dtype=np.float64).ravel() - float(np.dot(mu, v))

        def _rmatvec(v):
            v = np.asarray(v, dtype=np.float64)
            return np.asarray(X_op.T @ v, dtype=np.float64).ravel() - float(np.sum(v)) * mu

        def _matmat(V):
            V = np.asarray(V, dtype=np.float64)
            return np.asarray(X_op @ V, dtype=np.float64) - np.outer(np.ones(n_obs, dtype=np.float64), mu @ V)

        def _rmatmat(V):
            V = np.asarray(V, dtype=np.float64)
            return np.asarray(X_op.T @ V, dtype=np.float64) - np.outer(mu, np.sum(V, axis=0))

        linop = LinearOperator((n_obs, n_sel), matvec=_matvec, rmatvec=_rmatvec, matmat=_matmat, rmatmat=_rmatmat, dtype=np.float64)
        rng_svd = np.random.default_rng(int(random_state))
        v0 = rng_svd.standard_normal(min(n_obs, n_sel))
        try:
            u, s, vt = svds(linop, k=n_pcs, v0=v0)
            ord_s = np.argsort(-s)
            u = u[:, ord_s]
            s = s[ord_s]
            vt = vt[ord_s, :]
            comps = vt.T.copy()
            scores = u * s[None, :]
        except Exception:
            q_dim = min(n_sel, n_pcs + 10)
            omega = rng_svd.standard_normal((n_sel, q_dim))
            Q, _ = np.linalg.qr(_matmat(omega), mode="reduced")
            for _ in range(2):
                Q, _ = np.linalg.qr(_matmat(_rmatmat(Q)), mode="reduced")
            B = _rmatmat(Q).T
            ub, sb, vtb = np.linalg.svd(B, full_matrices=False)
            k_eff = min(n_pcs, len(sb))
            comps = np.zeros((n_sel, n_pcs), dtype=np.float64)
            scores = np.zeros((n_obs, n_pcs), dtype=np.float64)
            comps[:, :k_eff] = vtb[:k_eff].T
            scores[:, :k_eff] = (Q @ ub[:, :k_eff]) * sb[:k_eff][None, :]

    # Deterministic largest-magnitude loading sign convention matching sklearn/scanpy svd_flip
    for j in range(comps.shape[1]):
        idx_max = int(np.argmax(np.abs(comps[:, j])))
        if comps[idx_max, j] < 0.0:
            comps[:, j] *= -1.0
            scores[:, j] *= -1.0

    embed_state = {
        "mode": "pca",
        "use_rep": str(use_rep),
        "needs_norm": bool(needs_norm),
        "needs_log": bool(needs_log),
        "var_names": var_names_sel,
        "full_var_names": [str(v) for v in ad.var_names],
        "sel_indices": np.asarray(sel, dtype=np.int64),
        "mean": np.asarray(mu, dtype=np.float64),
        "components": np.asarray(comps, dtype=np.float64),
    }
    return np.asarray(scores, dtype=np.float64), embed_state


def _project_anndata_pca(ad, embed_state: dict) -> np.ndarray:
    """Project a query AnnData onto a saved auto-PCA basis matching genes safely by var_names."""
    n_obs = int(ad.n_obs)
    mu = np.asarray(embed_state["mean"], dtype=np.float64)
    comps = np.asarray(embed_state["components"], dtype=np.float64)
    if comps.shape[1] == 0:
        return np.empty((n_obs, 0), dtype=np.float64)
    if ad.X is None:
        raise ValueError("Query AnnData.X is None; cannot project onto saved auto-PCA basis.")
    X_raw = _materialize_x(ad.X)
    _require_finite_matrix(X_raw, label="query adata.X")

    target_vars = [str(v) for v in embed_state["var_names"]]
    q_vars = [str(v) for v in ad.var_names]
    full_vars = embed_state.get("full_var_names")
    sel_idx = embed_state.get("sel_indices")
    if (
        full_vars is not None
        and sel_idx is not None
        and len(q_vars) == len(full_vars)
        and q_vars == list(full_vars)
    ):
        dst_cols = list(range(len(target_vars)))
        src_cols = [int(i) for i in np.asarray(sel_idx, dtype=np.int64).tolist()]
    else:
        target_set = set(target_vars)
        if len(target_set) != len(target_vars):
            raise ValueError(
                "Fitted AnnData had duplicate var_names and query var_names do not match the exact training "
                "column order; call adata.var_names_make_unique() before fit/transform."
            )
        q_counts: dict[str, int] = {}
        q_map: dict[str, int] = {}
        for i, name in enumerate(q_vars):
            q_counts[name] = q_counts.get(name, 0) + 1
            q_map[name] = i
        dup_overlap = [name for name in target_vars if q_counts.get(name, 0) > 1]
        if dup_overlap:
            raise ValueError(
                f"Query AnnData has duplicate var_names overlapping the fitted PCA basis (e.g. {dup_overlap[0]!r}); "
                "call adata.var_names_make_unique() before fit/transform."
            )
        dst_cols = []
        src_cols = []
        for dst_j, name in enumerate(target_vars):
            src_j = q_map.get(name)
            if src_j is not None:
                dst_cols.append(dst_j)
                src_cols.append(src_j)
    if len(dst_cols) == 0 and len(target_vars) > 0:
        raise ValueError(
            "Query AnnData shares 0 genes (var_names) with the fitted Rheon model's saved PCA basis."
        )
    needs_norm = bool(embed_state.get("needs_norm", False))
    needs_log = bool(embed_state.get("needs_log", False))
    if needs_log:
        if "log1p" in ad.uns or _matrix_has_negative(X_raw):
            raise ValueError(
                "Model was fitted via auto-PCA on raw/unlogged counts, but query AnnData.X appears already "
                "log-transformed ('log1p' in adata.uns) or contains negative entries. Pass raw counts matching "
                "the training preprocessing, or fit both datasets in a shared coordinate basis."
            )
        if not _matrix_is_all_zero(X_raw):
            _rc_q = resolve_counts_matrix(X_raw, warn=False)
            if _rc_q.mode in ("inverted_log1p", "inverted_norm_log1p") or (
                _rc_q.mode == "binary_01"
                and isinstance(_rc_q.binary_counts, _RecoveredCountsView)
                and _rc_q.binary_counts._is_log
            ):
                raise ValueError(
                    "Model was fitted via auto-PCA on raw/unlogged counts, but query AnnData.X appears already "
                    "log-transformed (even without 'log1p' in adata.uns). Pass raw counts matching the training "
                    "preprocessing, or fit both datasets in a shared coordinate basis."
                )
    if needs_norm and full_vars is not None and q_vars != list(full_vars):
        full_set = set(full_vars)
        _q_full_counts: dict[str, int] = {}
        shared_q_idx: list[int] = []
        for i, nm in enumerate(q_vars):
            if nm in full_set:
                _q_full_counts[nm] = _q_full_counts.get(nm, 0) + 1
                if _q_full_counts[nm] > 1:
                    raise ValueError(
                        f"Query AnnData has duplicate var_names overlapping the training gene panel (e.g. {nm!r}); "
                        "call adata.var_names_make_unique() before transform."
                    )
                shared_q_idx.append(i)
        if len(full_set) > 0 and len(shared_q_idx) < 0.5 * len(full_set):
            raise ValueError(
                f"Query AnnData covers only {len(shared_q_idx)}/{len(full_set)} training genes; library-size "
                "normalization on a truncated gene panel would shift PCA coordinates. Pass the full gene panel "
                "matching training."
            )
        X_panel = X_raw[:, shared_q_idx]
        if sp.issparse(X_panel):
            rs_panel = np.asarray(X_panel.sum(axis=1)).ravel().astype(np.float64)
        else:
            rs_panel = np.asarray(X_panel, dtype=np.float64).sum(axis=1)
        scale_panel = np.where(rs_panel > 0.0, 1e4 / np.maximum(rs_panel, 1e-300), 1.0)
        sub_raw = X_raw[:, src_cols]
        if sp.issparse(sub_raw):
            sub = sub_raw.tocsr().astype(np.float64, copy=True)
            if sub.nnz > 0:
                sub.data *= np.repeat(scale_panel, np.diff(sub.indptr))
                if needs_log:
                    np.log1p(sub.data, out=sub.data)
        else:
            sub = np.asarray(sub_raw, dtype=np.float64) * scale_panel[:, None]
            if needs_log:
                np.log1p(sub, out=sub)
        X_work = None
    else:
        X_work = _normalize_and_log(X_raw, needs_norm=needs_norm, needs_log=needs_log)
        sub = None

    if X_work is not None and len(dst_cols) == len(target_vars) and src_cols == list(range(len(q_vars))):
        X_aligned = X_work
    else:
        if sub is None:
            sub = X_work[:, src_cols]
        if sp.issparse(sub):
            sub_coo = sub.tocoo()
            dst_arr = np.asarray(dst_cols, dtype=np.int64)
            X_aligned = sp.csr_matrix(
                (sub_coo.data, (sub_coo.row, dst_arr[sub_coo.col])),
                shape=(n_obs, len(target_vars)),
                dtype=np.float64,
            )
        else:
            X_aligned = np.zeros((n_obs, len(target_vars)), dtype=np.float64)
            X_aligned[:, dst_cols] = np.asarray(sub, dtype=np.float64)
    if sp.issparse(X_aligned):
        scores = np.asarray(X_aligned @ comps, dtype=np.float64) - (mu @ comps)[None, :]
    else:
        scores = (np.asarray(X_aligned, dtype=np.float64) - mu[None, :]) @ comps
    return np.asarray(scores, dtype=np.float64)


def _hash_rep_matrix(X) -> str | None:
    """Deterministic SHA-256 digest of a representation array for exact same-matrix recognition."""
    h = hashlib.sha256()
    if sp.issparse(X):
        xc = X.tocsr()
        h.update(f"csr:{xc.shape}".encode())
        h.update(np.ascontiguousarray(xc.indptr, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(xc.indices, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(xc.data, dtype=np.float64).tobytes())
        return h.hexdigest()
    if _is_lazy_matrix(X):
        return None
    arr = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    h.update(f"dense:{arr.shape}".encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def _hash_varm_pcs(ad, use_rep: str, dim: int) -> str | None:
    """Deterministic SHA-256 digest of varm['PCs'] + var_names when present for X_pca."""
    if use_rep != "X_pca" or "PCs" not in ad.varm:
        return None
    pcs = np.asarray(ad.varm["PCs"], dtype=np.float64)
    if pcs.ndim != 2 or pcs.shape[1] < dim:
        return None
    h = hashlib.sha256()
    h.update(json.dumps([str(v) for v in ad.var_names]).encode("utf-8"))
    h.update(np.ascontiguousarray(pcs[:, :dim], dtype=np.float64).tobytes())
    return h.hexdigest()


def _extract_uns_basis_id(ad) -> str | None:
    for k in ("rheon_basis_id", "basis_id", "latent_basis_id"):
        if k in ad.uns and ad.uns[k] is not None:
            s = str(ad.uns[k]).strip()
            if s:
                return s
    return None


def _anndata_rep_state(ad, use_rep: str, X) -> dict:
    dim = int(X.shape[1]) if len(getattr(X, "shape", ())) == 2 else 0
    return {
        "mode": "rep",
        "use_rep": str(use_rep),
        "dim": dim,
        "basis_id": _extract_uns_basis_id(ad),
        "pcs_sha256": _hash_varm_pcs(ad, use_rep, dim),
        "rep_sha256": _hash_rep_matrix(X),
    }


def _build_fate_names(ad, model: Rheon, label_key: Optional[str]) -> list[str]:
    """Build unique human-readable terminal fate names from cluster annotations or cell barcodes."""
    import pandas as pd

    k = int(model.fate_probs_.shape[1])
    if k == 0:
        return []
    terms = np.asarray(model.terminals_, dtype=np.int64)
    use_col = label_key if (label_key is not None and label_key in ad.obs) else None
    raw_names: list[str] = []
    for j in range(k):
        if len(terms) == k and 0 <= int(terms[j]) < ad.n_obs:
            t_idx = int(terms[j])
            if use_col is not None:
                val = ad.obs[use_col].iloc[t_idx]
                raw_names.append(str(val) if pd.notna(val) else str(ad.obs_names[t_idx]))
            else:
                raw_names.append(str(ad.obs_names[t_idx]))
        else:
            raw_names.append(f"fate_{j}")
    counts: dict[str, int] = {}
    for nm in raw_names:
        counts[nm] = counts.get(nm, 0) + 1
    seen: dict[str, int] = {}
    unique_names: list[str] = []
    for nm in raw_names:
        if counts[nm] == 1:
            unique_names.append(nm)
        else:
            idx = seen.get(nm, 0) + 1
            seen[nm] = idx
            unique_names.append(f"{nm}_{idx}")
    return unique_names


def embed_anndata(
    adata,
    use_rep: str = "X_pca",
    time_key: Optional[str] = None,
    velocity_key: Optional[str] = None,
    potency_key: Optional[str] = None,
    root: Optional[int | str | np.ndarray] = None,
    root_cluster_key: Optional[str] = None,
    cluster_key: Optional[str] = None,
    counts_layer: Optional[str] = None,
    embedding_key: Optional[str] = "X_umap",
    device: str = "auto",
    random_state: int = 0,
    n_threads: Optional[int] = None,
    copy: bool = False,
) -> tuple[object, Rheon]:
    """
    Drop-in AnnData interface for Rheon.

    Reads representation `adata.obsm[use_rep]` (auto-computing deterministic NumPy/SciPy PCA
    without requiring scanpy if absent), fits Rheon, stores outputs cleanly into `adata`, and
    records the coordinate-basis fingerprint or saved PCA projection on `model` so subsequent
    `transform_anndata()` / `rheon transform` calls either project raw counts cleanly or refuse
    unaligned query representations.
    """
    from contextlib import nullcontext
    from ._pbx import (
        PbxReader,
        _fit_pbx_pca,
        _gene_keys,
        _latent_basis_fingerprint,
        _prepare_counts_for_null,
        is_pbx_source,
    )

    pbx_counts = None
    _pbx_embed_state = None
    _h5ad_embed_state = None
    if is_pbx_source(adata):
        _pbx_ctx = nullcontext(adata) if isinstance(adata, PbxReader) else PbxReader(adata)
        with _pbx_ctx as _pbx_r:
            ad = _pbx_r.to_anndata(load_counts=True)
            if use_rep == "X_pca" and "X_pca" not in ad.obsm and "X_latent" in ad.obsm:
                use_rep = "X_latent"
            if use_rep in ad.obsm and use_rep == "X_latent":
                _lat_arr = np.asarray(ad.obsm[use_rep])
                _pbx_embed_state = {
                    "mode": "latent",
                    "dim": int(_lat_arr.shape[1]),
                    "latent_fingerprint": _latent_basis_fingerprint(_pbx_r),
                }
            if use_rep not in ad.obsm or _pbx_r.has_counts_matrix:
                if _pbx_r.modality == "proteomics":
                    _dense = np.asarray(ad.X, dtype=np.float32)
                    _ri, _ci = np.nonzero(~np.isnan(_dense))
                    _pbx_csr = sp.csr_matrix((_dense[_ri, _ci], (_ri, _ci)), shape=_dense.shape)
                else:
                    _pbx_csr = ad.X.tocsr() if sp.issparse(ad.X) else sp.csr_matrix(ad.X)
                if use_rep not in ad.obsm:
                    _X_pbx, _pbx_embed_state = _fit_pbx_pca(
                        _pbx_csr,
                        _gene_keys(_pbx_r),
                        is_counts=_pbx_r.has_counts_matrix,
                        is_proteomics=(_pbx_r.modality == "proteomics"),
                        random_state=random_state,
                        gene_names=_pbx_r.gene_names(),
                    )
                    ad.obsm[use_rep] = _X_pbx
                if _pbx_r.has_counts_matrix:
                    pbx_counts = _prepare_counts_for_null(_pbx_csr, has_counts=True)
    else:
        ad = (adata.to_memory() if getattr(adata, "isbacked", False) else adata.copy()) if copy else adata

    if use_rep in ad.obsm:
        X = ad.obsm[use_rep]
        if not _is_lazy_matrix(X) and not sp.issparse(X):
            X = np.asarray(X)
        if not is_pbx_source(adata):
            _h5ad_embed_state = _anndata_rep_state(ad, use_rep, X)
    else:
        if getattr(ad, "isbacked", False):
            raise ValueError(
                f"Representation {use_rep!r} not found in backed AnnData.obsm; "
                "pass an existing embedding key via use_rep (e.g. 'X_pca') or load into memory."
            )
        X, _h5ad_embed_state = _fit_anndata_pca(ad, use_rep=use_rep, random_state=random_state)
        ad.obsm[use_rep] = X

    time_labels = _obs_to_float64(ad.obs[time_key]) if time_key is not None else None
    potency_prior = _obs_to_float64(ad.obs[potency_key]) if potency_key is not None else None
    if velocity_key is not None:
        velocity_prior = ad.obsm[velocity_key]
        if not _is_lazy_matrix(velocity_prior) and not sp.issparse(velocity_prior):
            velocity_prior = np.asarray(velocity_prior, dtype=np.float64)
    else:
        velocity_prior = None

    root_arg = root
    if root_arg is None and "iroot" in ad.uns and ad.uns["iroot"] is not None:
        _iroot = ad.uns["iroot"]
        if isinstance(_iroot, np.ndarray) and _iroot.ndim == 0:
            _iroot = _iroot.item()
        root_arg = int(_iroot) if isinstance(_iroot, (int, np.integer)) else _iroot
    if isinstance(root_arg, str):
        if root_cluster_key is not None:
            if not isinstance(root_cluster_key, str) or root_cluster_key not in ad.obs:
                raise ValueError(f"root_cluster_key={root_cluster_key!r} not found in adata.obs.")
            col = ad.obs[root_cluster_key]
            mask = np.asarray((col.astype(str).to_numpy() == root_arg) & col.notna().to_numpy(), dtype=bool)
            if not np.any(mask):
                raise ValueError(f"root={root_arg!r} matched 0 cells in adata.obs[{root_cluster_key!r}].")
            root_arg = mask
        elif root_arg in ad.obs_names:
            loc = ad.obs_names.get_loc(root_arg)
            if isinstance(loc, (int, np.integer)):
                root_arg = int(loc)
            else:
                root_arg = np.asarray(ad.obs_names == root_arg, dtype=bool)
        else:
            raise ValueError(f"root={root_arg!r} not found in obs_names and root_cluster_key not provided.")

    # Resolve raw counts provenance: explicit counts_layer -> layers['counts'] -> pbx_counts -> raw.X
    # -> obs total-count column -> raw integer UMI counts detected directly in adata.X.
    counts = None
    counts_source = None
    if counts_layer is not None:
        if counts_layer not in ad.layers:
            raise ValueError(f"counts_layer={counts_layer!r} not found in adata.layers.")
        counts = ad.layers[counts_layer]
        counts_source = f"layers[{counts_layer!r}]"
    elif "counts" in ad.layers:
        counts = ad.layers["counts"]
        counts_source = "layers['counts']"
    elif pbx_counts is not None:
        counts = pbx_counts
        counts_source = "pbx_counts"
    elif getattr(ad, "raw", None) is not None and ad.raw.X is not None and ad.raw.X.shape[0] == ad.n_obs:
        counts = ad.raw.X
        counts_source = "raw.X"
    elif not is_pbx_source(adata):
        for _ck in _OBS_TOTAL_COUNT_KEYS:
            if _ck in ad.obs:
                _col = ad.obs[_ck]
                if _is_numeric_obs_column(_col):
                    _vals = _obs_to_float64(_col)
                    if np.all(np.isfinite(_vals)):
                        counts = _DeclaredTotalCounts(ad.X, _vals, key=_ck)
                        counts_source = f"X+obs[{_ck!r}]"
                        break
        if (
            counts is None
            and ad.X is not None
            and not getattr(ad, "isbacked", False)
            and "log1p" not in ad.uns
            and not _matrix_has_negative(ad.X)
            and not _matrix_is_all_zero(ad.X)
        ):
            _rc_x = resolve_counts_matrix(ad.X, warn=False)
            if _rc_x.mode == "raw_int":
                counts = ad.X
                counts_source = "X"

    model = Rheon(device=device, random_state=random_state, n_threads=n_threads).fit(
        X,
        time_labels=time_labels,
        velocity_prior=velocity_prior,
        potency_prior=potency_prior,
        counts=counts,
        root=root_arg,
    )
    if _pbx_embed_state is not None:
        model._pbx_embed_ = _pbx_embed_state
    if _h5ad_embed_state is not None:
        model._h5ad_embed_ = _h5ad_embed_state

    fate_label_key = cluster_key if cluster_key is not None else root_cluster_key
    fate_names = _build_fate_names(ad, model, fate_label_key)
    model._fate_names_ = list(fate_names)

    if getattr(ad, "isbacked", False) and getattr(ad.file, "_filemode", "r") == "r":
        warnings.warn(
            "adata is opened in read-only backed mode (backed='r'); returning the fitted model "
            "without writing rheon_* fields in-place. Pass copy=True or open with backed='r+' to modify adata.",
            UserWarning,
            stacklevel=2,
        )
        return ad, model

    import pandas as pd

    ad.obs["rheon_pseudotime"] = model.pseudotime_
    if model.root_distance_ is not None:
        ad.obs["rheon_root_distance"] = model.root_distance_
    ad.obs["rheon_cyclic_phase"] = model.cyclic_phase_
    ad.obs["rheon_fate_entropy"] = model.fate_entropy_
    ad.obs["rheon_growth_rate"] = model.growth_rate_
    ad.obs["rheon_branch"] = model.branch_labels_.astype(int)
    ad.obs["rheon_is_static"] = model.is_static_.astype(bool)
    ad.obsm["rheon_fate_probs"] = pd.DataFrame(
        model.fate_probs_,
        index=ad.obs_names,
        columns=pd.Index(fate_names, dtype="object"),
    )
    ad.obsp["rheon_transition"] = model.transition_matrix()
    if isinstance(model.velocity_, Velocity):
        v_left = model.velocity_.left if model.velocity_.rows is None else model.velocity_.left[model.velocity_.rows]
        ad.obsm["rheon_velocity_left"] = np.asarray(v_left, dtype=np.float64)
        ad.uns["rheon_velocity_right"] = np.asarray(model.velocity_.right, dtype=np.float64)
    else:
        ad.obsm["rheon_velocity"] = model.velocity_

    if embedding_key is not None and embedding_key in ad.obsm:
        emb_suffix = embedding_key.replace("X_", "")
        ad.obsm[f"rheon_velocity_{emb_suffix}"] = project_velocity_to_embedding(model, ad.obsm[embedding_key])

    _summary = model.summary()
    ad.uns["rheon"] = {
        "summary": _hdf5_safe_summary(_summary),
        "rank_branch": str(model.rank_branch_),
        "static_exit": list(_summary["static_exit"]),
        "roots": model.roots_,
        "terminals": model.terminals_,
        "branchpoints": model.branchpoints_,
        "branch_graph": _to_hdf5_safe_uns(model.branch_graph_),
        "fate_names": list(fate_names),
        "count_mode": str(model.count_mode_),
        "counts_source": str(counts_source) if counts_source is not None else "none",
    }
    return ad, model


def transform_anndata(
    model: Rheon,
    adata,
    *,
    use_rep: Optional[str] = None,
    trust_basis: bool = False,
    copy: bool = False,
) -> tuple[object, dict]:
    """
    Project a query AnnData onto a fitted Rheon model with coordinate-basis verification
    and full schema parity with `embed_anndata()`.
    """
    import pandas as pd

    ad = (adata.to_memory() if getattr(adata, "isbacked", False) else adata.copy()) if copy else adata
    h5_emb = getattr(model, "_h5ad_embed_", None)
    pbx_emb = getattr(model, "_pbx_embed_", None)
    if h5_emb is None and isinstance(pbx_emb, dict) and not trust_basis:
        raise ValueError(
            "Model was fitted from a .pbx file and carries a .pbx coordinate basis rather than an AnnData "
            "basis. Pass a .pbx query to model.transform(), or pass trust_basis=True / --trust-basis if the "
            "AnnData query representation is already aligned to the fitted .pbx coordinate space."
        )

    X_new = None
    if isinstance(h5_emb, dict) and h5_emb.get("mode") == "pca":
        rep_key = use_rep if use_rep is not None else None
        if rep_key is not None:
            if rep_key not in ad.obsm:
                raise ValueError(
                    f"Key {rep_key!r} not found in query AnnData.obsm (available: {sorted(ad.obsm.keys())})."
                )
            if not trust_basis:
                raise ValueError(
                    f"Model was fitted via auto-PCA from expression counts, whereas query specifies obsm[{rep_key!r}]. "
                    "Omit --key / use_rep so Rheon projects query.X onto the saved PCA basis, or pass "
                    "trust_basis=True / --trust-basis if the query embedding is already aligned."
                )
            X_new = np.asarray(ad.obsm[rep_key], dtype=np.float64)
        else:
            # Always project from query.X using the saved auto-PCA basis when var_names overlap,
            # preventing independent query obsm['X_pca'] from corrupting predictions!
            X_new = _project_anndata_pca(ad, h5_emb)
    else:
        rep_key = use_rep
        if rep_key is None:
            if isinstance(h5_emb, dict) and h5_emb.get("use_rep") in ad.obsm:
                rep_key = str(h5_emb["use_rep"])
            elif "X_pca" in ad.obsm:
                rep_key = "X_pca"
            elif "X_latent" in ad.obsm:
                rep_key = "X_latent"
        if rep_key is not None:
            if rep_key not in ad.obsm:
                raise ValueError(
                    f"Key {rep_key!r} not found in query AnnData.obsm (available: {sorted(ad.obsm.keys())})."
                )
            X_new = ad.obsm[rep_key]
            if not _is_lazy_matrix(X_new) and not sp.issparse(X_new):
                X_new = np.asarray(X_new, dtype=np.float64)
            if isinstance(h5_emb, dict) and h5_emb.get("mode") == "rep" and not trust_basis:
                dim = int(X_new.shape[1]) if len(getattr(X_new, "shape", ())) == 2 else 0
                q_bid = _extract_uns_basis_id(ad)
                q_pcs = _hash_varm_pcs(ad, rep_key, dim)
                q_rep = _hash_rep_matrix(X_new)
                s_bid = h5_emb.get("basis_id")
                s_pcs = h5_emb.get("pcs_sha256")
                s_rep = h5_emb.get("rep_sha256")
                matched = (
                    (s_bid is not None and q_bid == s_bid)
                    or (s_pcs is not None and q_pcs == s_pcs)
                    or (s_rep is not None and q_rep == s_rep)
                )
                if not matched:
                    raise ValueError(
                        f"Query AnnData obsm[{rep_key!r}] does not carry a verified matching coordinate basis "
                        "(matching varm['PCs'], shared uns['basis_id'], or identical matrix). Project query into "
                        "the fitted PCA basis (preserving varm['PCs']), fit directly from raw counts without "
                        "precomputed X_pca so Rheon stores the PCA basis, or pass trust_basis=True / --trust-basis "
                        "if the representation is already aligned."
                    )
        else:
            if isinstance(h5_emb, dict) and h5_emb.get("mode") == "rep" and not trust_basis:
                expected_rep = str(h5_emb.get("use_rep", "X_pca"))
                raise ValueError(
                    f"Model was fitted on AnnData obsm[{expected_rep!r}], which is missing from query AnnData.obsm "
                    f"(available: {sorted(ad.obsm.keys())}). Provide query obsm[{expected_rep!r}] in the matching "
                    "coordinate basis, or pass trust_basis=True / --trust-basis if query.X is already in the exact fitted space."
                )
            if ad.X is None:
                raise ValueError("Query AnnData has neither a matching obsm representation nor an X matrix.")
            X_new = _materialize_x(ad.X)

    res = model.transform(X_new)
    n_q = int(len(res["pseudotime"]))
    fp = np.asarray(res["fate_probs"], dtype=np.float64)
    is_static = np.asarray(res["is_static"], dtype=bool)
    branch = np.full(n_q, -1, dtype=int)
    if fp.shape[1] > 0:
        has_fate = (~is_static) & (fp.sum(axis=1) > 0.0)
        if np.any(has_fate):
            branch[has_fate] = np.argmax(fp[has_fate], axis=1).astype(int)
    elif np.any(~is_static):
        branch[~is_static] = 0

    saved_names = getattr(model, "_fate_names_", None)
    if isinstance(saved_names, list) and len(saved_names) == fp.shape[1]:
        fate_cols = list(saved_names)
    else:
        fate_cols = [f"fate_{j}" for j in range(fp.shape[1])]

    if getattr(ad, "isbacked", False) and getattr(ad.file, "_filemode", "r") == "r":
        warnings.warn(
            "Query adata is opened in read-only backed mode (backed='r'); returning predictions "
            "without writing rheon_* fields in-place. Pass copy=True or open with backed='r+' to modify adata.",
            UserWarning,
            stacklevel=2,
        )
        return ad, res

    ad.obs["rheon_pseudotime"] = np.asarray(res["pseudotime"], dtype=np.float64)
    if res.get("root_distance") is not None:
        ad.obs["rheon_root_distance"] = np.asarray(res["root_distance"], dtype=np.float64)
    ad.obs["rheon_cyclic_phase"] = np.asarray(res["cyclic_phase"], dtype=np.float64)
    ad.obs["rheon_fate_entropy"] = _fate_entropy_from_probs(fp, is_static)
    ad.obs["rheon_growth_rate"] = np.asarray(res["growth_rate"], dtype=np.float64)
    ad.obs["rheon_branch"] = branch
    ad.obs["rheon_is_static"] = is_static
    ad.obs["rheon_p_id"] = np.asarray(res["p_id"], dtype=np.float64)
    ad.obsm["rheon_fate_probs"] = pd.DataFrame(
        fp,
        index=ad.obs_names,
        columns=pd.Index(fate_cols, dtype="object"),
    )
    vel = res.get("velocity")
    if isinstance(vel, Velocity):
        v_left = vel.left if vel.rows is None else vel.left[vel.rows]
        ad.obsm["rheon_velocity_left"] = np.asarray(v_left, dtype=np.float64)
        ad.uns["rheon_velocity_right"] = np.asarray(vel.right, dtype=np.float64)
    elif vel is not None:
        ad.obsm["rheon_velocity"] = np.asarray(vel, dtype=np.float64)
    ad.uns["rheon"] = {
        "mode": "transform",
        "n_query": n_q,
        "median_p_id": float(np.nanmedian(res["p_id"])) if n_q else float("nan"),
        "fate_names": fate_cols,
    }
    return ad, res


fit_anndata = embed_anndata
