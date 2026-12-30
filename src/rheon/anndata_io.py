"""
Drop-in AnnData integration and distortion-free 2D embedding velocity projection for Rheon.
"""
from __future__ import annotations
from typing import Optional
import warnings
import numpy as np
import scipy.sparse as sp

from .drivers import _DeclaredTotalCounts, _RecoveredCountsView, resolve_counts_matrix
from .field import Velocity
from .model import Rheon, _is_lazy_matrix
from .orientation import circular_step_stats, circular_tangent, tangent

_OBS_TOTAL_COUNT_KEYS = ("total_counts", "n_counts", "nCount_RNA", "n_umi", "n_umis", "total_umis")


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


def _matrix_has_negative(mat) -> bool:
    """Return True if a sparse or dense matrix contains any negative entry."""
    if sp.issparse(mat):
        return bool(mat.nnz > 0 and float(np.nanmin(mat.data)) < 0.0)
    arr = np.asarray(mat)
    return bool(arr.size > 0 and float(np.nanmin(arr)) < 0.0)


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
    # Disambiguate any duplicate labels deterministically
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

    Reads representation `adata.obsm[use_rep]` (auto-computing standard Scanpy PCA if absent),
    fits Rheon, and stores outputs cleanly into:
      - `adata.obs['rheon_pseudotime']`
      - `adata.obs['rheon_root_distance']` (when `root` is provided)
      - `adata.obs['rheon_cyclic_phase']`
      - `adata.obs['rheon_fate_entropy']`
      - `adata.obs['rheon_growth_rate']` (geometric flux divergence along the inferred manifold, not measured cellular proliferation)
      - `adata.obs['rheon_branch']`
      - `adata.obs['rheon_is_static']`
      - `adata.obsm['rheon_fate_probs']`
      - `adata.obsm['rheon_velocity']` (when dense velocity is at or below 64 MiB), or compact factors `adata.obsm['rheon_velocity_left']` and `adata.uns['rheon_velocity_right']` (above 64 MiB)
      - `adata.obsm['rheon_velocity_umap']` (if `embedding_key` is in `adata.obsm`)
      - `adata.uns['rheon']` (HDF5-serializable topology summary including `orientation_identifiable` and `circulation_identifiable`, roots, terminals, branchpoints, branch graph)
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
    else:
        if getattr(ad, "isbacked", False):
            raise ValueError(
                f"Representation {use_rep!r} not found in backed AnnData.obsm; "
                "pass an existing embedding key via use_rep (e.g. 'X_pca') or load into memory."
            )
        import scanpy as sc
        import anndata as _anndata
        # Build a lightweight view-free AnnData holding ONLY X (never cloning all layers/obsm!)
        ad_tmp = _anndata.AnnData(X=ad.X.copy())
        already_logged = "log1p" in ad.uns
        has_neg = _matrix_has_negative(ad_tmp.X)
        needs_norm = False
        needs_log = False
        if not already_logged and not has_neg:
            _rc = resolve_counts_matrix(ad_tmp.X, warn=False)
            if _rc.mode == "raw_int":
                needs_norm = True
                needs_log = True
            elif _rc.mode == "inverted_norm":
                needs_log = True
            elif _rc.mode == "binary_01":
                if not (isinstance(_rc.binary_counts, _RecoveredCountsView) and _rc.binary_counts._is_log):
                    needs_norm = True
                    needs_log = True
        if needs_norm:
            sc.pp.normalize_total(ad_tmp, target_sum=1e4)
        if needs_log:
            sc.pp.log1p(ad_tmp)
        n_hvg = min(2000, ad_tmp.n_vars)
        if ad_tmp.n_vars > n_hvg:
            if has_neg:
                sel = _select_top_variance_cols(ad_tmp.X, n_hvg)
                ad_tmp = ad_tmp[:, sel].copy()
            else:
                sc.pp.highly_variable_genes(ad_tmp, n_top_genes=n_hvg)
                ad_tmp = ad_tmp[:, ad_tmp.var["highly_variable"]].copy()
        n_pcs = min(50, ad_tmp.n_obs - 1, ad_tmp.n_vars - 1)
        sc.tl.pca(ad_tmp, n_comps=n_pcs, random_state=random_state)
        X = np.asarray(ad_tmp.obsm["X_pca"])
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

    # Prefer declared raw counts provenance: explicit counts_layer -> layers['counts'] -> raw.X
    # -> adata.X paired with a declared obs total-count column (never silently sniffing undeclared adata.X).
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

    if getattr(ad, "isbacked", False) and getattr(ad.file, "_filemode", "r") == "r":
        warnings.warn(
            "adata is opened in read-only backed mode (backed='r'); returning the fitted model "
            "without writing rheon_* fields in-place. Pass copy=True or open with backed='r+' to modify adata.",
            UserWarning,
            stacklevel=2,
        )
        return ad, model

    import pandas as pd

    fate_label_key = cluster_key if cluster_key is not None else root_cluster_key
    fate_names = _build_fate_names(ad, model, fate_label_key)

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


fit_anndata = embed_anndata
