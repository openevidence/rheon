"""
Main Rheon estimator: unified splicing-free trajectory, cycle, and cell-fate inference
with zero tuning knobs and exact zero-drift streaming transform() for Rheon v0.6.0.
"""
from __future__ import annotations
from typing import Optional, Union
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr

from .geometry import (
    build_mesoscopic_substrate,
    test_component_static_null,
    nystrom_lift_streaming,
    _project_linear_streaming,
    _read_rows_dense,
    _canonical_norm_subsample,
)
from .topology import weighted_rips_h1
from .transport import (
    sparse_local_graph,
    solve_unbalanced_wfr_timecourse,
    find_timecourse_roots_and_sinks,
    calibrate_velocity_prior,
)
from .tpt import (
    discover_tips_and_origin,
    partition_tips_by_prior,
    solve_tpt_and_pseudotime,
    compute_cyclic_velocity,
)
from .drivers import (
    shannon_transcriptional_entropy,
    score_switch_genes,
    rank_driver_genes,
)


def _stationary_dist(P: np.ndarray, pi_init: np.ndarray, tol: float = 1e-9, max_iter: int = 500) -> tuple[np.ndarray, bool]:
    pi = pi_init.copy()
    for _ in range(max_iter):
        pi_new = pi @ P
        pi_new /= (pi_new.sum() + 1e-30)
        if float(np.max(np.abs(pi_new - pi))) < tol:
            return pi_new, True
        pi = pi_new
    return pi, False


def _is_lazy_matrix(X) -> bool:
    """True for scipy.sparse, backed h5py/zarr datasets, and backed AnnData sparse datasets (CSRDataset/CSCDataset)."""
    return sp.issparse(X) or hasattr(X, "chunks") or hasattr(X, "to_memory")


def _validate_matrix_streaming(X, name: str = "X", expected_cols: Optional[int] = None, min_rows: int = 1) -> tuple[int, int]:
    """Chunked shape, real-valued, and finiteness validation supporting dense, scipy.sparse, and backed h5py/AnnData matrices."""
    if not _is_lazy_matrix(X) and (not hasattr(X, "shape") or not hasattr(X, "ndim")):
        X = np.asarray(X)
    if len(getattr(X, "shape", ())) != 2 or X.shape[0] < min_rows or X.shape[1] < 1:
        if expected_cols is not None:
            raise ValueError(f"Expected {name} of shape (N, {expected_cols}), got {getattr(X, 'shape', None)}.")
        raise ValueError(f"Expected 2D array {name} with at least {min_rows} cells and 1 feature, got shape {getattr(X, 'shape', None)}.")
    N, D = int(X.shape[0]), int(X.shape[1])
    if expected_cols is not None and D != expected_cols:
        raise ValueError(f"Expected {name} of shape (N_new, {expected_cols}), got {X.shape}.")
    dtype = getattr(X, "dtype", None)
    if dtype is not None and np.issubdtype(dtype, np.complexfloating):
        raise ValueError(f"Input {name} must be real-valued, not complex.")
    chunk = 65536
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        blk = X[s0:s1]
        if sp.issparse(blk):
            if np.iscomplexobj(blk.data):
                raise ValueError(f"Input {name} must be real-valued, not complex.")
            if not np.all(np.isfinite(blk.data)):
                raise ValueError(f"Input {name} must contain only finite values (no NaN or Inf).")
        else:
            arr = np.asarray(blk)
            if np.iscomplexobj(arr):
                raise ValueError(f"Input {name} must be real-valued, not complex.")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Input {name} must contain only finite values (no NaN or Inf).")
    return N, D


def _streaming_time_flux_r2(X_den: np.ndarray, cell_c: np.ndarray, t_vals: np.ndarray) -> float:
    """
    Exact chunked normal-equations R^2 for Schwarz BIC time-flux test in O(r^2) memory
    (eliminating full-N_c float64 dense copies and full-N_c SVD on 10M-100M cell components).
    """
    n_ft = len(cell_c)
    r = X_den.shape[1]
    t_mean = float(np.mean(t_vals))
    x_mean = np.zeros(r, dtype=np.float64)
    chunk = 65536
    for s0 in range(0, n_ft, chunk):
        s1 = min(n_ft, s0 + chunk)
        x_mean += np.asarray(X_den[cell_c[s0:s1]], dtype=np.float64).sum(axis=0)
    x_mean /= float(n_ft)

    XtX = np.zeros((r, r), dtype=np.float64)
    Xtt = np.zeros(r, dtype=np.float64)
    ss_tot = 0.0
    for s0 in range(0, n_ft, chunk):
        s1 = min(n_ft, s0 + chunk)
        xb = np.asarray(X_den[cell_c[s0:s1]], dtype=np.float64) - x_mean[None, :]
        tb = t_vals[s0:s1] - t_mean
        XtX += xb.T @ xb
        Xtt += xb.T @ tb
        ss_tot += float(np.dot(tb, tb))
    ss_tot += 1e-30
    coef, _, _, _ = np.linalg.lstsq(XtX, Xtt, rcond=None)
    ss_reg = float(np.dot(coef, Xtt))
    return max(0.0, min(1.0 - 1e-12, ss_reg / ss_tot))


def _hodge_harmonic_vs_gradient(
    J_net: np.ndarray,
    coc: dict,
    M_c: int,
) -> tuple[float, float]:
    """
    Exact zero-constant Hodge energy decomposition on the cycle cocycle graph:
    compare harmonic circulation energy ||<J, eta_harm>||^2 / ||eta_harm||^2
    against gradient energy ||P_grad(J)||^2. On a true cycle, harmonic flow dominates;
    on a convergent diamond (acyclic parallel flow around a hole), gradient flow dominates!
    """
    eu = coc["edges_u"]
    ev = coc["edges_v"]
    sub_i = coc["sub_idx"]
    eta = coc["eta_e"]
    n_e = len(eu)
    if n_e == 0:
        return 0.0, 1.0
    j_e = np.array([J_net[sub_i[u], sub_i[v]] for u, v in zip(eu, ev)], dtype=np.float64)
    w_e = coc.get("w_e")
    sw = np.sqrt(np.maximum(np.asarray(w_e, dtype=np.float64), 1e-30)) if w_e is not None else np.ones(n_e, dtype=np.float64)
    j_w = sw * j_e
    eta_w = sw * eta
    eta_norm2 = float(np.dot(eta_w, eta_w)) + 1e-30
    e_harm = float(np.dot(j_w, eta_w) ** 2) / eta_norm2
    Ms = len(sub_i)
    rows = np.concatenate([np.arange(n_e), np.arange(n_e)])
    cols = np.concatenate([eu, ev])
    vals = np.concatenate([-sw, sw])
    B_w = sp.csr_matrix((vals, (rows, cols)), shape=(n_e, Ms))
    phi_j = lsmr(B_w, j_w, atol=1e-8, btol=1e-8)[0]
    j_grad_w = sw * (phi_j[ev] - phi_j[eu])
    e_grad = float(np.dot(j_grad_w, j_grad_w))
    return e_harm, e_grad


class Rheon:
    """
    Self-calibrating, splicing-free manifold flow, persistent-cohomology cycle,
    and non-equilibrium cell-fate inference estimator.

    Parameters
    ----------
    device : {"auto", "cpu", "cuda"}, default="auto"
        Compute backend for streaming O(N * M) RPCholesky and Nystrom operations.
    random_state : int, default=0
        Deterministic seed for randomized RPCholesky and matched Gaussian null draws.
    """

    def __init__(self, device: str = "auto", random_state: int = 0):
        self.device = device
        self.random_state = int(random_state)
        self.is_fitted_ = False

    def fit(
        self,
        X,
        time_labels: Optional[np.ndarray] = None,
        root: Optional[Union[int, np.ndarray]] = None,
        potency_prior: Optional[np.ndarray] = None,
        velocity_prior: Optional[np.ndarray] = None,
        counts=None,
    ) -> "Rheon":
        """Fit Rheon on an (N, D) biological manifold embedding (dense, scipy.sparse, or backed h5py)."""
        if not _is_lazy_matrix(X):
            X = np.asarray(X)
        N, D = _validate_matrix_streaming(X, name="X", min_rows=4)

        if root is not None:
            if isinstance(root, (bool, np.bool_)):
                raise ValueError("root must be an integer cell index or boolean mask of length N, not a scalar bool.")
            if isinstance(root, (int, np.integer)):
                if int(root) < 0 or int(root) >= N:
                    raise ValueError(f"root index {int(root)} out of bounds for N={N} cells.")
            else:
                rm_raw = np.asarray(root)
                if rm_raw.dtype != np.bool_:
                    raise ValueError("Array root must be a boolean mask (dtype=bool) of shape (N,), or pass a scalar integer cell index.")
                if rm_raw.shape != (N,) or not np.any(rm_raw):
                    raise ValueError(f"root boolean mask must have shape ({N},) with at least one True entry.")
        if time_labels is not None:
            tl = np.asarray(time_labels, dtype=np.float64)
            if tl.shape != (N,) or np.any(np.isinf(tl)) or not np.any(np.isfinite(tl)):
                raise ValueError(f"time_labels must have shape ({N},) with finite values (no Inf).")
        if potency_prior is not None:
            pp = np.asarray(potency_prior, dtype=np.float64)
            if pp.shape != (N,) or not np.all(np.isfinite(pp)):
                raise ValueError(f"potency_prior must have shape ({N},) with finite values.")
        if velocity_prior is not None:
            if not _is_lazy_matrix(velocity_prior):
                velocity_prior = np.asarray(velocity_prior, dtype=np.float64)
            _validate_matrix_streaming(velocity_prior, name="velocity_prior", expected_cols=D, min_rows=N)
            if velocity_prior.shape[0] != N:
                raise ValueError(f"velocity_prior must have shape ({N}, {D}) with finite values.")
        if counts is not None:
            if not _is_lazy_matrix(counts):
                counts = np.asarray(counts)
            if len(getattr(counts, "shape", ())) != 2 or counts.shape[0] != N:
                raise ValueError(f"counts must be a 2D matrix with N={N} rows.")

        shannon_pot = None
        if potency_prior is None and counts is not None and time_labels is None and root is None:
            shannon_pot = shannon_transcriptional_entropy(counts)

        sub = build_mesoscopic_substrate(
            X,
            time_labels=time_labels,
            potency_prior=potency_prior if potency_prior is not None else shannon_pot,
            velocity_prior=velocity_prior,
            seed=self.random_state,
            device=self.device,
        )
        self.sub_ = sub
        self.device_ = sub["device"]
        M = sub["M"]
        Z = sub["Z"]
        gd = sub["gd"]
        d_emb = Z.shape[1]

        self.phi_lm_ = np.full(M, np.nan, dtype=np.float64)
        self.theta_lm_ = np.full(M, np.nan, dtype=np.float64)
        self.entropy_lm_ = np.zeros(M, dtype=np.float64)
        self.vel_lm_den_ = np.zeros((M, d_emb), dtype=np.float64)
        self.growth_lm_ = np.zeros(M, dtype=np.float64)
        self.static_lm_ = np.zeros(M, dtype=bool)
        self.branch_lm_ = np.zeros(M, dtype=int)
        self.P_dir_lm_ = np.eye(M, dtype=np.float64)

        self.components_ = []
        self.roots_lm_ = []
        self.terminals_lm_ = []
        self.vel_prior_weight_ = 0.0
        self.n_cycles_ = 0
        self.converged_ = {"sinkhorn": True, "stationary": True}

        has_time = (sub["rhos"] is not None) and (len(sub["uniq_t"]) >= 2)
        explicit_pot_lm = sub["potency_lm"] if potency_prior is not None else None
        shannon_pot_lm = sub["potency_lm"] if (potency_prior is None and shannon_pot is not None) else None

        # Unified multi-timepoint unbalanced transport on MST-augmented geodesic graph
        wfr = None
        d_glob_wfr = float(np.median(sub["d_loc_a"])) if len(sub["d_loc_a"]) > 0 else 1.0
        if has_time:
            D_ZZ = np.sqrt(np.maximum(sub["D2"], 0.0))
            eps_g = np.sqrt(np.outer(sub["eps_a"], sub["eps_a"]))
            K_all = np.exp(-sub["D2"] / (4.0 * eps_g))
            wfr = solve_unbalanced_wfr_timecourse(
                sub["rhos"], sub["uniq_t"], D_ZZ, K_all, sub["mass"], sub["eps_a"],
                d_glob_wfr,
            )
            self.growth_lm_ = wfr["growth_lm"]
            self.converged_["sinkhorn"] = bool(wfr.get("converged", True))

        # Unite disconnected components linked by active WFR transport across time slices
        comp_list = list(sub["components"])
        if has_time and wfr is not None and len(comp_list) > 1:
            from scipy.sparse.csgraph import connected_components as _cc
            n_cl = len(comp_list)
            Pi_sym = wfr["Pi_total"] + wfr["Pi_total"].T
            adj_cc = np.zeros((n_cl, n_cl), dtype=int)
            for i_c in range(n_cl):
                li = comp_list[i_c]["lm_idx"]
                mi = float(sub["mass"][li].sum()) + 1e-12
                for j_c in range(i_c + 1, n_cl):
                    lj = comp_list[j_c]["lm_idx"]
                    mj = float(sub["mass"][lj].sum()) + 1e-12
                    cross_flow = float(Pi_sym[np.ix_(li, lj)].sum())
                    dt_comp = abs(float(np.mean(wfr["t_mean_lm"][li])) - float(np.mean(wfr["t_mean_lm"][lj])))
                    if dt_comp > 1e-6 and cross_flow >= 0.10 * min(mi, mj):
                        adj_cc[i_c, j_c] = adj_cc[j_c, i_c] = 1
            n_u, u_lbl = _cc(sp.csr_matrix(adj_cc), directed=False)
            if n_u < n_cl:
                D_ZZ_all = np.sqrt(np.maximum(sub["D2"], 0.0))
                eps_g_all = np.sqrt(np.outer(sub["eps_a"], sub["eps_a"]))
                K_all_m = np.exp(-sub["D2"] / (4.0 * eps_g_all))
                merged = []
                for uid in range(n_u):
                    members = [comp_list[k] for k in range(n_cl) if u_lbl[k] == uid]
                    if len(members) == 1:
                        merged.append(members[0])
                        continue
                    lm_u = np.sort(np.concatenate([m_c["lm_idx"] for m_c in members]))
                    cell_u = np.sort(np.concatenate([m_c["cell_idx"] for m_c in members]))
                    mu_c = sub["mass"][lm_u]
                    mu_c = mu_c / (mu_c.sum() + 1e-30)
                    Ku = K_all_m[np.ix_(lm_u, lm_u)]
                    D_u = D_ZZ_all[np.ix_(lm_u, lm_u)]
                    eps_bar_u = float(np.average(sub["eps_a"][lm_u], weights=mu_c))
                    from scipy.sparse.csgraph import minimum_spanning_tree as _mst
                    mst_u = float(_mst(D_u).max()) if len(lm_u) > 1 else 0.0
                    eps_br_u = max(eps_bar_u, (mst_u ** 2) / (4.0 * np.log(max(len(lm_u), 2))))
                    K_bu = np.exp(-(D_u ** 2) / (4.0 * max(eps_br_u, 1e-12)))
                    q_bu = np.maximum(K_bu @ mu_c, 1e-30)
                    K1_u = K_bu / np.outer(q_bu, q_bu)
                    P_sym_u = K1_u * mu_c[None, :]
                    P_sym_u /= np.maximum(P_sym_u.sum(axis=1, keepdims=True), 1e-30)
                    pi_sym_u = mu_c * (K1_u * mu_c[None, :]).sum(axis=1)
                    pi_sym_u /= (pi_sym_u.sum() + 1e-30)
                    sp_u = np.sqrt(pi_sym_u)
                    S_u = 0.5 * ((sp_u[:, None] * P_sym_u) / (sp_u[None, :] + 1e-30) + ((sp_u[:, None] * P_sym_u) / (sp_u[None, :] + 1e-30)).T)
                    from scipy.linalg import eigh as _eigh
                    from scipy.sparse.linalg import eigsh as _eigsh
                    Mc_u = len(lm_u)
                    k_u = min(Mc_u - 2, max(32, int(np.ceil(2.5 * np.sqrt(Mc_u)))))
                    if Mc_u > 400 and k_u < Mc_u // 2:
                        try:
                            ev_u, vec_u = _eigsh(sp.csr_matrix(S_u), k=k_u, which="LA", v0=np.ones(Mc_u) / np.sqrt(float(Mc_u)), maxiter=2000)
                        except Exception:
                            ev_u, vec_u = _eigh(S_u)
                    else:
                        ev_u, vec_u = _eigh(S_u)
                    ord_u = np.argsort(ev_u)[::-1]
                    ev_u = np.clip(ev_u[ord_u], -1.0, 1.0)
                    psi_u = vec_u[:, ord_u] / (sp_u[:, None] + 1e-30)
                    mu_u = np.maximum(1.0 - ev_u, 0.0) / max(eps_br_u, 1e-12)
                    mu1_u = max(float(mu_u[1]) if Mc_u >= 2 and mu_u[1] > 1e-12 else 1.0, 1e-6)
                    merged.append({
                        "cid": int(members[0]["cid"]), "lm_idx": lm_u, "cell_idx": cell_u,
                        "M_c": Mc_u, "N_c": len(cell_u), "Z_c": Z[lm_u],
                        "D2_c": sub["D2"][np.ix_(lm_u, lm_u)], "eps_c": sub["eps_a"][lm_u],
                        "eps_bar": eps_bar_u,
                        "mass_c": mu_c, "d_c": float(np.median([m_c["d_c"] for m_c in members])),
                        "K_c": Ku, "adj_local_c": None,
                        "op_one": {"P": P_sym_u, "pi": pi_sym_u, "evals": ev_u, "psi": psi_u, "mu": mu_u},
                        "mu1": mu1_u, "force_mp_static": False,
                    })
                comp_list = merged

        n_comps_tot = max(1, len(comp_list))
        fate_blocks = []
        fate_offset = 0
        for comp in comp_list:
            lm_c = comp["lm_idx"]
            cell_c = comp["cell_idx"]
            Mc = comp["M_c"]
            Zc = comp["Z_c"]
            Dc = np.sqrt(np.maximum(comp["D2_c"], 0.0))

            if comp["force_mp_static"] or comp["op_one"] is None:
                self.static_lm_[lm_c] = True
                self.components_.append({
                    "cid": comp["cid"], "regime": "static", "is_static": True,
                    "n_cycles": 0, "n_roots": 0, "n_terminals": 0,
                })
                continue

            # Exact Bonferroni FWER <= 0.05 across all K components (with exact early exit in weighted_rips_h1)
            n_b_bonf = 20 * max(1, n_comps_tot) - 1
            h1 = weighted_rips_h1(
                Zc, Dc, comp["eps_c"], comp["d_c"],
                seed=self.random_state + comp["cid"], n_null_draws=n_b_bonf,
            )

            comp_has_flux = False
            time_has_flux = False
            omega_c = None
            t_mean_c = None
            if has_time and wfr is not None and time_labels is not None:
                t_mean_c = wfr["t_mean_lm"][lm_c]
                # Exact O(r^2) streaming Schwarz BIC F-test (zero full-N_c dense copy / SVD!)
                tl_c = np.asarray(time_labels, dtype=np.float64)[cell_c]
                fin_t = np.isfinite(tl_c)
                if int(fin_t.sum()) >= 6 and float(np.var(tl_c[fin_t])) > 1e-12:
                    r2_t = _streaming_time_flux_r2(sub["X_den"], cell_c[fin_t], tl_c[fin_t])
                    n_ft = float(fin_t.sum())
                    r_dim = float(sub["X_den"].shape[1])
                    if -n_ft * float(np.log(1.0 - r2_t)) > r_dim * float(np.log(n_ft)):
                        comp_has_flux = True
                        time_has_flux = True
                        omega_c = wfr["omega"][np.ix_(lm_c, lm_c)]

            w_vel_c = None
            w_cal_c = 0.0
            if velocity_prior is not None and sub["velocity_lm"] is not None:
                w_vel_c, w_cal_c = calibrate_velocity_prior(
                    Zc, sub["velocity_lm"][lm_c], sub["vel_den"][cell_c],
                    sub["argmax_lm"][cell_c], lm_c, comp["K_c"], comp["eps_c"], omega_time=omega_c,
                )
                self.vel_prior_weight_ = max(self.vel_prior_weight_, w_cal_c)
                if w_cal_c > 0.0:
                    comp_has_flux = True
                    omega_c = w_vel_c if omega_c is None else (omega_c + w_vel_c)

            if len(cell_c) > 16384:
                if len(cell_c) == N and gd.get("sub_idx") is not None:
                    _sub_st = gd["sub_idx"]
                else:
                    _sub_st = _canonical_norm_subsample(sub["X_den"], cell_c, max_rows=16384)
                _X_st = _read_rows_dense(X, _sub_st, dtype=np.float64)
            else:
                _X_st = _read_rows_dense(X, cell_c, dtype=np.float64)

            has_explicit_root_c = False
            if root is not None:
                if isinstance(root, (int, np.integer)):
                    has_explicit_root_c = bool(np.any(cell_c == int(root)))
                else:
                    rm_bool = np.asarray(root, dtype=bool)
                    has_explicit_root_c = bool(np.any(rm_bool[cell_c]))

            st = test_component_static_null(
                _X_st, comp,
                has_significant_h1=(h1["n_cycles"] > 0),
                has_significant_flux=(comp_has_flux or has_explicit_root_c),
                seed=self.random_state + comp["cid"],
            )
            if st["is_static"]:
                self.static_lm_[lm_c] = True
                self.components_.append({
                    "cid": comp["cid"], "regime": "static", "is_static": True,
                    "n_cycles": 0, "n_roots": 0, "n_terminals": 0,
                    "delta_bic": st["delta_bic"],
                })
                continue

            edge_mask_c, edge_len_c, D_geo_c = sparse_local_graph(
                Dc, comp["K_c"], adj_local=comp.get("adj_local_c"),
            )
            op_one = comp["op_one"]
            P_c = op_one["P"].copy()
            pi_c = op_one["pi"].copy()

            Pi_list_c = None
            rhos_c_use = None
            J_c_hodge = None
            D_cost_geo_c = None
            if has_time and time_has_flux and wfr is not None and time_labels is not None:
                tl_use = sub["tl_binned"] if sub.get("tl_binned") is not None else np.asarray(time_labels, dtype=np.float64)
                tl_c_act = tl_use[cell_c]
                fin_tl_c = tl_c_act[np.isfinite(tl_c_act)]
                uniq_t_all = wfr["uniq_t"]
                active_t_mask = np.isin(uniq_t_all, np.unique(fin_tl_c)) if len(fin_tl_c) > 0 else np.ones(len(uniq_t_all), dtype=bool)
                if int(np.sum(active_t_mask)) < 2:
                    active_t_mask = np.ones(len(uniq_t_all), dtype=bool)
                rhos_c_raw = wfr["rhos"][np.ix_(active_t_mask, lm_c)]
                row_sums_c = rhos_c_raw.sum(axis=1, keepdims=True)
                valid_rows = row_sums_c[:, 0] > 1e-12
                if int(np.sum(valid_rows)) >= 2:
                    rhos_c_use = rhos_c_raw[valid_rows] / row_sums_c[valid_rows]
                    uniq_t_c = uniq_t_all[active_t_mask][valid_rows]
                else:
                    rhos_c_use = rhos_c_raw / np.maximum(row_sums_c, 1e-15)
                    uniq_t_c = uniq_t_all[active_t_mask]
                is_staggered = len(uniq_t_c) < len(uniq_t_all)
                if (w_cal_c > 0.0 and w_vel_c is not None) or is_staggered or len(comp_list) > 1:
                    wfr_c = solve_unbalanced_wfr_timecourse(
                        rhos_c_use, uniq_t_c, Dc, comp["K_c"], comp["mass_c"], comp["eps_c"],
                        d_glob_wfr, omega_tilt=(w_vel_c if (w_cal_c > 0.0 and w_vel_c is not None) else None),
                    )
                    Pi_list_c = wfr_c["Pi_list"]
                    J_c_hodge = wfr_c["J_wfr"]
                    D_cost_geo_c = wfr_c["D_geo"]
                    t_mean_c = wfr_c["t_mean_lm"]
                    self.growth_lm_[lm_c] = wfr_c["growth_lm"]
                    self.converged_["sinkhorn"] = self.converged_["sinkhorn"] and bool(wfr_c.get("converged", True))
                else:
                    Pi_list_c = [pk[np.ix_(lm_c, lm_c)] for pk in wfr["Pi_list"]]
                    J_c_hodge = wfr["J_wfr"][np.ix_(lm_c, lm_c)]
                    D_cost_geo_c = wfr["D_geo"][np.ix_(lm_c, lm_c)]
            elif omega_c is not None:
                P_c = P_c * np.exp(np.clip(0.5 * omega_c, -6.0, 6.0))
                P_c /= np.maximum(P_c.sum(axis=1, keepdims=True), 1e-30)
                pi_c, st_conv = _stationary_dist(P_c, pi_c)
                self.converged_["stationary"] = self.converged_["stationary"] and st_conv

            has_h1 = h1["n_cycles"] > 0
            # Exact W_e-orthogonal Hodge harmonic-vs-gradient energy test (separates convergent diamonds from cycles!)
            if has_h1 and J_c_hodge is not None:
                e_harm, e_grad = _hodge_harmonic_vs_gradient(J_c_hodge, h1["cocycles"][0], Mc)
                if e_grad > e_harm:
                    has_h1 = False

            core_mask = h1["cycle_core_mask"] if has_h1 else np.zeros(Mc, dtype=bool)
            vp = discover_tips_and_origin(
                op_one, D_geo_c, comp["K_c"], Zc, comp["eps_c"],
                has_h1, core_mask, adj_local=comp.get("adj_local_c"),
            )

            # Pure cycle iff persistent H^1 is active and zero exiting branch tips exist!
            if has_h1 and len(vp["tips"]) == 0 and not has_explicit_root_c:
                self.n_cycles_ += h1["n_cycles"]
                self.theta_lm_[lm_c] = h1["theta"]
                v_cyc, P_cyc = compute_cyclic_velocity(Zc, h1["theta"], edge_mask_c, edge_len_c, comp["eps_bar"])
                self.vel_lm_den_[lm_c] = v_cyc
                self.P_dir_lm_[np.ix_(lm_c, lm_c)] = P_cyc
                self.components_.append({
                    "cid": comp["cid"], "regime": "pure_cycle", "is_static": False,
                    "n_cycles": h1["n_cycles"], "n_roots": 0, "n_terminals": 0,
                    "h1_ratio": round(h1["max_ratio"], 2),
                })
                continue

            explicit_root_lm = None
            if root is not None:
                if isinstance(root, (int, np.integer)):
                    r_idx = int(root)
                    if has_explicit_root_c:
                        g_lm = int(sub["argmax_lm"][r_idx])
                        pos = np.where(lm_c == g_lm)[0]
                        if len(pos) > 0:
                            explicit_root_lm = int(pos[0])
                else:
                    rmask_all = np.asarray(root, dtype=bool)
                    rm_c = rmask_all[cell_c]
                    if rm_c.sum() >= 1:
                        r_lms = sub["argmax_lm"][cell_c[rm_c]]
                        vals_r, cnts_r = np.unique(r_lms, return_counts=True)
                        for g_lm in vals_r[np.argsort(cnts_r)[::-1]]:
                            pos = np.where(lm_c == g_lm)[0]
                            if len(pos) > 0:
                                explicit_root_lm = int(pos[0])
                                break

            tip_basin_c = vp["tip_basin"]
            h_refl_c = vp["h_refl"]
            prom_c = vp["prominence"]

            def _exclude_root_tips(r_lm: int) -> list[int]:
                r_owner = int(tip_basin_c[r_lm])
                kept = []
                for t in vp["tips"]:
                    if t == r_lm:
                        continue
                    if D_geo_c[t, r_lm] < 3.0 * np.sqrt(comp["eps_c"][t] + comp["eps_c"][r_lm]):
                        continue
                    if t == r_owner and float(h_refl_c[r_lm]) >= float(h_refl_c[t] - prom_c[t]):
                        continue
                    kept.append(t)
                return kept if kept else [int(np.argmax(D_geo_c[r_lm]))]

            if explicit_root_lm is not None:
                roots = [explicit_root_lm]
                sinks = _exclude_root_tips(explicit_root_lm)
                orient_ok = True
            elif has_time and time_has_flux and not has_h1 and rhos_c_use is not None:
                delta_lms_c = float((1.0 / np.pi) * np.sqrt(2.0 * comp["d_c"] / max(comp["mu1"], 1e-6)))
                roots, sinks = find_timecourse_roots_and_sinks(rhos_c_use, Dc, comp["eps_c"], delta_lms=delta_lms_c)
                orient_ok = True
            elif has_h1 or explicit_pot_lm is not None or shannon_pot_lm is not None or omega_c is not None:
                pot_use = explicit_pot_lm[lm_c] if explicit_pot_lm is not None else (
                    None if shannon_pot_lm is None else shannon_pot_lm[lm_c]
                )
                p_cnt = sub["pot_cell_cnt"][lm_c] if sub.get("pot_cell_cnt") is not None else None
                p_sum = sub["pot_cell_sum"][lm_c] if sub.get("pot_cell_sum") is not None else None
                p_sq = sub["pot_cell_sq"][lm_c] if sub.get("pot_cell_sq") is not None else None
                t_cnt = sub["time_cell_cnt"][lm_c] if (t_mean_c is not None and sub.get("time_cell_cnt") is not None) else None
                t_sum = sub["time_cell_sum"][lm_c] if (t_mean_c is not None and sub.get("time_cell_sum") is not None) else None
                t_sq = sub["time_cell_sq"][lm_c] if (t_mean_c is not None and sub.get("time_cell_sq") is not None) else None
                roots, sinks, orient_ok = partition_tips_by_prior(
                    vp["tips"], D_geo_c, op_one["P"], has_h1, core_mask,
                    t_mean_lm=t_mean_c, potency_lm=pot_use, omega_ext=omega_c,
                    pot_cell_cnt=p_cnt, pot_cell_sum=p_sum, pot_cell_sq=p_sq,
                    time_cell_cnt=t_cnt, time_cell_sum=t_sum, time_cell_sq=t_sq,
                    n_comps=n_comps_tot,
                )
            else:
                hub = vp["tensor_origin"]
                roots = [hub]
                sinks = _exclude_root_tips(hub)
                orient_ok = False

            tpt = solve_tpt_and_pseudotime(
                P_c, pi_c, D_geo_c, edge_mask_c, edge_len_c, roots, sinks, Zc,
                t_mean_lm=t_mean_c if (has_time and time_has_flux) else None,
                D_cost_geo=D_cost_geo_c,
                op_local=op_one,
                branch_offset=fate_offset,
                Pi_list=Pi_list_c,
                rhos_c=rhos_c_use,
            )
            fate_offset += tpt["fate_probs"].shape[1]
            self.phi_lm_[lm_c] = tpt["pseudotime"]
            self.entropy_lm_[lm_c] = tpt["fate_entropy"]
            self.vel_lm_den_[lm_c] = tpt["velocity_lm"]
            self.branch_lm_[lm_c] = tpt["branch_lm"]
            self.P_dir_lm_[np.ix_(lm_c, lm_c)] = tpt["P_dir_lm"]

            if has_h1:
                self.n_cycles_ += h1["n_cycles"]
                self.theta_lm_[lm_c[core_mask]] = h1["theta"][core_mask]
                v_cyc, P_cyc = compute_cyclic_velocity(Zc, h1["theta"], edge_mask_c, edge_len_c, comp["eps_bar"])
                self.vel_lm_den_[lm_c[core_mask]] = v_cyc[core_mask]
                for loc_i in np.where(core_mask)[0]:
                    self.P_dir_lm_[lm_c[loc_i], lm_c] = P_cyc[loc_i]

            if not has_h1:
                self.roots_lm_.extend([int(lm_c[r]) for r in roots])
            else:
                self.roots_lm_.append(int(lm_c[roots[0]]))
            self.terminals_lm_.extend([int(lm_c[s]) for s in sinks])
            fate_blocks.append((lm_c, tpt["fate_probs"]))
            self.components_.append({
                "cid": comp["cid"], "regime": "cycle_to_branch" if has_h1 else "acyclic",
                "is_static": False, "n_cycles": h1["n_cycles"] if has_h1 else 0,
                "n_roots": 1 if has_h1 else len(roots), "n_terminals": len(sinks),
                "orientation_identifiable": bool(orient_ok),
                "h1_ratio": round(h1["max_ratio"], 2),
            })

        total_fates = sum(fb.shape[1] for _, fb in fate_blocks)
        self.fate_lm_ = np.zeros((M, total_fates), dtype=np.float64)
        col = 0
        for lm_b, fb in fate_blocks:
            k_b = fb.shape[1]
            self.fate_lm_[lm_b, col : col + k_b] = fb
            col += k_b

        if gd["r_gd"] > 0:
            self.vel_lm_orig_ = (self.vel_lm_den_ @ gd["V_r"].T) * float(gd["rms_scale"])
        else:
            self.vel_lm_orig_ = np.zeros((M, D), dtype=np.float64)

        lifted = nystrom_lift_streaming(
            sub["X_den"], Z, sub["eps_a"],
            fields_1d={
                "pseudotime": self.phi_lm_,
                "fate_entropy": self.entropy_lm_,
                "growth_rate": self.growth_lm_,
                "is_static_prob": self.static_lm_.astype(np.float64),
            },
            fields_2d={
                "fate_probs": self.fate_lm_,
                "velocity": self.vel_lm_orig_,
            },
            theta_lm=self.theta_lm_ if self.n_cycles_ > 0 else None,
            device=sub["device"],
        )

        self.pseudotime_ = lifted["pseudotime"]
        self.cyclic_phase_ = lifted.get("cyclic_phase", np.full(N, np.nan, dtype=np.float64))
        self.fate_probs_ = lifted["fate_probs"]
        self.fate_entropy_ = lifted["fate_entropy"]
        self.growth_rate_ = lifted["growth_rate"]
        self.velocity_ = lifted["velocity"]
        self.is_static_ = lifted["is_static_prob"] > 0.5
        # Strictly zero velocity on static cells in both fit() and transform()
        self.velocity_[self.is_static_] = 0.0
        self.branch_labels_ = self.branch_lm_[sub["argmax_lm"]]
        self.abstained_ = bool(np.all(self.is_static_))
        self.roots_ = np.array([sub["lm_idx"][r] for r in self.roots_lm_], dtype=int)
        self.terminals_ = np.array([sub["lm_idx"][t] for t in self.terminals_lm_], dtype=int)
        self.n_roots_ = len(self.roots_)
        self.n_terminals_ = len(self.terminals_)
        self.n_fates_ = total_fates
        self.branchpoints_ = np.array([], dtype=int)
        if total_fates >= 2:
            ent_max = float(np.nanmax(self.entropy_lm_)) if len(self.entropy_lm_) > 0 else 0.0
            if ent_max > 0.1:
                bp_lm = np.where((self.branch_lm_ == 0) & (self.entropy_lm_ >= 0.5 * ent_max))[0]
                self.branchpoints_ = np.array([sub["lm_idx"][b] for b in bp_lm], dtype=int)
        self.branch_graph_ = {"n_roots": self.n_roots_, "n_terminals": self.n_terminals_, "n_cycles": self.n_cycles_}
        self.is_fitted_ = True
        return self

    def summary(self) -> dict:
        """Return a compact topology, convergence, and regime summary dictionary."""
        if not self.is_fitted_:
            raise RuntimeError("Call fit() before summary().")
        return {
            "n_cells": int(self.sub_["N"]),
            "n_landmarks": int(self.sub_["M"]),
            "n_components": int(len(self.components_)),
            "n_cycles": int(self.n_cycles_),
            "n_roots": int(self.n_roots_),
            "n_terminals": int(self.n_terminals_),
            "n_fates": int(self.n_fates_),
            "abstained": bool(self.abstained_),
            "static_fraction": float(np.mean(self.is_static_)),
            "converged": dict(self.converged_),
            "components": list(self.components_),
        }

    def transform(self, X_new) -> dict:
        """
        Streaming O(N_new * M) out-of-sample Nystrom pushforward (zero refit drift)
        with leave-self-out finite-sample conformal in-distribution p-value p_id.
        """
        if not self.is_fitted_:
            raise RuntimeError("Call fit() before transform().")
        if not _is_lazy_matrix(X_new):
            X_new = np.asarray(X_new)
        N_new, _ = _validate_matrix_streaming(X_new, name="X_new", expected_cols=self.sub_["D"], min_rows=1)

        gd = self.sub_["gd"]
        rms = float(gd["rms_scale"])
        if gd["r_gd"] > 0 and rms > 0.0:
            proj = gd["V_r"] * (gd["shrink"] / rms)[None, :]
            X_den_new = _project_linear_streaming(X_new, gd["mean"], proj, device=self.sub_["device"])
        else:
            X_den_new = np.zeros((N_new, self.sub_["Z"].shape[1]), dtype=np.float64)

        lifted = nystrom_lift_streaming(
            X_den_new, self.sub_["Z"], self.sub_["eps_a"],
            fields_1d={
                "pseudotime": self.phi_lm_,
                "fate_entropy": self.entropy_lm_,
                "growth_rate": self.growth_lm_,
                "is_static_prob": self.static_lm_.astype(np.float64),
            },
            fields_2d={
                "fate_probs": self.fate_lm_,
                "velocity": self.vel_lm_orig_,
            },
            theta_lm=self.theta_lm_ if self.n_cycles_ > 0 else None,
            device=self.sub_["device"],
        )
        z_ref = self.sub_["z_sorted"]
        z_new = lifted["z_cell"]
        ranks = np.searchsorted(z_ref, z_new, side="right")
        p_id = (1.0 + ranks) / (float(len(z_ref)) + 1.0)
        branch_new = self.branch_lm_[lifted["argmax_lm"]]
        is_static_new = lifted["is_static_prob"] > 0.5
        vel_new = lifted["velocity"]
        vel_new[is_static_new] = 0.0

        return {
            "pseudotime": lifted["pseudotime"],
            "cyclic_phase": lifted.get("cyclic_phase", np.full(N_new, np.nan, dtype=np.float64)),
            "fate_probs": lifted["fate_probs"],
            "fate_entropy": lifted["fate_entropy"],
            "growth_rate": lifted["growth_rate"],
            "velocity": vel_new,
            "is_static": is_static_new,
            "branch_labels": branch_new,
            "p_id": p_id,
        }

    def driver_genes(
        self,
        expr,
        gene_names: Optional[list[str]] = None,
        top_n: int = 20,
    ) -> dict:
        """Identify early bifurcation-switch driver genes with decision-zone trend subtraction, p-values, and BH-FDR."""
        if not self.is_fitted_:
            raise RuntimeError("Call fit() before driver_genes().")
        scores, pvals, qvals = score_switch_genes(
            expr, self.sub_["argmax_lm"], self.phi_lm_, self.fate_lm_, return_stats=True,
        )
        return {
            "scores": scores,
            "p_values": pvals,
            "q_values": qvals,
            "top_genes": rank_driver_genes(scores, gene_names=gene_names, top_n=top_n),
        }
