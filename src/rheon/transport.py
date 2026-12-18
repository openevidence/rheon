"""
Geodesic Entropic Unbalanced Transport (WFR / Schrodinger Bridge) and
Velocity Prior Calibration for Rheon v0.6.0.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.sparse.linalg import eigsh


def sparse_local_graph(
    D_mat: np.ndarray,
    K_mat: np.ndarray,
    adj_local: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the MST-augmented local tangent graph and compute intrinsic geodesic
    shortest-path distances D_geo (continuously uniting connected manifolds and
    disjoint-support temporal leaps without any hard metric switch).
    """
    M = D_mat.shape[0]
    mst = minimum_spanning_tree(D_mat).toarray()
    mst_mask = (mst + mst.T) > 0
    if adj_local is not None:
        mask = adj_local | mst_mask
    else:
        mask = (K_mat >= (1.0 / max(M, 2))) & (~np.eye(M, dtype=bool))
        mask = mask | mst_mask
    edge_len = D_mat.copy()
    D_geo = shortest_path(sp.csr_matrix(np.where(mask, edge_len, 0.0)), directed=False)
    return mask, edge_len, D_geo


def solve_unbalanced_wfr_timecourse(
    rhos: np.ndarray,
    uniq_t: np.ndarray,
    D_ZZ: np.ndarray,
    K_sym: np.ndarray,
    mass: np.ndarray,
    eps_a: np.ndarray,
    d_global: float,
    adj_local: Optional[np.ndarray] = None,
    omega_tilt: Optional[np.ndarray] = None,
) -> dict:
    """
    Chizat-stabilized BLAS + exact log-domain fallback Geodesic Entropic Unbalanced Transport
    across T >= 2 timepoints. Uses a single unified inter-slice manifold-geodesic ground cost
    C = D_wfr^2 and the mesh-invariant Liero-Mielke-Savare length scale delta_* = (1/pi)*sqrt(2*d/mu_1).
    """
    T, M = rhos.shape
    eps_bar = float(np.average(eps_a, weights=mass))
    mst_max = float(minimum_spanning_tree(D_ZZ).max())
    eps_bridge = max(eps_bar, (mst_max ** 2) / (4.0 * np.log(max(M, 2))))
    K_br = np.exp(-(D_ZZ ** 2) / (4.0 * eps_bridge))
    q_br = np.maximum(K_br @ mass, 1e-30)
    K1 = K_br / np.outer(q_br, q_br)
    P1 = K1 * mass[None, :]
    P1 /= np.maximum(P1.sum(axis=1, keepdims=True), 1e-30)
    pi1 = mass * (K1 * mass[None, :]).sum(axis=1)
    pi1 /= pi1.sum()
    sp1 = np.sqrt(pi1)
    S1 = (sp1[:, None] * P1) / (sp1[None, :] + 1e-30)
    S1 = 0.5 * (S1 + S1.T)
    if M > 300:
        try:
            v0_tr = np.ones(M, dtype=np.float64) / np.sqrt(float(M))
            ev1 = np.sort(eigsh(S1, k=4, which="LA", v0=v0_tr, maxiter=2000, return_eigenvectors=False))[::-1]
        except Exception:
            ev1 = np.sort(eigh(S1, eigvals_only=True))[::-1]
    else:
        ev1 = np.sort(eigh(S1, eigvals_only=True))[::-1]
    mu1_glob = max(float((1.0 - ev1[1]) / max(eps_bridge, 1e-12)) if len(ev1) > 1 else 1.0, 1e-6)
    delta_lms = float((1.0 / np.pi) * np.sqrt(2.0 * d_global / mu1_glob))

    # Unified inter-slice manifold-geodesic WFR ground cost C = D_wfr^2 (zero is_disjoint cliff!):
    # Local manifold edges preserve curved geodesic arms, while direct nearest-neighbor inter-slice
    # links between consecutive timepoints (t_k -> t_{k+1}) connect separated temporal islands symmetrically.
    adj_loc = K_sym >= np.exp(-2.0)
    np.fill_diagonal(adj_loc, False)
    adj_wfr = adj_loc.copy()
    for k in range(T - 1):
        src_m = np.where(rhos[k] > 1e-9)[0]
        dst_m = np.where(rhos[k + 1] > 1e-9)[0]
        if len(src_m) > 0 and len(dst_m) > 0:
            D_sd = D_ZZ[np.ix_(src_m, dst_m)]
            for idx_i, a in enumerate(src_m):
                b = int(dst_m[int(np.argmin(D_sd[idx_i]))])
                adj_wfr[a, b] = adj_wfr[b, a] = True
            for idx_j, b in enumerate(dst_m):
                a = int(src_m[int(np.argmin(D_sd[:, idx_j]))])
                adj_wfr[a, b] = adj_wfr[b, a] = True
    mst_wfr = minimum_spanning_tree(D_ZZ).toarray() > 0
    adj_wfr = adj_wfr | mst_wfr | mst_wfr.T
    D_wfr = shortest_path(sp.csr_matrix(np.where(adj_wfr, D_ZZ, 0.0)), directed=False)
    C_cost = D_wfr ** 2
    eps_ent = 2.0 * eps_bar
    tau_fr = delta_lms ** 2

    Pi_total = np.zeros((M, M), dtype=np.float64)
    Pi_list: list[np.ndarray] = []
    all_converged = True
    growth_num = np.zeros(M, dtype=np.float64)
    growth_den = np.zeros(M, dtype=np.float64)
    dts = np.maximum(np.diff(np.asarray(uniq_t, dtype=np.float64)), 1e-12)
    dt_med = float(np.median(dts)) if len(dts) > 0 else 1.0
    tilt_clipped = np.clip(0.5 * omega_tilt, -6.0, 6.0) if omega_tilt is not None else None
    prev_eps_k = -1.0
    K_log = None
    K_shift = 0.0
    K_base = None
    lam_ub = tau_fr / (tau_fr + eps_ent)

    for k in range(T - 1):
        dt = float(dts[k])
        eps_k = max(eps_ent * (dt / dt_med), 1e-12)
        if K_log is None or abs(eps_k - prev_eps_k) > 1e-12 * max(eps_k, 1.0):
            lam_ub = tau_fr / (tau_fr + eps_k)
            K_log = -C_cost / eps_k
            if tilt_clipped is not None:
                K_log = K_log + tilt_clipped
            K_shift = float(np.max(K_log))
            K_base = np.exp(np.clip(K_log - K_shift, -700.0, 0.0))
            prev_eps_k = eps_k
        a_k = np.maximum(rhos[k], 1e-30)
        b_k = np.maximum(rhos[k + 1], 1e-30)
        log_a = np.log(a_k)
        log_b = np.log(b_k)

        # Chizat-stabilized BLAS Sinkhorn with automatic fallback to exact log-domain Sinkhorn
        alpha_l = np.zeros(M, dtype=np.float64)
        beta_l = np.zeros(M, dtype=np.float64)
        u_sc = np.ones(M, dtype=np.float64)
        v_sc = np.ones(M, dtype=np.float64)
        K_cur = K_base
        K_cur_shift = K_shift
        n_absorb = 0
        use_log_fallback = False
        just_absorbed = False

        step_conv = False
        for _ in range(500):
            Kv = K_cur @ v_sc
            if not np.all(np.isfinite(Kv)) or np.min(Kv) <= 1e-250:
                use_log_fallback = True
                break
            exp_u = -(1.0 - lam_ub) * alpha_l - lam_ub * K_cur_shift
            if np.max(np.abs(exp_u)) > 600.0:
                use_log_fallback = True
                break
            u_new = ((a_k / Kv) ** lam_ub) * np.exp(exp_u)
            if not np.all(np.isfinite(u_new)) or np.max(u_new) > 1e100 or np.min(u_new) < 1e-100:
                n_absorb += 1
                if n_absorb > 8:
                    use_log_fallback = True
                    break
                alpha_l = alpha_l + np.log(np.maximum(u_sc, 1e-300))
                beta_l = beta_l + np.log(np.maximum(v_sc, 1e-300))
                L_abs = K_log + alpha_l[:, None] + beta_l[None, :]
                K_cur_shift = float(np.max(L_abs))
                K_cur = np.exp(L_abs - K_cur_shift)
                u_sc = np.ones(M, dtype=np.float64)
                v_sc = np.ones(M, dtype=np.float64)
                just_absorbed = True
                continue
            Ktu = K_cur.T @ u_new
            if not np.all(np.isfinite(Ktu)) or np.min(Ktu) <= 1e-250:
                use_log_fallback = True
                break
            exp_v = -(1.0 - lam_ub) * beta_l - lam_ub * K_cur_shift
            if np.max(np.abs(exp_v)) > 600.0:
                use_log_fallback = True
                break
            v_new = ((b_k / Ktu) ** lam_ub) * np.exp(exp_v)
            if not np.all(np.isfinite(v_new)) or np.max(v_new) > 1e100 or np.min(v_new) < 1e-100:
                n_absorb += 1
                if n_absorb > 8:
                    use_log_fallback = True
                    break
                alpha_l = alpha_l + np.log(np.maximum(u_sc, 1e-300))
                beta_l = beta_l + np.log(np.maximum(v_sc, 1e-300))
                L_abs = K_log + alpha_l[:, None] + beta_l[None, :]
                K_cur_shift = float(np.max(L_abs))
                K_cur = np.exp(L_abs - K_cur_shift)
                u_sc = np.ones(M, dtype=np.float64)
                v_sc = np.ones(M, dtype=np.float64)
                just_absorbed = True
                continue
            rel_err = float(np.max(np.abs(np.log(u_new) - np.log(u_sc))))
            u_sc, v_sc = u_new, v_new
            if not just_absorbed and rel_err < 1e-5:
                step_conv = True
                break
            just_absorbed = False

        if use_log_fallback:
            u = np.zeros(M, dtype=np.float64)
            v = np.zeros(M, dtype=np.float64)
            for _ in range(500):
                u_prev = u
                M_u = K_log + v[None, :]
                m_u = np.max(M_u, axis=1)
                lse_u = m_u + np.log(np.sum(np.exp(M_u - m_u[:, None]), axis=1) + 1e-300)
                u = lam_ub * (log_a - lse_u)
                M_v = K_log + u[:, None]
                m_v = np.max(M_v, axis=0)
                lse_v = m_v + np.log(np.sum(np.exp(M_v - m_v[None, :]), axis=0) + 1e-300)
                v = lam_ub * (log_b - lse_v)
                if np.max(np.abs(u - u_prev)) < 1e-5:
                    step_conv = True
                    break
            log_Pi = K_log + u[:, None] + v[None, :]
        else:
            u_tot = alpha_l + np.log(u_sc)
            v_tot = beta_l + np.log(v_sc)
            log_Pi = K_log + u_tot[:, None] + v_tot[None, :]

        all_converged = all_converged and step_conv
        Pi_k = np.exp(log_Pi - np.max(log_Pi))
        Pi_k /= (Pi_k.sum() + 1e-30)
        Pi_list.append(Pi_k)
        Pi_total += Pi_k
        # Exact symmetric unbalanced WFR log-growth rate across BOTH outgoing t_k and incoming t_{k+1}
        # marginals (so final-timepoint proliferating/apoptotic arms receive exact WFR growth instead of 0!)
        m_out = Pi_k.sum(axis=1)
        g_out = np.log((m_out + 1e-12) / (rhos[k] + 1e-12)) / dt
        growth_num += rhos[k] * g_out
        growth_den += rhos[k]
        # Terminal slice t_{T-1} has no outgoing transition; inherit exact WFR pushforward growth
        if k == T - 2:
            m_in = Pi_k.sum(axis=0)
            g_arr = (Pi_k.T @ g_out) / np.maximum(m_in, 1e-30)
            w_in = rhos[k + 1] * (m_in > 1e-12)
            growth_num += w_in * g_arr
            growth_den += w_in

    growth_lm = growth_num / np.maximum(growth_den, 1e-12)
    growth_lm -= np.average(growth_lm, weights=mass)

    J_wfr = Pi_total - Pi_total.T
    div_J = J_wfr.sum(axis=1)
    pi_floor = 1e-9 * float(np.max(Pi_total) + 1e-30)
    omega = np.log((Pi_total + pi_floor) / (Pi_total.T + pi_floor))
    t_mean_lm = (uniq_t[:, None] * rhos).sum(axis=0) / np.maximum(rhos.sum(axis=0), 1e-15)

    # Smooth transport kernel regularized by vanishing local diffusion on zero-outflow terminal states
    out_mass = Pi_total.sum(axis=1)
    P_loc = K_sym * mass[None, :]
    P_loc /= np.maximum(P_loc.sum(axis=1, keepdims=True), 1e-30)
    mean_out = float(np.mean(out_mass)) + 1e-30
    alpha_fwd = out_mass / (out_mass + mean_out * 1e-2)
    P_wfr_row = Pi_total / np.maximum(out_mass[:, None], 1e-30)
    P_fwd = alpha_fwd[:, None] * P_wfr_row + (1.0 - alpha_fwd[:, None]) * P_loc

    return {
        "Pi_total": Pi_total, "Pi_list": Pi_list, "J_wfr": J_wfr, "omega": omega,
        "growth_lm": growth_lm, "div_J": div_J, "t_mean_lm": t_mean_lm,
        "rhos": rhos, "uniq_t": uniq_t, "D_geo": D_wfr,
        "delta_lms": delta_lms, "eps_bridge": eps_bridge,
        "P_bridge": P1, "P_fwd": P_fwd, "converged": bool(all_converged),
    }


def find_timecourse_roots_and_sinks(
    rhos: np.ndarray,
    D_ZZ: np.ndarray,
    eps_a: np.ndarray,
    delta_lms: Optional[float] = None,
) -> tuple[list[int], list[int]]:
    """
    Spectral-scale 0-D Morse superlevel mode discovery at t_0 (roots) and t_{T-1} (sinks).
    Uses the mesh-invariant Liero-Mielke-Savare length delta_* for mode separation
    (zero global diameter heuristics).
    """
    from .tpt import morse_superlevel_peaks

    M = D_ZZ.shape[0]
    eps_geom = np.sqrt(np.outer(eps_a, eps_a))
    K_loc = np.exp(-(D_ZZ ** 2) / (4.0 * np.maximum(eps_geom, 1e-12)))
    adj_t = (K_loc >= np.exp(-2.0)) & (~np.eye(M, dtype=bool))
    P_sm = np.where(adj_t, K_loc, 0.0)
    P_sm /= np.maximum(P_sm.sum(axis=1, keepdims=True), 1e-30)

    sep_spec = 0.5 * float(delta_lms) if (delta_lms is not None and delta_lms > 0.0) else 0.0
    D_loc_graph = shortest_path(sp.csr_matrix(np.where(adj_t, D_ZZ, 0.0)), directed=False)

    def _find_modes(rho_vec: np.ndarray) -> list[int]:
        rho_sm = rho_vec.copy()
        for _ in range(4):
            rho_sm = P_sm @ rho_sm
        cand_peaks, prom_r, _ = morse_superlevel_peaks(rho_sm, adj_t, rel_prom_min=0.25)
        rho_max = float(np.max(rho_sm)) + 1e-30
        modes = []
        for a in cand_peaks:
            if prom_r[a] < 0.05 * rho_max:
                continue
            if any(D_loc_graph[a, b] < max(sep_spec, 3.0 * np.sqrt(eps_a[a] + eps_a[b])) for b in modes):
                continue
            modes.append(a)
        return modes if modes else [int(np.argmax(rho_sm))]

    roots = _find_modes(rhos[0])
    sinks = [s for s in _find_modes(rhos[-1]) if all(D_loc_graph[s, r] >= max(sep_spec, 3.0 * np.sqrt(eps_a[s] + eps_a[r])) for r in roots)]
    if not sinks:
        sinks = [int(np.argmax(np.min(D_ZZ[:, roots], axis=1) * rhos[-1]))]
    return roots, sinks


def calibrate_velocity_prior(
    Zc: np.ndarray,
    vel_lm: np.ndarray,
    vel_den_cells: np.ndarray,
    argmax_lm_cells: np.ndarray,
    lm_c: np.ndarray,
    Kc: np.ndarray,
    eps_c: np.ndarray,
    omega_time: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, float]:
    """
    Tangent-projected 1-form for an optional external velocity prior, calibrated continuously:
    - When temporal transport omega_time is present: positive-part cosine alignment max(0, cos)^2.
    - Without time labels: within-landmark signal-to-noise shrinkage max(0, 1 - sigma_within^2 / sigma_total^2).
    """
    Mc = Zc.shape[0]
    # Exact algebraic decomposition without allocating 3 dense (Mc, Mc, r) tensors:
    # (z_j - z_i) . (v_i + v_j)/2 = 0.5 * (z_j.v_i - z_i.v_i + z_j.v_j - z_i.v_j)
    # Computed via 2 BLAS GEMMs in O(Mc^2) memory instead of O(Mc^2 * r)!
    zv_diag = np.sum(Zc * vel_lm, axis=1)
    proj_ij = 0.5 * ((vel_lm @ Zc.T) - (Zc @ vel_lm.T) + zv_diag[None, :] - zv_diag[:, None])
    eps_g = np.sqrt(np.outer(eps_c, eps_c))
    omega_vel = proj_ij / (2.0 * np.maximum(eps_g, 1e-12))
    omega_vel = 0.5 * (omega_vel - omega_vel.T)

    if omega_time is not None:
        mask = (Kc > 1e-4) & (~np.eye(Mc, dtype=bool))
        a = np.asarray(omega_vel[mask], dtype=np.float64)
        b = np.asarray(omega_time[mask], dtype=np.float64)
        if a.size == 0 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return np.zeros((Mc, Mc), dtype=np.float64), 0.0
        max_a = float(np.max(np.abs(a)))
        max_b = float(np.max(np.abs(b)))
        if max_a <= 0.0 or max_b <= 0.0:
            return np.zeros((Mc, Mc), dtype=np.float64), 0.0
        a_s = a / max_a
        b_s = b / max_b
        norm_a = float(np.linalg.norm(a_s))
        norm_b = float(np.linalg.norm(b_s))
        if norm_a <= 0.0 or norm_b <= 0.0:
            return np.zeros((Mc, Mc), dtype=np.float64), 0.0
        cos_agree = float(np.clip(np.dot(a_s / norm_a, b_s / norm_b), -1.0, 1.0))
        w = max(0.0, cos_agree) ** 2
        return w * omega_vel, float(w)

    # Filter strictly to cells assigned to landmarks inside this component (never corrupting landmark 0!)
    lm_map = {int(g): idx for idx, g in enumerate(lm_c)}
    valid_cells = np.array([int(g) in lm_map for g in argmax_lm_cells], dtype=bool)
    if valid_cells.sum() < 2:
        return np.zeros((Mc, Mc), dtype=np.float64), 0.0
    local_ids = np.array([lm_map[int(g)] for g in argmax_lm_cells[valid_cells]], dtype=int)
    v_sub = np.asarray(vel_den_cells[valid_cells], dtype=np.float64)
    v_lm = np.asarray(vel_lm, dtype=np.float64)
    if not (np.all(np.isfinite(v_sub)) and np.all(np.isfinite(v_lm))):
        return np.zeros((Mc, Mc), dtype=np.float64), 0.0
    max_sub = float(np.max(np.abs(v_sub)))
    max_lm = float(np.max(np.abs(v_lm)))
    if max_sub <= 0.0 or max_lm <= 0.0:
        return np.zeros((Mc, Mc), dtype=np.float64), 0.0
    v_scale = max(max_sub, max_lm)
    v_sub_s = v_sub / v_scale
    v_lm_s = v_lm / v_scale
    sig_var = float(np.mean(np.sum(v_lm_s ** 2, axis=1)))
    if sig_var <= 0.0 or not np.isfinite(sig_var):
        return np.zeros((Mc, Mc), dtype=np.float64), 0.0
    resid = v_sub_s - v_lm_s[local_ids]
    resid_var = float(np.mean(np.sum(resid ** 2, axis=1)))
    n_eff = max(1.0, float(len(v_sub_s)) / max(Mc, 1))
    w = float(max(0.0, 1.0 - (resid_var / n_eff) / sig_var))
    return w * omega_vel, w
