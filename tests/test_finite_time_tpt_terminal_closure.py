"""Regression tests for absorbing terminal-sink consistency in finite-time TPT."""
from __future__ import annotations

import numpy as np
import pytest

from rheon.tpt import _solve_singleton_committors, solve_tpt_and_pseudotime


def _star_geometry(n_sinks: int):
    """Build a (1 + n_sinks)-node star centered at landmark 0."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_sinks, endpoint=False)
    tips = np.column_stack([np.cos(angles), np.sin(angles)])
    Zc = np.vstack([np.zeros((1, 2), dtype=np.float64), tips])
    Mc = n_sinks + 1
    edge_mask = np.zeros((Mc, Mc), dtype=bool)
    edge_mask[0, 1:] = True
    edge_mask[1:, 0] = True
    edge_len = np.linalg.norm(Zc[:, None, :] - Zc[None, :, :], axis=-1)
    D_geo = np.full((Mc, Mc), 2.0, dtype=np.float64)
    np.fill_diagonal(D_geo, 0.0)
    D_geo[0, 1:] = 1.0
    D_geo[1:, 0] = 1.0
    return Zc, edge_mask, edge_len, D_geo


def test_finite_time_tpt_symmetric_star_and_terminal_dwell_invariance():
    """Exact 3-node star: terminal sink absorption fixes 41/60 bias, branch flip, and dwell discontinuity."""
    Zc, edge_mask, edge_len, D_geo = _star_geometry(2)
    P = np.array(
        [
            [0.5, 0.25, 0.25],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
        ],
        dtype=np.float64,
    )
    pi = np.array([0.5, 0.25, 0.25], dtype=np.float64)
    rho0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    rho1 = np.array([0.0, 0.8, 0.2], dtype=np.float64)
    Pi0 = np.zeros((3, 3), dtype=np.float64)
    Pi0[0, :] = rho1

    res_t2 = solve_tpt_and_pseudotime(
        P, pi, D_geo, edge_mask, edge_len, [0], [1, 2], Zc,
        op_local={"P": P}, Pi_list=[Pi0], rhos_c=np.vstack([rho0, rho1]),
    )
    np.testing.assert_allclose(res_t2["fate_probs"][0], [0.8, 0.2], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(res_t2["fate_probs"][[1, 2]], np.eye(2), rtol=0.0, atol=1e-12)
    assert int(res_t2["branch_lm"][0]) == 1

    # Appending a zero-dynamics terminal dwell step Pi_1 = diag(rho_1) must leave hub fates & branch invariant
    res_t3 = solve_tpt_and_pseudotime(
        P, pi, D_geo, edge_mask, edge_len, [0], [1, 2], Zc,
        op_local={"P": P}, Pi_list=[Pi0, np.diag(rho1)], rhos_c=np.vstack([rho0, rho1, rho1]),
    )
    np.testing.assert_allclose(res_t3["fate_probs"], res_t2["fate_probs"], rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(res_t3["branch_lm"], res_t2["branch_lm"])

    # Reversing sink order must permute columns equivariantly
    res_rev = solve_tpt_and_pseudotime(
        P, pi, D_geo, edge_mask, edge_len, [0], [2, 1], Zc,
        op_local={"P": P}, Pi_list=[Pi0], rhos_c=np.vstack([rho0, rho1]),
    )
    np.testing.assert_allclose(res_rev["fate_probs"], res_t2["fate_probs"][:, ::-1], rtol=0.0, atol=1e-12)


def test_finite_time_tpt_asymmetric_star_no_dominant_fate_reversal():
    """Asymmetric reversible background must not reverse a 52/48 terminal transport split at the hub."""
    Zc, edge_mask, edge_len, D_geo = _star_geometry(2)
    P = np.array(
        [
            [0.5, 0.05, 0.45],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
        ],
        dtype=np.float64,
    )
    pi = np.array([0.5, 0.05, 0.45], dtype=np.float64)
    rho0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    rho1 = np.array([0.0, 0.52, 0.48], dtype=np.float64)
    Pi0 = np.zeros((3, 3), dtype=np.float64)
    Pi0[0, :] = rho1

    res = solve_tpt_and_pseudotime(
        P, pi, D_geo, edge_mask, edge_len, [0], [1, 2], Zc,
        op_local={"P": P}, Pi_list=[Pi0], rhos_c=np.vstack([rho0, rho1]),
    )
    np.testing.assert_allclose(res["fate_probs"][0], [0.52, 0.48], rtol=0.0, atol=1e-12)
    assert int(np.argmax(res["fate_probs"][0])) == 0


def test_finite_time_tpt_mixed_terminal_k3_early_hit_and_zero_occ_preservation():
    """Preserve soft Robin continuation on terminal nonsinks, zero-occupancy fallback, early-hit absorption, and K=3."""
    Zc, edge_mask, edge_len, D_geo = _star_geometry(3)
    # 4-node star (hub=0, sinks=[1, 2, 3]) + 1 extra transient nonsink node 4 connected to hub 0
    Zc = np.vstack([Zc, np.array([[0.0, 0.5]], dtype=np.float64)])
    Mc = 5
    edge_mask_5 = np.zeros((Mc, Mc), dtype=bool)
    edge_mask_5[:4, :4] = edge_mask
    edge_mask_5[0, 4] = edge_mask_5[4, 0] = True
    edge_len_5 = np.linalg.norm(Zc[:, None, :] - Zc[None, :, :], axis=-1)
    D_geo_5 = np.full((Mc, Mc), 2.0, dtype=np.float64)
    np.fill_diagonal(D_geo_5, 0.0)
    D_geo_5[0, 1:] = edge_len_5[0, 1:]
    D_geo_5[1:, 0] = edge_len_5[1:, 0]
    for i in range(1, Mc):
        for j in range(1, Mc):
            if i != j:
                D_geo_5[i, j] = D_geo_5[i, 0] + D_geo_5[0, j]

    # Reversible transition matrix with asymmetric sink weights and zero-occupancy node 4
    w = np.zeros((Mc, Mc), dtype=np.float64)
    for j, wj in ((1, 0.1), (2, 0.3), (3, 0.6), (4, 0.2)):
        w[0, j] = w[j, 0] = wj
    deg = w.sum(axis=1)
    P = 0.5 * np.eye(Mc) + 0.5 * (w / deg[:, None])
    pi = deg / deg.sum()
    sinks = [1, 2, 3]
    q_eq = _solve_singleton_committors(P, sinks, edge_mask=edge_mask_5, pi=pi, op_local={"P": P})

    # T=3 slices:
    # Slice 0 -> 1: hub sends 0.5 to sink 1 (early hit) and 0.5 stays at hub
    # Slice 1 -> 2: sink 1 moves away to sink 2 (must STILL absorb at sink 1 on slice 1!);
    #               hub sends 0.3 to sink 2, 0.1 to sink 3, and 0.1 remains at nonsink hub 0
    # Node 4 has zero occupancy throughout (must retain exact q_eq[4] fallback).
    Pi0 = np.zeros((Mc, Mc), dtype=np.float64)
    Pi0[0, 1] = 0.5
    Pi0[0, 0] = 0.5
    Pi1 = np.zeros((Mc, Mc), dtype=np.float64)
    Pi1[1, 2] = 0.5
    Pi1[0, 2] = 0.3
    Pi1[0, 3] = 0.1
    Pi1[0, 0] = 0.1
    rho0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    rho1 = np.array([0.5, 0.5, 0.0, 0.0, 0.0])
    rho2 = np.array([0.1, 0.0, 0.8, 0.1, 0.0])
    rhos = np.vstack([rho0, rho1, rho2])

    res = solve_tpt_and_pseudotime(
        P, pi, D_geo_5, edge_mask_5, edge_len_5, [0], sinks, Zc,
        op_local={"P": P}, Pi_list=[Pi0, Pi1], rhos_c=rhos,
    )
    # Exact analytic backward recursion at hub 0:
    # q_2[0] = q_eq[0] (soft nonsink), q_2[sinks] = I_3
    # q_1[0] = 0.2 * q_eq[0] + 0.6 * e_1 + 0.2 * e_2  (row 0 of P_1 = [0.2, 0, 0.6, 0.2, 0])
    # q_1[1] = e_0 (absorbed early at slice 1 even though Pi1[1, 2] = 0.5!)
    # q_0[0] = 0.5 * q_1[1] + 0.5 * q_1[0] = 0.5 * e_0 + 0.5 * q_1[0]
    e0, e1, e2 = np.eye(3)
    q2_h = q_eq[0]
    q1_h = 0.2 * q2_h + 0.6 * e1 + 0.2 * e2
    q0_h = 0.5 * e0 + 0.5 * q1_h
    expected_hub = (1.0 * q0_h + 0.5 * q1_h + 0.1 * q2_h) / 1.6
    np.testing.assert_allclose(res["fate_probs"][0], expected_hub, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(res["fate_probs"][sinks], np.eye(3), rtol=0.0, atol=1e-12)
    # Zero-occupancy nonsink node 4 preserves exact soft equilibrium fallback q_eq[4]
    np.testing.assert_allclose(res["fate_probs"][4], q_eq[4], rtol=0.0, atol=1e-12)


def test_finite_time_tpt_k1_and_snapshot_mode_preserved():
    """Single-sink finite-time mode and snapshot mode (Pi_list=None) are unaffected."""
    Zc, edge_mask, edge_len, D_geo = _star_geometry(2)
    P = np.array(
        [
            [0.5, 0.25, 0.25],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
        ],
        dtype=np.float64,
    )
    pi = np.array([0.5, 0.25, 0.25], dtype=np.float64)
    rho0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    rho1 = np.array([0.0, 0.8, 0.2], dtype=np.float64)
    Pi0 = np.zeros((3, 3), dtype=np.float64)
    Pi0[0, :] = rho1

    # K = 1 finite-time mode
    res_k1 = solve_tpt_and_pseudotime(
        P, pi, D_geo, edge_mask, edge_len, [0], [1], Zc,
        op_local={"P": P}, Pi_list=[Pi0], rhos_c=np.vstack([rho0, rho1]),
    )
    np.testing.assert_allclose(res_k1["fate_probs"], np.ones((3, 1)), rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(res_k1["branch_lm"], np.zeros(3, dtype=int))

    # Snapshot mode (Pi_list=None): Robin committors stay intentionally soft at sinks
    res_snap = solve_tpt_and_pseudotime(
        P, pi, D_geo, edge_mask, edge_len, [0], [1, 2], Zc, op_local={"P": P},
    )
    q_eq = _solve_singleton_committors(P, [1, 2], edge_mask=edge_mask, pi=pi, op_local={"P": P})
    assert float(q_eq[1, 0]) < 0.99
    np.testing.assert_allclose(res_snap["fate_probs"], q_eq, rtol=0.0, atol=1e-12)
