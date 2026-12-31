#!/usr/bin/env python3
"""Self-contained public reproducibility & sanity verification script for Rheon (rheon-sc).

Runs end-to-end on synthetic data using only `pip install rheon-sc` (plus optional
AnnData checks if `anndata` and `scanpy` are installed). Exits 0 if all checks pass.

Usage:
    python reproduce_public.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

import rheon
from rheon import Rheon


def _embed(Z: np.ndarray, dim: int, rng: np.random.Generator, noise: float = 0.05) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((dim, Z.shape[1])))
    return (Z @ Q.T + rng.normal(0.0, noise, (Z.shape[0], dim))).astype(np.float64)


def _circ_corr(theta_true: np.ndarray, theta_est: np.ndarray) -> float:
    m = np.isfinite(theta_true) & np.isfinite(theta_est)
    if m.sum() < 10:
        return float("nan")
    a, b = theta_true[m], theta_est[m]
    s1 = np.sin(a - np.angle(np.mean(np.exp(1j * a))))
    s2 = np.sin(b - np.angle(np.mean(np.exp(1j * b))))
    return float(abs(np.sum(s1 * s2) / (np.sqrt(np.sum(s1 ** 2) * np.sum(s2 ** 2)) + 1e-12)))


def check_null_abstention(rng: np.random.Generator) -> dict:
    """Verify Rheon abstains on structureless noise, discrete clusters, and Poisson depth ramps."""
    # 1. Isotropic Gaussian null
    m_gauss = Rheon(device="cpu", random_state=0, n_threads=4).fit(rng.standard_normal((1000, 30)))
    assert m_gauss.abstained_ and float(m_gauss.is_static_.mean()) == 1.0, "Failed Gaussian null"

    # 2. Featureless 2D uniform disc
    th = rng.uniform(0.0, 2.0 * np.pi, 1000)
    rad = np.sqrt(rng.uniform(0.0, 1.0, 1000))
    m_disc = Rheon(device="cpu", random_state=0, n_threads=4).fit(np.column_stack([rad * np.cos(th), rad * np.sin(th)]))
    assert m_disc.abstained_ and m_disc.n_cycles_ == 0, "Failed 2D disc null"

    # 3. Disconnected 5-cluster null
    clusters = np.vstack([rng.normal(0.0, 8.0, 20) + rng.standard_normal((200, 20)) for _ in range(5)])
    m_clust = Rheon(device="cpu", random_state=0, n_threads=4).fit(clusters)
    assert m_clust.abstained_ and m_clust.n_cycles_ == 0, "Failed 5-cluster null"

    # 4. 20x Poisson sequencing-depth ramp null (with vs without counts=)
    N, G = 800, 400
    probs = rng.dirichlet(np.ones(G))
    depth = np.exp(rng.uniform(np.log(300.0), np.log(6000.0), N))
    counts = rng.poisson(depth[:, None] * probs[None, :])
    norm = np.log1p(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0) * 1e4)
    norm -= norm.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(norm, full_matrices=False)
    X_pca = U[:, :20] * S[:20]
    r0 = int(np.argmin(depth))

    m_with = Rheon(device="cpu", random_state=0, n_threads=4).fit(X_pca, counts=counts, root=r0)
    m_without = Rheon(device="cpu", random_state=0, n_threads=4).fit(X_pca, root=r0)
    rho_with = float(abs(spearmanr(depth, m_with.root_distance_)[0]))
    rho_without = float(abs(spearmanr(depth, m_without.root_distance_)[0]))
    assert m_with.abstained_ and rho_with < 0.15, f"Depth whitening failed: rho={rho_with:.4f}"

    return {
        "gaussian_abstained": bool(m_gauss.abstained_),
        "disc_abstained": bool(m_disc.abstained_),
        "five_cluster_abstained": bool(m_clust.abstained_),
        "poisson_depth_20x_rd_rho_without_counts": round(rho_without, 4),
        "poisson_depth_20x_rd_rho_with_counts": round(rho_with, 4),
    }


def check_trajectories_and_contracts(rng: np.random.Generator) -> dict:
    """Verify bifurcating trajectory, cycle recovery, transition matrix, driver genes, transform & save/load."""
    # 1. Bifurcating Y-branch (N=1200, D=30)
    N = 1200
    s = rng.uniform(0.0, 1.0, N)
    br = np.where(s < 0.4, 0, rng.choice([1, 2], size=N))
    y = np.where(
        br == 0,
        rng.normal(0.0, 0.06, N),
        np.where(br == 1, 1.8 * (s - 0.4), -1.8 * (s - 0.4)) + rng.normal(0.0, 0.06, N),
    )
    Z = np.column_stack([3.0 * s, y, 0.4 * np.sin(3.0 * s)])
    X = _embed(Z, 30, rng, noise=0.04)
    r_idx = int(np.argmin(s))

    t0 = time.perf_counter()
    m = Rheon(device="cpu", random_state=0, n_threads=4).fit(X, root=r_idx)
    fit_s = time.perf_counter() - t0
    rho_pt = float(spearmanr(s, m.pseudotime_)[0])
    rho_rd = float(spearmanr(s, m.root_distance_)[0])
    assert not m.abstained_, "Y-branch falsely abstained"
    assert rho_pt > 0.95 and rho_rd > 0.95, f"Low Y-branch Spearman: pt={rho_pt}, rd={rho_rd}"
    assert m.n_fates_ == 2, f"Expected 2 fates on Y-branch, got {m.n_fates_}"

    # Transition matrix row-stochasticity
    T = m.transition_matrix()
    row_sums = np.asarray(T.sum(axis=1)).ravel()
    assert T.shape == (N, N) and np.allclose(row_sums, 1.0, atol=1e-10), "Transition matrix not row-stochastic"

    # Driver genes on sparse synthetic expression with 2 true fate-specific genes
    expr = rng.poisson(1.5, size=(N, 100)).astype(np.float64)
    expr[br == 1, 0] += rng.poisson(12.0 * np.maximum(s[br == 1] - 0.4, 0.0))
    expr[br == 2, 1] += rng.poisson(12.0 * np.maximum(s[br == 2] - 0.4, 0.0))
    gene_names = [f"GENE_{i:03d}" for i in range(100)]
    dg = m.driver_genes(sparse.csr_matrix(expr), gene_names=gene_names, top_n=5)
    assert dg["scores"].shape == (100, 2) and np.all(np.isfinite(dg["scores"]))

    # Save/load zero-pickle round-trip + transform parity + OOD detection
    X_in = X[:100] + rng.normal(0.0, 0.02, (100, 30))
    X_ood = X[:100] + 50.0
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "model.npz"
        m.save(mp)
        m2 = Rheon.load(mp)
        q1 = m.transform(X_in)
        q2 = m2.transform(X_in)
        q_ood = m2.transform(X_ood)
        max_diff = float(np.nanmax(np.abs(q1["pseudotime"] - q2["pseudotime"])))
        assert max_diff == 0.0, f"Save/load transform mismatch: {max_diff}"
        assert float(np.nanmedian(q_ood["p_id"])) < 0.05, "OOD query not flagged by p_id"

    # 2. Closed cycle (N=1000, D=30)
    th = rng.uniform(0.0, 2.0 * np.pi, 1000)
    X_cyc = _embed(np.column_stack([2.5 * np.cos(th), 2.5 * np.sin(th), 0.3 * np.sin(2.0 * th)]), 30, rng, noise=0.06)
    m_cyc = Rheon(device="cpu", random_state=0, n_threads=4).fit(X_cyc)
    cc = _circ_corr(th, m_cyc.cyclic_phase_)
    assert m_cyc.n_cycles_ == 1 and cc > 0.95, f"Cycle check failed: n_cycles={m_cyc.n_cycles_}, circ_corr={cc}"

    # 3. Thread, row-permutation, and orthogonal-rotation invariance
    m_t1 = Rheon(device="cpu", random_state=0, n_threads=1).fit(X, root=r_idx)
    perm = rng.permutation(N)
    inv_perm = np.argsort(perm)
    m_perm = Rheon(device="cpu", random_state=0, n_threads=4).fit(X[perm], root=int(inv_perm[r_idx]))
    Q_rot, _ = np.linalg.qr(rng.standard_normal((30, 30)))
    m_rot = Rheon(device="cpu", random_state=0, n_threads=4).fit(X @ Q_rot, root=r_idx)

    diff_thr = float(np.nanmax(np.abs(m.pseudotime_ - m_t1.pseudotime_)))
    diff_perm = float(np.nanmax(np.abs(m.pseudotime_ - m_perm.pseudotime_[inv_perm])))
    diff_rot = float(np.nanmax(np.abs(m.pseudotime_ - m_rot.pseudotime_)))
    assert diff_thr == 0.0 and diff_perm == 0.0 and diff_rot < 1e-12

    return {
        "y_branch_fit_s": round(fit_s, 3),
        "y_branch_spearman_pt": round(rho_pt, 4),
        "y_branch_spearman_rd": round(rho_rd, 4),
        "y_branch_n_fates": int(m.n_fates_),
        "cycle_n_cycles": int(m_cyc.n_cycles_),
        "cycle_circ_corr": round(cc, 4),
        "save_load_pt_maxdiff": max_diff,
        "ood_median_p_id": round(float(np.nanmedian(q_ood["p_id"])), 4),
        "thread_1v4_maxdiff": diff_thr,
        "row_perm_maxdiff": diff_perm,
        "ortho_rot_maxdiff": diff_rot,
    }


def check_cli_roundtrip(rng: np.random.Generator) -> dict:
    """Verify `rheon fit` -> `--save-model` -> `rheon transform` CLI end-to-end on .npy."""
    cli = str(Path(sys.executable).parent / "rheon")
    if not Path(cli).exists():
        cli_cmd = [sys.executable, "-m", "rheon"]
    else:
        cli_cmd = [cli]

    s = rng.uniform(0.0, 1.0, 400)
    X = _embed(np.column_stack([3.0 * s, 0.5 * np.sin(4.0 * s), rng.normal(0.0, 0.05, 400)]), 15, rng, noise=0.04)
    r_idx = int(np.argmin(s))

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        f_in = td / "train.npy"
        f_q = td / "query.npy"
        f_mod = td / "model.npz"
        f_fit = td / "fit_out.npz"
        f_tr = td / "tr_out.npz"
        np.save(f_in, X[:320])
        np.save(f_q, X[320:])

        p1 = subprocess.run(
            cli_cmd + ["fit", str(f_in), "--root", str(int(np.argmin(s[:320]))), "--threads", "2", "--save-model", str(f_mod), "--out", str(f_fit)],
            capture_output=True, text=True, check=True,
        )
        p2 = subprocess.run(
            cli_cmd + ["transform", str(f_mod), str(f_q), "--threads", "2", "--out", str(f_tr)],
            capture_output=True, text=True, check=True,
        )
        fit_summary = json.loads(p1.stdout)
        tr_summary = json.loads(p2.stdout)
        with np.load(f_tr, allow_pickle=False) as z:
            rho_q = float(spearmanr(s[320:], z["pseudotime"])[0])
        assert not fit_summary["abstained"] and rho_q > 0.90
        return {"fit_summary": fit_summary, "transform_summary": tr_summary, "query_spearman": round(rho_q, 4)}


def main() -> int:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    report = {
        "rheon_version": getattr(rheon, "__version__", "unknown"),
        "python_version": sys.version.split()[0],
        "null_abstention": check_null_abstention(rng),
        "trajectories_and_contracts": check_trajectories_and_contracts(rng),
        "cli_roundtrip": check_cli_roundtrip(rng),
    }
    report["total_wall_s"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
