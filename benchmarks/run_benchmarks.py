"""
Reproducible synthetic stress-test and scaling benchmark suite for Rheon.

Usage:
    python benchmarks/run_benchmarks.py [--scale-1m] [--device auto]
"""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr, pearsonr

from rheon import Rheon


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float = 0.05) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return (Z @ Q.T + rng.normal(0.0, noise, (Z.shape[0], D))).astype(np.float64)


def _circ_corr(t1: np.ndarray, t2: np.ndarray) -> float:
    m = np.isfinite(t1) & np.isfinite(t2)
    if m.sum() < 10:
        return float("nan")
    a, b = t1[m], t2[m]
    s1 = np.sin(a - np.angle(np.mean(np.exp(1j * a))))
    s2 = np.sin(b - np.angle(np.mean(np.exp(1j * b))))
    return float(abs(np.sum(s1 * s2) / (np.sqrt(np.sum(s1 ** 2) * np.sum(s2 ** 2)) + 1e-12)))


def run_synthetic_suite(device: str = "cpu", seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    results = {}

    # 1. Static nulls
    m_iso = Rheon(device=device, random_state=0).fit(rng.standard_normal((1500, 50)))
    results["static_isotropic_gaussian"] = {"abstained": m_iso.abstained_, "static_frac": float(m_iso.is_static_.mean())}

    scales = np.ones(50); scales[0] = 10.0; scales[1] = 3.0
    Q, _ = np.linalg.qr(rng.standard_normal((50, 50)))
    m_ell = Rheon(device=device, random_state=0).fit((rng.standard_normal((1500, 50)) * scales) @ Q.T)
    results["static_ellipsoid_10to1"] = {"abstained": m_ell.abstained_, "static_frac": float(m_ell.is_static_.mean())}

    # 2. 5:1 Asymmetric Y-bifurcation
    n_tr, n_a, n_b = 500, 1600, 500
    s_tr, s_a, s_b = rng.uniform(0, 1, n_tr), rng.uniform(0, 5, n_a), rng.uniform(0, 1, n_b)
    Z_ay = np.vstack([
        np.column_stack([s_tr, rng.normal(0, 0.06, n_tr), 0.3 * np.sin(2 * s_tr)]),
        np.column_stack([1.0 + s_a * np.cos(0.6), s_a * np.sin(0.6) + rng.normal(0, 0.06, n_a), 0.3 * np.sin(2 + s_a)]),
        np.column_stack([1.0 + s_b * np.cos(-0.6), s_b * np.sin(-0.6) + rng.normal(0, 0.06, n_b), 0.3 * np.sin(2 + s_b)]),
    ])
    t_ay = np.concatenate([s_tr, 1.0 + s_a, 1.0 + s_b])
    m_ay = Rheon(device=device, random_state=0).fit(_embed(Z_ay, 50, rng, 0.04), root=int(np.argmin(t_ay)))
    results["asymmetric_y_5to1"] = {
        "spearman_t": round(float(spearmanr(t_ay, m_ay.pseudotime_)[0]), 4),
        "trunk_fate_bias": round(abs(float(m_ay.fate_probs_[:n_tr, 0].mean()) - 0.5), 4),
        "n_roots": m_ay.n_roots_, "n_terminals": m_ay.n_terminals_,
    }

    # 3. Convergent Y & Convergent Diamond
    n = 800
    s1, s2, s3 = rng.uniform(0, 0.55, n), rng.uniform(0, 0.55, n), rng.uniform(0.55, 1.0, n)
    Z_cy = np.vstack([
        np.column_stack([3.0 * s1, 1.5 * (0.55 - s1) + rng.normal(0, 0.05, n), 0.5 * np.sin(3 * s1)]),
        np.column_stack([3.0 * s2, -1.5 * (0.55 - s2) + rng.normal(0, 0.05, n), 0.5 * np.sin(3 * s2)]),
        np.column_stack([3.0 * s3, rng.normal(0, 0.05, n), 0.5 * np.sin(3 * s3)]),
    ])
    t_cy = np.concatenate([s1, s2, s3])
    m_cy = Rheon(device=device, random_state=0).fit(_embed(Z_cy, 50, rng, 0.04), potency_prior=1.0 - 0.85 * t_cy)
    results["convergent_y"] = {
        "spearman_t": round(float(spearmanr(t_cy, m_cy.pseudotime_)[0]), 4),
        "n_roots": m_cy.n_roots_, "n_terminals": m_cy.n_terminals_,
    }

    # 4. 4:1 Eccentric Ellipse
    th = rng.uniform(0, 2 * np.pi, 1800)
    m_el = Rheon(device=device, random_state=0).fit(_embed(np.column_stack([4 * np.cos(th), np.sin(th), 0.25 * np.sin(2 * th)]), 50, rng, 0.08))
    results["eccentric_ellipse_4to1"] = {
        "n_cycles": m_el.n_cycles_, "n_terminals": m_el.n_terminals_,
        "circ_corr": round(_circ_corr(th, m_el.cyclic_phase_), 4),
    }

    # 5. Cycle-to-Y-Branch
    n_c, n_t, n_a, n_b = 1200, 600, 700, 700
    th_c = rng.uniform(0, 2 * np.pi, n_c)
    s_t, s_a, s_b = rng.uniform(0, 1.5, n_t), rng.uniform(0, 1.8, n_a), rng.uniform(0, 1.8, n_b)
    Z_cb = np.vstack([
        np.column_stack([1.5 * np.cos(th_c) - 1.5, 1.5 * np.sin(th_c), 0.3 * np.sin(2 * th_c)]),
        np.column_stack([s_t, rng.normal(0, 0.07, n_t), 0.2 * np.sin(2 * s_t)]),
        np.column_stack([1.5 + s_a * 0.85, s_a * 0.75 + rng.normal(0, 0.07, n_a), 0.2 * np.sin(3 + s_a)]),
        np.column_stack([1.5 + s_b * 0.85, -s_b * 0.75 + rng.normal(0, 0.07, n_b), 0.2 * np.sin(3 + s_b)]),
    ])
    t_cb = np.concatenate([np.zeros(n_c), s_t, 1.5 + s_a, 1.5 + s_b])
    m_cb = Rheon(device=device, random_state=0).fit(_embed(Z_cb, 50, rng, 0.05))
    results["cycle_to_y_branch"] = {
        "n_cycles": m_cb.n_cycles_, "n_terminals": m_cb.n_terminals_,
        "spearman_t": round(float(spearmanr(t_cb, m_cb.pseudotime_)[0]), 4),
    }

    return results


def run_scaling_benchmark(device: str = "auto", sizes=(10_000, 50_000, 200_000, 1_000_000)) -> dict:
    rng = np.random.default_rng(123)
    N_max, D = max(sizes), 50
    s = rng.uniform(0.0, 1.0, N_max).astype(np.float32)
    br = np.where(s < 0.45, 0, rng.choice([1, 2], size=N_max))
    y = np.where(br == 0, rng.normal(0, 0.08, N_max),
                 np.where(br == 1, 1.8 * (s - 0.45), -1.8 * (s - 0.45)) + rng.normal(0, 0.08, N_max)).astype(np.float32)
    Z = np.column_stack([3.0 * s, y, 0.7 * np.sin(np.pi * s)]).astype(np.float32)
    Q, _ = np.linalg.qr(rng.standard_normal((D, 3)))
    X = (Z @ Q.T.astype(np.float32)) + rng.normal(0, 0.05, (N_max, D)).astype(np.float32)
    n_q = min(10_000, N_max)
    X_new = X[:n_q] + rng.normal(0, 0.02, (n_q, D)).astype(np.float32)

    out = {}
    for N_cur in sizes:
        r_idx = int(np.argmin(s[:N_cur]))
        t0 = time.perf_counter()
        m = Rheon(device=device, random_state=0).fit(X[:N_cur], root=r_idx)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        _ = m.transform(X_new)
        tr_ms = (time.perf_counter() - t1) * 1000.0
        tr_self = m.transform(X[:500])
        out[str(N_cur)] = {
            "fit_s": round(fit_s, 3),
            "transform_10k_ms": round(tr_ms, 2),
            "n_landmarks": int(m.summary()["n_landmarks"]),
            "spearman_t": round(float(spearmanr(s[:N_cur], m.pseudotime_)[0]), 4),
            "self_match_maxdiff": float(np.nanmax(np.abs(tr_self["pseudotime"] - m.pseudotime_[:500]))),
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--scale-1m", action="store_true")
    args = ap.parse_args()
    out = {"synthetic": run_synthetic_suite(device=args.device)}
    if args.scale_1m:
        out["scaling"] = run_scaling_benchmark(device=args.device)
    print(json.dumps(out, indent=2))
