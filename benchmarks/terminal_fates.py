"""Paired, rooted terminal-fate simulations plus unrooted controls.

Run with the same script and PYTHONPATH pointing to each release's src:
    python benchmarks/terminal_fates.py --seeds 10 > results.csv

No external datasets. Each row is one CPU fit. Terminal recall counts distinct
true arms with a site in their distal half. Score one-hot fates on committed
cells only. Hungarian matching maximizes total probability on the true classes
(minimizes squared error after zero padding). Extra columns incur Brier loss,
missing classes get zero probability and chance AUROC. Spearman uses finite
pairs, with zero for an undefined order. Minor-arm recall applies only when
one arm has strictly fewer committed cells than every other arm. Times exclude
generation and scoring.
"""
import argparse
import csv
import hashlib
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import rheon


PATHS = ("straight", "linear", "s_curve", "bottleneck", "uneven", "noisy", "broad", "flare", "bulge")
BRANCHES = ("fork", "trifurcation", "rare", "asymmetric", "broad_fork")
CONTROLS = ("cloud", "clusters", "binary", "ring")
SCORE_FIELDS = ("truth", "exact", "mae", "recall", "minor_hit", "auroc", "brier",
                "time_rho", "root_rho")
CSV_FIELDS = ("version", "kind", "family", "seed", "n", "d", "root", "inputs", "seconds",
              "fates", "cycles", "abstain", "static", "mode", "clocks", "output", *SCORE_FIELDS)


def control(kind, rng, n=600):
    if kind == "binary":
        # Binarized Poisson reads with constant composition over a 20x depth ramp.
        p = rng.dirichlet(np.full(400, 0.5))
        counts = (rng.poisson(np.outer(np.geomspace(500, 10000, 800), p)) > 0).astype(np.float32)
        b = counts.astype(float)
        u, s, _ = np.linalg.svd(b - b.mean(axis=0), full_matrices=False)
        return u[:, :20] * s[:20], counts
    x = rng.standard_normal((n, 20))
    if kind == "clusters":
        x[:, 0] += np.repeat([-20, 0, 20], n // 3)
    if kind == "ring":
        angle = rng.uniform(0, 2 * np.pi, n)
        x *= 0.05
        x[:, :2] += 2 * np.column_stack([np.cos(angle), np.sin(angle)])
    return x, None


def tree(kind, rng):
    # A toy trunk and diverging rays. The short and rare arms are separate tests.
    sizes = {"fork": (210, 210), "broad_fork": (210, 210), "trifurcation": (140, 140, 140),
             "rare": (348, 72), "asymmetric": (300, 120)}[kind]
    n = 600
    labels = np.repeat(np.arange(len(sizes) + 1) - 1, (n - sum(sizes), *sizes))
    length = np.where((kind == "asymmetric") & (labels == 1), 0.6, 3.0)
    progress = rng.random(n)
    trunk = labels < 0
    distance = np.where(trunk, 0, progress * length)
    angle = 2 * np.pi * labels / len(sizes)
    t = np.where(trunk, progress, 1 + distance)
    z = np.column_stack([np.minimum(t, 1) + distance * np.cos(0.7),
                         distance * np.sin(0.7) * np.cos(angle),
                         distance * np.sin(0.7) * np.sin(angle)])
    if kind == "broad_fork":
        z = np.column_stack([z, rng.normal(0, 0.35, (n, 3))])
        return observe(z, rng), t, labels, progress
    q, _ = np.linalg.qr(rng.standard_normal((20, 3)))
    x = z @ q.T + rng.normal(0, 0.08, (n, 20))
    return x, t, labels, progress


def observe(z, rng):
    """Nonlinear observation of latent coordinates, as in test_fates._bent."""
    x = np.cos(z @ rng.normal(size=(z.shape[1], 30)) + rng.uniform(0, 2 * np.pi, 30))
    q, _ = np.linalg.qr(rng.standard_normal((30, 30)))
    return x @ q.T + rng.normal(0, 0.35, x.shape)


def path(kind, rng, n=600):
    """One latent path. Independent transverse scatter never defines a branch."""
    t = rng.uniform(size=n)
    if kind == "bottleneck":
        t[:400] = rng.choice([0.25, 0.75], 400) + rng.normal(0, 0.06, 400)
    if kind == "uneven":
        t[:400] = rng.beta(12, 2, 400)
    z = np.zeros((n, 5))
    z[:, 0] = 4 * t
    if kind == "straight":
        return z + rng.normal(0, 0.08, z.shape), t
    if kind != "linear":
        z[:, 1] = np.sin(2 * np.pi * t)
    if kind == "s_curve":
        return z + rng.normal(0, 0.08, z.shape), t
    if kind == "noisy":
        waves = np.exp(-0.5 * ((t[:, None] - np.linspace(0, 1, 40)) / 0.13) ** 2)
        return waves + rng.normal(0, 0.35, waves.shape), t
    width = {"linear": 0.25, "bottleneck": 0.35, "uneven": 0.35,
             "broad": 0.5, "flare": 0.65 * t[:, None],
             "bulge": 0.15 + 0.65 * np.exp(-0.5 * ((t[:, None] - 0.7) / 0.12) ** 2)}[kind]
    z[:, 2:] = rng.normal(size=(n, 3)) * width
    return observe(z, rng), t


def score(model, labels, progress):
    k = int(labels.max()) + 1
    sites = model.fate_sites_
    hits = set(labels[sites[progress[sites] >= 0.5]]) - {-1}
    mask = labels >= 0
    y = np.eye(k)[labels[mask]]
    p = model.fate_probs_[mask]
    i, j = linear_sum_assignment(y.T @ p, maximize=True)
    aligned = np.zeros_like(y)
    aligned[:, i] = p[:, j]
    extra = np.delete(p, j, axis=1)
    loss = ((y - aligned) ** 2).sum(axis=1) + (extra ** 2).sum(axis=1)
    auc = np.mean([roc_auc_score(a, b) for a, b in zip(y.T, aligned.T)]) if k > 1 else None
    sizes = np.bincount(labels[mask])
    smallest = np.flatnonzero(sizes == sizes.min())
    minor_hit = int(smallest[0] in hits) if k > 1 and len(smallest) == 1 else None
    return dict(truth=k, exact=int(k == model.n_fates_), mae=abs(k - model.n_fates_),
                recall=len(hits) / k, minor_hit=minor_hit,
                auroc=auc, brier=loss.mean())


def rho(t, values):
    finite = np.isfinite(t) & np.isfinite(values)
    if finite.sum() < 2 or np.ptp(t[finite]) == 0 or np.ptp(values[finite]) == 0:
        return 0.0
    return spearmanr(t[finite], values[finite]).statistic


def digest(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        if x is not None:
            h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def fit_case(kind, seed, family, x, t=None, labels=None, progress=None, *, counts=None):
    root = int(t.argmin()) if t is not None else None
    start = perf_counter()
    m = rheon.Rheon(device="cpu", random_state=0).fit(x, root=root, counts=counts)
    elapsed = perf_counter() - start
    row = dict(version=rheon.__version__, kind=kind, family=family, seed=seed, n=len(x),
               d=x.shape[1], root=root,
               inputs=digest(x, t, labels, progress, counts), seconds=elapsed,
               fates=m.n_fates_, cycles=m.n_cycles_, abstain=int(m.abstained_),
               static=m.is_static_.mean(), mode=m.count_mode_,
               clocks=digest(m.pseudotime_, m.root_distance_, m.cyclic_phase_),
               output=digest(m.fate_sites_, m.fate_probs_, m.fate_support_))
    if root is not None:
        row.update(score(m, labels, progress), time_rho=rho(t, m.pseudotime_),
                   root_rho=rho(t, m.root_distance_))
    else:
        row.update(dict.fromkeys(SCORE_FIELDS))
    return row


def run(kind, seed):
    rng = np.random.default_rng(seed)
    if kind in CONTROLS:
        x, counts = control(kind, rng)
        family = "ring" if kind == "ring" else "static_null"
        return fit_case(kind, seed, family, x, counts=counts)
    if kind in BRANCHES:
        return fit_case(kind, seed, "branch", *tree(kind, rng))
    x, t = path(kind, rng)
    return fit_case(kind, seed, "single", x, t, np.zeros(len(t), int), t)


def run_cli(description, cases, run_case):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--case", choices=cases, action="append", help="case to run (repeatable)")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    if args.seeds <= 0:
        parser.error("--seeds must be positive")
    if args.start < 0:
        parser.error("--start must be nonnegative")
    selected = args.case or cases
    if len(set(selected)) != len(selected):
        parser.error("--case cannot be repeated for the same case")

    print(rheon.__file__, file=sys.stderr)
    writer = csv.DictWriter(sys.stdout, fieldnames=CSV_FIELDS)
    writer.writeheader()
    for kind in selected:
        for seed in range(args.start, args.start + args.seeds):
            writer.writerow(run_case(kind, seed))
            sys.stdout.flush()


def main():
    run_cli(__doc__, PATHS + BRANCHES + CONTROLS, run)


if __name__ == "__main__":
    main()
