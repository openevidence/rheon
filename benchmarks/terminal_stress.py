"""Synthetic stress cases for the rooted CPU terminal-fate benchmark.

Run with PYTHONPATH pointing to the release's src directory, for example:
    python benchmarks/terminal_stress.py --seeds 3 > stress.csv

The short-fork panel varies minor-arm length in latent units and the rare-fork
panel varies minor-arm prevalence among all cells. Each holds sample size,
dimension, and its other generator settings constant. Seed and case identify
the input. The converging Y has a single terminal outflow and is rooted on one
inlet. Report the loop separately from trees. Its root is on the ring opposite
the exit, and its time coordinate orders ring cells by shortest arc distance
from that root, then continues up the exit stalk and along the two arms.
"""

import numpy as np

if __package__:
    from .terminal_fates import fit_case, run_cli
else:
    from terminal_fates import fit_case, run_cli


SHORT_FORKS = {"late_short_022": 0.22, "late_short_045": 0.45, "late_short_080": 0.80}
RARE_FORKS = {f"rare_{percent:02d}pct": percent for percent in (2, 5, 10, 15, 20)}
PATHS = {
    "curved_path": (600, 5),
    "stage_clusters": (300, 20),
    "terminal_cap": (1200, 50),
    "heteroscedastic_path": (600, 50),
    "heteroscedastic_stages": (3000, 20),
    "wide_terminal_cap": (150, 20),
}
LOOP_CASE = "loop_y_exit"
CASES = (*SHORT_FORKS, *RARE_FORKS, "shallow_fork", "overlapping_fork", "converging_y",
         *PATHS, LOOP_CASE)


def _progress(rng, n):
    """Sample one point per interval so the smallest arms have distal cells."""
    return (np.arange(n) + rng.random(n)) / n


def _observe(z, width, rng, d):
    latent_noise = rng.standard_normal(z.shape) * width
    basis, _ = np.linalg.qr(rng.standard_normal((d, 3)))
    return (z + latent_noise) @ basis.T + rng.normal(0, 0.14 / np.sqrt(d), (len(z), d))


def _fork(rng, n, d, *, minor_fraction=0.16, minor_length=1.25, angle=0.46, width=0.065,
          trunk_length=2.25, trunk_fraction=0.50):
    n_trunk = round(n * trunk_fraction)
    n_minor = round(n * minor_fraction)
    sizes = (n_trunk, n - n_trunk - n_minor, n_minor)
    labels = np.repeat((-1, 0, 1), sizes)
    progress = np.concatenate([_progress(rng, size) for size in sizes])
    trunk = labels == -1
    length = np.where(labels == 1, minor_length, 1.25)
    axial = np.where(trunk, trunk_length * progress, trunk_length + length * progress)
    spread = np.where(trunk, 0, (2 * labels - 1) * length * progress * np.tan(angle))
    z = np.column_stack((axial, 0.31 * np.sin(0.92 * axial) + spread, 0.23 * np.sin(1.39 * axial)))
    noise = width * (0.85 + 0.30 * axial[:, None] / trunk_length)
    return _observe(z, noise, rng, d), axial, labels, progress


def _single_path(kind, rng):
    n, d = PATHS[kind]
    if kind in ("stage_clusters", "heteroscedastic_stages"):
        n_clustered = n * 4 // 5
        centers = rng.choice((0.16, 0.49, 0.79), n_clustered, p=(0.24, 0.50, 0.26))
        clustered = np.clip(centers + rng.normal(0, 0.023, n_clustered), 0, 1)
        t = np.concatenate((_progress(rng, n - n_clustered), clustered))
    elif kind in ("terminal_cap", "wide_terminal_cap"):
        cap = 0.89 + 0.11 * rng.beta(3, 1.4, n - n // 2)
        t = np.concatenate((_progress(rng, n // 2), cap))
    else:
        t = _progress(rng, n)
    width = 0.055
    if kind in ("heteroscedastic_path", "heteroscedastic_stages"):
        width = (0.035 + 0.19 * np.exp(-0.5 * ((t[:, None] - 0.72) / 0.13) ** 2))
    if kind == "wide_terminal_cap":
        width = 0.045 + 0.23 * t[:, None] ** 5
    z = np.column_stack((3.2 * t, np.sin(2 * np.pi * t), 0.45 * np.sin(3 * np.pi * t)))
    return _observe(z, width, rng, d), t, np.zeros(n, dtype=int), t


def _converging_y(rng):
    n, d = 600, 20
    inlet_size = 150
    lower = _progress(rng, inlet_size)
    upper = 0.08 + 0.92 * _progress(rng, inlet_size)
    outlet = _progress(rng, n - 2 * inlet_size)
    progress = np.concatenate((lower, upper, outlet))
    t = np.concatenate((lower, upper, 1 + outlet))
    spread = np.concatenate((-(1 - lower), 1 - upper, np.zeros_like(outlet)))
    z = np.column_stack((1.9 * t, spread, 0.17 * np.sin(2.6 * t)))
    labels = np.repeat((-1, 0), (2 * inlet_size, len(outlet)))
    return _observe(z, 0.07, rng, d), t, labels, progress


def _loop_y_exit(rng):
    ring_n, stalk_n, arm_n = 660, 180, 180
    angle = 2 * np.pi * np.arange(ring_n) / ring_n
    zero = np.zeros(ring_n)
    ring = np.column_stack((-np.cos(angle), np.sin(angle), zero))
    stalk, left, right = (_progress(rng, size) for size in (stalk_n, arm_n, arm_n))
    exit_x = np.concatenate((1 + 0.65 * stalk, 1.65 + left, 1.65 + right))
    exit_y = np.concatenate((np.zeros_like(stalk), -0.62 * left, 0.62 * right))
    z = np.vstack((ring, np.column_stack((exit_x, exit_y, 0.12 * (exit_x - 1)))))
    arc = np.minimum(angle, 2 * np.pi - angle) / np.pi
    t = np.concatenate((arc, exit_x))
    labels = np.repeat((-1, 0, 1), (ring_n + stalk_n, arm_n, arm_n))
    progress = np.concatenate((arc, stalk, left, right))
    return _observe(z, 0.045, rng, 20), t, labels, progress


def sample(kind, seed):
    """Return x, stage, fate label (-1 upstream), and within-segment progress."""
    rng = np.random.default_rng(seed)
    if kind in SHORT_FORKS:
        arrays = _fork(rng, 600, 20, minor_length=SHORT_FORKS[kind], width=0.105,
                       trunk_length=3.2, trunk_fraction=0.60)
    elif kind in RARE_FORKS:
        arrays = _fork(rng, 600, 20, minor_fraction=RARE_FORKS[kind] / 100)
    elif kind == "shallow_fork":
        arrays = _fork(rng, 300, 5, minor_fraction=0.22, angle=0.09, width=0.055)
    elif kind == "overlapping_fork":
        arrays = _fork(rng, 1200, 50, minor_fraction=0.22, angle=0.13, width=0.17)
    elif kind in PATHS:
        arrays = _single_path(kind, rng)
    elif kind == "converging_y":
        arrays = _converging_y(rng)
    elif kind == LOOP_CASE:
        arrays = _loop_y_exit(rng)
    else:
        raise ValueError(f"Unknown terminal stress case {kind!r}")
    order = rng.permutation(len(arrays[0]))
    return tuple(array[order] for array in arrays)


def run(kind, seed):
    if kind == LOOP_CASE:
        family = "loop"
    elif kind in PATHS or kind == "converging_y":
        family = "single"
    else:
        family = "branch"
    return fit_case(kind, seed, family, *sample(kind, seed))


def main():
    run_cli(__doc__, CASES, run)


if __name__ == "__main__":
    main()
