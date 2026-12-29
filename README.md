# Rheon

[![PyPI](https://img.shields.io/pypi/v/rheon-sc)](https://pypi.org/project/rheon-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Zero-tuning single-cell trajectory, cycle, and fate inference that refuses to hallucinate trajectories on null data.**

Rheon tests whether an embedding contains genuine low-dimensional trajectory structure before ordering cells, detecting cycles, or computing terminal fate probabilities. It requires no neighborhood count, bandwidth, diffusion scale, or abstention threshold; runs across CPU, CuPy CUDA, and PyTorch-only CUDA backends with bit-exact GPU parity (`0.00e+00` max difference between CuPy and PyTorch-only on the 89,701-cell *C. elegans* embryo); and stays invariant to row/column ordering, appended zero columns to machine precision (`7.1 × 10^-15`), and exact duplicates during `fit()` (while out-of-sample `p_id` reflects empirical duplicate multiplicity).

![Rheon benchmark summary](docs/figures/fig0_v0180_benchmark.png)

## Install

```bash
pip install rheon-sc
```

Python `>= 3.10`. Core dependencies are `numpy`, `scipy`, `scikit-learn`, and `ripser`. Optional GPU acceleration uses `cupy-cuda12x` or `torch` (a single shared CUDA kernel runtime runs identically on either CuPy or PyTorch-only installations).

## Quickstart

```python
import rheon

model = rheon.Rheon().fit(X_pca, root=root_cell)
if not model.abstained_:
    pseudotime = model.pseudotime_       # [0, 1] smooth continuous-time diffusion order
    root_dist  = model.root_distance_    # [0, 1] arrival distance from root
    fates      = model.fate_probs_       # (n_cells, n_fates) terminal probabilities
    cycles     = model.n_cycles_         # certified H1 topological loops
    velocity   = model.velocity_         # (n_cells, d) manifold flow vectors

# Zero-drift out-of-sample extension and conformal in-distribution support
query = model.transform(X_new)           # pseudotime, fate_probs, velocity, p_id
```

Pass raw integer UMI counts via `fit(X_pca, counts=raw_counts)` when sequencing depth varies sharply across cells so Rheon can certify compositional depth-only nulls directly and remove depth-driven distortion from fallback root distances.

## What changed in v0.18.0

1. **Compositional count-null depth whitening (`_whiten_compositional_null` & `_is_depth_split_single_group` in `src/rheon/counts_null.py` & `src/rheon/model.py`):** Eliminates sequencing-depth leakage in fallback `root_distance_` on abstained single-population count nulls via Silverman-bandwidth, Kish-shrinkage conditional mean and covariance whitening along observed log-exposure (gated by a 2-moment Welch–Satterthwaite chi-squared Weingarten coupling test (`0/200` false triggers on uncoupled random counts) and an unbiased two-sample compositional-homogeneity SNR test across separated groups or depth halves (working identically for integer and binary `{0, 1}` counts so multi-cell-type mixtures with unequal library sizes are never whitened). On 3×-thinned pure human blood cells with raw `counts=`, `root_distance_` thinning AUROC drops from `0.9293` to `0.5252` max (`0.8925 -> 0.5173` mean) on CD19 B cells and from `0.8130` to `0.5104` max (`0.7751 -> 0.5079` mean) on Jurkat cells, with exact `0.0` row/gene permutation and `transform(X)` parity, while preserving `root_distance_` bit-for-bit (`0.0` max diff) on real trajectories (`dyn_gold_macro_saliba 0.7501`, `disconn_1 0.9780`), all 10 pairwise sorted FACS human blood-type mixtures (`AUROC 0.9892–1.0000`, `0.0` diff) and all 7 benchmarked FACS mixtures (6 distinct matrices, `min AUROC 0.9939`), and uncoupled random counts (`0.9282`, `0/200` false triggers).
2. **Spiked-covariance optimal arm-discovery coordinates (`Projection.resolved` in `src/rheon/geometry.py`, wired to `fronts` in `src/rheon/model.py`):** Applies continuous Baik–Ben Arous–Péché / Gavish–Donoho left cell-score MMSE overlap shrinkage using an $O(d)$-rotation-invariant self-consistent Marchenko–Pastur bulk dispersion aspect ratio (`0/32` active Open-38 fate flips under `[X, 0_100] @ Q` rotation; keeps both signal axes in `Projection.resolved()` on `20/20` simulated `d > n` datasets, although `fit()` still declines all `20/20`), lifting every open fate metric with zero accuracy or Brier regressions: 13 active multi-terminal datasets (`7/13 -> 8/13` exact, count MAE `0.7692 -> 0.6923`, Hungarian AUROC `0.9036 -> 0.9045` 0.5-fill / `0.9155 -> 0.9165` matched, Brier `0.0613 -> 0.0613`), all 17 multi-terminal datasets (`7/17 -> 8/17` exact, Hungarian AUROC `0.8379 -> 0.8498` 0.5-fill / `0.8470 -> 0.8674` matched, count MAE `1.7059 -> 1.4706`, Brier `0.0810 -> 0.0699`, *disconn_2* matched AUROC `0.5000 -> 0.8341`), and all 25 fate datasets (`8/25 -> 9/25` exact, Hungarian AUROC `0.8234 -> 0.8262` 0.5-fill / `0.8296 -> 0.8325` matched, count MAE `1.5200 -> 1.4400`, Brier `0.1538 -> 0.1531`).
3. **Fail-closed piecewise cluster count-null certification (`_is_piecewise_compositional_null` in `src/rheon/counts_null.py`):** Extends the dispersion-calibrated Bandeira–van Handel + Tracy–Widom count-null test across separated merge-tree clusters (preserving per-gene negative-binomial dispersion `col_tau`, failing closed on leaves with `< 16` primitive rows, and mapping through primitive unique sites for exact `+1` duplicate and `4×` copy invariance), eliminating wide-depth multi-cluster false calls on Poisson counts when raw counts are provided (`2,000`-gene `dv=1.0` 5-cluster Poisson mixtures `12/12 -> 0/12` — with `7/12` at negative-binomial `theta=25`, `12/12` at `theta=10`, and `12/12` without counts — `sep=0.5` `dv=1.0` Poisson mixtures `1/12 -> 0/12`, `dv=1.0` 3/5/8-type mixtures with counts `2/30 -> 0/30`, 500-gene `dv=0.8` `NB theta=25` `0/10`, `+1dup` `0/10`, `4×` copy `0/10`) while preserving `0/5` core null classes and `8/8` `1%` rare minority forks (with a `1.17×` CPU slowdown on 10k-cell raw-count thinning checks).

## Benchmarks (v0.17.0 vs v0.18.0, strictly paired on identical hardware)

### Scaling and memory (isolated subprocess per run, 3 alternating pairs unless noted)

| Workload | v0.17.0 wall (s) | v0.18.0 wall (s) | Speedup | v0.17.0 Host / VRAM (GiB) | v0.18.0 Host / VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open-37 mean (CPU 4 vCPU) | 0.6888 | 0.7192 | 0.96× | 0.78 / — | 0.77 / — |
| Open-37 median (CPU 4 vCPU) | 0.4393 | 0.4844 | 0.91× | 0.78 / — | 0.77 / — |
| 100×100 lattice (CPU 4 vCPU) | 2.97 | 2.80 | 1.06× | 0.30 / — | 0.30 / — |
| 30-cluster 50k (CPU 4 vCPU) | 16.44 | 16.16 | 1.02× | 0.70 / — | 0.71 / — |
| C. elegans 89.7k (CPU 4 vCPU, 1 pair) | 193.39 | 176.96 | 1.09× | 2.05 / — | 2.12 / — |
| 2k × 2k Poisson L=2000 (CPU 4 vCPU) | 1.03 | 1.02 | 1.01× | 0.52 / — | 0.52 / — |
| 2k × 2k unlogged norm (CPU 4 vCPU) | 1.04 | 0.99 | 1.04× | 0.53 / — | 0.53 / — |
| 10k × 1k thinning null (CPU 4 vCPU) | 3.52 | 4.12 | 0.85× | 0.69 / — | 0.69 / — |
| 30k × 300 binary depth (CPU 4 vCPU) | 32.25 | 33.99 | 0.95× | 1.08 / — | 1.09 / — |
| 20k helix (CPU 8 vCPU) | 11.88 | 11.67 | 1.02× | 0.46 / — | 0.46 / — |
| 50k helix (CPU 8 vCPU) | 26.22 | 28.41 | 0.92× | 0.82 / — | 0.83 / — |
| pbmc68k 68.6k × 50 (CPU 8 vCPU, 1 pair) | 170.94 | 156.72 | 1.09× | 1.59 / — | 1.60 / — |
| davie57 56.9k × 50 (CPU 8 vCPU, 1 pair) | 179.81 | 163.72 | 1.10× | 1.64 / — | 1.69 / — |
| kmnist 60k × 50 (CPU 8 vCPU) | 94.39 | 99.31 | 0.95× | 1.79 / — | 1.79 / — |
| C. elegans 89.7k (CPU 8 vCPU) | 202.01 | 204.72 | 0.99× | 2.53 / — | 2.52 / — |
| Retina 44.8k × 50 (CPU 8 vCPU) | 92.24 | 91.50 | 1.01× | 1.73 / — | 1.71 / — |
| 200k helix (H100 CuPy) | 4.61 | 4.54 | 1.02× | 2.77 / 1.70 | 2.77 / 1.70 |
| 1M helix (H100 CuPy) | 17.98 | 17.91 | 1.00× | 3.56 / 5.78 | 3.57 / 5.78 |
| 2M helix (H100 CuPy) | 50.21 | 51.12 | 0.98× | 4.51 / 12.15 | 4.50 / 12.15 |
| 200k fork (H100 CuPy) | 5.71 | 5.71 | 1.00× | 2.78 / 1.73 | 2.78 / 1.74 |
| 1M fork (H100 CuPy) | 27.93 | 27.62 | 1.01× | 3.57 / 6.15 | 3.57 / 6.15 |
| 300k disc null (H100 CuPy) | 5.32 | 5.28 | 1.01× | 2.64 / 2.24 | 2.64 / 2.24 |
| C. elegans 89.7k (H100 CuPy) | 12.18 | 12.86 | 0.95× | 2.92 / 1.49 | 2.89 / 1.49 |
| 200k helix (H100 PyTorch) | 6.25 | 6.23 | 1.00× | 5.78 / 2.30 | 5.78 / 2.30 |
| 1M helix (H100 PyTorch) | 21.90 | 21.88 | 1.00× | 6.58 / 7.20 | 6.59 / 7.20 |
| 2M helix (H100 PyTorch, 1 pair) | 56.94 | 55.62 | 1.02× | 7.58 / 14.45 | 7.58 / 14.45 |
| 200k fork (H100 PyTorch) | 7.38 | 7.37 | 1.00× | 5.78 / 2.43 | 5.78 / 2.43 |
| 1M fork (H100 PyTorch) | 31.45 | 31.88 | 0.99× | 6.62 / 7.64 | 6.61 / 7.64 |
| 300k disc null (H100 PyTorch) | 7.03 | 7.00 | 1.00× | 5.67 / 3.11 | 5.67 / 3.11 |
| C. elegans 89.7k (H100 PyTorch) | 16.21 | 15.98 | 1.01× | 5.89 / 1.91 | 5.90 / 1.91 |
| C. elegans 89.7k (L4 CuPy) | 22.19 | 22.34 | 0.99× | 2.77 / 0.76 | 2.74 / 0.76 |
| C. elegans 89.7k (L4 PyTorch) | 31.80 | 31.87 | 1.00× | 5.69 / 0.94 | 5.69 / 0.96 |

### Accuracy and topology (Open-38 & synthetic trees)

| Benchmark metric | v0.17.0 | v0.18.0 | Delta |
| --- | ---: | ---: | ---: |
| Open-38: pseudotime Spearman (0-fill) | 0.7207 | 0.7207 | 0.0000 |
| Open-38 Real-20: pseudotime Spearman (0-fill) | 0.6472 | 0.6472 | 0.0000 |
| Open-38 Syn-18: pseudotime Spearman (0-fill) | 0.8024 | 0.8024 | 0.0000 |
| Open-38: root-distance Spearman (argmin) | 0.7755 | 0.7755 | 0.0000 |
| Open-38 Real-20: root-distance Spearman (argmin) | 0.6721 | 0.6721 | 0.0000 |
| Open-38 Syn-18: root-distance Spearman (argmin) | 0.8903 | 0.8903 | 0.0000 |
| Open-38: root-distance Spearman (medoid) | 0.7937 | 0.7937 | 0.0000 |
| Open-38: root-distance Spearman (5 random roots) | 0.7725 | 0.7725 | 0.0000 |
| Open-38: pairwise distance correlation | 0.5758 | 0.5758 | 0.0000 |
| Open-38: abstentions | 2/38 | 2/38 | 0 |
| Open-38: open cycles recovered | 2/2 | 2/2 | 0 |
| C. elegans 89.7k: pseudotime Spearman | 0.7821 | 0.7821 | 0.0000 |
| C. elegans 89.7k: root-distance Spearman | 0.7822 | 0.7822 | 0.0000 |
| C. elegans 89.7k: 37-type best fate AUROC | 0.9482 | 0.9482 | 0.0000 |
| Multi-terminal 13 active: Hungarian AUROC (0.5-fill) | 0.9036 | 0.9045 | +0.0009 |
| Multi-terminal 13 active: Hungarian AUROC (matched) | 0.9155 | 0.9165 | +0.0010 |
| Multi-terminal 13 active: exact fate counts | 7/13 | 8/13 | +1 |
| Multi-terminal 13 active: fate count MAE | 0.7692 | 0.6923 | -0.0769 |
| Multi-terminal 13 active: Brier score | 0.0613 | 0.0613 | 0.0000 |
| Multi-terminal all 17: Hungarian AUROC (0.5-fill) | 0.8379 | 0.8498 | +0.0119 |
| Multi-terminal all 17: Hungarian AUROC (matched) | 0.8470 | 0.8674 | +0.0204 |
| Multi-terminal all 17: exact fate counts | 7/17 | 8/17 | +1 |
| Multi-terminal all 17: fate count MAE | 1.7059 | 1.4706 | -0.2353 |
| Multi-terminal all 17: Brier score | 0.0810 | 0.0699 | -0.0111 |
| All 25 fate datasets: Hungarian AUROC (0.5-fill) | 0.8234 | 0.8262 | +0.0028 |
| All 25 fate datasets: Hungarian AUROC (matched) | 0.8296 | 0.8325 | +0.0029 |
| All 25 fate datasets: exact fate counts | 8/25 | 9/25 | +1 |
| All 25 fate datasets: fate count MAE | 1.5200 | 1.4400 | -0.0800 |
| All 25 fate datasets: Brier score | 0.1538 | 0.1531 | -0.0007 |
| Synthetic trees (12 multi-end): Hungarian AUROC | 0.9220 | 0.9220 | 0.0000 |
| Synthetic trees (12 multi-end): exact count rate | 11/12 | 11/12 | 0 |
| Synthetic trees (all 15): root-distance Spearman | 0.9460 | 0.9460 | 0.0000 |
| Potency stem discovery (3-limb star, 10 seeds) | 8/10 | 8/10 | 0 |
| Potency stem discovery: mean Spearman (10 seeds) | 0.8281 | 0.8281 | 0.0000 |
| High-dimensional d > n 2-spike `Projection.resolved()` signal axes kept (full `fit()` declines 20/20) | 0/20 | 20/20 | +20 |
| High-dimensional d > n 2-spike full `fit()` trajectories called | 0/20 | 0/20 | 0 |

### Null calibration, invariances, and robustness

| Stress test / null suite | Null class | v0.17.0 | v0.18.0 |
| --- | --- | ---: | ---: |
| 5-class core depth/shuffle/seed/swap/structureless | Classes 1–5 | 0/5 | 0/5 |
| 3×-thinned CD19 B cells: `root_distance_` depth AUROC (max, lower is better) | Class 1 | 0.9293 | 0.5252 |
| 3×-thinned CD19 B cells: `root_distance_` depth AUROC (mean, lower is better) | Class 1 | 0.8925 | 0.5173 |
| 3×-thinned Jurkat cells: `root_distance_` depth AUROC (max, lower is better) | Class 1 | 0.8130 | 0.5104 |
| 3×-thinned Jurkat cells: `root_distance_` depth AUROC (mean, lower is better) | Class 1 | 0.7751 | 0.5079 |
| 3×-thinned CD19 B new cells via `transform()`: `root_distance_` depth AUROC (max, lower is better) | Class 1 | 0.9369 | 0.5391 |
| 3×-thinned Jurkat new cells via `transform()`: `root_distance_` depth AUROC (max, lower is better) | Class 1 | 0.7926 | 0.6364 |
| Pure CD14 monocytes (3 normalizations × unr/root) | Class 1 | 0/6 | 0/6 |
| Real Jurkat & CD19 B binary 0/1 20× depth (no counts) | Class 1 | 0/10 | 0/10 |
| Real Jurkat & CD19 B binary 0/1 20× depth (with counts) | Class 1 | 0/10 | 0/10 |
| Multi-cluster 2,000-gene wide-depth Poisson mixtures (dv=1.0, with counts) | Class 1 | 12/12 | 0/12 |
| Multi-cluster 2,000-gene wide-depth NB theta=25 mixtures (dv=1.0, with counts) | Class 1 | 12/12 | 7/12 |
| Multi-cluster 2,000-gene wide-depth NB theta=10 mixtures (dv=1.0, with counts) | Class 1 | 12/12 | 12/12 |
| Multi-cluster 2,000-gene wide-depth Poisson mixtures (dv=1.0, no counts) | Class 1 | 12/12 | 12/12 |
| Multi-cluster sep=0.5 wide-depth Poisson mixtures (dv=1.0, with counts) | Class 1 | 1/12 | 0/12 |
| Multi-cluster NB theta=25 mixtures (dv=0.8, with counts) | Class 1 | 0/10 | 0/10 |
| Multi-cluster wide-depth mixtures (+1 duplicate / 4× copy, with counts) | Class 1 | 0/10 | 0/10 |
| Depth-confounded mixtures, dv=0.75 (no counts / with counts) | Class 1 | 0/30 | 0/30 |
| Depth-confounded mixtures, dv=1.0 (no counts) | Class 1 | 2/30 | 2/30 |
| Depth-confounded mixtures, dv=1.0 (with counts) | Class 1 | 2/30 | 0/30 |
| 50-draw geometric depth ramps (no counts) | Class 1 | 1/50 | 1/50 |
| 50-draw equal-step depth ramps (no counts) | Class 1 | 12/50 | 12/50 |
| 20-draw equal-step depth ramps (with counts) | Class 1 | 0/20 | 0/20 |
| Zero-dof 30×29 & 45×44 binary depth ramps | Class 1 | 0/60 | 0/60 |
| Sorted FACS blood mixtures with counts: min `root_distance_` AUROC (7 mixtures) | — | 0.9939 | 0.9939 |
| Uncoupled random counts on static 2-subcluster: mean `root_distance_` AUROC (10 seeds) | — | 0.9282 | 0.9282 |
| Duo ZhengMix discrete blood mixtures (4eq, 4uneq, 8eq) | Class 5 | 0/3 | 0/3 |
| Sorted FACS blood mixtures (`zheng_K3` remains active) | Class 5 | 1/7 | 1/7 |
| Sorted FACS blood mixtures with counts (`zheng_K3` remains active, 6 distinct matrices) | Class 5 | 1/7 | 1/7 |
| Sorted FACS pure single blood types | Class 5 | 0/5 | 0/5 |
| Isotropic 2–8 cluster clouds (4–12 SD) | Class 5 | 0/320 | 0/320 |
| Sparse i.i.d. NB PCA (no counts, 40 fresh seeds) | Class 5 | 9/40 | 9/40 |
| Sparse i.i.d. NB PCA (with counts, 40 fresh seeds) | Class 5 | 0/40 | 0/40 |
| Sparse i.i.d. Bernoulli(0.05) PCA | Class 5 | 0/5 | 0/5 |
| Sparse i.i.d. zero-inflated Gamma (30 fresh seeds) | Class 5 | 1/30 | 1/30 |
| Sparse i.i.d. lognormal (20 fresh seeds) | Class 5 | 0/20 | 0/20 |
| Symmetric potency null false orientations | Class 4 | 0/20 | 0/20 |
| Rare 1% minority forks (20k & 50k cells) | — | 8/8 | 8/8 |
| 95:5 density-uneven paths | — | 3/3 | 3/3 |
| 30-cluster 50k ARI (abstained) | Class 5 | 1.0000 | 1.0000 |
| Off-path static side-cloud beside 20k path | Class 5 | 0/1000 | 0/1000 |
| Out-of-sample ring-hole OOD AUROC (`p_id`) | — | 1.0000 | 1.0000 |
| Out-of-sample 70/30 tight/diffuse void OOD AUROC (`p_id`) | — | 0.8292 | 0.8292 |
| Rare 1.5% subpopulation false rejection (`p_id < 0.05`) | — | 1.2% | 1.2% |
| Exact copy of 80% duplicate mode mean `p_id` | — | 0.9521 | 0.9521 |
| Rooted asymmetric V-fork short-branch deletions | — | 0/15 | 0/15 |
| Rooted asymmetric V-fork pooled short-branch AUROC | — | 0.9994 | 0.9994 |
| Multi-loop rings recovered (bridged & touching) | — | 2/2 | 2/2 |
| 1- and 3-outlier curve resilience (500–5,000 cells, 10–100σ) | — | 0/35 | 0/35 |
| Rare 5% moving component beside 95% static cluster | — | 5/5 | 5/5 |
| Velocity direction certified under 3 extreme outliers | — | 5/5 | 5/5 |
| Static cluster active fraction when root sits inside it | — | 0.24% | 0.24% |
| Unequal branches: share of null pan-lineage genes called at q < 0.05 (`driver_table`) | — | 3.6% | 3.6% |
| Unequal branches: share of null pan-lineage genes called at q < 0.05 (`score_switch_genes` linear) | — | 0.2% | 0.2% |
| Appending 50 constant-zero columns max diff | Class 2 | 7.11e-15 | 7.11e-15 |
| 150k × 20 Poisson row-permutation noise-level drift | Class 2 | 0.00e+00 | 0.00e+00 |

## Known limitations

- **Sparse negative-binomial genes without raw counts:** Without `counts=`, sparse negative-binomial genes through PCA still give a false trajectory in `9/40` fresh draws; with `counts=`, `0/40`.
- **Depth ramps without raw counts:** When `counts=` is omitted on synthetic 20× depth ramps, Rheon still produces false calls on `12/50` equal-step ramps and `1/50` equal-ratio ramps (passing raw UMI `counts=` eliminates all of them: `0/20` equal-step ramps, `0/10` real binary 0/1 20× depth).
- **Sorted blood mixtures (`zheng_K3`) with or without counts:** `1/7` sorted FACS blood mixtures (`zheng_K3`, out of 6 distinct matrices) remains active both without raw counts and with raw counts (`1.921` bits in both `v0.17.0` and `v0.18.0`).
- **Overdispersed or uncounted 2,000-gene multi-cluster mixtures:** The piecewise multi-cluster count-null cure (`12/12 -> 0/12` at `dv = 1.0`) applies to Poisson counts with raw `counts=` supplied; on the same 2,000-gene mixtures, negative-binomial overdispersion still triggers `7/12` calls at `theta = 25` and `12/12` at `theta = 10`, and omitting raw `counts=` leaves `12/12` calls.
- **Held-out `transform(X_test)` depth attenuation on thinned abstained fits:** Compositional count-null whitening uses the observed per-cell library depth supplied to `fit(X, counts=...)`, so in-sample `root_distance_` and `transform(X)` are depth-invariant (`~0.51–0.54` AUROC). For unseen cells via `transform(X_test)` (no counts passed), largest depth AUROC drops from `0.9369` to `0.5391` on CD19 B cells and from `0.7926` to `0.6364` on Jurkat cells (so residual depth remains in new Jurkat cells).
- **CPU overhead on raw-count depth checks:** Piecewise cluster count-null checks make 10k-cell raw-count thinning checks `1.17×` slower on 4 CPU threads (`3.52 -> 4.12 s`) and 30k-cell binary depth checks slightly slower across all 3 pairs (`32.25 -> 33.99 s`).

## License and citation

MIT License — `Copyright (c) 2026 Alexander Tarashansky, OpenEvidence`. See [CITATION.cff](CITATION.cff).
