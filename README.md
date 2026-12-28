# Rheon

[![PyPI](https://img.shields.io/pypi/v/rheon-sc)](https://pypi.org/project/rheon-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Zero-tuning single-cell trajectory, cycle, and fate inference that refuses to hallucinate trajectories on null data.**

Rheon tests whether an embedding contains genuine low-dimensional trajectory structure before ordering cells, detecting cycles, or computing terminal fate probabilities. It requires no neighborhood count, bandwidth, diffusion scale, or abstention threshold; runs across CPU, CuPy CUDA, and PyTorch-only CUDA backends with bit-exact GPU parity (`0.00e+00` max difference between CuPy and PyTorch-only on the 89,701-cell *C. elegans* embryo); and stays invariant to row/column ordering, appended zero columns to machine precision (`7.1 × 10^-15`), and exact duplicates during `fit()` (while out-of-sample `p_id` reflects empirical duplicate multiplicity).

![Rheon benchmark summary](docs/figures/fig0_v0170_benchmark.png)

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

Pass raw integer UMI counts via `fit(X_pca, counts=raw_counts)` when sequencing depth varies sharply across cells so Rheon can certify compositional depth-only nulls directly.

## What changed in v0.17.0

1. **Unified single-source CUDA runtime (`-146` net lines in `src/rheon/`, bit-exact CuPy == PyTorch-only):** Retired the separate PyTorch fallback kernels and compiled the same NVRTC CUDA kernels through `libcuda` on the active PyTorch stream when CuPy is absent, improving CuPy-vs-PyTorch parity on the 89,701-cell *C. elegans* embryo from `1.6 × 10^-15` to `0.00e+00`. On an H100 GPU, PyTorch-only fits speed up `18.50×` on 2M cells (`974.9 s -> 52.7 s`; total Host+VRAM drops `79%–82%` across H100 containers, with `v0.16.0` peaking at `74.2–93.3 GiB` GPU / `105.1–124.2 GiB` total vs `22.0 GiB` total in `v0.17.0`), `18.15×` on a 1M-cell fork (`576.8 -> 31.8 s`, `-81.8%` memory), `14.26×` on a 1M-cell helix (`308.8 -> 21.7 s`), and `13.28×` on a 300k disc null (`98.4 -> 7.4 s`), while CuPy speeds up `6.01×` on a 1M-cell fork (`174.2 -> 29.0 s`), `4.68×` on a 300k disc (`22.3 -> 4.8 s`), `3.25×` on 2M cells (`163.1 -> 50.1 s`), and `2.52×` on *C. elegans* (`27.7 -> 11.0 s`). On an L4 GPU, *C. elegans* speeds up `3.58×` on CuPy (`80.1 -> 22.4 s`, `-46.7%` VRAM) and `6.04×` on PyTorch-only (`191.3 -> 31.7 s`, `-70.6%` VRAM).
2. **Exact host GEMM nearest-neighbor search and Chebyshev control-variate evidence (`1.83×–6.63×` faster on 4 of 5 large real scRNA-seq/image cohorts, `7.84×` on a 100×100 regular grid):** Replaces repeated exact eigendecompositions with single-value Chebyshev control-variates, Tukey jackknife standard errors, Pythagorean mode selection, and exact host GEMM kNN search, with power-of-2 `frexp/ldexp` rescaled double-precision search fixing `cKDTree` overflow sentinels on extreme `1e200` distant queries (where `v0.16.0` raised `IndexError` and `v0.17.0` returns finite `p_id = 0.0025`). On 8 CPU threads, 4 of 5 large real datasets speed up `1.83×–6.63×` with `21%–72%` lower RAM: `pbmc68k` (68.6k × 50) drops `1,097.9 -> 165.5 s` (`6.63×`, RAM `5.78 -> 1.62 GiB`; note terminal fate count changes from `28` to `21`), `davie57` fly brain (56.9k × 50) drops `650.0 -> 157.3 s` (`4.13×`, RAM `4.12 -> 1.65 GiB`; terminal fate count changes from `27` to `26`), `kmnist` handwritten characters (60k × 50, scaling benchmark) drops `207.9 -> 83.0 s` (`2.50×`, RAM `5.33 -> 1.76 GiB`), and *C. elegans* (89.7k × 50) drops `274.4 -> 150.3 s` (`1.83×`, RAM `3.12 -> 2.47 GiB`; `432.0 -> 176.9 s`, `2.44×` on 4 threads). On 4 threads, a simulated 100×100 regular grid drops `7.84×` (`22.05 -> 2.81 s`). The fifth large cohort (`macosko2015_retina`, 44.8k × 50) is slower (`69.65 -> 91.99 s`, `0.76×`, RAM `1.46 -> 1.70 GiB`) due to deeper conditional merge-tree checks.
3. **Exact conditional merge-tree entropy (`duo_zhengmix` `1/3 -> 0/3`):** Replaces the approximate merge-tree prior with exact conditional Shannon entropy and a three-pass unseen-node prior, dropping `duo_zhengmix8eq` from `1.2007` to `0.9851` bits (`0/3` across `4eq`, `4uneq`, and `8eq`) while preserving all 5 null classes (`0/5` core false calls), all 9 robustness guarantees from `v0.16.0`, and Open-38 accuracy (`Real-20 pt 0.6472`, `n13 0.9036`, `all17 0.8379`, *C. elegans* `pt 0.7821`, `37`-type fate AUROC `0.9482`).
4. **Zero-constant multi-limb potency stem discovery (`Axes.stem`):** Automatically identifies an interior progenitor stem when `potency_prior` is supplied on unrooted multi-branch manifolds (`0/10 -> 8/10` 3-limb star recovery, mean Spearman `0.2730 -> 0.8281`, at `0/20` false orientations on symmetric potency nulls).

## Benchmarks (v0.16.0 vs v0.17.0, strictly paired on identical hardware)

### Scaling and memory (isolated subprocess per run, 3 alternating pairs unless noted)

| Workload | v0.16.0 wall (s) | v0.17.0 wall (s) | Speedup | v0.16.0 Host / VRAM (GiB) | v0.17.0 Host / VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open-37 mean (CPU 4 vCPU) | 0.4268 | 0.4287 | 1.00× | 0.71 / — | 0.76 / — |
| Open-37 median (CPU 4 vCPU) | 0.2625 | 0.2678 | 0.98× | 0.71 / — | 0.76 / — |
| 100×100 lattice (CPU 4 vCPU) | 22.05 | 2.81 | 7.84× | 0.47 / — | 0.30 / — |
| 30-cluster 50k (CPU 4 vCPU) | 14.07 | 15.17 | 0.93× | 0.75 / — | 0.68 / — |
| C. elegans 89.7k (CPU 4 vCPU, 1 pair) | 431.96 | 176.95 | 2.44× | 2.96 / — | 2.00 / — |
| 2k × 2k Poisson L=2000 (CPU 4 vCPU) | 1.10 | 0.94 | 1.17× | 0.52 / — | 0.52 / — |
| 2k × 2k unlogged norm (CPU 4 vCPU) | 0.94 | 1.09 | 0.86× | 0.54 / — | 0.53 / — |
| 10k × 1k thinning null (CPU 4 vCPU) | 3.83 | 3.90 | 0.98× | 0.69 / — | 0.69 / — |
| 30k × 300 binary depth (CPU 4 vCPU) | 36.10 | 33.08 | 1.09× | 1.01 / — | 1.09 / — |
| 20k helix (CPU 8 vCPU) | 12.70 | 11.41 | 1.11× | 0.49 / — | 0.46 / — |
| 50k helix (CPU 8 vCPU) | 37.19 | 28.88 | 1.29× | 0.96 / — | 0.81 / — |
| pbmc68k 68.6k × 50 (CPU 8 vCPU, 1 pair) | 1097.89 | 165.52 | 6.63× | 5.78 / — | 1.62 / — |
| davie57 56.9k × 50 (CPU 8 vCPU, 1 pair) | 650.04 | 157.33 | 4.13× | 4.12 / — | 1.65 / — |
| kmnist 60k × 50 (CPU 8 vCPU) | 207.85 | 83.02 | 2.50× | 5.33 / — | 1.76 / — |
| C. elegans 89.7k (CPU 8 vCPU) | 274.41 | 150.27 | 1.83× | 3.12 / — | 2.47 / — |
| Retina 44.8k × 50 (CPU 8 vCPU) | 69.65 | 91.99 | 0.76× | 1.46 / — | 1.70 / — |
| 200k helix (H100 CuPy) | 7.47 | 3.98 | 1.88× | 2.41 / 1.33 | 2.78 / 1.70 |
| 1M helix (H100 CuPy) | 54.06 | 19.03 | 2.84× | 5.43 / 5.41 | 3.56 / 5.78 |
| 2M helix (H100 CuPy) | 163.06 | 50.14 | 3.25× | 9.39 / 11.51 | 4.51 / 12.15 |
| 200k fork (H100 CuPy) | 15.50 | 5.01 | 3.09× | 2.60 / 1.32 | 2.78 / 1.73 |
| 1M fork (H100 CuPy) | 174.24 | 29.01 | 6.01× | 5.94 / 8.43 | 3.57 / 6.15 |
| 300k disc null (H100 CuPy) | 22.32 | 4.77 | 4.68× | 2.65 / 3.72 | 2.64 / 2.24 |
| C. elegans 89.7k (H100 CuPy) | 27.72 | 11.00 | 2.52× | 3.00 / 1.74 | 2.89 / 1.45 |
| 200k helix (H100 PyTorch) | 36.75 | 6.59 | 5.57× | 7.41 / 5.45 | 5.78 / 2.29 |
| 1M helix (H100 PyTorch) | 308.77 | 21.66 | 14.26× | 16.66 / 32.64 | 6.59 / 7.16 |
| 2M helix (H100 PyTorch, 1 pair) | 974.89 | 52.69 | 18.50× | 30.87 / 93.32 | 7.54 / 14.45 |
| 200k fork (H100 PyTorch) | 54.02 | 7.75 | 6.97× | 7.42 / 6.48 | 5.78 / 2.42 |
| 1M fork (H100 PyTorch) | 576.83 | 31.78 | 18.15× | 23.04 / 55.34 | 6.61 / 7.64 |
| 300k disc null (H100 PyTorch) | 98.36 | 7.40 | 13.28× | 12.52 / 26.30 | 5.66 / 3.11 |
| C. elegans 89.7k (H100 PyTorch) | 73.61 | 16.95 | 4.34× | 7.17 / 3.71 | 5.88 / 1.90 |
| C. elegans 89.7k (L4 CuPy) | 80.10 | 22.38 | 3.58× | 2.96 / 1.44 | 2.75 / 0.77 |
| C. elegans 89.7k (L4 PyTorch) | 191.26 | 31.66 | 6.04× | 7.19 / 3.18 | 5.68 / 0.94 |

### Accuracy and topology (Open-38 & synthetic trees)

| Benchmark metric | v0.16.0 | v0.17.0 | Delta |
| --- | ---: | ---: | ---: |
| Open-38: pseudotime Spearman (0-fill) | 0.7207 | 0.7207 | 0.0000 |
| Open-38 Real-20: pseudotime Spearman (0-fill) | 0.6472 | 0.6472 | 0.0000 |
| Open-38 Syn-18: pseudotime Spearman (0-fill) | 0.8024 | 0.8024 | 0.0000 |
| Open-38: root-distance Spearman (argmin) | 0.7755 | 0.7755 | 0.0000 |
| Open-38 Real-20: root-distance Spearman (argmin) | 0.6721 | 0.6721 | 0.0000 |
| Open-38 Syn-18: root-distance Spearman (argmin) | 0.8904 | 0.8903 | -0.0001 |
| Open-38: root-distance Spearman (medoid) | 0.7937 | 0.7937 | 0.0000 |
| Open-38: root-distance Spearman (5 random roots) | 0.7725 | 0.7725 | 0.0000 |
| Open-38: pairwise distance correlation | 0.5759 | 0.5758 | -0.0001 |
| Open-38: abstentions | 2/38 | 2/38 | 0 |
| Open-38: open cycles recovered | 2/2 | 2/2 | 0 |
| C. elegans 89.7k: pseudotime Spearman | 0.7821 | 0.7821 | 0.0000 |
| C. elegans 89.7k: root-distance Spearman | 0.7822 | 0.7822 | 0.0000 |
| C. elegans 89.7k: 37-type best fate AUROC | 0.9482 | 0.9482 | 0.0000 |
| Multi-terminal 13 active: Hungarian AUROC (0.5-fill) | 0.9037 | 0.9036 | -0.0001 |
| Multi-terminal 13 active: Hungarian AUROC (matched) | 0.9156 | 0.9155 | -0.0001 |
| Multi-terminal 13 active: exact fate counts | 7/13 | 7/13 | 0 |
| Multi-terminal 13 active: fate count MAE | 0.7692 | 0.7692 | 0.0000 |
| Multi-terminal 13 active: Brier score | 0.0613 | 0.0613 | 0.0000 |
| Multi-terminal all 17: Hungarian AUROC (0.5-fill) | 0.8380 | 0.8379 | -0.0001 |
| Multi-terminal all 17: Hungarian AUROC (matched) | 0.8471 | 0.8470 | -0.0001 |
| Multi-terminal all 17: Brier score | 0.0809 | 0.0810 | +0.0001 |
| All 25 fate datasets: Hungarian AUROC (0.5-fill) | 0.8234 | 0.8234 | 0.0000 |
| All 25 fate datasets: Hungarian AUROC (matched) | 0.8296 | 0.8296 | 0.0000 |
| Synthetic trees (12 multi-end): Hungarian AUROC | 0.9220 | 0.9220 | 0.0000 |
| Synthetic trees (12 multi-end): exact count rate | 11/12 | 11/12 | 0 |
| Synthetic trees (all 15): root-distance Spearman | 0.9460 | 0.9460 | 0.0000 |
| Potency stem discovery (3-limb star, 10 seeds) | 0/10 | 8/10 | +8 |
| Potency stem discovery: mean Spearman (10 seeds) | 0.2730 | 0.8281 | +0.5551 |

### Null calibration, invariances, and robustness

| Stress test / null suite | Null class | v0.16.0 | v0.17.0 |
| --- | --- | ---: | ---: |
| 5-class core depth/shuffle/seed/swap/structureless | Classes 1–5 | 0/5 | 0/5 |
| Pure CD14 monocytes (3 normalizations × unr/root) | Class 1 | 0/6 | 0/6 |
| Real Jurkat & CD19 B binary 0/1 20× depth (no counts) | Class 1 | 0/10 | 0/10 |
| Real Jurkat & CD19 B binary 0/1 20× depth (with counts) | Class 1 | 0/10 | 0/10 |
| Depth-confounded mixtures, dv=0.75 (no counts / with counts) | Class 1 | 0/30 | 0/30 |
| Depth-confounded mixtures, dv=1.0 (no counts / with counts) | Class 1 | 2/30 | 2/30 |
| 50-draw geometric depth ramps (no counts) | Class 1 | 1/50 | 1/50 |
| 50-draw equal-step depth ramps (no counts) | Class 1 | 12/50 | 12/50 |
| 20-draw equal-step depth ramps (with counts) | Class 1 | 0/20 | 0/20 |
| Zero-dof 30×29 & 45×44 binary depth ramps | Class 1 | 0/60 | 0/60 |
| Duo ZhengMix discrete blood mixtures (4eq, 4uneq, 8eq) | Class 5 | 1/3 | 0/3 |
| Sorted FACS blood mixtures (`zheng_K3` remains active) | Class 5 | 1/7 | 1/7 |
| Sorted FACS pure single blood types | Class 5 | 0/5 | 0/5 |
| Isotropic 2–8 cluster clouds (4–12 SD) | Class 5 | 0/320 | 0/320 |
| Sparse i.i.d. NB PCA (no counts, 40 fresh seeds) | Class 5 | 8/40 | 9/40 |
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
| Appending 50 constant-zero columns max diff | Class 2 | 9.77e-15 | 7.11e-15 |
| 150k × 20 Poisson row-permutation noise-level drift | Class 2 | 3.69e-13 | 0.00e+00 |

## Known limitations

- **Sparse negative-binomial genes without raw counts:** Without `counts=`, sparse negative-binomial genes through PCA still give a false trajectory in `9/40` fresh draws (`8/40` in `v0.16.0`); with `counts=`, `0/40`.
- **Depth ramps without raw counts:** When `counts=` is omitted on synthetic 20× depth ramps, Rheon still produces false calls on `12/50` equal-step ramps and `1/50` equal-ratio ramps (passing raw UMI `counts=` eliminates all of them: `0/20` equal-step ramps, `0/10` real binary 0/1 20× depth).
- **Extreme depth-confounded mixtures (`dv = 1.0`) and sorted blood mixtures (`zheng_K3`):** Depth-confounded multi-cluster mixtures with log-depth SD `dv = 1.0` still trigger `2/30` false calls (with or without counts), and `1/7` sorted FACS blood mixtures (`zheng_K3`) remains active.
- **Root-distance leakage on thinned abstained fits:** On 3× thinned pure CD19 B cells, Rheon properly abstains (`0` false calls), but `root_distance_` (the fallback diagnostic distance) still correlates with thinning depth (AUROC `0.9293`); lower is better, and `root_distance_` should not be interpreted as biological progression when `abstained_` is `True`.
- **Large cohort runtime and fate-count tradeoffs:** On 8 CPU threads, `macosko2015_retina` (44.8k × 50) slows from `69.65` to `91.99 s` (`0.76×`), and on the two fastest large cohorts (`pbmc68k`, `davie57`) exact conditional merge-tree entropy changes the inferred terminal fate count (`28 -> 21` and `27 -> 26`).

## License and citation

MIT License — `Copyright (c) 2026 Alexander Tarashansky, OpenEvidence`. See [CITATION.cff](CITATION.cff).
