# Rheon

[![PyPI](https://img.shields.io/pypi/v/rheon-sc)](https://pypi.org/project/rheon-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Zero-tuning single-cell trajectory, cycle, and fate inference that refuses to hallucinate trajectories on null data.**

Rheon tests whether an embedding contains genuine low-dimensional trajectory structure before ordering cells, detecting cycles, or computing terminal fate probabilities. It requires no neighborhood count, bandwidth, diffusion scale, or abstention threshold; runs across CPU, CuPy CUDA, and PyTorch-only CUDA backends with bit-exact GPU parity (`0.00e+00` max difference between CuPy and PyTorch-only on the 89,701-cell *C. elegans* embryo); and stays invariant to row/column ordering, appended zero columns to machine precision (`1.6 × 10^-15`), and exact duplicates during `fit()` (while out-of-sample `p_id` reflects empirical duplicate multiplicity).

![Rheon benchmark summary](docs/figures/fig0_v0190_benchmark.png)

## Install

```bash
pip install rheon-sc
```

Python `>= 3.10`. Core dependencies are `numpy`, `scipy`, `scikit-learn`, and `ripser`. Optional GPU acceleration uses `cupy-cuda12x` or `torch` (a single shared CUDA kernel runtime runs identically on either CuPy or PyTorch-only installations).

## Quickstart

```python
import rheon

model = rheon.Rheon().fit(X_pca, counts=raw_counts, root=root_cell)  # omit counts= for non-count data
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

Passing raw UMI `counts=` activates compositional depth whitening and multi-cluster count-null certification; passing a `.pbx` file supplies both the embedding and counts automatically.

## What changed in v0.19.0

Rheon `0.19.0` adds four orthogonal, zero-tuning upgrades on top of `v0.18.0`, with zero new mandatory dependencies:

1. **Multi-group optimal-transport depth whitening & unseen-cell `transform()` whitener (`counts_null.py`, `model.py`):**
   - Extends compositional depth whitening from single homogeneous clouds to multi-cell-type static mixtures by merging depth-split sibling basins via streamed `O(nnz)` Cochran homogeneity testing (with no jump at `4,096` cells: `0.5067` at `4,096` vs `0.5051` at `4,097`) and recoloring each group's depth-conditional covariance onto its pooled group covariance (`cov_k^{-1/2} cov_glob^{1/2}`), while persisting a zero-pickle (`allow_pickle=False`) whitener inside `Rheon.save()` / `Rheon.load()` so unseen `transform(X_new)` queries also attenuate depth artifacts with exact `0.0` save/load drift.
   - On 5-seed 3×-thinned 4-type mixed human FACS PBMCs with the deepest cell as root and raw `counts=`, the within-type exposed linear depth probe drops from `0.8879` to `0.6443` (while preserving exact root-invariance of `support_` and `evidence_`; in 1 of 5 mixes both versions report a false trajectory over 750/1,000 cells, and there the leak stays at `0.91`), held-out `transform(X_test)` within-type depth AUROC drops from `0.9052` to `0.6735`, and inter-type separation `>= 0.99` rises from `5/15` to `12/15` (with a central cell as root, depth leak drops `0.8831 -> 0.6393` fitted and `0.8837 -> 0.6741` new cells, while inter-type separation rises `14/15 -> 15/15`), with `0.0` training-cell and save/load drift.
   - Unrooted static fits skip redundant whitening completely, speeding up 4-vCPU raw-count depth nulls by **`1.39×–2.26×`** (`2k × 2k` even depth `0.68 -> 0.31 s`, unlogged `0.71 -> 0.32 s`, `10k` thinned `2.60 -> 1.87 s`), while keeping `10/10` real sorted FACS human blood pairs at `min AUROC >= 0.9967`, `1/1,000` uncoupled random Poisson false triggers, and `1/200` heavy-tailed Student-$t_3$ false triggers.
2. **Zero-cliff two-stage interior + boundary potency stem discovery (`arrival.py`):**
   - Replaces the boundary-only potency check with a zero-cliff two-stage landmark-to-interior search so `potency_prior` locates stem cells sitting in the middle or off-center of a 1D path as well as at multi-limb branch hubs.
   - On 20-seed scRNA-seq count trajectories, midpoint-root recovery jumps from **`0/20` (`-0.0047`) to `18/20` (`0.8764`)**, the true start at 35% of the path (`rho > 0.9`) is found in **`8/20`, up from `0/20`**, 3-limb stars rise from `17/20` (`0.8498`) to `19/20` (`0.9275`), and 4-limb stars hold `20/20` (`0.9853`), with **`0/20`** false orientations on random noise potency and **`0/20`** on tied high-potency tips. On a second, curved simulation without counts, midpoint recovery rises from `0/20` to `5/20` (3-limb `16/20 -> 19/20`, 4-limb `15/20 -> 20/20`, 35% start `0/20` in both, noise `0/20`), with `1/20` false starts on tied tips there in both versions.
3. **Zero-dependency PBX v1 (`.pbx`) ingestion & CLI (`_pbx.py`, `cli.py`, `model.py`, `anndata_io.py`):**
   - `Rheon().fit("run.pbx")`, `m.transform("query.pbx")`, `embed_anndata("run.pbx")`, `read_pbx()`, `read_pbx_manifest()`, and the `rheon inspect` / `rheon fit` / `rheon transform` CLI read local `.pbx` files and HTTP(S) Range URLs directly using only Python's standard library + NumPy/SciPy (delegating to `panbiota_pbx` / `panbiota_atlas` when installed).
   - Enforces the frozen PBX v1 reader contract: hides all 7 legacy trajectory blocks (both `cell/`-prefixed and unprefixed) and `meta.flow` / `meta.tools.rheon`, validates CRC-32 and `int64` / `math.prod` bounds against hostile `0x80000005` overflow headers, maps `gene/svg` `uint8` categories, preserves proteomics unmeasured entries as `NaN`, aligns `pbx-manifest/v1` `cell_mask` slices, matches query genes strictly by ID/name, and applies `np.rint` to fractional EM counts only when `<= 1%` of molecule mass sits at `<= 0.5`.
4. **Double-double `(center, center_lo)` shift-anchor centering (`geometry.py`, `_project.py`, `_project.cu`):**
   - Preserves the exact Dekker low-order centering remainder across CPU (`longdouble`), GPU (`struct Two` on CuPy and PyTorch-only), and zero-pickle `save()`/`load()`, for values the shift does not itself round, dropping `+1e12` coordinate shift drift from **`1.22e-7` to `4.07e-12`** on the 500-cell CPU grid (`root_distance_` `0.0`) and from **`6.37e-5` to `3.63e-10`** on the 4,000-cell dataset on both CPU and L4 GPU (`0.0` CPU vs GPU projection diff, `0` fate flips; ordinary float values rounded by the shift itself remain `3.56e-3` in both versions).

### Direct `.pbx` and CLI usage

```python
import rheon

model = rheon.Rheon().fit("run.pbx", root="stem_cluster")
out = model.transform("query.pbx")
model.save("rheon_model.npz")
```

```bash
rheon inspect run.pbx
rheon fit run.pbx --root 0 --save-model rheon_model.npz --out fit.npz
rheon transform rheon_model.npz query.pbx --out query_out.npz
```

## Benchmarks (v0.18.0 vs v0.19.0, strictly paired on identical hardware)

### Scaling and memory (isolated subprocess per run, 3 alternating pairs unless noted)

| Workload | v0.18.0 wall (s) | v0.19.0 wall (s) | Speedup | v0.18.0 Host / VRAM (GiB) | v0.19.0 Host / VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open-37 mean (CPU 4 vCPU) | 0.4505 | 0.4595 | 0.98× | 0.76 / — | 0.75 / — |
| Open-37 median (CPU 4 vCPU) | 0.2889 | 0.2817 | 1.03× | 0.76 / — | 0.75 / — |
| 100×100 lattice (CPU 4 vCPU) | 1.82 | 1.80 | 1.01× | 0.29 / — | 0.30 / — |
| 30-cluster 50k (CPU 4 vCPU) | 10.41 | 10.09 | 1.03× | 0.72 / — | 0.74 / — |
| C. elegans 89.7k (CPU 4 vCPU, 1 pair) | 163.20 | 173.92 | 0.94× | 2.02 / — | 2.02 / — |
| 2k × 2k Poisson L=2000 (CPU 4 vCPU) | 0.68 | 0.31 | 2.23× | 0.52 / — | 0.53 / — |
| 2k × 2k unlogged norm (CPU 4 vCPU) | 0.71 | 0.32 | 2.26× | 0.54 / — | 0.52 / — |
| 10k × 1k thinning null (CPU 4 vCPU) | 2.60 | 1.87 | 1.39× | 0.70 / — | 0.70 / — |
| 30k × 300 binary depth (CPU 4 vCPU) | 19.13 | 18.80 | 1.02× | 1.12 / — | 1.10 / — |
| 20k helix (CPU 8 vCPU) | 13.09 | 13.32 | 0.98× | 0.46 / — | 0.46 / — |
| 50k helix (CPU 8 vCPU) | 34.29 | 34.53 | 0.99× | 0.84 / — | 0.85 / — |
| pbmc68k 68.6k × 50 (CPU 8 vCPU, 1 pair) | 170.79 | 168.12 | 1.02× | 1.63 / — | 1.60 / — |
| davie57 56.9k × 50 (CPU 8 vCPU, 1 pair) | 170.69 | 167.26 | 1.02× | 1.63 / — | 1.66 / — |
| kmnist 60k × 50 (CPU 8 vCPU) | 82.66 | 81.35 | 1.02× | 1.77 / — | 1.80 / — |
| C. elegans 89.7k (CPU 8 vCPU) | 108.61 | 109.83 | 0.99× | 2.50 / — | 2.49 / — |
| Retina 44.8k × 50 (CPU 8 vCPU) | 92.57 | 92.33 | 1.00× | 1.73 / — | 1.70 / — |
| 200k helix (H100 CuPy) | 5.39 | 5.15 | 1.05× | 2.78 / 1.70 | 2.78 / 1.70 |
| 1M helix (H100 CuPy) | 22.89 | 21.82 | 1.05× | 3.57 / 5.78 | 3.57 / 5.78 |
| 2M helix (H100 CuPy) | 59.59 | 54.87 | 1.09× | 4.51 / 12.15 | 4.51 / 12.15 |
| 200k fork (H100 CuPy) | 6.42 | 6.31 | 1.02× | 2.78 / 1.73 | 2.79 / 1.73 |
| 1M fork (H100 CuPy) | 32.34 | 32.32 | 1.00× | 3.57 / 6.15 | 3.57 / 6.15 |
| 300k disc null (H100 CuPy) | 6.26 | 6.16 | 1.02× | 2.64 / 2.24 | 2.65 / 2.24 |
| C. elegans 89.7k (H100 CuPy) | 13.15 | 13.85 | 0.95× | 2.91 / 1.49 | 2.89 / 1.49 |
| 200k helix (H100 PyTorch) | 8.05 | 7.90 | 1.02× | 5.79 / 2.36 | 5.79 / 2.36 |
| 1M helix (H100 PyTorch) | 24.66 | 24.35 | 1.01× | 6.59 / 7.16 | 6.58 / 7.16 |
| 2M helix (H100 PyTorch, 1 pair) | 65.69 | 61.73 | 1.06× | 7.58 / 14.45 | 7.62 / 14.45 |
| 200k fork (H100 PyTorch) | 9.56 | 9.00 | 1.06× | 5.79 / 2.49 | 5.79 / 2.49 |
| 1M fork (H100 PyTorch) | 35.22 | 33.01 | 1.07× | 6.61 / 7.64 | 6.59 / 7.64 |
| 300k disc null (H100 PyTorch) | 8.75 | 8.67 | 1.01× | 5.67 / 3.18 | 5.67 / 3.18 |
| C. elegans 89.7k (H100 PyTorch) | 19.16 | 18.77 | 1.02× | 5.88 / 1.97 | 5.89 / 1.97 |
| C. elegans 89.7k (L4 CuPy) | 22.35 | 22.33 | 1.00× | 2.75 / 0.77 | 2.74 / 0.77 |
| C. elegans 89.7k (L4 PyTorch) | 32.15 | 31.74 | 1.01× | 5.69 / 0.94 | 5.69 / 0.94 |
### Accuracy and topology (Open-38 & synthetic trees)

| Benchmark metric | v0.18.0 | v0.19.0 | Delta |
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
| Multi-terminal 13 active: Hungarian AUROC (0.5-fill) | 0.9033 | 0.9033 | 0.0000 |
| Multi-terminal 13 active: Hungarian AUROC (matched) | 0.9153 | 0.9153 | 0.0000 |
| Multi-terminal 13 active: exact fate counts | 8/13 | 8/13 | 0 |
| Multi-terminal 13 active: fate count MAE | 0.6923 | 0.6923 | 0.0000 |
| Multi-terminal 13 active: Brier score | 0.0613 | 0.0613 | 0.0000 |
| Multi-terminal all 17: Hungarian AUROC (0.5-fill) | 0.8489 | 0.8489 | 0.0000 |
| Multi-terminal all 17: Hungarian AUROC (matched) | 0.8665 | 0.8665 | 0.0000 |
| Multi-terminal all 17: exact fate counts | 8/17 | 8/17 | 0 |
| Multi-terminal all 17: fate count MAE | 1.4706 | 1.4706 | 0.0000 |
| Multi-terminal all 17: Brier score | 0.0699 | 0.0699 | 0.0000 |
| All 25 fate datasets: Hungarian AUROC (0.5-fill) | 0.8256 | 0.8256 | 0.0000 |
| All 25 fate datasets: Hungarian AUROC (matched) | 0.8318 | 0.8318 | 0.0000 |
| All 25 fate datasets: exact fate counts | 9/25 | 9/25 | 0 |
| All 25 fate datasets: fate count MAE | 1.4400 | 1.4400 | 0.0000 |
| All 25 fate datasets: Brier score | 0.1531 | 0.1531 | 0.0000 |
| Synthetic trees (12 multi-end): Hungarian AUROC | 0.9220 | 0.9220 | 0.0000 |
| Synthetic trees (12 multi-end): exact count rate | 11/12 | 11/12 | 0 |
| Synthetic trees (all 15): root-distance Spearman | 0.9460 | 0.9460 | 0.0000 |
| Potency stem discovery (3-limb star, 10 seeds) | 8/10 | 8/10 | 0 |
| Potency stem discovery: mean Spearman (10 seeds) | 0.8281 | 0.8281 | 0.0000 |
| High-dimensional d > n 2-spike `Projection.resolved()` signal axes kept (full `fit()` declines 20/20) | 20/20 | 20/20 | 0 |
| Potency midpoint path (`n=900`, 20 seeds): recovered (`rho > 0.65`) | 0/20 | 18/20 | +18 |
| Potency midpoint path (`n=900`, 20 seeds): mean Spearman | -0.0047 | 0.8764 | +0.8811 |
| Potency off-center `0.35` path (20 seeds): true start found (`rho > 0.9`) | 0/20 | 8/20 | +8 |
| Potency 3-limb scRNA-seq star (20 seeds): recovered (`rho > 0.65`) | 17/20 | 19/20 | +2 |
| Potency 4-limb scRNA-seq star (20 seeds): recovered (`rho > 0.65`) | 20/20 | 20/20 | 0 |
| High-dimensional d > n 2-spike full `fit()` trajectories called | 0/20 | 0/20 | 0 |

### Null calibration, invariances, and robustness

| Stress test / null suite | Null class | v0.18.0 | v0.19.0 |
| --- | --- | ---: | ---: |
| 5-class core depth/shuffle/seed/swap/structureless | Classes 1–5 | 0/5 | 0/5 |
| 3×-thinned CD19 B cells: `root_distance_` depth AUROC (max, lower is better) | Class 1 | 0.5252 | 0.5482 |
| 3×-thinned CD19 B cells: `root_distance_` depth AUROC (mean, lower is better) | Class 1 | 0.5173 | 0.5326 |
| 3×-thinned Jurkat cells: `root_distance_` depth AUROC (max, lower is better) | Class 1 | 0.5104 | 0.5687 |
| 3×-thinned Jurkat cells: `root_distance_` depth AUROC (mean, lower is better) | Class 1 | 0.5079 | 0.5333 |
| 3×-thinned CD19 B new cells via `transform()`: `root_distance_` depth AUROC (max, lower is better) | Class 1 | 0.6485 | 0.6534 |
| 3×-thinned Jurkat new cells via `transform()`: `root_distance_` depth AUROC (max, lower is better) | Class 1 | 0.6364 | 0.7006 |
| 3×-thinned 4-type mixed PBMCs: within-type exposed depth probe (5 seeds) | Class 1 | 0.8879 | 0.6443 |
| 3×-thinned 4-type mixed PBMCs: within-type OOD `transform()` depth AUROC | Class 1 | 0.9052 | 0.6735 |
| 3×-thinned 4-type mixed PBMCs: inter-type separation `>= 0.99` | Class 1 | 5/15 | 12/15 |
| Uncoupled random Poisson counts: false whitening triggers (1,000 seeds) | Class 1 | 0/1000 | 1/1000 |
| Uncoupled heavy-tailed Student-$t_3$: false whitening triggers (200 seeds) | Class 1 | 0/200 | 1/200 |
| Pure CD14 monocytes (3 normalizations × unr/root) | Class 1 | 0/6 | 0/6 |
| Real Jurkat & CD19 B binary 0/1 20× depth (no counts) | Class 1 | 0/10 | 0/10 |
| Real Jurkat & CD19 B binary 0/1 20× depth (with counts) | Class 1 | 0/10 | 0/10 |
| Multi-cluster 2,000-gene wide-depth Poisson mixtures (dv=1.0, with counts) | Class 1 | 0/12 | 0/12 |
| Multi-cluster 2,000-gene wide-depth NB theta=25 mixtures (dv=1.0, with counts) | Class 1 | 7/12 | 7/12 |
| Multi-cluster 2,000-gene wide-depth NB theta=10 mixtures (dv=1.0, with counts) | Class 1 | 12/12 | 12/12 |
| Multi-cluster 2,000-gene wide-depth Poisson mixtures (dv=1.0, no counts) | Class 1 | 12/12 | 12/12 |
| Multi-cluster sep=0.5 wide-depth Poisson mixtures (dv=1.0, with counts) | Class 1 | 0/12 | 0/12 |
| Multi-cluster NB theta=25 mixtures (dv=0.8, with counts) | Class 1 | 0/10 | 0/10 |
| Multi-cluster wide-depth mixtures (+1 duplicate / 4× copy, with counts) | Class 1 | 0/10 | 0/10 |
| Depth-confounded mixtures, dv=0.75 (no counts / with counts) | Class 1 | 0/30 | 0/30 |
| Depth-confounded mixtures, dv=1.0 (no counts) | Class 1 | 2/30 | 2/30 |
| Depth-confounded mixtures, dv=1.0 (with counts) | Class 1 | 0/30 | 0/30 |
| 50-draw geometric depth ramps (no counts) | Class 1 | 1/50 | 1/50 |
| 50-draw equal-step depth ramps (no counts) | Class 1 | 12/50 | 12/50 |
| 20-draw equal-step depth ramps (with counts) | Class 1 | 0/20 | 0/20 |
| Zero-dof 30×29 & 45×44 binary depth ramps | Class 1 | 0/60 | 0/60 |
| Sorted FACS blood mixtures with counts: min `root_distance_` AUROC (7 mixtures) | — | 0.9939 | 0.9930 |
| Uncoupled random counts on static 2-subcluster: mean `root_distance_` AUROC (10 seeds) | — | 0.9282 | 0.9282 |
| Duo ZhengMix discrete blood mixtures (4eq, 4uneq, 8eq) | Class 5 | 0/3 | 0/3 |
| Sorted FACS blood mixtures (`zheng_K3` remains active) | Class 5 | 1/7 | 1/7 |
| Sorted FACS blood mixtures with counts (`zheng_K3` remains active, 6 distinct matrices) | Class 5 | 1/7 | 1/7 |
| Sorted FACS pure single blood types | Class 5 | 0/5 | 0/5 |
| Isotropic 2–8 cluster clouds (4–12 SD) | Class 5 | 1/320 | 1/320 |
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
| Appending 50 constant-zero columns max diff | Class 2 | 1.22e-15 | 1.55e-15 |
| Exact-grid `+1e12` coordinate shift: max pseudotime diff (CPU) | Class 2 | 1.22e-7 | 4.07e-12 |
| 150k × 20 Poisson row-permutation noise-level drift | Class 2 | 0.00e+00 | 0.00e+00 |

## Known limitations

- **Sparse negative-binomial genes without raw counts:** Without `counts=`, sparse negative-binomial genes through PCA still give a false trajectory in `9/40` fresh draws; with `counts=`, `0/40`.
- **Depth ramps without raw counts:** When `counts=` is omitted on synthetic 20× depth ramps, Rheon still produces false calls on `12/50` equal-step ramps and `1/50` equal-ratio ramps (passing raw UMI `counts=` eliminates all of them: `0/20` equal-step ramps, `0/10` real binary 0/1 20× depth).
- **Sorted blood mixtures (`zheng_K3`) with or without counts:** `1/7` sorted FACS blood mixtures (`zheng_K3`, out of 6 distinct matrices) remains active both without raw counts and with raw counts (`1.921` bits in both `v0.18.0` and `v0.19.0`).
- **Overdispersed or uncounted 2,000-gene multi-cluster mixtures:** The piecewise multi-cluster count-null cure (`12/12 -> 0/12` at `dv = 1.0`) applies to Poisson counts with raw `counts=` supplied; on the same 2,000-gene mixtures, negative-binomial overdispersion still triggers `7/12` calls at `theta = 25` and `12/12` at `theta = 10`, and omitting raw `counts=` leaves `12/12` calls.
- **Held-out `transform(X_test)` depth attenuation on thinned abstained fits:** Compositional count-null whitening uses the observed per-cell library depth supplied to `fit(X, counts=...)`, keeping in-sample `root_distance_` and `transform(X)` up to `0.569` AUROC (`0.5482` max on CD19 B, `0.5687` max on Jurkat). For unseen cells of a single type via `transform(X_test)` (no counts passed, 6 paired draws), largest depth AUROC reaches `0.6534` on CD19 B (mean `0.5949`) and `0.7006` on Jurkat (mean `0.5876`).
- **OT covariance-recoloring tradeoff on single-type thinning:** Recoloring depth-whitened static components onto their pooled group covariance (`cov_k^{-1/2} cov_glob^{1/2}`) preserves inter-type distances in multi-type mixtures (`0.8879 -> 0.6443` 4-type PBMC within-type depth probe; `5/15 -> 12/15` inter-type separations `>= 0.99` from the deepest cell, `14/15 -> 15/15` from a central cell), while slightly raising single-type 3×-thinning `root_distance_` AUROC (`pure_cd19_b` `0.5252 -> 0.5482` max, `pure_jurkat` `0.5104 -> 0.5687` max; held-out `transform()` max `0.6485 -> 0.6534` / `0.6364 -> 0.7006`). In 1 of 5 mixed 4-type PBMC draws, both versions report a false trajectory over 750/1,000 cells, and there the depth leak stays at `0.91`. On `dyn_syn_dyntoy_disconn_1` with raw `counts=`, `root_distance_` Spearman moves `0.9780 -> 0.9610` (without `counts=`, `0.9780` in both) because 3 small synthetic terminal arms have mild depth-correlated progression at depth-half compositional SNR `1.31–1.47`, below real `pure_cd14_mono` (`1.46–1.51`), so the `2.0` variance gate is kept untouched.

## License and citation

MIT License — `Copyright (c) 2026 Alexander Tarashansky, OpenEvidence`. See [CITATION.cff](CITATION.cff).
