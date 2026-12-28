# Rheon

[![PyPI](https://img.shields.io/pypi/v/rheon-sc)](https://pypi.org/project/rheon-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Zero-tuning single-cell trajectory, cycle, and fate inference that refuses to hallucinate trajectories on null data.**

Rheon tests whether an embedding contains genuine low-dimensional trajectory structure before ordering cells, detecting cycles, or computing terminal fate probabilities. It requires no neighborhood-size, resolution, or pseudotime tuning knobs, stays invariant to row/column ordering and exact duplicates during `fit()` (while out-of-sample `p_id` reflects empirical duplicate multiplicity), and scales from small datasets to millions of cells on CPU or CUDA GPUs.

![Rheon v0.16.0 compared with v0.15.0: speed and memory, branch fates, cell ordering, and false calls on data with no trajectory](docs/figures/fig0_v0160_benchmark.png)

## What is new in v0.16.0

- **3.37x faster CPU fits and up to 2.20x faster million-cell GPU fits:** Across 37 open trajectories on matched 4-vCPU runs, mean fit time drops from 1.26 s to 0.37 s (median 0.89 s to 0.23 s, 3.88x faster; peak RAM 0.65 to 0.61 GiB). On 8 CPU threads (3 interleaved isolated pairs each), 20,000-cell curves drop from 42.2 s to 37.9 s (1.11x) and 50,000-cell curves drop from 73.2 s to 59.6 s (1.23x). On 4 CPU threads, 30-cluster 50,000-cell mixtures drop from 19.4 s to 8.8 s (2.21x, 1 paired run, ARI 1.0000), 100 x 100 uniform lattices drop 2.90x from 27.1 s to 9.3 s, and 30,000-cell binary depth checks drop 1.36x from 29.5 s to 21.7 s (peak RAM 1.06 to 0.94 GiB). On H100 (CuPy), 2M-cell curves accelerate 2.20x (359.0 s to 163.3 s; host RAM median 7.32 to 7.03 GiB across overlapping pairs, total Host+VRAM 17.60 to 19.03 GiB), 1M curves 1.45x (96.2 s to 66.3 s), and 1M forks 1.23x (87.2 s to 71.1 s, AUROC 1.000); H100 PyTorch-only 1M curves accelerate 1.29x (477.9 s to 371.0 s). On 200k curves and forks, 3-pair run ranges overlap (1 of 3 v0.16.0 pairs was slower).
- **Stronger real-data ordering, multi-terminal fates, and full cycle detection:** Continuous-time Brownian-scaled Helmholtz ordering lifts real-20 biological pseudotime Spearman from 0.6326 to 0.6472 (both-ordered real-19: 0.6659 to 0.6813; *C. elegans* 89.7k: 0.7780 to 0.7821) while cutting false pan-lineage driver-gene calls on unequal-rate forks (share of null genes called at BH q < 0.05) from 100.0% to 3.6% (`driver_table`) and 52.2%/99.8% to 0.2%/0.0% (`score_switch_genes`). Multi-terminal fate inference lifts 13-dataset Hungarian AUROC from 0.8970 to 0.9037 (Brier 0.0728 to 0.0613, count MAE 1.000 to 0.769, exact matches 6/13 to 7/13) and 17-dataset AUROC from 0.7956 to 0.8380 (Brier 0.1138 to 0.0809, exact 6/17 to 7/17); both mean AUROC gains are concentrated in `dyngen_1` (0.848 to 0.998; the other 12 of 13 shift 0.901 to 0.897) and `mesoderm_loh` (0.363 to 0.998; the other 15 of 17 shift 0.821 to 0.817). Both open cyclic datasets (1/2 to 2/2) and multi-loop rings (0/2 to 2/2) now recover all loops.
- **Tighter negative controls across normalizations, sparse nulls, and depth mixtures:** Multiplicity-weighted radial-independence and dispersion-calibrated count tests eliminate false calls on scaled and Pearson-normalized pure monocytes (4/6 to 0/6), 20x-thinned binary B-cell/Jurkat nulls (1/10 to 0/10 with and without `counts=`), moderate-depth discrete mixtures (2/30 to 0/30), and sparse/heavy-tailed i.i.d. nulls (NB with counts: 2/5 to 0/5 on Scanpy PCA and 4/5 to 0/5 on `log1p`; Bernoulli PCA 5/5 to 0/5; zero-inflated Gamma 5/5 to 0/5; Scanpy NB PCA without `counts=` drops 5/5 to 1/5), while cutting extreme depth-spread discrete-mixture false calls by 92% (25/30 to 2/30).
- **Calibrated out-of-sample `p_id`, short-branch preservation, and outlier resilience:** Multiplicity-preserving local distance-ratio conformal calibration cures out-of-distribution `p_id` inversion (ring void AUROC 0.0082 to 1.0000, heteroscedastic 70/30 void 0.1238 to 0.8292, rare 1.5% subpopulation false rejection 100.0% to 1.2%, 80% duplicate-mode `p_id` 0.0196 to 0.9521). Local tangent filtering stops rooted asymmetric forks from deleting shorter branches (10/15 to 0/15 deleted; pooled short-branch AUROC 0.6664 to 0.9994 across all 3 lengths, worst length 0.5999 to 0.9995), smooth bounded-influence weights stop single outliers from collapsing active curves (4/5 to 0/5 flips), rooting in a static cluster drops static-cell activation from 100.0% to 0.24% (4/5 seeds 0.0%, 1/5 seed 1.2%), rare 5% active components recover beside 95% static noise (0/5 to 5/5), and unit-vector velocity tests resist outlier velocity cells (0/5 to 5/5).

## Installation

```bash
pip install rheon-sc
```

Optional CUDA acceleration uses CuPy (`cupy-cuda12x`) or PyTorch (`torch`) when installed; Rheon automatically selects CUDA when available (`device="auto"`).

## Quick start

```python
import rheon

model = rheon.Rheon(device="auto", random_state=0)
model.fit(X_pca, root=root_cell, counts=raw_counts)  # root and counts are optional

if not model.abstained_:
    pseudotime = model.pseudotime_       # [0, 1] trajectory ordering (NaN on static cells)
    fates = model.fate_probs_            # (n_cells, n_fates) absorption probabilities
    cycles = model.n_cycles_             # detected closed-loop count
```

Pass raw integer UMI counts (or exact unsubsetted `normalize_total` + `log1p` matrices) via `counts=` whenever sequencing depth varies strongly across a homogeneous population.

## Benchmarks (v0.15.0 vs v0.16.0)

### Trajectory ordering and cycle detection (38 open benchmarks)

Across all 38 open datasets, both versions decline the same 2 datasets (`macro_saliba` and `dyntoy_disconn_1`, 2/38 abstentions: 1/20 real and 1/18 synthetic). Switching rooted acyclic trajectories from cell-count ranks to continuous-time Brownian-scaled Helmholtz diffusion lifts real-20 pseudotime Spearman from 0.6326 to 0.6472 (both-ordered real-19: 0.6659 to 0.6813; *C. elegans* 89.7k: 0.7780 to 0.7821) and distance correlation from 0.5733 to 0.5759, while trading synthetic-18 pseudotime Spearman from 0.8398 to 0.8024 (overall 38-set pseudotime Spearman 0.7307 to 0.7207; root-distance Spearman improves 0.7748 to 0.7755). Both open cyclic trajectories now detect their cycle (1/2 to 2/2, rescuing `dyntoy_cyclic_2`).

| Metric | v0.15.0 | v0.16.0 | Change |
| --- | ---: | ---: | ---: |
| Open-38 abstentions (of 38) | 2 | 2 | 0 |
| Open-38 real-20 abstentions (of 20) | 1 | 1 | 0 |
| Open-38 synthetic-18 abstentions (of 18) | 1 | 1 | 0 |
| Open-38 pseudotime Spearman (0-filled) | 0.7307 | 0.7207 | -0.0100 |
| Open-38 root-distance Spearman (argmin) | 0.7748 | 0.7755 | +0.0007 |
| Open-38 root-distance Spearman (medoid) | 0.7916 | 0.7937 | +0.0021 |
| Open-38 root-distance Spearman (rand5) | 0.7711 | 0.7725 | +0.0014 |
| Open-38 distance correlation (argmin) | 0.5733 | 0.5759 | +0.0026 |
| Open-38 real-20 pseudotime Spearman | 0.6326 | 0.6472 | +0.0146 |
| Open-38 real-20 root-distance Spearman | 0.6699 | 0.6721 | +0.0022 |
| Open-38 synthetic-18 pseudotime Spearman | 0.8398 | 0.8024 | -0.0374 |
| Open-38 synthetic-18 root-distance Spearman | 0.8913 | 0.8904 | -0.0009 |
| Open-38 both-ordered (36 sets) pseudotime Spearman | 0.7713 | 0.7608 | -0.0105 |
| Open-38 both-ordered real (19 sets) pseudotime Spearman | 0.6659 | 0.6813 | +0.0154 |
| Open-38 both-ordered synthetic (17 sets) pseudotime Spearman | 0.8892 | 0.8496 | -0.0396 |
| Open cyclic datasets with cycle detected (of 2) | 1 | 2 | +1 |
| C. elegans 89.7k pseudotime Spearman | 0.7780 | 0.7821 | +0.0041 |
| C. elegans 89.7k root-distance Spearman | 0.7822 | 0.7822 | 0.0000 |

### Branch fate inference

Multi-terminal fate accuracy rises across both the 13 active multi-branch benchmarks (0.8970 to 0.9037, matched 0.9154 to 0.9156, Brier 0.0728 to 0.0613, count MAE 1.0000 to 0.7692, exact matches 6/13 to 7/13) and the full 17-dataset multi-terminal panel (0.7956 to 0.8380, matched 0.8096 to 0.8471, exact matches 6/17 to 7/17). Both mean AUROC lifts are driven by single-dataset rescues: `dyngen_1` rises 0.8482 to 0.9975 (without it, the remaining 12 of 13 shift 0.901 to 0.897) and `mesoderm_loh` rises 0.3633 to 0.9975 (without those two, the remaining 15 of 17 shift 0.821 to 0.817). Anchor hit rate on the 13 sets moves from 0.8910 to 0.8590 (`cellbench_sc1` ends found moves from 1.0 to 0.5, AUROC 0.9553 to 0.9526). On the 12 simulated multi-branch trees, Rheon keeps 11/12 exact branch counts (0.9220 AUROC) and recovers all 8/8 1% rare minority forks at 20,000 and 50,000 cells.

| Benchmark and metric | v0.15.0 | v0.16.0 | Change |
| --- | ---: | ---: | ---: |
| Multi-terminal 13 active: Hungarian AUROC (0.5-fill) | 0.8970 | 0.9037 | +0.0067 |
| Multi-terminal 13 active: Hungarian AUROC (matched) | 0.9154 | 0.9156 | +0.0002 |
| Multi-terminal 13 active: anchor hit rate | 0.8910 | 0.8590 | -0.0320 |
| Multi-terminal 13 active: fate Brier score (13/13 active) | 0.0728 | 0.0613 | -0.0115 |
| Multi-terminal 13 active: terminal count MAE | 1.0000 | 0.7692 | -0.2308 |
| Multi-terminal 13 active: exact terminal count (of 13) | 6 | 7 | +1 |
| CellBench sc1: Hungarian AUROC (0.5-fill) | 0.9553 | 0.9526 | -0.0027 |
| CellBench sc1: anchor hit rate | 1.0000 | 0.5000 | -0.5000 |
| Multi-terminal all 17: Hungarian AUROC (0.5-fill) | 0.7956 | 0.8380 | +0.0424 |
| Multi-terminal all 17: Hungarian AUROC (matched) | 0.8096 | 0.8471 | +0.0375 |
| Multi-terminal all 17: anchor hit rate | 0.7108 | 0.7241 | +0.0133 |
| Multi-terminal all 17: fate Brier score | 0.1138 | 0.0809 | -0.0329 |
| Multi-terminal all 17: terminal count MAE | 1.8235 | 1.7059 | -0.1176 |
| Multi-terminal all 17: exact terminal count (of 17) | 6 | 7 | +1 |
| All 25 fate datasets: Hungarian AUROC (0.5-fill) | 0.8183 | 0.8234 | +0.0051 |
| All 25 fate datasets: Hungarian AUROC (matched) | 0.8279 | 0.8296 | +0.0017 |
| All 25 fate datasets: anchor hit rate | 0.8633 | 0.8467 | -0.0166 |
| All 25 fate datasets: fate Brier score (25/25 active) | 0.1598 | 0.1538 | -0.0060 |
| All 25 fate datasets: terminal count MAE | 1.6400 | 1.5200 | -0.1200 |
| All 25 fate datasets: exact terminal count (of 25) | 7 | 8 | +1 |
| Single-end 12 sets: Hungarian AUROC (0.5-fill) | 0.7330 | 0.7365 | +0.0035 |
| Single-end 12 sets: Hungarian AUROC (matched) | 0.7330 | 0.7365 | +0.0035 |
| Single-end 12 sets: anchor hit rate | 0.8333 | 0.8333 | 0.0000 |
| Single-end 12 sets: fate Brier score | 0.2541 | 0.2540 | -0.0001 |
| Single-end 12 sets: terminal count MAE | 2.3333 | 2.3333 | 0.0000 |
| Single-end 12 sets: exact terminal count (of 12) | 1 | 1 | 0 |
| Simulated trees 12 multi: exact branch count (of 12) | 11 | 11 | 0 |
| Simulated trees 12 multi: anchor hit rate | 0.9167 | 0.9167 | 0.0000 |
| Simulated trees 12 multi: Hungarian AUROC | 0.9219 | 0.9220 | +0.0001 |
| Simulated trees 3 linear: exact single-end count (of 3) | 0 | 0 | 0 |
| Simulated trees all 15: root-distance Spearman | 0.9461 | 0.9460 | -0.0001 |
| C. elegans 89.7k (37 labels): best-match AUROC | 0.9481 | 0.9482 | +0.0001 |
| C. elegans 89.7k (37 labels): Hungarian AUROC (0.5-fill) | 0.6910 | 0.6910 | 0.0000 |
| C. elegans 89.7k (37 labels): Hungarian AUROC (matched) | 0.9712 | 0.9711 | -0.0001 |
| C. elegans 89.7k: predicted fates | 15 | 15 | 0 |
| 20k and 50k 1% rare forks: minor branch recovered (of 8) | 8 | 8 | 0 |
| 95:5 uneven-density paths: active recovery (of 3) | 3 | 3 | 0 |

### Calibration, edge-case robustness, and driver-gene control

| Stress test | v0.15.0 | v0.16.0 | Change |
| --- | ---: | ---: | ---: |
| Out-of-sample `p_id` ring-void AUROC (5 seeds) | 0.0082 | 1.0000 | +0.9918 |
| Out-of-sample `p_id` 70/30 heteroscedastic void AUROC | 0.1238 | 0.8292 | +0.7054 |
| Out-of-sample `p_id` rare 1.5% subpop false rejection | 1.0000 | 0.0120 | -0.9880 |
| Out-of-sample `p_id` 80% duplicate-mode mean `p_id` | 0.0196 | 0.9521 | +0.9325 |
| Asymmetric rooted V-fork short branches deleted (of 15) | 10 | 0 | -10 |
| Asymmetric rooted V-fork pooled short-branch AUROC (of 15) | 0.6664 | 0.9994 | +0.3330 |
| Multi-loop ring recovery (of 2 topologies) | 0 | 2 | +2 |
| Single-outlier active-to-abstained flips (of 5) | 4 | 0 | -4 |
| Unequal branches: share of null genes called by `driver_table` at q < 0.05 | 1.0000 | 0.0360 | -0.9640 |
| Unequal branches: share of null linear genes called by `score_switch_genes` at q < 0.05 | 0.5220 | 0.0020 | -0.5200 |
| Unequal branches: share of null tanh genes called by `score_switch_genes` at q < 0.05 | 0.9980 | 0.0000 | -0.9980 |
| Root inside static cluster: static active fraction | 1.0000 | 0.0024 | -0.9976 |
| Rare 5% active component beside 95% static (of 5) | 0 | 5 | +5 |
| Velocity orientation with 3 outlier cells (of 5) | 0 | 5 | +5 |

### Negative controls and invariance (all 5 null classes)

Every mandatory null class passes cleanly (0 false calls across all 5 classes). In addition, v0.16.0 eliminates false calls on scaled and Pearson-normalized pure monocytes (4/6 to 0/6), 20x-thinned binary B-cell/Jurkat nulls (1/10 to 0/10 with and without `counts=`), moderate-depth discrete mixtures (2/30 to 0/30), and sparse/heavy-tailed i.i.d. nulls (NB with `counts=`: 2/5 to 0/5 on Scanpy PCA and 4/5 to 0/5 on `log1p`; Bernoulli PCA 5/5 to 0/5; zero-inflated Gamma 5/5 to 0/5; Scanpy NB PCA without `counts=` drops 5/5 to 1/5), cuts extreme depth-spread discrete-mixture false calls from 25/30 to 2/30, and reduces false calls on v0.15.0's 50 geometric no-counts depth ramps from 2/50 to 1/50.

| Null class / stress panel | Test description | v0.15.0 | v0.16.0 |
| --- | --- | ---: | ---: |
| Class 1 depth standard (of 116) | Poisson, 20x rising (norm_f32, raw, unlogged, bin01), 6 thinned real draws, 30/45-cell zero-dof | 0 | 0 |
| Class 1 depth 30k binary with counts | 30,000-cell binary depth ramp with counts= (false fates on 1 fit) | 0 | 0 |
| Class 1 real 20x binary with counts (of 10) | 20x-thinned binary Jurkat and CD19+ B cells with counts= | 1 | 0 |
| Class 1 real 20x binary without counts (of 10) | 20x-thinned binary Jurkat and CD19+ B cells without counts= | 1 | 0 |
| Class 1 discrete mix log SD 0.75 no counts (of 30) | Discrete K=3,5,8 mixtures, moderate depth spread | 2 | 0 |
| Class 1 discrete mix log SD 0.75 with counts (of 30) | Discrete K=3,5,8 mixtures, moderate depth spread | 2 | 0 |
| Class 1 discrete mix log SD 1.0 no counts (of 30) | Discrete K=3,5,8 mixtures, extreme depth spread | 25 | 2 |
| Class 1 discrete mix log SD 1.0 with counts (of 30) | Discrete K=3,5,8 mixtures, extreme depth spread | 25 | 2 |
| Class 5 sparse NB Scanpy PCA without counts (of 5) | i.i.d. NB(mu=0.03, phi=20) CP10K+log1p+PCA20, no counts= | 5 | 1 |
| Class 5 sparse NB Scanpy PCA with counts (of 5) | i.i.d. NB(mu=0.03, phi=20) CP10K+log1p+PCA20 with counts= | 2 | 0 |
| Class 5 sparse NB log1p with counts (of 5) | i.i.d. NB(mu=0.1, phi=10) d=20 with counts= | 4 | 0 |
| Class 5 sparse Bernoulli PCA (of 5) | i.i.d. Bernoulli(0.05) d=30 PCA(15), no counts= | 5 | 0 |
| Class 5 zero-inflated Gamma (of 5) | i.i.d. zero-inflated Gamma d=10, no counts= | 5 | 0 |
| Class 2 permutation standard | Row/col shuffle drift, 16 cyclic flips, 24 unit squares (max drift) | 0.0000 | 0.0000 |
| Class 2 permutation 150k Poisson | Discrete Poisson 150,000-cell noise-level shuffle drift | 0.0000 | 0.0000 |
| Class 3 seeds (of 11) | Real-data call flips across 5 seeds | 0 | 0 |
| Class 4 role swap (of 5) | Root-exchange mismatches | 0 | 0 |
| Class 5 structureless standard (of 426) | 94 standard shapes, 320 iso-clusters, 6 discs at 300k, 30-cluster 50k, 5 FACS pure | 0 | 0 |
| Class 5 pure CD14+ monocytes all norms (of 6) | log1p unscaled/scaled and Pearson, unrooted and rooted | 4 | 0 |
| Class 5 FACS mixtures diagnostic (of 7) | Multi-population FACS mixtures (zheng_K3 remains) | 1 | 1 |
| Class 5 PBMC mixtures (of 3) | Discrete 4-type and 8-type PBMC mixtures | 1 | 1 |
| Class 5 30-cluster 50k partition ARI | Separated 30-cluster 50,000-cell partition accuracy | 1.0000 | 1.0000 |

### Runtime and peak memory (strictly paired same-hardware runs)

All CPU rows were measured strictly paired on matched Google Cloud nodes (3 interleaved fresh-subprocess pairs per workload for 20k/50k helices, 100 x 100 lattice, and all four raw-count null workloads so every peak RAM figure is that workload's own `VmHWM`; 3 warm repeats for 37 open datasets; 1 paired run each for 30-cluster 50k on 4 vCPU and *C. elegans* 89.7k on 4 vCPU). All GPU rows were measured strictly paired in 3 interleaved fresh-subprocess repeats on the same GPU container with 50 ms `nvidia-smi` peak VRAM polling and `VmHWM` host RSS. On 200k curves (CuPy and PyTorch), 200k forks (CuPy), and 300k disc (PyTorch: 62.18 to 68.14 s median, 1 of 3 pairs faster at 46.34 to 42.06 s), 3-pair spreads overlap and do not represent clear speedups or slowdowns.

| Workload and backend | v0.15.0 time | v0.16.0 time | Speedup | v0.15.0 RAM | v0.16.0 RAM | v0.15.0 VRAM | v0.16.0 VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 37 open datasets mean (CPU 4 vCPU) | 1.26 s | 0.37 s | 3.37x | 0.65 GiB | 0.61 GiB | — | — |
| 37 open datasets median (CPU 4 vCPU) | 0.89 s | 0.23 s | 3.88x | 0.65 GiB | 0.61 GiB | — | — |
| 20k helix (CPU 8 vCPU) | 42.18 s | 37.92 s | 1.11x | 1.27 GiB | 1.23 GiB | — | — |
| 50k helix (CPU 8 vCPU) | 73.23 s | 59.59 s | 1.23x | 1.42 GiB | 1.42 GiB | — | — |
| 30-cluster 50k (CPU 4 vCPU) | 19.42 s | 8.77 s | 2.21x | 1.12 GiB | 0.98 GiB | — | — |
| 100 x 100 lattice (CPU 4 vCPU) | 27.07 s | 9.33 s | 2.90x | 0.43 GiB | 0.42 GiB | — | — |
| C. elegans 89.7k (CPU 4 vCPU) | 262.88 s | 496.08 s | 0.53x | 1.96 GiB | 2.94 GiB | — | — |
| 2k x 2k Poisson L=2000 (CPU 4 vCPU) | 0.84 s | 0.70 s | 1.20x | 0.49 GiB | 0.54 GiB | — | — |
| 2k x 2k unlogged norm (CPU 4 vCPU) | 1.11 s | 0.94 s | 1.18x | 0.52 GiB | 0.54 GiB | — | — |
| 10k x 1k thinning null (CPU 4 vCPU) | 3.09 s | 2.11 s | 1.47x | 0.92 GiB | 0.96 GiB | — | — |
| 30k x 300 binary depth (CPU 4 vCPU) | 29.51 s | 21.70 s | 1.36x | 1.06 GiB | 0.94 GiB | — | — |
| C. elegans 89.7k (L4 CuPy) | 46.18 s | 77.88 s | 0.59x | 2.49 GiB | 2.92 GiB | 1.25 GiB | 1.44 GiB |
| C. elegans 89.7k (H100 CuPy) | 15.93 s | 24.51 s | 0.65x | 2.57 GiB | 3.00 GiB | 1.63 GiB | 1.77 GiB |
| 200k helix (H100 CuPy) | 13.22 s | 12.36 s | 1.07x | 2.49 GiB | 2.41 GiB | 1.58 GiB | 1.44 GiB |
| 200k fork AUROC 1.000 (H100 CuPy) | 9.50 s | 9.25 s | 1.03x | 2.44 GiB | 2.49 GiB | 1.59 GiB | 1.75 GiB |
| 300k disc 0 FP (H100 CuPy) | 22.07 s | 20.89 s | 1.06x | 2.67 GiB | 2.70 GiB | 3.65 GiB | 3.76 GiB |
| 1M helix (H100 CuPy) | 96.22 s | 66.32 s | 1.45x | 4.18 GiB | 4.47 GiB | 5.27 GiB | 5.63 GiB |
| 1M fork AUROC 1.000 (H100 CuPy) | 87.18 s | 71.11 s | 1.23x | 3.99 GiB | 4.98 GiB | 8.24 GiB | 8.63 GiB |
| 2M helix (H100 CuPy) | 359.03 s | 163.34 s | 2.20x | 7.32 GiB | 7.03 GiB | 10.26 GiB | 11.99 GiB |
| C. elegans 89.7k (H100 PyTorch) | 37.57 s | 75.65 s | 0.50x | 6.85 GiB | 7.16 GiB | 2.87 GiB | 3.71 GiB |
| 200k helix (H100 PyTorch) | 50.14 s | 48.86 s | 1.03x | 7.48 GiB | 7.73 GiB | 4.45 GiB | 4.94 GiB |
| 300k disc 0 FP (H100 PyTorch) | 62.18 s | 68.14 s | 0.91x | 12.62 GiB | 12.53 GiB | 24.72 GiB | 22.71 GiB |
| 1M helix (H100 PyTorch) | 477.88 s | 370.98 s | 1.29x | 14.08 GiB | 18.60 GiB | 19.76 GiB | 32.36 GiB |

## Known limitations

- **Without `counts=` on unnormalized depth ramps and sparse NB counts:** Passing raw `counts=` keeps all tested 2,000-cell ramps at 0/20 false calls in both versions (0/10 binary and 0/10 unnormalized `log1p(raw)`) and keeps Scanpy NB PCA at 0/5 (down from 2/5). Without `counts=`, Scanpy NB PCA still yields 1/5 false calls (down from 5/5); false calls drop from 2/50 to 1/50 on v0.15.0's geometric depth draws (400-cell 500-gene binary: 1/10 to 0/10; 2,000-cell binary: 1/10 to 1/10; all other 30 draws stay 0/30). On a separate set of linear depth draws with uniform Dirichlet gene frequencies, PCA alone gives 10/10 false calls on 2,000-cell binary in both versions and 0/10 to 2/10 on 2,000-cell unnormalized `log1p(raw)` (all other 30 draws stay 0/30).
- **`root_distance_` under 3x binomial thinning:** On 3x-thinned pure CD19+ B cells with `counts=` given, `pseudotime_` abstains cleanly, while diagnostic `root_distance_` still correlates with library size (AUROC 0.9293 in both versions).
- **Discrete immune mixtures with internal continuums or extreme depth skew:** On `duo_zhengmix8eq`, B cells, NK cells, and monocytes stay static while the naive-to-memory T-cell continuum remains active; on `zheng_K3` and extreme depth-spread discrete mixtures (log SD 1.0, 2/30), residual sparse bridges can still activate. Uneven cluster noise across separated clouds also remains an open limitation.
- **Very small rare side-branches:** While 1% minority branches are recovered 8/8 times at 20,000 and 50,000 cells (200 to 500 branch cells), a 30-cell (1% of 3,000) side-branch is below the statistical evidence floor (0/6 in both versions).
- **Runtime and memory tradeoffs on *C. elegans* and PyTorch-only 1M:** Deleting the legacy `n = 4096` noise-level branch and adding continuous-time Helmholtz ordering increases *C. elegans* 89.7k wall time (15.9 s to 24.5 s on H100 CuPy across all 3 pairs, 46.2 s to 77.9 s on L4 CuPy, 37.6 s to 75.6 s on H100 PyTorch, 262.9 s to 496.1 s on 4-vCPU CPU in 1 paired run) and shifts 1M PyTorch-only peak VRAM from 19.76 to 32.36 GiB (while 1M PyTorch-only speeds up 1.29x and 2M CuPy speeds up 2.20x (host RAM median 7.32 to 7.03 GiB across overlapping pairs; total Host+VRAM 17.60 to 19.03 GiB)).

## Architecture and audited constants

Rheon uses zero user-facing tuning knobs and one unified mathematical core across all dataset sizes and modalities. All numeric literals in `src/rheon/` are audited via sensitivity sweeps (0 new heuristic cliffs introduced in v0.16.0; the legacy `4096`-cell noise-level cutoff was deleted).

## Citation

See [`CITATION.cff`](CITATION.cff). Licensed under the [MIT License](LICENSE).
