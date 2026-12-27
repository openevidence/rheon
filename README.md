# Rheon

**Zero-tuning-knob trajectory, cycle, and fate inference for single-cell data.**

Rheon takes a cell-by-feature embedding (and optional raw counts, velocity, or time labels) and decides from the data itself whether a real progression exists, where cells are static, which paths form closed cycles, how many terminal fates are present, and where each cell sits along the manifold. When no trajectory exists, Rheon abstains rather than inventing pseudotime or branches.

![Rheon v0.15.0 compared with v0.14.0: speed and memory, branch ends found, cell ordering, and false calls on data with no trajectory](docs/figures/fig0_v0150_benchmark.png)

> **What is new in v0.15.0:** Rebuilt piece-level gap search, two-view neighborhood noise estimation across every cell, automatic ring closure, and all-ends arrival axes (+4 net source lines: 1,375 added, 1,371 removed). Open-38 pseudotime rises from 0.6906 to 0.7307 (Real-20: 0.5989 to 0.6326; abstentions drop from 5 to 2 of 38; on the 33 datasets both versions order, mean correlation moves from 0.7952 to 0.7662), multi-terminal fate AUROC rises from 0.8603 to 0.8970 (0.8691 to 0.9154 matched; anchor hit rises 0.8333 to 0.8910, driven by newly ordered `cellbench_sc1`), *C. elegans* 89.7k embryo one-to-one fate AUROC rises from 0.6291 to 0.6976 (0.9167 to 0.9471 best-per-type, 10 to 15 fates), sorted FACS cell-type mixture false calls drop from 4/7 to 1/7, and false calls on 50 newly drawn no-counts 20x depth ramps drop from 35/50 to 2/50.

## Installation

```bash
pip install rheon-sc
```

For CUDA acceleration, install either CuPy (`cupy-cuda12x`) or PyTorch with CUDA support alongside `rheon-sc`.

## Quick start

```python
import rheon

model = rheon.Rheon(device="auto").fit(X, counts=raw_counts)
if not model.abstained_:
    pseudotime = model.pseudotime_
    fates = model.fate_probs_
```

Pass `root=<cell_index>` when the starting population is known to compute `model.root_distance_` and rooted fates, or pass `counts=<raw_umi_matrix>` so Rheon tests whether sequencing-depth variation alone explains the embedding.

## Benchmarks (v0.14.0 vs v0.15.0)

### Trajectory ordering and cell fates

Evaluated across the 38 open trajectory benchmarks (20 real biological datasets and 18 synthetic trajectories), 15 simulated multi-branch trees, and the 89,701-cell *C. elegans* embryo atlas.

| Metric | v0.14.0 | v0.15.0 | Change |
| --- | ---: | ---: | ---: |
| Open-38 pseudotime Spearman (argmin, 0-fill) | 0.6906 | 0.7307 | +0.0401 |
| Open-38 Real-20 biological pseudotime Spearman (0-fill) | 0.5989 | 0.6326 | +0.0336 |
| Open-38 Synthetic-18 pseudotime Spearman (0-fill) | 0.7924 | 0.8398 | +0.0474 |
| Open-38 both-ordered pseudotime Spearman (n=33) | 0.7952 | 0.7662 | -0.0290 |
| Open-38 both-ordered Real-17 pseudotime Spearman (n=17) | 0.7046 | 0.6567 | -0.0479 |
| Open-38 both-ordered Synthetic-16 pseudotime Spearman (n=16) | 0.8915 | 0.8825 | -0.0090 |
| Open-38 abstentions (argmin, of 38) | 5 | 2 | -3 |
| Open-38 root distance Spearman (argmin) | 0.7771 | 0.7748 | -0.0023 |
| Open-38 root distance Spearman (medoid) | 0.7945 | 0.7916 | -0.0029 |
| Open-38 root distance Spearman (5 random roots) | 0.7731 | 0.7711 | -0.0020 |
| Open-38 pairwise distance correlation | 0.5836 | 0.5733 | -0.0103 |
| Multi-terminal fate AUROC (0.5-fill, n=13) | 0.8603 | 0.8970 | +0.0367 |
| Multi-terminal fate AUROC (matched, n=13) | 0.8691 | 0.9154 | +0.0463 |
| Multi-terminal anchor hit rate (n=13) | 0.8333 | 0.8910 | +0.0577 |
| Multi-terminal fate Brier score (n=13, lower better) | 0.0702 | 0.0728 | +0.0026 |
| Multi-terminal fate count MAE (n=13, lower better) | 0.7692 | 1.0000 | +0.2308 |
| Multi-terminal exact fate counts (of 13) | 6 | 6 | 0 |
| All multi-terminal fate AUROC (0.5-fill, n=17) | 0.7755 | 0.7956 | +0.0201 |
| All multi-terminal fate AUROC (matched, n=17) | 0.7823 | 0.8096 | +0.0273 |
| All multi-terminal anchor hit rate (n=17) | 0.6373 | 0.7108 | +0.0735 |
| All multi-terminal fate Brier score (n=17, lower better) | 0.0861 | 0.1138 | +0.0277 |
| All multi-terminal fate count MAE (n=17, lower better) | 1.6471 | 1.8235 | +0.1764 |
| All multi-terminal exact fate counts (of 17) | 6 | 6 | 0 |
| Single-end fate AUROC (0.5-fill, n=12) | 0.6974 | 0.7330 | +0.0356 |
| Single-end anchor hit rate (n=12) | 0.8333 | 0.8333 | 0.0000 |
| Single-end fate Brier score (n=12, lower better) | 0.2312 | 0.2541 | +0.0229 |
| Single-end fate count MAE (n=12, lower better) | 1.5833 | 2.3333 | +0.7500 |
| Single-end exact fate counts (of 12) | 2 | 1 | -1 |
| All-25 fate AUROC (0.5-fill) | 0.7821 | 0.8183 | +0.0362 |
| All-25 fate AUROC (matched) | 0.7867 | 0.8279 | +0.0412 |
| All-25 anchor hit rate | 0.8333 | 0.8633 | +0.0300 |
| All-25 fate Brier score (lower better) | 0.1507 | 0.1598 | +0.0091 |
| All-25 fate count MAE (lower better) | 1.1600 | 1.6400 | +0.4800 |
| All-25 exact fate counts (of 25) | 8 | 7 | -1 |
| Simulated trees multi-branch fate AUROC (n=12) | 0.8854 | 0.9219 | +0.0365 |
| Simulated trees multi-branch anchor hit rate (n=12) | 0.8333 | 0.9167 | +0.0834 |
| Simulated trees multi-branch exact count rate (n=12) | 0.8333 | 0.9167 | +0.0834 |
| Simulated trees root distance Spearman (n=15) | 0.9461 | 0.9461 | 0.0000 |
| Simulated single paths exact fate counts (of 3) | 0 | 0 | 0 |
| C. elegans 89.7k named36 fate AUROC (best per type) | 0.9167 | 0.9471 | +0.0304 |
| C. elegans 89.7k named36 fate AUROC (Hungarian 0.5-fill) | 0.6291 | 0.6976 | +0.0685 |
| C. elegans 89.7k named36 fate AUROC (Hungarian matched) | 0.9648 | 0.9744 | +0.0096 |
| C. elegans 89.7k pseudotime Spearman | 0.7838 | 0.7780 | -0.0058 |
| C. elegans 89.7k root distance Spearman | 0.7572 | 0.7822 | +0.0250 |
| C. elegans 89.7k fates found | 10 | 15 | +5 |

Three previously declined benchmarks now recover trajectories in v0.15.0: `cellbench_sc1` (pseudotime Spearman 0.6469, fate AUROC 0.9553, anchor hit 1.0), `mesoderm_loh` (pseudotime Spearman 0.8398; fate AUROC 0.3633, outside the 25-dataset fate set), and `dyntoy_linear_1` (pseudotime Spearman 0.9965). On the 33 datasets ordered by both versions, mean pseudotime correlation moves from 0.7952 to 0.7662 (17 real: 0.7046 to 0.6567), so the +0.0401 overall gain comes from ordering those three newly active datasets. Likewise, on the 12 multi-terminal datasets active in both versions, mean fate AUROC moves from 0.8903 to 0.8922 and anchor hit moves from 0.9028 to 0.8819, so the 13-dataset rise in AUROC (0.8603 to 0.8970) and anchor hit (0.8333 to 0.8910) comes largely from recovering `cellbench_sc1`.

### Runtime and memory scaling

All GPU and 8-vCPU rows below compare v0.14.0 and v0.15.0 strictly interleaved in the same container on matched hardware (medians of 3 interleaved runs where noted, single paired runs for 1M/2M); the 37 small datasets row comes from separate matched 4-vCPU evaluation runs (median per-dataset time falls from 1.10 to 1.07 s). Peak GPU VRAM is sampled every 50 ms via `nvidia-smi`; peak host memory is process `VmHWM`.

| Benchmark | v0.14.0 time (s) | v0.15.0 time (s) | Speed | v0.14.0 host RSS (GiB) | v0.15.0 host RSS (GiB) | v0.14.0 peak VRAM (GiB) | v0.15.0 peak VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 CuPy: C. elegans 89.7k (3x med) | 15.81 | 17.93 | 0.88x | 6.36 | 6.35 | 1.26 | 1.63 |
| H100 CuPy: 200k helix (3x med) | 7.08 | 8.68 | 0.82x | 2.53 | 2.62 | 1.40 | 1.40 |
| H100 CuPy: 300k disc null (3x med) | 11.85 | 20.64 | 0.57x | 2.52 | 2.67 | 2.34 | 3.65 |
| H100 CuPy: 200k two-branch fork | 10.26 | 9.87 | 1.04x | 2.54 | 2.51 | 1.58 | 1.58 |
| H100 CuPy: 1M helix (3x med) | 51.63 | 66.31 | 0.78x | 4.51 | 4.45 | 5.64 | 5.64 |
| H100 CuPy: 1M two-branch fork | 79.74 | 90.87 | 0.88x | 4.15 | 4.06 | 8.44 | 8.47 |
| H100 CuPy: 2M helix | 134.54 | 160.27 | 0.84x | 6.96 | 6.83 | 12.20 | 12.21 |
| H100 PyTorch-only: C. elegans 89.7k (3x med) | 23.41 | 32.72 | 0.72x | 5.81 | 5.66 | 2.04 | 2.65 |
| H100 PyTorch-only: 200k helix (3x med) | 28.38 | 37.54 | 0.76x | 6.51 | 6.43 | 4.29 | 7.53 |
| H100 PyTorch-only: 300k disc null (3x med) | 48.19 | 72.40 | 0.67x | 8.61 | 11.20 | 19.83 | 23.83 |
| H100 PyTorch-only: 1M helix | 311.61 | 422.19 | 0.74x | 16.82 | 16.63 | 25.90 | 24.47 |
| L4 CuPy: C. elegans 89.7k (3x med) | 29.79 | 46.76 | 0.64x | 6.28 | 6.28 | 0.88 | 1.25 |
| CPU 8 vCPUs: 20k helix (3x med) | 10.43 | 11.12 | 0.94x | 0.44 | 0.45 | - | - |
| CPU 8 vCPUs: 50k helix (3x med) | 47.54 | 44.97 | 1.06x | 0.91 | 0.96 | - | - |
| CPU 8 vCPUs: 50k 30-cluster null | 15.96 | 16.61 | 0.96x | 0.60 | 0.59 | - | - |
| CPU 8 vCPUs: 2k x 2k even-depth count check (3x med) | 0.80 | 0.85 | 0.94x | 0.44 | 0.43 | - | - |
| CPU 8 vCPUs: 2k x 2k unlogged count check (3x med) | 0.62 | 0.69 | 0.89x | 0.43 | 0.43 | - | - |
| CPU 8 vCPUs: 10k x 1k thinned count check (3x med) | 1.90 | 2.12 | 0.90x | 0.61 | 0.61 | - | - |
| CPU 8 vCPUs: 30k x 300 0/1 count check | 24.51 | 24.67 | 0.99x | 1.11 | 1.11 | - | - |
| CPU 4 vCPUs: 37 small datasets, mean | 1.29 | 1.44 | 0.90x | - | - | - | - |

Both versions achieve fate AUROC 1.0000 and 2/2 exact fates on the 200k and 1M two-branch forks.

### Null calibration (all 5 classes)

| Null class | Coverage | v0.14.0 false calls | v0.15.0 false calls |
| --- | --- | ---: | ---: |
| Class 1 (depth-only) | Poisson, 20x ramps with counts, 3x real thinning, 30k binary, 30/45-cell zero-dof binary (of 117) | 0 | 0 |
| Class 2 (reordering) | Row/column permutations, unit squares, cyclic phases (of 40) | 0 | 0 |
| Class 3 (random seeds) | Real datasets across 5 seeds (of 11; oligodendrocyte max delta 0) | 0 | 0 |
| Class 4 (role swaps) | Root exchange on 5 pairs (Jurkat A/B foreign rates 6.0% and 4.9%) | 0 | 0 |
| Class 5 (structureless) | Gaussians, discs (120 to 300k), 320 round-cluster grids, 30-cluster 50k, FACS pure (of 426) | 0 | 0 |

### Known limitations and open diagnostics

- **Sorted FACS cell-type mixtures (`zheng2017`):** False trajectories dropped from 4 of 7 in v0.14.0 to 1 of 7 in v0.15.0 (only the 3-type mixture `zheng_K3` still triggers).
- **Depth ramps without `counts=`:** On 50 newly drawn synthetic 20x depth ramps without raw counts (compared directly against v0.14.0 on the same draws, where v0.14.0 had 35/50 false calls; v0.14.0's own README draws totaled 27/50), false calls dropped to 2/50 in v0.15.0 (`0/10` on 400-cell 300-gene binary, `1/10` on 400-cell 500-gene binary, `1/10` on 2,000-cell binary, and `0/20` on 2,000-cell unnormalized log-count ramps at both 200 to 4,000 and 500 to 10,000 counts per cell). With `counts=` passed, the 400-cell 300-gene ramps (0/40) and the 30,000-cell binary ramp (0/1) abstain cleanly.
- **Depth leakage into `root_distance_`:** Diagnostic `root_distance_` AUROC on 3x-thinned CD19 B cells with `counts=` given remains up to 0.9293 (pseudotime abstains cleanly).
- **Rare side branches:** A synthetic 1% side branch (30 of 3,000 cells) is missed in 6 of 6 draws by both v0.14.0 and v0.15.0.
- **Uneven cluster noise and mixed types with varying depth:** Clusters with unequal per-cluster noise and multi-type discrete mixtures with varying sequencing depth remain open limitations carried over from v0.14.0.
- **Fixed internal constants:** Rheon exposes zero tuning knobs in its public API; 44 previously audited internal constants remain tracked as open canonicalization targets, with 0 new cliff constants added in v0.15.0.

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
