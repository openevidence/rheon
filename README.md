# Rheon

[![PyPI version](https://img.shields.io/pypi/v/rheon-sc.svg)](https://pypi.org/project/rheon-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Rheon is a zero-tuning-knob single-cell trajectory, fate, and Hodge velocity library. It certifies whether a cell manifold contains genuine ordered progression or closed cycles before fitting pseudotime, terminal fates, branchpoints, circulating velocity, and switch-gene statistics.

On standard structureless inputs, single-type Poisson depth nulls, and round-noise clusters, Rheon abstains instead of fabricating paths (uneven cluster noise and multi-type varying-depth mixtures remain open limitations below).

Outputs are invariant to row order, column order, rotations, uniform scaling, and random seeds (an unoriented loop's velocity and growth sign may reflect under a mirror image).

![Rheon v0.14.0 compared with v0.13.0: speed and memory, branch ends found, cell ordering, and false calls on data with no trajectory](docs/figures/fig0_v0140_benchmark.png)

## What is new in v0.14.0

- **Exact finite-sample sphere variance:** Replaces the asymptotic sphere-variance denominator with the exact finite-sample orthogonal-frame trace correction (with exact zero-dof sphericity at `d = n - 1`), lifting 38-dataset pseudotime Spearman (0-fill) from 0.6645 to 0.6906, multi-terminal fate AUROC (0.5-fill) from 0.8313 to 0.8603, and anchor hit rate from 0.7564 to 0.8333 with 0 false calls across all five null classes.
- **Large-N binary depth-null cure:** Adds canonical feature-space Johnstone-Wachter CCA deflation against the certified binary count span (using dense Gram eigendecomposition or matrix-free block CGLS across all gene counts), abstaining when all directions are count-coupled or certifying the count-orthogonal complement directly when partially coupled; turns a 30,000-cell 20x binary depth ramp from 15 false fates (176.87s) to clean abstention with 0 false fates in 25.38s (6.97x faster) while preserving independent mixed trajectories.
- **3.2x to 10.0x faster CPU count-null certification:** Caches bounded-RAM (<= 32 MiB) BLAS Gram/kernel operators across all-row count checks, cutting 2,000 x 2,000 near-constant-depth checks from 5.36s to 0.85s (6.28x) and unlogged depth-normalized checks from 5.89s to 0.59s (9.99x) by 3-run median with zero subsampling.
- **Exact symmetry, joint copy invariance, and faster parallel host algebra:** Fixes equal-mass group ties, antipodal component ties, and joint `(X, counts)` copy invariance, while parallel Householder QR panels and sign-only packet registration speed up H100 CuPy fits by 1.02x to 1.12x by median at unchanged peak GPU VRAM.

## Installation

```bash
pip install rheon-sc
```

Optional extras for AnnData or GPU acceleration (`[gpu]` targets CUDA 12 via `torch>=2.1,<2.11` plus `cupy-cuda12x` on Linux, providing all eleven `.cu` CUDA kernels; use `[cuda12]` for explicit CUDA 12 CuPy + PyTorch):

```bash
pip install "rheon-sc[anndata]"
pip install "rheon-sc[gpu]"
pip install "rheon-sc[cuda12]"
```

## Quickstart

### NumPy array

```python
import numpy as np
from rheon import Rheon

rng = np.random.default_rng(0)
t = np.linspace(0.0, 1.0, 300)
X = np.column_stack([3.0 * t, np.sin(np.pi * t), rng.normal(0.0, 0.05, (300, 10))])

model = Rheon().fit(X, root=0)
print(model.abstained_, model.n_fates_, round(float(np.corrcoef(model.pseudotime_, t)[0, 1]), 3))

query = model.transform(X[:20])
print(query["pseudotime"].shape, query["p_id"].min())
```

### AnnData workflow

```python
import anndata as ad
import numpy as np
from rheon import embed_anndata

rng = np.random.default_rng(0)
t = np.linspace(0.0, 1.0, 300)
X = np.column_stack([3.0 * t, np.sin(np.pi * t), rng.normal(0.0, 0.05, (300, 10))])
adata = ad.AnnData(X=X)
adata.obsm["X_rep"] = X

adata, model = embed_anndata(adata, use_rep="X_rep", root=0)
print(list(adata.obs.columns), list(adata.obsm.keys()))
```

## Benchmarks

All numbers below compare v0.13.0 and v0.14.0 on the exact same inputs, hardware, and scorers. Multi-repeat timing rows report paired medians across three interleaved runs per version inside the same container (eliminating cold-first-run bias); peak GPU VRAM comes from separate runs that sampled GPU memory during the fit.

### Accuracy and terminal fate recovery (38 open datasets)

| Benchmark | v0.13.0 | v0.14.0 | Delta |
| --- | ---: | ---: | ---: |
| Open-38 root distance Spearman (argmin) | 0.7771 | 0.7771 | 0.0000 |
| Open-38 root distance Spearman (medoid) | 0.7945 | 0.7945 | 0.0000 |
| Open-38 root distance Spearman (5 random roots) | 0.7731 | 0.7731 | 0.0000 |
| Open-38 pseudotime Spearman (argmin, 0-fill) | 0.6645 | 0.6906 | +0.0261 |
| Open-38 abstentions (argmin, of 38) | 6 | 5 | -1 |
| Open-38 pairwise distance correlation | 0.5836 | 0.5836 | 0.0000 |
| Open-38 mean CPU runtime per dataset (s) | 1.1625 | 1.2470 | +0.0845 |
| Rescued bifurcating benchmark (dyntoy bifurc 1) pseudotime Spearman | 0.0000 | 0.9910 | +0.9910 |
| Multi-terminal fate AUROC (0.5-fill, n=13) | 0.8313 | 0.8603 | +0.0290 |
| Multi-terminal fate AUROC (matched, n=13) | 0.8401 | 0.8691 | +0.0290 |
| Multi-terminal anchor hit rate (n=13) | 0.7564 | 0.8333 | +0.0769 |
| Multi-terminal fate Brier score (n=13, lower better) | 0.0659 | 0.0702 | +0.0043 |
| Multi-terminal fate count MAE (n=13, lower better) | 0.9231 | 0.7692 | -0.1539 |
| Multi-terminal exact fate count (n=13, of 13) | 5 | 6 | +1 |
| Single-end anchor hit rate (n=12) | 0.8333 | 0.8333 | 0.0000 |
| Single-end fate count MAE (n=12, lower better) | 1.5833 | 1.5833 | 0.0000 |
| Single-end fate Brier score (n=12, lower better) | 0.2312 | 0.2312 | 0.0000 |
| Single-end exact fate count (n=12, of 12) | 2 | 2 | 0 |
| All-25 open fate AUROC (0.5-fill) | 0.7670 | 0.7821 | +0.0151 |
| All-25 open fate AUROC (matched) | 0.7717 | 0.7867 | +0.0150 |
| All-25 open anchor hit rate | 0.7933 | 0.8333 | +0.0400 |
| All-25 open fate Brier score (lower better) | 0.1522 | 0.1507 | -0.0015 |
| All-25 open fate count MAE (lower better) | 1.2400 | 1.1600 | -0.0800 |
| All-25 open exact fate count (of 25) | 7 | 8 | +1 |
| C. elegans 89.7k 36-type best fate AUROC | 0.9167 | 0.9167 | 0.0000 |
| C. elegans 89.7k 36-type Hungarian AUROC (0.5-fill) | 0.6291 | 0.6291 | 0.0000 |
| C. elegans 89.7k 36-type Hungarian AUROC (matched) | 0.9648 | 0.9648 | 0.0000 |
| C. elegans 89.7k pseudotime Spearman | 0.7838 | 0.7838 | 0.0000 |
| C. elegans 89.7k root distance Spearman | 0.7572 | 0.7572 | 0.0000 |
| Synthetic trees multi-branch exact count rate | 0.8333 | 0.8333 | 0.0000 |
| Synthetic trees multi-branch Hungarian AUROC | 0.8854 | 0.8854 | 0.0000 |
| Synthetic trees multi-branch anchor hit rate | 0.8333 | 0.8333 | 0.0000 |
| Synthetic trees linear exact count (of 3) | 0 | 0 | 0 |

Multi-terminal Brier shifted from 0.0659 to 0.0702 solely because rescuing `dyntoy_bifurc_1` expanded the active multi-terminal denominator from 11/13 to 12/13 (among previously active datasets, `splatter_bifurc_1` AUROC rose 0.9572 to 0.9659, `germline_fem_li` moved 0.5807 to 0.5808, and all other 10 previously active multi-terminal sets were unchanged); overall all-25 Brier improved from 0.1522 to 0.1507.

### CPU count-null acceleration and large-scale GPU/CPU runtime

| Workload | v0.13.0 (s) | v0.14.0 (s) | Speedup | v0.13.0 RSS (GiB) | v0.14.0 RSS (GiB) | Peak VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU count null 2k x 2k near-constant depth (3-rep median) | 5.36 | 0.85 | 6.28x | 0.62 | 0.44 | 0.00 |
| CPU count null 2k x 2k unlogged norm (3-rep median) | 5.89 | 0.59 | 9.99x | 0.66 | 0.44 | 0.00 |
| CPU count null 10k x 1k thin shape (3-rep median) | 6.16 | 1.91 | 3.23x | 0.62 | 0.62 | 0.00 |
| CPU 30k x 300 20x binary depth ramp (0 FP vs 15 FP) | 176.87 | 25.38 | 6.97x | 1.67 | 1.15 | 0.00 |
| CPU 50k 30-cluster 7-sigma discrete null (0 FP) | 19.94 | 15.66 | 1.27x | — | — | 0.00 |
| H100 CuPy C. elegans 89.7k embryo (3-rep median) | 12.92 | 12.67 | 1.02x | 6.20 | 6.27 | 0.75 |
| H100 CuPy 200k x 50 helix (3-rep median) | 6.55 | 5.87 | 1.12x | 2.43 | 2.52 | 0.72 |
| H100 CuPy 300k uniform disc (3-rep median, 0 FP) | 10.78 | 10.25 | 1.05x | 2.47 | 2.49 | 1.82 |
| H100 CuPy 1M x 50 helix (3-rep median) | 47.67 | 43.74 | 1.09x | 4.37 | 4.50 | 3.12 |
| H100 CuPy 2M x 50 helix | 124.03 | 117.23 | 1.06x | 6.64 | 6.90 | 7.03 |
| H100 CuPy 200k 2-branch fork (2/2 fates, AUROC 1.0000) | 8.85 | 8.25 | 1.07x | 2.47 | 2.51 | — |
| H100 CuPy 1M noisy 2-branch fork (2/2 fates, AUROC 1.0000) | 71.43 | 69.86 | 1.02x | 3.98 | 4.14 | — |
| H100 PyTorch-only C. elegans 89.7k (3-rep median) | 23.29 | 22.37 | 1.04x | 5.75 | 5.84 | 0.77 |
| H100 PyTorch-only 200k x 50 helix (3-rep median) | 27.62 | 27.13 | 1.02x | 6.44 | 6.51 | 1.95 |
| H100 PyTorch-only 300k uniform disc (3-rep median, 0 FP) | 45.00 | 44.32 | 1.02x | 8.62 | 8.60 | 8.38 |
| H100 PyTorch-only 1M x 50 helix | 313.50 | 314.27 | 1.00x | 16.56 | 16.70 | 10.71 |
| CPU 8-vCPU 20k x 50 helix (3-rep median) | 6.59 | 6.80 | 0.97x | 0.51 | 0.52 | 0.00 |
| CPU 8-vCPU 50k x 50 helix (3-rep median) | 21.44 | 21.14 | 1.01x | 1.07 | 1.07 | 0.00 |

### Five-class null calibration

| Null class | Control | v0.13.0 | v0.14.0 |
| --- | --- | ---: | ---: |
| Class 1 (depth) | Poisson + 20x rising ramps + 3x thinning (of 56) & 30/45-cell zero-dof binary ramps (of 60) | 0 | 0 |
| Class 1 (depth) | 30,000-cell 20x binary ramp false fates (1 fit, with `counts=`) | 15 | 0 |
| Class 2 (invariance) | Row/column shuffle max drift, unit-square FP (of 24) | 0.0000 / 0 | 0.0000 / 0 |
| Class 3 (seed) | Real-data 5-seed call flips (of 11) | 0 | 0 |
| Class 4 (role swap) | Root-exchange mismatches (of 5) / Jurkat A/B FP rate | 0 / 0.060 | 0 / 0.060 |
| Class 5 (structureless) | Gaussians, discs (120 to 300k), 320 iso-5 clusters, 30-cluster 50k, FACS pure (of 426) | 0 | 0 |

### Known limitations

- **Multi-type discrete mixtures without `counts=`:** Real FACS mixtures of two to five distinct immune cell types can still show weak inter-cluster bridges (4/7 mixtures flagged in diagnostics).
- **Binary 0/1 or unnormalized `log1p(raw)` depth ramps without `counts=`:** At 400 cells with 300 genes, binary 0/1 PCA-only 20x depth ramps give 0/10 false calls, whereas without `counts=` on a 200 to 4,000 counts-per-cell ramp a 400-cell 500-gene binary 0/1 draw gives 9/10 false calls and a 2,000-cell 300-gene binary 0/1 draw gives 10/10, and a 2,000-cell unnormalized `log1p(raw)` ramp gives 7/10 at 500 to 10,000 counts per cell and 1/10 at 200 to 4,000 (exact parity with v0.13.0). Passing `counts=` restores 0/10 abstention at 400 cells and clean 0-fate abstention on the 30,000-cell binary depth ramp.
- **Root distance on 3x-thinned pure populations:** `pseudotime_` abstains cleanly on 3x-thinned FACS controls, while `root_distance_` remains a purely geometric graph distance even when `counts=` is given (max CD19 B-cell 3x-thinning AUROC 0.9304 on both v0.13.0 and v0.14.0).

## License & citation

MIT License (`Copyright (c) 2026 Alexander Tarashansky, OpenEvidence`). See `CITATION.cff` for citation metadata.
