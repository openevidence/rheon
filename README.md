# Rheon

[![PyPI](https://img.shields.io/pypi/v/rheon-sc)](https://pypi.org/project/rheon-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Rheon infers single-cell trajectories, cell cycles, and terminal fates, and abstains when the data shows no trajectory. You do not pick a neighbor count, bandwidth, diffusion scale, or abstention cutoff.

![Rheon benchmark summary](docs/figures/fig0_v0190_benchmark.png)

## Install

```bash
pip install rheon-sc
```

Rheon requires Python 3.10 or newer and runs on NumPy, SciPy, scikit-learn, and Ripser. Optional GPU support uses either CuPy (`cupy-cuda12x`) or PyTorch, running the same CUDA kernels on both backends.

## Quickstart

```python
import rheon

model = rheon.Rheon().fit(X_pca, counts=raw_counts, root=root_cell)
if not model.abstained_:
    pseudotime = model.pseudotime_   # smooth continuous-time order in [0, 1]
    root_dist  = model.root_distance_
    fates      = model.fate_probs_   # terminal fate probabilities per cell
    cycles     = model.n_cycles_     # certified topological loops
    velocity   = model.velocity_     # flow vectors in the input space

query = model.transform(X_new)       # maps new cells without moving fitted ones
```

Pass raw integer UMI counts via `counts=` whenever sequencing depth varies sharply across cells, so Rheon can separate depth artifacts from real biology. For non-count data, omit `counts=`.

You can also fit, transform, or inspect `.pbx` files directly in Python or from the command line, with no extra dependencies:

```python
model = rheon.Rheon().fit("run.pbx", root="stem_cluster")
query = model.transform("query.pbx")
model.save("rheon_model.npz")
```

```bash
rheon inspect run.pbx
rheon fit run.pbx --root 0 --save-model rheon_model.npz --out fit.npz
rheon transform rheon_model.npz query.pbx --out query_out.npz
```

## Highlights

- **Refuses false trajectories:** Tests whether cells share reproducible low-dimensional flow before fitting a path, abstaining on pure noise, discrete clusters, and sequencing-depth ramps.
- **Handles raw UMI counts and depth shifts:** Certifies compositional depth nulls directly when `counts=` is provided, and removes depth-driven drift from fallback root distances for both fitted cells and new `transform()` queries.
- **Finds starting states from potency scores:** Uses an optional `potency_prior` vector to locate progenitor states at branch hubs or along the interior of a path, while abstaining on noisy or tied scores.
- **Maps new cells without drift:** Out-of-sample `transform()` keeps the fitted manifold fixed and returns a conformal in-distribution p-value (`p_id`) for every query cell.
- **Scales across CPU and GPU:** Fits typical single-cell datasets in under a second on CPU, the 89,701-cell *C. elegans* embryo in about 14 seconds on an H100 GPU, and two million cells in under a minute on one GPU.

## How it works

Rheon runs four stages with no dataset-specific tuning. First, it denoises the input embedding using its own singular-value spectrum and tests whether the cell neighborhood graph carries reproducible progression across random splits, declining to call a trajectory when the evidence falls below chance. Second, it solves a continuous-time diffusion arrival problem from the root (or an inferred high-potency region) to order cells smoothly along unequal branches, and checks persistent homology for genuine closed loops. Third, it identifies terminal attractors and solves absorption probabilities onto each fate, plus manifold flow vectors and lineage-specific driver genes. Fourth, it stores the fitted local geometry so new cells project cleanly onto the existing trajectory and can be saved or reloaded without Python pickling.

## Current limits

- **Overdispersed count mixtures:** Multi-cluster count-null calibration is exact for Poisson noise; strong negative-binomial overdispersion in large gene panels can still trigger false trajectories.
- **Unaligned `.pbx` latent embeddings:** Calling `fit("train.pbx")` and then `transform("other.pbx")` when both files hold independently computed latent spaces does not align their axes; use gene-aligned counts or align the latent spaces first.
- **Single-type depth spread and sparse discrete mixes:** Wide depth spread in a single static cell type can still leak some depth signal into fallback root distances, and some discrete sorted-blood mixtures remain active without counts.

## History, citation, and license

See [CHANGELOG.md](CHANGELOG.md) for the full release history and detailed version-by-version benchmark tables, and [CITATION.cff](CITATION.cff) for citation metadata.

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
