# Rheon

[![PyPI](https://img.shields.io/pypi/v/rheon-sc)](https://pypi.org/project/rheon-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

Rheon infers single-cell trajectories, cell cycles, and terminal fates, and abstains when the data shows no trajectory. You do not pick a neighbor count, bandwidth, diffusion scale, or abstention cutoff.

![Rheon benchmark summary](docs/figures/fig0_v0200_benchmark.png)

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
rheon fit data.h5ad --root cell_0 --time-col day --threads 16 --save-model rheon_model.npz --out result.h5ad
rheon transform rheon_model.npz query.h5ad --out query_out.h5ad
```

## Highlights

- **Refuses false trajectories across whole organs:** Tests whether cells share reproducible low-dimensional flow and refines separated cell clusters inside their own local subspaces, abstaining on pure noise, discrete clusters, P14 mouse retina, and adult fly brain even without raw counts.
- **Removes sequencing-depth drift cleanly:** Certifies compositional depth nulls when `counts=` is provided and removes depth-driven drift from fallback root distances across single and mixed populations for both fitted cells and new `transform()` queries.
- **Finds starting states from potency scores:** Uses an optional `potency_prior` vector to locate progenitor states at branch hubs or along the interior of a path, while abstaining on noisy or tied scores.
- **Guards `.pbx` cross-file latent transforms:** Maps new cells without moving fitted coordinates, returns a conformal in-distribution p-value (`p_id`) per query cell, and refuses unaligned `.pbx` latent spaces from separate files.
- **Scales across CPU and GPU:** Fits typical single-cell datasets in under a second on CPU, the 89,701-cell *C. elegans* embryo in about twelve seconds on an H100 GPU, and two million cells in under a minute on one GPU.

## How it works

Rheon runs four stages with no dataset-specific tuning. First, it denoises the input embedding using its own singular-value spectrum, refines separated cell populations inside their own local subspaces, and tests whether the cell neighborhood graph carries reproducible progression across random splits, declining to call a trajectory when the evidence falls below chance. Second, it solves a continuous-time diffusion arrival problem from the root (or an inferred high-potency region) to order cells smoothly along unequal branches, and checks persistent homology for genuine closed loops. Third, it identifies terminal attractors and solves absorption probabilities onto each fate, plus manifold flow vectors and lineage-specific driver genes. Fourth, it stores the fitted local geometry and any `.pbx` coordinate-basis fingerprint so new cells project cleanly onto the existing trajectory and can be saved or reloaded without Python pickling.

## Current limits

- **Overdispersed count mixtures:** Multi-cluster count-null calibration is exact for Poisson noise; strong negative-binomial overdispersion in large gene panels can still trigger false trajectories.
- **Unimodal adult blood basins without counts:** Without raw counts, continuous unimodal basins in adult human PBMC (68.6k cells) and the three-type sorted-blood mixture (`zheng_K3`) still register active variance.
- **Unaligned `.pbx` latent embeddings:** Calling `transform("other.pbx")` on a model fitted from a `.pbx` latent block raises a `ValueError` unless both files share a declared latent basis; use gene-aligned counts or align embeddings into a shared basis first.

## History, citation, and license

See [CHANGELOG.md](CHANGELOG.md) for the full release history and detailed version-by-version benchmark tables, and [CITATION.cff](CITATION.cff) for citation metadata.

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.

## Citation

```bibtex
@software{tarashansky2026rheon,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {Rheon: Splicing-Free Manifold Flow, Pseudotime, and Cell-Fate Inference},
  year    = {2026},
  url     = {https://github.com/openevidence/rheon},
  note    = {Corresponding author: OpenEvidence}
}
```
