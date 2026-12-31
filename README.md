# Rheon

[![PyPI](https://img.shields.io/pypi/v/rheon-sc)](https://pypi.org/project/rheon-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/openevidence/rheon/blob/main/LICENSE)

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

Rheon infers single-cell trajectories, cell cycles, and terminal fates, and abstains when the data shows no reproducible trajectory. You do not pick a neighbor count, bandwidth, diffusion scale, or abstention cutoff.

![Rheon benchmark overview](https://raw.githubusercontent.com/openevidence/rheon/main/docs/figures/rheon_benchmark_overview.png)

## Install

```bash
pip install rheon-sc                  # core package (.npy, .npz, .pbx)
pip install "rheon-sc[anndata]"       # adds .h5ad / AnnData support
```

Rheon requires Python 3.10 or newer. Optional GPU support uses either CuPy (`cupy-cuda12x`) or PyTorch, running the same CUDA kernels on both backends. Run [benchmarks/reproduce_public.py](https://github.com/openevidence/rheon/blob/main/benchmarks/reproduce_public.py) after installing to verify null abstention, trajectories, cycles, invariances, and the CLI end to end on synthetic data.

## Quickstart

```python
import rheon

model = rheon.Rheon().fit(X_pca, counts=raw_counts, root=root_cell)
root_dist = model.root_distance_     # always computed when root is given

if not model.abstained_:
    pseudotime = model.pseudotime_   # smooth continuous-time order in [0, 1]
    fates      = model.fate_probs_   # terminal fate probabilities per cell
    cycles     = model.n_cycles_     # certified topological loops
    velocity   = model.velocity_     # flow vectors in the input space

query = model.transform(X_new)       # maps new cells without moving fitted ones
```

Use `root_distance_` when you need a continuous ordering from a known starting cell even on noisy or small cohorts where `pseudotime_` abstains. Pass raw integer UMI counts via `counts=` whenever sequencing depth varies across cells so Rheon can separate depth artifacts from biology; omit `counts=` for non-count inputs.

You can also run Rheon from Python or the command line on `.pbx` (no extra dependencies) or `.h5ad` (with `rheon-sc[anndata]`):

```bash
rheon inspect run.pbx
rheon fit data.h5ad --root cell_0 --time-col day --threads 8 --save-model rheon_model.npz --out result.h5ad
rheon transform rheon_model.npz query.h5ad --out query_out.h5ad
```

## Highlights

- **Consistent ordering and fate inference without tuning:** Across 22 real single-cell cohorts on 8 CPU cores, `root_distance_` averages highest on developmental ordering from the first-listed early cell and matches Scanpy DPT from central or random early cells; terminal fate AUROC averages highest over all 14 multi-fate cohorts without timeouts or out-of-memory failures.
- **Refuses false trajectories on calibrated nulls:** Tests whether cells share reproducible low-dimensional flow before fitting a path, abstaining on isotropic noise, discrete clusters, three sorted PBMC mixtures, pure monocytes, binary depth ramps, P14 mouse retina, and adult fly brain.
- **Removes Poisson sequencing-depth drift:** Certifies compositional depth nulls when raw integer `counts=` are passed and removes depth-driven drift from `root_distance_` for both fitted cells and new `transform()` queries.
- **Finds starting states and projects new cells without drift:** Uses an optional `potency_prior` vector to orient paths from high-potency tips or hubs, keeps fitted coordinates frozen during `transform()`, returns a conformal in-distribution p-value (`p_id`), and refuses unaligned `.pbx` cross-file latent blocks.
- **Scales across CPU and GPU:** Fits typical cohorts in a few seconds on CPU (comparable to Palantir below 50k cells and using the lowest mean peak RAM), the 89,701-cell *C. elegans* embryo in about four minutes on 8 CPU cores or twelve seconds on an H100 GPU, and two million cells in under a minute on one GPU.

## How it works

Rheon runs four stages with no dataset-specific tuning. First, it denoises the input embedding from its own singular-value spectrum, refines separated cell populations inside their own local subspaces, and checks whether the neighborhood graph carries reproducible progression across random splits. Second, it solves a continuous-time diffusion arrival problem from the root (or an inferred high-potency region) to order cells along unequal branches, and checks persistent homology for closed loops. Third, it identifies terminal attractors and solves absorption probabilities onto each fate, plus manifold flow vectors and lineage-specific driver genes. Fourth, it stores the fitted geometry and coordinate-basis fingerprint so new cells project onto the existing trajectory and models save or reload without Python pickling.

## Limitations and trade-offs

- **Unseen adult discrete tissues without counts:** While P14 mouse retina and adult fly brain abstain, 6 of 8 runs across unseen adult discrete tissues still register active trajectories with or without raw counts, as do unimodal blood basins in adult human PBMC and the three-type sorted-blood mixture (`zheng_K3`).
- **Overdispersed count mixtures:** Multi-cluster count-null calibration is exact for Poisson noise; strong negative-binomial overdispersion in large gene panels can still trigger false trajectories.
- **Abstention on small or large noisy cohorts:** Conservative abstention can leave `pseudotime_` undefined on small cohorts, weak rare side branches, or large 50k–150k developmental trajectories where local subspace refinement over-prunes; read `root_distance_` when a rooted ordering is still required.
- **Latent basis alignment:** Out-of-sample `transform()` requires query embeddings to share the fitted coordinate basis; unaligned cross-file `.pbx` latent blocks raise `ValueError`, and raw counts should be projected onto the fitted PCA basis rather than recomputed independently.

## History, citation, and license

See [CHANGELOG.md](https://github.com/openevidence/rheon/blob/main/CHANGELOG.md) for the full release history and version-by-version benchmark tables, and [CITATION.cff](https://github.com/openevidence/rheon/blob/main/CITATION.cff) for citation metadata.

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
