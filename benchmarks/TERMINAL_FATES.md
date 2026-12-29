# CPU terminal fate benchmarks

These simulations test whether a method can suppress extra terminals while retaining short or sparsely sampled branches. They require the package and its development dependencies. They use no external datasets.

From the repository root, run

```sh
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 PYTHONHASHSEED=0
export PYTHONPATH="$PWD/src"
python -m pytest -q benchmarks/test_terminal_benchmarks.py
python benchmarks/terminal_fates.py --start 700 --seeds 10 > terminal.csv
python benchmarks/terminal_stress.py --start 700 --seeds 10 > stress.csv
```

For a quick check, select individual cases. Both scripts support repeated `--case` with distinct names.

```sh
python benchmarks/terminal_stress.py --case late_short_045 --case rare_05pct --start 704 --seeds 1
```

For a paired comparison, run the same scripts, seed range and dependencies with `PYTHONPATH` pointing to each checkout's `src` directory. Each script prints the imported package path to standard error. Save each run to separate files and record the Git revisions. The package version alone cannot distinguish two builds based on the same release.

## Cases

Each suite has 18 cases. Each row represents a CPU fit with `random_state=0`. The seed controls the simulated input. Rooted cases use the earliest simulated cell. The family name `static_null` stays a string when read with pandas defaults. Controls receive no root.

| Script | Family | Cases |
|---|---|---|
| terminal_fates | single | Straight line, nonlinear observation of a line, S curve, bottleneck, uneven density, noisy 40D waves, broad, flared and bulging paths |
| terminal_fates | branch | Fork, trifurcation, 12% minor arm, 5:1 arm lengths and a broad fork |
| terminal_fates | static_null, ring | Isotropic cloud, separated clouds, binary counts with a 20-fold depth ramp, noisy ring |
| terminal_stress | single | Curved path, stages, two terminal caps, two varying-noise paths and an inlet-rooted converging Y |
| terminal_stress | branch | Three short-arm lengths, 2%, 5%, 10%, 15% and 20% minor arms, shallow and overlapping forks |
| terminal_stress | loop | Ring with an exit stalk and two terminal arms |

The rare-arm percentages use all cells, including the trunk. The shortest arms may contain fewer cells than the estimator needs to resolve a split. With a single root on one inlet, the second inlet of a converging Y can resemble an extra outlet. Report that case separately when assessing strictly unbranched paths. Report cycle counts and fate columns separately for rings.

## Reading the CSV

- Join on `kind` and `seed`. Check that `inputs`, dimensions and `root` agree before comparing outcomes. SHA-256 digests of raw array bytes enable exact rerun checks on a common software and hardware stack. Tiny floating-point changes, site order or a permutation of output columns can change the hashes.
- `exact` and `mae` are a per-fit indicator and absolute count error. Include abstentions in their averages. `static` is the fraction of static cells. A blank score means the metric does not apply.
- `recall` is the fraction of true arms with a predicted site at least halfway along that arm. Repeated sites on one arm count once. `minor_hit` applies only to the unique smallest arm by committed cell count.
- Score probabilities on labeled cells only. Use a one-to-one assignment maximizing total probability on the true classes. `brier` is mean per-cell summed squared error, including unmatched predicted columns. Absent true columns get probability zero. Abstention gives a loss of one. `auroc` is the mean one-versus-rest AUROC over true arms, with 0.5 for missing or constant predictions. An assignment tie can leave AUROC dependent on column order.
- `time_rho` and `root_rho` are Spearman correlations with the simulated stage on finite rows, using zero for an undefined order. `clocks` covers pseudotime, root distance and cyclic phase. `output` covers fate sites, probabilities and support.
- `seconds` measures model construction and fitting. Compare repeated interleaved timings for performance claims.

The synthetic scores use their own labels and matching rules. Report them separately from evaluations on published datasets.
