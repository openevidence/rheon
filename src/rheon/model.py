"""Estimator interface for zero-tuning-knob manifold flow, cycles, and cell fates."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import gc
import json
import warnings
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .arrival import Arrival, boundary_order, conditioned, midrank, unit_interval
from .counts_null import _is_poisson_compositional_null, resolve_counts_matrix
from .device import action
from .drivers import rank_driver_genes, score_switch_genes
from .fate import fates
from .field import Velocity
from .gaps import Groups, groups
from .geometry import BLOCK_BYTES, EPS, Projection, dense, observations, project, squared_norm
from .graph import Transfer, nearest, neighborhood, tract_size, transport
from .kinetic import harmonics
from .locations import locations
from .online import Calibration, interpolation, projected_queries, shares
from .orientation import circular_flow, flow, orientation
from .support import Support, certify_together
from .topology import detect_cycles


def _is_lazy_matrix(X) -> bool:
    """Return True for HDF5/Zarr/backed array views that should not be eagerly copied."""
    if isinstance(X, np.ndarray) or sparse.issparse(X):
        return False
    return hasattr(X, "shape") and hasattr(X, "dtype")


def _backend(requested: str, n: int) -> str:
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be 'auto', 'cpu' or 'cuda'")
    if requested != "auto":
        return requested
    if n * n * np.dtype(float).itemsize > BLOCK_BYTES:
        try:
            import torch
        except ImportError:
            pass
        else:
            if torch.cuda.is_available():
                return "cuda"
    return "cpu"



def _labels(values, order) -> np.ndarray | None:
    if values is None:
        return None
    array = np.asarray(values, dtype=np.float64).ravel()
    if len(array) != len(order):
        raise ValueError("Prior vector length must match the number of observations")
    return array[order]


def _site_mean_1d(values, site_index_map: np.ndarray, n_sites: int) -> np.ndarray | None:
    """Order-invariant site-wise finite mean for 1-D cell-level priors when duplicate rows collapse."""
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64).ravel()
    finite = np.isfinite(arr)
    sums = np.zeros(n_sites, dtype=np.float64)
    cnts = np.zeros(n_sites, dtype=np.float64)
    if np.any(finite):
        np.add.at(sums, site_index_map[finite], arr[finite])
        np.add.at(cnts, site_index_map[finite], 1.0)
    out = np.full(n_sites, np.nan, dtype=np.float64)
    valid = cnts > 0.0
    out[valid] = sums[valid] / cnts[valid]
    return out


def _site_mean_2d(values, site_index_map: np.ndarray, n_sites: int) -> np.ndarray | None:
    """Order-invariant site-wise mean for 2-D velocity priors when duplicate rows collapse."""
    if values is None:
        return None
    arr = dense(values)
    out = np.zeros((n_sites, arr.shape[1]), dtype=np.float64)
    cnts = np.bincount(site_index_map, minlength=n_sites).astype(np.float64)
    np.add.at(out, site_index_map, arr)
    out /= np.maximum(cnts[:, None], 1.0)
    return out


def _phase_mean(angles: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(angles)
    if not np.any(valid):
        return float("nan")
    w = weights[valid]
    s = float(np.sum(w * np.sin(angles[valid])))
    c = float(np.sum(w * np.cos(angles[valid])))
    if abs(s) < 1e-15 and abs(c) < 1e-15:
        return float("nan")
    return float(np.arctan2(s, c) % (2.0 * np.pi))


def _normalize_root(root, n: int) -> list[int] | None:
    """Normalize root (int, bool mask, or array/list of ints) into a deduplicated list of ints."""
    if root is None:
        return None
    if isinstance(root, (bool, np.bool_)):
        raise ValueError(f"Boolean root must be a 1D mask of shape ({n},), not scalar {root!r}")
    if isinstance(root, (int, np.integer)):
        r = int(root)
        if not (0 <= r < n):
            raise ValueError(f"root index {r} out of bounds for n={n}")
        return [r]
    arr = np.asarray(root)
    if arr.dtype == bool:
        if arr.shape != (n,):
            raise ValueError(f"Boolean root mask must have shape ({n},), got {arr.shape}")
        idx = np.flatnonzero(arr).tolist()
        if not idx:
            raise ValueError("Boolean root mask has no True entries")
        return [int(i) for i in idx]
    if arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"root indices must be integers or a boolean mask of shape ({n},), got dtype {arr.dtype}")
    idx = [int(i) for i in arr.ravel().tolist()]
    if not idx:
        raise ValueError("Root index array is empty")
    for r in idx:
        if not (0 <= r < n):
            raise ValueError(f"root index {r} out of bounds for n={n}")
    return list(dict.fromkeys(idx))


def _pool_duplicates(result: dict, dup_idx: np.ndarray, y: np.ndarray, order: np.ndarray, root_set: set[int]) -> None:
    """Pool fields across exact duplicate rows so permutation symmetry holds identically."""
    if len(dup_idx) == 0:
        return
    y_sub = y[dup_idx]
    _, inv, counts = np.unique(y_sub, axis=0, return_inverse=True, return_counts=True)
    for g_id in np.flatnonzero(counts > 1):
        ord_members = dup_idx[inv == g_id]
        orig_members = order[ord_members]
        for key in ("pseudotime_", "fate_entropy_", "growth_rate_"):
            arr = result.get(key)
            if arr is not None and np.all(np.isfinite(arr[orig_members])):
                arr[orig_members] = float(np.mean(arr[orig_members]))
        if result.get("root_distance_") is not None:
            rd = result["root_distance_"]
            if np.all(np.isfinite(rd[orig_members])):
                rd[orig_members] = 0.0 if any(int(m) in root_set for m in orig_members) else float(np.mean(rd[orig_members]))
        fp = result.get("fate_probs_")
        if fp is not None and fp.shape[1] > 0:
            fp[orig_members] = np.mean(fp[orig_members], axis=0, keepdims=True)
        vel = result.get("velocity_")
        if vel is not None and vel.shape[1] > 0:
            if isinstance(vel, Velocity):
                v_left = np.array(vel.left if vel.rows is None else vel.left[vel.rows], dtype=np.float64, copy=True)
                v_left[orig_members] = np.mean(v_left[orig_members], axis=0, keepdims=True)
                result["velocity_"] = Velocity(v_left, vel.right)
            else:
                vel[orig_members] = np.mean(vel[orig_members], axis=0, keepdims=True)
        cp = result.get("cyclic_phase_")
        if cp is not None and np.all(np.isfinite(cp[orig_members])):
            w = np.full(len(orig_members), 1.0 / len(orig_members), dtype=np.float64)
            cp[orig_members] = _phase_mean(cp[orig_members], w)


def _partition_components(X, population: Projection, *, device: str = "cpu") -> list[np.ndarray]:
    """Partition observations into disconnected multiplicity-aware tract_size(n)-NN components.

    Collapses exact geometric duplicates first so a dense constant group (e.g., 80 identical
    cells) satisfies its own k-NN budget internally without reaching across space to a distant
    manifold, while a single continuous trajectory remains one connected component.
    """
    n = len(population.order)
    if n < 4 or population.scores.shape[1] == 0:
        return [np.arange(n, dtype=np.int64)]
    p_all, sim_all, _ = locations(X, population)
    n_sites = len(p_all.order)
    if n_sites <= 1:
        return [np.arange(n, dtype=np.int64)]
    k_sites = min(n_sites - 1, tract_size(n_sites))
    freq = np.ones(n_sites, dtype=np.int64) if sim_all is None else np.bincount(sim_all, minlength=n_sites)[p_all.order]
    min_freq = max(int(np.min(freq)), 1)
    # Normalize multiplicity by minimum site frequency so uniform row replication is exact-invariant,
    # while an isolated collapsed point mass (e.g. 80 identical cells beside a 300-cell curve) satisfies
    # its own k-NN budget internally without linking across ambient space.
    need_sites = np.flatnonzero(freq <= k_sites * min_freq)
    if len(need_sites) == 0 or k_sites <= 0:
        comp_labels = np.arange(n_sites, dtype=np.int64)
        n_comp = n_sites
    else:
        count_nn = min(k_sites + 1, n_sites - 1)
        idx_all, d2_all = nearest(p_all.scores, count_nn, device=device)
        d_sc = p_all.scores.shape[1]
        max_r2 = float(np.max(squared_norm(p_all.scores))) if d_sc else 0.0
        err = max(n_sites, d_sc) * EPS * float(np.sqrt(max_r2))
        zero = (2.0 * err) ** 2
        d2_all[d2_all <= zero] = 0.0
        gamma = (d_sc + 2) * EPS / (1.0 - (d_sc + 2) * EPS)
        tol = 2.0 * 4.0 * max_r2 * gamma
        if k_sites < count_nn:
            amb = need_sites[d2_all[need_sites, k_sites] - d2_all[need_sites, k_sites - 1] <= tol]
        else:
            amb = np.empty(0, dtype=np.int64)
        idx_k = idx_all[:, :k_sites]
        if len(need_sites) == n_sites:
            indptr = np.arange(0, n_sites * k_sites + 1, k_sites, dtype=np.int64)
            adj = sparse.csr_matrix(
                (np.ones(n_sites * k_sites, dtype=np.int8), idx_k.ravel(), indptr),
                shape=(n_sites, n_sites),
            )
        else:
            idx_mat = idx_k[need_sites]
            rows = np.repeat(need_sites, idx_mat.shape[1])
            cols = idx_mat.ravel()
            adj = sparse.csr_matrix(
                (np.ones(len(rows), dtype=np.int8), (rows, cols)),
                shape=(n_sites, n_sites),
            )
        if len(amb):
            ii, jj = [], []
            for row in amb:
                dist = squared_norm(p_all.scores - p_all.scores[row])
                dist[dist <= zero] = 0.0
                dist[row] = np.inf
                sel = np.flatnonzero(dist <= d2_all[row, k_sites - 1] + tol)
                ii.append(np.full(len(sel), row, dtype=np.int64))
                jj.append(sel)
            cols_amb = np.concatenate(jj)
            adj = adj + sparse.csr_matrix(
                (np.ones(len(cols_amb), dtype=np.int8), (np.concatenate(ii), cols_amb)),
                shape=(n_sites, n_sites),
            )
        n_comp, comp_labels = connected_components(adj, directed=False)
    if n_comp == 1:
        return [np.arange(n, dtype=np.int64)]
    # Map site component labels back to original cell indices
    site_orig_comp = p_all.inverse_rows(comp_labels)
    cell_comp = site_orig_comp if sim_all is None else site_orig_comp[sim_all]
    # Canonical order-invariant component ordering: largest first, tie-broken by centroid squared norm
    inv_pop = np.empty(n, dtype=np.int64)
    inv_pop[population.order] = np.arange(n, dtype=np.int64)
    comps = []
    for cid in range(n_comp):
        idx = np.flatnonzero(cell_comp == cid).astype(np.int64)
        if len(idx) == 0:
            continue
        # Use population.scores centroid norm as a permutation-invariant tie-breaker
        c_norm = float(np.sum(population.scores[inv_pop[idx]].mean(axis=0) ** 2))
        comps.append((-len(idx), c_norm, idx))
    comps.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in comps]


def _extract_branchpoints(
    graph: Transfer,
    fp_site: np.ndarray,
    fe_site: np.ndarray,
    order: np.ndarray,
    representatives: np.ndarray | None,
) -> np.ndarray:
    """Identify canonical highest-fate-entropy saddle cells along interfaces between distinct fates."""
    if fp_site.shape[1] < 2:
        return np.empty(0, dtype=np.int64)
    fp_ord = fp_site[order]
    fe_ord = fe_site[order]
    dom = np.argmax(fp_ord, axis=1)
    coo = graph.weight.tocoo()
    if coo.nnz == 0:
        return np.empty(0, dtype=np.int64)
    diff = dom[coo.row] != dom[coo.col]
    if not np.any(diff):
        return np.empty(0, dtype=np.int64)
    u = coo.row[diff]
    v = coo.col[diff]
    du, dv = dom[u], dom[v]
    lo_f, hi_f = np.minimum(du, dv), np.maximum(du, dv)
    n_f = fp_site.shape[1]
    pair_key = lo_f * n_f + hi_f
    best_per_pair: dict[int, tuple[float, int]] = {}
    for ui, vi, pk in zip(u.tolist(), v.tolist(), pair_key.tolist()):
        for cell_ord in (ui, vi):
            ent = float(fe_ord[cell_ord])
            prev = best_per_pair.get(pk)
            if prev is None or ent > prev[0] + 1e-12:
                best_per_pair[pk] = (ent, cell_ord)
    chosen = sorted({int(order[v[1]]) for v in best_per_pair.values()})
    if representatives is not None:
        chosen = [int(representatives[c]) for c in chosen]
    return np.asarray(chosen, dtype=np.int64)


@dataclass
class _Part:
    """A connected component in its own coordinates: its cells, their distinct places, and the groups of these. If cells share places, `index` holds the
    place of every cell and `representatives` one cell at every place."""

    cells: Projection
    places: Projection
    index: np.ndarray | None = None
    representatives: np.ndarray | None = None
    tree: Groups | None = None

    @property
    def visits(self):
        return None if self.index is None else np.bincount(self.index)[self.places.order]


def _part(X, cells=None) -> _Part:
    cells = project(X) if cells is None else cells
    if X.shape[0] < 3 or cells.scores.shape[1] == 0:
        return _Part(cells, cells)
    return _Part(cells, *locations(X, cells))


class Rheon:
    """Zero-tuning-knob manifold flow, cycle, and cell-fate estimator."""

    def __init__(self, device: str = "auto", random_state: int = 0):
        self.device = device
        self.random_state = int(random_state)

    def _fit_single_component(
        self,
        X_c,
        *,
        orig_idx: np.ndarray,
        root_local: list[int] | None,
        time_c,
        potency_c,
        vel_c,
        resolved_counts,
        device: str,
        comp_id: int,
        part: _Part,
        support: Support,
        loops: tuple[int, np.ndarray, np.ndarray] | None = None,
        factored_velocity: bool | None = None,
    ) -> dict:
        """Solve the active cells of a component.

        A cell is active if `support` shows an order there or if a loop runs through its group. A root is no evidence, but an order that is there begins in
        the group of the root. If only some cells are active, they are solved by themselves: `loops` then holds the number of loops and the phases of these
        cells, and all of them are active.
        """
        n_c, d = X_c.shape
        root_set = set(root_local) if root_local is not None else set()
        pop_c, p, site_index_map, representatives = part.cells, part.places, part.index, part.representatives
        if loops is None:
            n_cyc, cyc_phase, loop_weight = detect_cycles(p, tree=part.tree, device=device, return_weight=True)
            # A closed loop has no first cell, so the certificate for an order can miss it. It counts by its own evidence.
            live = (support.evidence >= 1) | np.isfinite(cyc_phase)
            if live.any() and root_local is not None:
                group, start = part.tree.likely(), root_local if site_index_map is None else site_index_map[root_local]
                live |= np.isin(group, group[np.isin(p.order, start)])
        else:
            n_cyc, phase_c, lw_c = loops
            cyc_phase = (phase_c if representatives is None else phase_c[representatives])[p.order]
            loop_weight = (lw_c if representatives is None else lw_c[representatives])[p.order]
            live = np.ones(len(p.order), dtype=bool)
        static_reason = (
            "structured_manifold" if live.any()
            else "zero_diameter" if len(p.order) == 1 or pop_c.scores.shape[1] == 0
            else "degenerate_size" if len(p.order) < 3
            else "no_reproducible_order"
        )
        is_active = bool(live.any())

        # Optional orthogonal count-matrix compositional depth-null certification
        poisson_meta: dict = {}
        is_counts_null = False
        if loops is None and resolved_counts is not None and resolved_counts.mode != "non_count":
            n_check = min(n_c, 16384)
            if n_c > n_check:
                sub_ord = np.linspace(0, n_c - 1, num=n_check, dtype=np.int64)
                X_sub_cn = pop_c.scores[sub_ord]
                c_idx = orig_idx[pop_c.order[sub_ord]]
            else:
                X_sub_cn = pop_c.scores
                c_idx = orig_idx[pop_c.order]
            if is_active or (support.groups <= 1 and len(p.order) >= 8):
                poisson_meta = _is_poisson_compositional_null(
                    X_sub_cn, resolved_counts, counts_idx=c_idx, seed=self.random_state,
                )
                if poisson_meta.get("is_null", False):
                    is_counts_null = True
                    is_active = False
                    live = np.zeros(len(p.order), dtype=bool)
                    n_cyc = 0
                    cyc_phase = np.full(len(p.order), np.nan, dtype=np.float64)
                    static_reason = "poisson_compositional_null"

        n_sites = len(p.order)
        inv_order = np.empty(n_sites, dtype=np.int64)
        inv_order[p.order] = np.arange(n_sites, dtype=np.int64)

        def _expand(arr):
            return arr if site_index_map is None else arr[site_index_map]

        # Build exact row-order-invariant site-level priors (nanmean across identical rows!)
        if site_index_map is None:
            lbl_s = _labels(time_c, p.order)
            pot_s = _labels(potency_c, p.order)
            vel_s = vel_c
        else:
            lbl_raw = _site_mean_1d(time_c, site_index_map, n_sites)
            pot_raw = _site_mean_1d(potency_c, site_index_map, n_sites)
            lbl_s = None if lbl_raw is None else lbl_raw[p.order]
            pot_s = None if pot_raw is None else pot_raw[p.order]
            vel_s = _site_mean_2d(vel_c, site_index_map, n_sites)



        comp_out = dict(
            orig_idx=orig_idx,
            n_cells=n_c,
            projection=p,
            site_index_map=site_index_map,
            representatives=representatives,
            support=support,
            is_active=is_active,
            static_reason=static_reason,
            poisson_meta=poisson_meta,
            is_static=~_expand(p.inverse_rows(live)),
            evidence=np.zeros(n_c) if support.evidence is None else _expand(p.inverse_rows(support.evidence)),
            pseudotime=np.full(n_c, np.nan, dtype=np.float64),
            root_distance=None,
            fate_probs=np.empty((n_c, 0), dtype=np.float64),
            fate_entropy=np.full(n_c, np.nan, dtype=np.float64),
            fate_sites=np.empty(0, dtype=np.int64),
            fate_support=np.empty(0, dtype=np.float64),
            roots=np.empty(0, dtype=np.int64),
            terminals=np.empty(0, dtype=np.int64),
            branchpoints=np.empty(0, dtype=np.int64),
            n_cycles=0,
            cyclic_phase=np.full(n_c, np.nan, dtype=np.float64),
            velocity=Velocity(np.empty((n_c, 0), dtype=np.float64), p.axes[:, :0]) if ((n_c * d * 8 > BLOCK_BYTES) if factored_velocity is None else factored_velocity) else np.zeros((n_c, d), dtype=np.float64),
            growth_rate=np.zeros(n_c, dtype=np.float64),
            orientation_identifiable=False,
            circ_oriented=False,
            orientation_pvalues={},
            orientation_weights={},
            vel_prior_weight=0.0,
            kinetic_rank=0,
            vel_graph=None,
        )

        whole = bool(live.all())
        fraction = p.concentration
        if whole or root_local is not None:
            y = p.metric() if is_active else p.scores
            if n_sites <= 2 and root_local is not None:
                if n_sites == 1:
                    comp_out["root_distance"] = np.zeros(n_c, dtype=np.float64)
                else:
                    r0 = int(root_local[0]) if site_index_map is None else int(site_index_map[root_local[0]])
                    rd_site = (np.arange(n_sites) != r0).astype(np.float64)
                    comp_out["root_distance"] = _expand(rd_site)
            elif y.shape[1]:
                if n_sites > 4096:
                    gc.collect()
                anchor_list = None
                if root_local is not None:
                    seen_a = []
                    for r in root_local:
                        sr = int(r) if site_index_map is None else int(site_index_map[r])
                        ai = int(inv_order[sr])
                        if ai not in seen_a:
                            seen_a.append(ai)
                    anchor_list = seen_a

                if not is_active:
                    if anchor_list is not None:
                        dists = [np.linalg.norm(p.scores - p.scores[a], axis=1) for a in anchor_list]
                        radial = np.minimum.reduce(dists)
                        comp_out["root_distance"] = _expand(p.inverse_rows(unit_interval(radial)))
                else:
                    local = neighborhood(y, tract_size(n_sites), device=device)
                    graph = transport(y, local, consume_directed=True)
                    dup_idx = np.flatnonzero(local.squared[:, 0] == 0.0)
                    local.squared = np.empty((0, 0), dtype=np.float64)
                    modes = harmonics(graph.symmetric, graph.degree, device=device) if whole else None
                    walk = Arrival(graph, local, device=device)
                    graph.symmetric = None
                    arrival_f = None
                    if anchor_list is not None:
                        dist, arrival_f, _ = walk.fields_multi(anchor_list)
                        if fraction < 1.0:
                            dists = [np.linalg.norm(p.scores - p.scores[a], axis=1) for a in anchor_list]
                            radial = unit_interval(np.minimum.reduce(dists))
                            dist = unit_interval(fraction * dist + (1.0 - fraction) * radial)
                        comp_out["root_distance"] = _expand(p.inverse_rows(dist))

                    if whole:
                        order = boundary_order(walk, modes)
                        clock = midrank(order.potential) / (n_sites + 1)
                        if anchor_list is not None and arrival_f is not None:
                            if order.pole is None:
                                # Symmetric tied poles cancel in order.potential; use arrival field directly
                                clock = unit_interval(arrival_f)
                            else:
                                clock = conditioned(arrival_f, clock, anchor_list)

                        direction, tests, weight, circ_oriented = orientation(
                            graph, clock, p, lbl_s, pot_s, vel_s,
                            cyclic_phase=cyc_phase if n_cyc > 0 else None,
                            loop_weight=loop_weight if n_cyc > 0 else None,
                            return_circ=True,
                        )
                        del walk, local
                        if anchor_list is None and direction < 0:
                            clock = 1.0 - clock
                        clock = unit_interval(clock)

                        w_grad_v = float(weight.get("velocity", 0.0))
                        w_circ_v = float(weight.get("velocity_circular", 0.0))
                        if vel_s is not None and n_cyc > 0:
                            if circ_oriented:
                                if tests["velocity_circular"].sign < 0:
                                    fin_c = np.isfinite(cyc_phase)
                                    cyc_phase = cyc_phase.copy()
                                    cyc_phase[fin_c] = np.mod(-cyc_phase[fin_c], 2.0 * np.pi)
                            elif w_grad_v > 0.0:
                                n_cyc = 0
                                cyc_phase = np.full(n_sites, np.nan, dtype=np.float64)

                        clock_oriented = bool(anchor_list is not None or direction != 0)
                        oriented = bool(clock_oriented)
                        fate = fates(graph, modes, clock, oriented=clock_oriented, root_indices=anchor_list, device=device)
                        kinetic_rank = int(modes.rank)
                        del modes, order

                        use_circular_vel = bool(n_cyc > 0 and (circ_oriented or (anchor_list is None and vel_s is None)))
                        factored_v = (n_c * d * 8 > BLOCK_BYTES) if factored_velocity is None else bool(factored_velocity)
                        if use_circular_vel:
                            blend_clock = clock
                            velocity_site, growth_site = circular_flow(
                                graph, cyc_phase, fate.rate, p, clock=blend_clock, loop_weight=loop_weight, factored=factored_v, device=device
                            )
                        else:
                            blend_clock = clock
                            velocity_site, growth_site = flow(graph, clock, fate.rate, p, factored=factored_v, device=device)

                        fp_site = p.inverse_rows(fate.probabilities)
                        fe_site = p.inverse_rows(fate.entropy)
                        sites_site = p.order[fate.sites]
                        sites_local = sites_site if representatives is None else representatives[sites_site]
                        sites_out = orig_idx[sites_local]
                        fate_support_out = fate.terminal_mass
                        bp_local = _extract_branchpoints(graph, fp_site, fe_site, p.order, representatives)
                        bp_out = orig_idx[bp_local] if len(bp_local) else np.empty(0, dtype=np.int64)

                        if anchor_list is not None:
                            roots_out = orig_idx[np.asarray(root_local, dtype=np.int64)]
                        else:
                            r_site = int(p.order[int(np.argmin(clock))])
                            r_local = r_site if representatives is None else int(representatives[r_site])
                            roots_out = np.asarray([orig_idx[r_local]], dtype=np.int64)

                        comp_out.update(
                            pseudotime=_expand(p.inverse_rows(clock)),
                            fate_probs=_expand(fp_site),
                            fate_entropy=_expand(fe_site),
                            fate_sites=sites_out,
                            fate_support=fate_support_out,
                            roots=roots_out,
                            terminals=sites_out,
                            branchpoints=bp_out,
                            velocity=(Velocity(velocity_site.left, velocity_site.right, site_index_map) if isinstance(velocity_site, Velocity) else _expand(velocity_site)),
                            growth_rate=_expand(growth_site),
                            orientation_identifiable=bool(oriented),
                            circ_oriented=bool(circ_oriented),
                            orientation_pvalues={k: float(v.pvalue) for k, v in tests.items()},
                            orientation_weights={k: float(v) for k, v in weight.items()},
                            vel_prior_weight=float(max(w_grad_v, w_circ_v)),
                            n_cycles=int(n_cyc),
                            cyclic_phase=_expand(p.inverse_rows(cyc_phase)),
                            kinetic_rank=kinetic_rank,
                            vel_graph=dict(
                                orig_idx=orig_idx,
                                p=graph.p.tocsr(),
                                clock=blend_clock,
                                cyc_phase=cyc_phase if use_circular_vel else None,
                                loop_weight=loop_weight if use_circular_vel else None,
                                beta=float(fate.rate),
                                order=p.order,
                                site_index_map=site_index_map,
                                is_circular=bool(use_circular_vel),
                                _proj=p,
                            ),
                        )
                        if site_index_map is None:
                            tmp_res = {
                                "pseudotime_": comp_out["pseudotime"],
                                "fate_entropy_": comp_out["fate_entropy"],
                                "growth_rate_": comp_out["growth_rate"],
                                "root_distance_": comp_out["root_distance"],
                                "fate_probs_": comp_out["fate_probs"],
                                "velocity_": comp_out["velocity"],
                                "cyclic_phase_": comp_out["cyclic_phase"],
                            }
                            _pool_duplicates(tmp_res, dup_idx, y, p.order, root_set)
                            comp_out["velocity"] = tmp_res["velocity_"]
                        graph = Transfer(None, graph.p, None, graph.degree, graph.components)
                        if n_sites > 4096:
                            gc.collect()
            elif root_local is not None:
                comp_out["root_distance"] = np.zeros(n_c, dtype=np.float64)

        if is_active and not whole:
            # The active cells are solved in their own coordinates; static cells keep only their distance from the root.
            cells = np.flatnonzero(~comp_out["is_static"])
            solved = self._fit_single_component(
                X_c[cells],
                orig_idx=orig_idx[cells],
                root_local=None if root_local is None else np.flatnonzero(np.isin(cells, root_local)).tolist(),
                time_c=None if time_c is None else time_c[cells],
                potency_c=None if potency_c is None else potency_c[cells],
                vel_c=None if vel_c is None else (vel_c.tocsr() if sparse.issparse(vel_c) else np.asarray(vel_c))[cells],
                resolved_counts=None,
                device=device,
                comp_id=comp_id,
                part=_part(X_c[cells]),
                support=replace(support, evidence=None),
                loops=(n_cyc, _expand(p.inverse_rows(cyc_phase))[cells], _expand(p.inverse_rows(loop_weight))[cells]),
                factored_velocity=isinstance(comp_out["velocity"], Velocity),
            )
            for name in ("pseudotime", "fate_entropy", "cyclic_phase", "growth_rate"):
                comp_out[name][cells] = solved[name]
            s_vel = solved["velocity"]
            if isinstance(comp_out["velocity"], Velocity) or isinstance(s_vel, Velocity):
                if isinstance(s_vel, Velocity):
                    s_left = s_vel.left if s_vel.rows is None else s_vel.left[s_vel.rows]
                    left_full = np.zeros((n_c, s_left.shape[1]), dtype=np.float64)
                    left_full[cells] = s_left
                    comp_out["velocity"] = Velocity(left_full, s_vel.right)
                else:
                    comp_out["velocity"][cells] = s_vel
            else:
                comp_out["velocity"][cells] = s_vel
            comp_out["fate_probs"] = np.zeros((n_c, solved["fate_probs"].shape[1]), dtype=np.float64)
            comp_out["fate_probs"][cells] = solved["fate_probs"]
            for name in ("fate_sites", "fate_support", "roots", "terminals", "branchpoints", "n_cycles", "orientation_identifiable", "circ_oriented", "orientation_pvalues",
                         "orientation_weights", "vel_prior_weight", "kinetic_rank", "vel_graph"):
                comp_out[name] = solved[name]
            if root_local is not None:
                comp_out["roots"] = orig_idx[np.asarray(root_local, dtype=np.int64)]
        return comp_out

    def fit(
        self,
        X,
        *,
        root: Optional[int | np.ndarray | list[int]] = None,
        time_labels=None,
        potency_prior=None,
        velocity_prior=None,
        counts=None,
    ) -> "Rheon":
        """Fit the certified manifold flow model directly from observations X."""
        X = observations(X)
        n, d = X.shape
        if velocity_prior is not None:
            velocity_prior = observations(velocity_prior)
            if velocity_prior.shape != (n, d):
                raise ValueError(
                    f"velocity_prior must have shape ({n}, {d}) to match X, got {velocity_prior.shape}"
                )
        if time_labels is not None:
            t_arr = np.asarray(time_labels)
            if t_arr.ndim != 1 or len(t_arr) != n:
                raise ValueError(f"time_labels must have length {n} to match X, got shape {t_arr.shape}")
        if potency_prior is not None:
            p_arr = np.asarray(potency_prior)
            if p_arr.ndim != 1 or len(p_arr) != n:
                raise ValueError(f"potency_prior must have length {n} to match X, got shape {p_arr.shape}")
        device = _backend(self.device, n)
        root_list = _normalize_root(root, n)

        resolved_counts = None
        count_mode = "none"
        if counts is not None:
            c_shape = getattr(counts, "shape", None)
            if c_shape is None:
                counts = np.asarray(counts)
                c_shape = counts.shape
            if len(c_shape) != 2 or int(c_shape[0]) != n:
                raise ValueError(f"counts must be 2D with {n} rows to match X, got shape {c_shape}")
            resolved_counts = resolve_counts_matrix(counts, warn=True)
            count_mode = resolved_counts.mode
            if count_mode == "empty":
                warnings.warn(
                    "counts contains no positive entries; skipping count-matrix compositional depth check.",
                    UserWarning,
                    stacklevel=2,
                )

        if d == 0:
            if root_list is not None:
                warnings.warn(
                    "Rheon received a zero-column input matrix: abstaining with NaN pseudotime_ and NaN root_distance_.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                warnings.warn(
                    "Rheon received a zero-column input matrix: abstaining with NaN pseudotime_.",
                    UserWarning,
                    stacklevel=2,
                )
            p_empty = Projection(
                center=np.empty(0, dtype=np.float64),
                mantissa=1.0,
                axes=np.empty((0, 0), dtype=np.float64),
                values=np.empty(0, dtype=np.float64),
                noise=0.0,
                scores=np.empty((n, 0), dtype=np.float64),
                order=np.arange(n, dtype=np.int64),
            )
            self._projection = p_empty
            self._calibration = None
            self._graph = None
            self._clock = None
            self._beta = 0.0
            self._vel_graphs = []
            self.__dict__.update(
                is_fitted_=True,
                root_=root_list[0] if (root_list is not None and len(root_list) == 1) else root_list,
                roots_=np.asarray(root_list, dtype=np.int64) if root_list is not None else np.empty(0, dtype=np.int64),
                n_roots_=len(root_list) if root_list is not None else 0,
                n_features_in_=0,
                device_=device,
                count_mode_=count_mode,
                support_={"bits": 0.0, "lower": 0.0, "upper": 0.0, "modes": 0, "reliability": 0.0, "exposure_reliability": 0.0},
                abstained_=True,
                evidence_=np.zeros(n, dtype=np.float64),
                is_static_=np.ones(n, dtype=bool),
                pseudotime_=np.full(n, np.nan, dtype=np.float64),
                root_distance_=np.full(n, np.nan, dtype=np.float64) if root_list is not None else None,
                fate_probs_=np.empty((n, 0), dtype=np.float64),
                fate_entropy_=np.full(n, np.nan, dtype=np.float64),
                fate_sites_=np.empty(0, dtype=np.int64),
                fate_support_=np.empty(0, dtype=np.float64),
                terminals_=np.empty(0, dtype=np.int64),
                n_terminals_=0,
                n_fates_=0,
                rank_branch_=0,
                branch_labels_=np.full(n, -1, dtype=np.int64),
                branchpoints_=np.empty(0, dtype=np.int64),
                branch_graph_={"n_roots": len(root_list) if root_list is not None else 0, "n_terminals": 0, "n_cycles": 0},
                n_cycles_=0,
                cyclic_phase_=np.full(n, np.nan, dtype=np.float64),
                velocity_=np.zeros((n, 0), dtype=np.float64),
                growth_rate_=np.zeros(n, dtype=np.float64),
                orientation_identifiable_=False,
                circulation_identifiable_=False,
                vel_prior_weight_=0.0,
                orientation_pvalues_={},
                orientation_weights_={},
                kinetic_rank_=0,
                converged_={"kinetic": True, "absorption": True},
                components_=[{"component_id": 0, "n_cells": int(n), "is_static": True, "static_reason": "empty_latent", "regime": "static", "n_cycles": 0, "n_terminals": 0, "orientation_identifiable": False, "circulation_identifiable": False}],
                site_rows_=None,
            )
            return self

        population = project(X)
        comp_indices = _partition_components(X, population, device=device)

        t_arr = None if time_labels is None else np.asarray(time_labels, dtype=np.float64).ravel()
        p_arr = None if potency_prior is None else np.asarray(potency_prior, dtype=np.float64).ravel()
        if t_arr is not None and len(t_arr) != n:
            raise ValueError("time_labels length must match the number of observations")
        if p_arr is not None and len(p_arr) != n:
            raise ValueError("potency_prior length must match the number of observations")

        # Whatever any group shows is weighed against all groups of all components.
        parts = [_part(X, population)] if len(comp_indices) == 1 else [_part(X[ix]) for ix in comp_indices]
        for part in parts:
            part.tree = groups(part.places, device=device)
        supports = certify_together([(part.places, part.visits, part.tree) for part in parts], device=device)

        root_set_all = set(root_list) if root_list is not None else set()
        comp_results = []
        rooted_static_warn = False

        for cid, orig_idx in enumerate(comp_indices):
            if len(comp_indices) == 1:
                X_c = X
                t_c, pot_c, vel_c = t_arr, p_arr, velocity_prior
                r_loc = root_list
            else:
                X_c = X[orig_idx]
                t_c = None if t_arr is None else t_arr[orig_idx]
                pot_c = None if p_arr is None else p_arr[orig_idx]
                vel_c = None if velocity_prior is None else (
                    velocity_prior.tocsr()[orig_idx] if sparse.issparse(velocity_prior) else np.asarray(velocity_prior)[orig_idx]
                )
                if root_list is not None:
                    pos = {int(g): loc_i for loc_i, g in enumerate(orig_idx.tolist())}
                    r_loc = [pos[r] for r in root_list if r in pos]
                    if not r_loc:
                        r_loc = None
                else:
                    r_loc = None

            c_out = self._fit_single_component(
                X_c,
                orig_idx=orig_idx,
                root_local=r_loc,
                time_c=t_c,
                potency_c=pot_c,
                vel_c=vel_c,
                resolved_counts=resolved_counts,
                device=device,
                comp_id=cid,
                part=parts[cid],
                support=supports[cid],
                factored_velocity=(n * d * 8 > BLOCK_BYTES),
            )
            if r_loc is not None and np.all(c_out["is_static"][r_loc]):
                rooted_static_warn = True
            comp_results.append(c_out)

        if rooted_static_warn:
            warnings.warn(
                "The supplied root lies among static cells: pseudotime_ is NaN there; root_distance_ is still computed from it.",
                UserWarning,
                stacklevel=2,
            )

        # Assemble global outputs across all components
        is_static = np.ones(n, dtype=bool)
        evidence = np.zeros(n, dtype=np.float64)
        pseudotime = np.full(n, np.nan, dtype=np.float64)
        root_distance = np.full(n, np.nan, dtype=np.float64) if root_list is not None else None
        fate_entropy = np.full(n, np.nan, dtype=np.float64)
        cyclic_phase = np.full(n, np.nan, dtype=np.float64)
        use_factored_all = (n * d * 8 > BLOCK_BYTES) and any(isinstance(c["velocity"], Velocity) for c in comp_results)
        if use_factored_all:
            if len(comp_results) == 1 and isinstance(comp_results[0]["velocity"], Velocity):
                velocity = comp_results[0]["velocity"]
            else:
                right_blocks = []
                total_r = 0
                for c in comp_results:
                    if c["is_active"] and isinstance(c["velocity"], Velocity) and c["velocity"].left.shape[1] > 0:
                        right_blocks.append(c["velocity"].right)
                        total_r += c["velocity"].right.shape[1]
                if total_r >= d:
                    use_factored_all = False
                    velocity = np.zeros((n, d), dtype=np.float64)
                else:
                    left_all = np.zeros((n, total_r), dtype=np.float64)
                    right_all = np.hstack(right_blocks) if right_blocks else np.empty((d, 0), dtype=np.float64)
                    r_off = 0
                    for c in comp_results:
                        if c["is_active"] and isinstance(c["velocity"], Velocity) and c["velocity"].left.shape[1] > 0:
                            v_c = c["velocity"]
                            s_l = v_c.left if v_c.rows is None else v_c.left[v_c.rows]
                            r_c = s_l.shape[1]
                            left_all[c["orig_idx"], r_off:r_off + r_c] = s_l
                            r_off += r_c
                    velocity = Velocity(left_all, right_all)
        else:
            velocity = np.zeros((n, d), dtype=np.float64)
        growth_rate = np.zeros(n, dtype=np.float64)

        total_fates = sum(c["fate_probs"].shape[1] for c in comp_results if c["is_active"])
        fate_probs = np.zeros((n, total_fates), dtype=np.float64)
        fate_sites_list, fate_support_list, roots_out_list, bp_list = [], [], [], []
        components_meta = []
        vel_graphs = []
        col_off = 0
        any_active = False
        any_oriented = False
        any_circ_oriented = False
        best_support = comp_results[0]["support"]
        best_pvals: dict = {}
        best_weights: dict = {}
        max_vel_w = 0.0
        total_cycles = 0
        max_kr = 0

        for cid, c in enumerate(comp_results):
            ix = c["orig_idx"]
            is_static[ix] = c["is_static"]
            evidence[ix] = c["evidence"]
            if root_distance is not None and c["root_distance"] is not None:
                root_distance[ix] = c["root_distance"]
            if c["is_active"]:
                any_active = True
                pseudotime[ix] = c["pseudotime"]
                fate_entropy[ix] = c["fate_entropy"]
                cp_c = c["cyclic_phase"]
                if len(comp_results) > 1 and c["n_cycles"] > 0 and population.scores.shape[1] >= 2 and not c["circ_oriented"]:
                    fin_cp = np.isfinite(cp_c)
                    if int(np.count_nonzero(fin_cp)) >= 3:
                        inv_pop = np.empty(n, dtype=np.int64)
                        inv_pop[population.order] = np.arange(n, dtype=np.int64)
                        u_c = population.scores[inv_pop[ix[fin_cp]]]
                        u_c = u_c - np.mean(u_c, axis=0, keepdims=True)
                        phi_f = cp_c[fin_cp]
                        vc = np.mean(np.cos(phi_f)[:, None] * u_c, axis=0)
                        vs = np.mean(np.sin(phi_f)[:, None] * u_c, axis=0)
                        biv = vc[:, None] * vs[None, :] - vs[:, None] * vc[None, :]
                        tri_r, tri_c = np.triu_indices(biv.shape[0], k=1)
                        biv_abs = np.abs(biv[tri_r, tri_c])
                        best_p = int(np.argmax(biv_abs))
                        if biv_abs[best_p] > 0.0:
                            a_ax, b_ax = int(tri_r[best_p]), int(tri_c[best_p])
                            w_glob = u_c[:, a_ax] + 1j * u_c[:, b_ax]
                            alpha = complex(np.mean(np.exp(-1j * phi_f) * w_glob))
                            beta = complex(np.mean(np.exp(1j * phi_f) * w_glob))
                            cp_c = cp_c.copy()
                            if abs(beta) > abs(alpha):
                                cp_c[fin_cp] = np.mod(-phi_f + float(np.angle(beta)), 2.0 * np.pi)
                                vg_c = c["vel_graph"]
                                if vg_c is not None and vg_c.get("is_circular"):
                                    c_ph_old = vg_c["cyc_phase"]
                                    fin_vg = np.isfinite(c_ph_old)
                                    c_ph_new = c_ph_old.copy()
                                    c_ph_new[fin_vg] = np.mod(-c_ph_old[fin_vg], 2.0 * np.pi)
                                    vg_c["cyc_phase"] = c_ph_new
                                    g_re = Transfer(None, vg_c["p"], None, None, None)
                                    p_re = vg_c["_proj"]
                                    is_fac = isinstance(c["velocity"], Velocity)
                                    v_new_site, g_new_site = circular_flow(
                                        g_re, c_ph_new, vg_c["beta"], p_re, clock=vg_c["clock"], loop_weight=vg_c.get("loop_weight"), factored=is_fac, device="cpu"
                                    )
                                    s_map = vg_c.get("site_index_map")
                                    act_sub = np.flatnonzero(~c["is_static"])
                                    g_exp = g_new_site if s_map is None else g_new_site[s_map]
                                    if len(act_sub) == len(ix):
                                        c["growth_rate"] = g_exp
                                    else:
                                        g_full = np.zeros(len(ix), dtype=np.float64)
                                        g_full[act_sub] = g_exp
                                        c["growth_rate"] = g_full
                                    if is_fac:
                                        v_loc = Velocity(v_new_site.left, v_new_site.right, s_map)
                                        if len(act_sub) == len(ix):
                                            c["velocity"] = v_loc
                                        else:
                                            s_l = v_loc.left if v_loc.rows is None else v_loc.left[v_loc.rows]
                                            lf = np.zeros((len(ix), s_l.shape[1]), dtype=np.float64)
                                            lf[act_sub] = s_l
                                            c["velocity"] = Velocity(lf, v_loc.right)
                                    else:
                                        v_exp = v_new_site if s_map is None else v_new_site[s_map]
                                        if len(act_sub) == len(ix):
                                            c["velocity"] = v_exp
                                        else:
                                            v_full = np.zeros((len(ix), d), dtype=np.float64)
                                            v_full[act_sub] = v_exp
                                            c["velocity"] = v_full
                            else:
                                cp_c[fin_cp] = np.mod(phi_f + float(np.angle(alpha)), 2.0 * np.pi)
                cyclic_phase[ix] = cp_c
                if not use_factored_all:
                    velocity[ix] = c["velocity"].toarray() if isinstance(c["velocity"], Velocity) else c["velocity"]
                growth_rate[ix] = c["growth_rate"]
                nf_c = c["fate_probs"].shape[1]
                if nf_c > 0:
                    fate_probs[ix, col_off:col_off + nf_c] = c["fate_probs"]
                    col_off += nf_c
                if len(c["fate_sites"]):
                    fate_sites_list.append(c["fate_sites"])
                    fate_support_list.append(c["fate_support"])
                if len(c["roots"]):
                    roots_out_list.append(c["roots"])
                if len(c["branchpoints"]):
                    bp_list.append(c["branchpoints"])
                if c["orientation_identifiable"]:
                    any_oriented = True
                if c["circ_oriented"]:
                    any_circ_oriented = True
                if c["support"].bits >= best_support.bits:
                    best_support = c["support"]
                if c["vel_prior_weight"] >= max_vel_w:
                    max_vel_w = c["vel_prior_weight"]
                if c["orientation_pvalues"]:
                    best_pvals.update(c["orientation_pvalues"])
                if c["orientation_weights"]:
                    best_weights.update(c["orientation_weights"])
                total_cycles += int(c["n_cycles"])
                max_kr = max(max_kr, int(c["kinetic_rank"]))
                if c["vel_graph"] is not None:
                    vg_save = {k: v for k, v in c["vel_graph"].items() if k != "_proj"}
                    vel_graphs.append(vg_save)

            n_term_c = int(c["fate_probs"].shape[1]) if c["is_active"] else 0
            regime_c = (
                "static"
                if not c["is_active"]
                else (("pure_cycle" if n_term_c <= 1 else "cyclic") if c["n_cycles"] > 0 else "acyclic")
            )
            components_meta.append({
                "component_id": int(cid),
                "n_cells": int(c["n_cells"]),
                "n_static": int(np.sum(c["is_static"])),
                "is_static": bool(not c["is_active"]),
                "static_reason": str(c["static_reason"]),
                "regime": regime_c,
                "n_cycles": int(c["n_cycles"]),
                "n_terminals": n_term_c,
                "orientation_identifiable": bool(c["orientation_identifiable"]),
                "circulation_identifiable": bool(c["circ_oriented"]),
                "support_bits": float(c["support"].bits),
                "support_lower": float(c["support"].lower),
                **{k: float(v) for k, v in c["poisson_meta"].items() if isinstance(v, (int, float))},
            })

        sites_out = np.concatenate(fate_sites_list) if fate_sites_list else np.empty(0, dtype=np.int64)
        support_out = np.concatenate(fate_support_list) if fate_support_list else np.empty(0, dtype=np.float64)
        roots_out = (
            np.concatenate(roots_out_list)
            if roots_out_list
            else (np.asarray(root_list, dtype=np.int64) if root_list is not None else np.empty(0, dtype=np.int64))
        )
        bp_out = np.concatenate(bp_list) if bp_list else np.empty(0, dtype=np.int64)

        b_labels = np.full(n, -1, dtype=np.int64)
        if total_fates > 0:
            act_mask = ~is_static
            b_labels[act_mask] = np.argmax(fate_probs[act_mask], axis=1).astype(np.int64)
        elif any_active:
            b_labels[~is_static] = 0

        if len(comp_results) == 1:
            self._projection = comp_results[0]["projection"]
            site_rows_out = comp_results[0]["representatives"]
            if vel_graphs:
                self._graph = Transfer(None, vel_graphs[0]["p"], None, None, None)
                self._clock = vel_graphs[0]["clock"]
                self._beta = vel_graphs[0]["beta"]
            else:
                self._graph = None
                self._clock = None
                self._beta = 0.0
        else:
            p_glob, _, rep_glob = locations(X, population)
            self._projection = p_glob
            site_rows_out = rep_glob
            self._graph = None
            self._clock = None
            self._beta = 0.0

        self._vel_graphs = vel_graphs
        self._calibration = None

        self.__dict__.update(
            is_fitted_=True,
            root_=root_list[0] if (root_list is not None and len(root_list) == 1) else root_list,
            roots_=roots_out,
            n_roots_=int(len(roots_out)),
            n_features_in_=d,
            device_=device,
            count_mode_=count_mode,
            support_={
                **{k: v for k, v in asdict(replace(best_support, evidence=None)).items() if k != "evidence"},
                "groups": int(sum(max(1, int(c["support"].groups)) for c in comp_results)),
            },
            evidence_=evidence,
            abstained_=not any_active,
            is_static_=is_static,
            pseudotime_=pseudotime,
            root_distance_=root_distance,
            fate_probs_=fate_probs,
            fate_entropy_=fate_entropy,
            fate_sites_=sites_out,
            fate_support_=support_out,
            terminals_=sites_out,
            n_terminals_=int(total_fates),
            n_fates_=int(total_fates),
            rank_branch_=int(total_fates),
            branch_labels_=b_labels,
            branchpoints_=bp_out,
            branch_graph_={
                "n_roots": int(len(roots_out)),
                "n_terminals": int(total_fates),
                "n_cycles": int(total_cycles),
            },
            n_cycles_=int(total_cycles),
            cyclic_phase_=cyclic_phase,
            velocity_=velocity,
            growth_rate_=growth_rate,
            orientation_identifiable_=bool(any_oriented),
            circulation_identifiable_=bool(any_circ_oriented),
            vel_prior_weight_=float(max_vel_w),
            orientation_pvalues_=best_pvals,
            orientation_weights_=best_weights,
            kinetic_rank_=int(max_kr),
            converged_={"kinetic": True, "absorption": True},
            components_=components_meta,
            site_rows_=site_rows_out,
        )
        return self

    def _fitted(self) -> Projection:
        if not hasattr(self, "_projection"):
            raise RuntimeError("Fit the estimator first")
        return self._projection

    def transform(self, X_new) -> dict:
        """Independently extend fitted fields and compute exact full-conformal support p_id."""
        p = self._fitted()
        scores, residual = projected_queries(p, X_new)
        n = len(scores)
        if self.n_features_in_ == 0:
            return dict(
                pseudotime=np.full(n, np.nan, dtype=np.float64),
                root_distance=None if self.root_distance_ is None else np.full(n, np.nan, dtype=np.float64),
                fate_probs=np.zeros((n, 0), dtype=np.float64),
                velocity=np.zeros((n, 0), dtype=np.float64),
                growth_rate=np.zeros(n, dtype=np.float64),
                cyclic_phase=np.full(n, np.nan, dtype=np.float64),
                is_static=np.ones(n, dtype=bool),
                p_id=np.ones(n, dtype=np.float64),
            )
        n_ref = len(p.scores)
        k_cal = tract_size(n_ref + 1)
        if k_cal >= n_ref or k_cal < 2:
            probability = np.full(n, np.nan, dtype=np.float64)
        else:
            if self._calibration is None:
                self._calibration = Calibration.fit(p.scores, device=self.device_)
            probability = self._calibration.pvalues(scores, residual, device=self.device_)
        factored_q = isinstance(self.velocity_, Velocity) and (n * self.n_features_in_ * 8 > BLOCK_BYTES)
        out = dict(
            pseudotime=np.full(n, np.nan, dtype=np.float64),
            root_distance=None if self.root_distance_ is None else np.full(n, np.nan, dtype=np.float64),
            fate_probs=np.zeros((n, self.fate_probs_.shape[1]), dtype=np.float64),
            velocity=(
                Velocity(np.empty((n, 0), dtype=np.float64), p.axes[:, :0])
                if factored_q
                else np.zeros((n, self.n_features_in_), dtype=np.float64)
            ),
            growth_rate=np.zeros(n, dtype=np.float64),
            cyclic_phase=np.full(n, np.nan, dtype=np.float64),
            is_static=np.full(n, self.abstained_, dtype=bool),
            p_id=probability,
        )
        if self.abstained_ and self.root_distance_ is None:
            return out
        fields = self._extended(scores)
        out.update({k: fields[k] for k in out if k in fields})
        return out

    def _extended(self, scores) -> dict:
        """Fields of new rows via blocked inverse-squared-distance interpolation over nearest fitted sites."""
        p, n = self._projection, len(scores)
        whole = self.abstained_ or len(self.components_) > 1
        metric, queries = (p.scores, scores) if whole else (p.metric(), p.metric(scores))
        site_rows = getattr(self, "site_rows_", None)
        rows = p.order if site_rows is None else site_rows[p.order]
        order = self.pseudotime_[rows]
        ordered = np.isfinite(order)
        phase = self.cyclic_phase_[rows]
        on_ring = ordered & np.isfinite(phase)
        distance = np.full(len(rows), np.nan) if self.root_distance_ is None else self.root_distance_[rows]
        reached = np.isfinite(distance)
        vel_is_factored = isinstance(self.velocity_, Velocity)
        if vel_is_factored:
            v_left = self.velocity_.left if self.velocity_.rows is None else self.velocity_.left[self.velocity_.rows]
            vel_table = v_left[rows]
        else:
            vel_table = self.velocity_[rows]
        table = np.column_stack((
            reached,
            np.where(reached, distance, 0.0),
            ordered,
            np.where(ordered, order, 0.0),
            np.where(on_ring, np.cos(phase), 0.0),
            np.where(on_ring, np.sin(phase), 0.0),
            np.where(ordered, self.growth_rate_[rows], 0.0),
            np.where(ordered[:, None], self.fate_probs_[rows], 0.0),
            np.where(ordered[:, None], vel_table, 0.0),
        ))
        mean = np.zeros((n, table.shape[1]), dtype=np.float64)
        closest = np.zeros(n, dtype=np.int64)
        share = np.ones(n, dtype=np.float64)
        row_static = self.is_static_[rows]
        has_static = bool(np.any(row_static))
        has_active = bool(np.any(~row_static))
        mixed_ref = has_static and has_active
        static = np.full(n, has_static, dtype=bool)
        if mixed_ref:
            n_ref, d_ref = metric.shape
            rad_ref = float(np.sqrt(np.max(squared_norm(metric)))) if n_ref and d_ref else 0.0
            scale_factor = max(n_ref, d_ref) * EPS

            def _resolve_static(q_row, cand_idx):
                st_cand = row_static[cand_idx]
                if bool(np.all(st_cand)):
                    return True
                if not bool(np.any(st_cand)):
                    return False
                d2_c = squared_norm(metric[cand_idx] - q_row)
                d2_min = float(np.min(d2_c))
                q_scale = max(rad_ref, float(np.sqrt(float(q_row @ q_row)))) if d_ref else rad_ref
                err_q = scale_factor * q_scale
                tol_d2 = 4.0 * err_q * float(np.sqrt(d2_min)) + 4.0 * err_q * err_q
                st_top = st_cand[d2_c <= d2_min + tol_d2]
                return int(np.count_nonzero(st_top)) * 2 >= len(st_top)

        if not metric.shape[1] or len(rows) <= 1:
            mean[:] = table.mean(axis=0)
            if mixed_ref:
                static[:] = int(np.count_nonzero(row_static)) * 2 >= len(row_static)
        elif len(rows) < 4:
            all_ref = np.arange(len(rows), dtype=np.int64)
            for row, near, mass in interpolation(metric, queries):
                mean[row], closest[row], share[row] = mass @ table[near], near[int(np.argmax(mass))], float(mass.max())
                if mixed_ref:
                    static[row] = _resolve_static(queries[row], all_ref)
        else:
            all_ref = np.arange(len(rows), dtype=np.int64) if mixed_ref else None
            for sl, index, weight in shares(metric, queries, device=self.device_):
                size = index.shape[1]
                clear = np.isfinite(weight[:, 0])
                sums = sparse.csr_matrix(
                    (np.where(clear[:, None], weight, 0.0).ravel(), index.ravel(), np.arange(0, index.size + 1, size)),
                    shape=(len(index), len(rows)),
                )
                mean[sl] = action(sums, "cpu") @ table
                best = weight.argmax(axis=1)
                closest[sl], share[sl] = index[np.arange(len(index)), best], weight[np.arange(len(index)), best]
                if mixed_ref:
                    st_blk = row_static[index]
                    st_out = row_static[closest[sl]].copy()
                    w_max = share[sl]
                    w_min = np.min(weight, axis=1)
                    all_tied = clear & (w_min >= w_max * (1.0 - 1e-9))
                    mixed_blk = clear & np.any(st_blk, axis=1) & ~np.all(st_blk, axis=1)
                    for r in np.flatnonzero(mixed_blk | all_tied):
                        cand = all_ref if all_tied[r] else index[r]
                        st_out[r] = _resolve_static(queries[sl.start + r], cand)
                    static[sl] = st_out
                rest = sl.start + np.flatnonzero(~clear)
                for row, near, mass in interpolation(metric, queries[rest]):
                    row = rest[row]
                    mean[row], closest[row], share[row] = mass @ table[near], near[int(np.argmax(mass))], float(mass.max())
                    if mixed_ref:
                        static[row] = _resolve_static(queries[row], near)
        with np.errstate(divide="ignore", invalid="ignore"):
            root_distance = mean[:, 1] / mean[:, 0]
            mean[:, 3:] /= mean[:, [2]]
        free = static | (mean[:, 2] == 0)
        mean[free, 3], mean[free, 6:] = np.nan, 0.0
        angle = np.where(np.hypot(mean[:, 4], mean[:, 5]) < 1e-15, np.nan, np.arctan2(mean[:, 5], mean[:, 4]) % (2.0 * np.pi))
        angle = np.where(share == 1.0, phase[closest], angle)
        fates_k = self.fate_probs_.shape[1]
        vel_out = mean[:, 7 + fates_k:]
        if vel_is_factored:
            v_right = self.velocity_.right
            if n * self.n_features_in_ * 8 > BLOCK_BYTES:
                vel_out = Velocity(vel_out, v_right)
            else:
                vel_out = vel_out @ v_right.T
        return dict(
            pseudotime=mean[:, 3],
            root_distance=None if self.root_distance_ is None else root_distance,
            cyclic_phase=np.where(free, np.nan, angle),
            growth_rate=mean[:, 6],
            fate_probs=mean[:, 7:7 + fates_k],
            velocity=vel_out,
            is_static=static,
        )

    def driver_genes(
        self,
        expr,
        gene_names: Optional[list[str]] = None,
        top_n: int = 20,
    ) -> dict:
        """Identify early bifurcation-switch driver genes using exact Bernoulli Fisher/Rao weighting."""
        self._fitted()
        n = len(self.pseudotime_)
        e_shape = getattr(expr, "shape", None)
        if e_shape is None:
            expr = np.asarray(expr)
            e_shape = expr.shape
        if len(e_shape) != 2 or int(e_shape[0]) != n:
            raise ValueError(f"expr must be 2D with {n} rows to match fitted model, got shape {e_shape}")
        nh = np.arange(n, dtype=np.int64)
        scores, pvals, qvals = score_switch_genes(
            expr, nh, self.pseudotime_, self.fate_probs_, return_stats=True,
        )
        return {
            "scores": scores,
            "p_values": pvals,
            "q_values": qvals,
            "top_genes": rank_driver_genes(scores, gene_names=gene_names, top_n=top_n),
        }

    def summary(self) -> dict:
        """Return a JSON/HDF5-serializable summary of the fitted manifold."""
        self._fitted()
        return {
            "abstained": bool(self.abstained_),
            "n_cells": int(len(self.pseudotime_)),
            "n_features": int(self.n_features_in_),
            "n_landmarks": int(len(self.pseudotime_)),
            "n_components": int(len(self.components_)),
            "n_roots": int(self.n_roots_),
            "n_terminals": int(self.n_terminals_),
            "n_fates": int(self.n_fates_),
            "rank_branch": int(self.rank_branch_),
            "n_cycles": int(self.n_cycles_),
            "kinetic_rank": int(self.kinetic_rank_),
            "static_fraction": float(np.mean(self.is_static_)) if len(self.is_static_) else 1.0,
            "static_exit": ["none" if not c.get("is_static") else str(c.get("static_reason") or "static") for c in self.components_],
            "converged": {str(k): bool(v) for k, v in self.converged_.items()},
            "orientation_identifiable": bool(self.orientation_identifiable_),
            "circulation_identifiable": bool(self.circulation_identifiable_),
            "vel_prior_weight": float(self.vel_prior_weight_),
            "count_mode": str(self.count_mode_),
            "support": dict(self.support_),
            "components": list(self.components_),
            "branch_graph": dict(self.branch_graph_),
        }

    def save(self, path) -> None:
        """Write fitted numeric arrays (including velocity transition graphs) and JSON metadata without pickling."""
        projection = self._fitted()
        skip = {"_projection", "_calibration", "_graph", "_clock", "_beta", "_vel_graphs"}
        values = {k: v for k, v in vars(self).items() if k not in skip and not k.startswith("_")}
        values.update({"map_" + k: v for k, v in vars(projection).items()})
        if isinstance(self.velocity_, Velocity):
            v_field = values.pop("velocity_")
            values["velocity_left"] = v_field.left
            values["velocity_right"] = v_field.right
            if v_field.rows is not None:
                values["velocity_rows"] = v_field.rows
            values["_vel_factored"] = True
        arrays = {k: v for k, v in values.items() if isinstance(v, np.ndarray)}
        meta = {k: v for k, v in values.items() if k not in arrays}

        # Persist sparse velocity projection graphs as pure numeric arrays (zero pickling!)
        vg_meta = []
        for idx_g, vg in enumerate(getattr(self, "_vel_graphs", []) or []):
            p_csr = vg["p"].tocsr()
            pref = f"_vg_{idx_g}_"
            arrays[pref + "orig_idx"] = np.asarray(vg["orig_idx"], dtype=np.int64)
            arrays[pref + "data"] = np.asarray(p_csr.data, dtype=np.float64)
            arrays[pref + "indices"] = np.asarray(p_csr.indices, dtype=np.int64)
            arrays[pref + "indptr"] = np.asarray(p_csr.indptr, dtype=np.int64)
            has_clock = vg.get("clock") is not None
            if has_clock:
                arrays[pref + "clock"] = np.asarray(vg["clock"], dtype=np.float64)
            has_cyc = vg.get("cyc_phase") is not None
            if has_cyc:
                arrays[pref + "cyc_phase"] = np.asarray(vg["cyc_phase"], dtype=np.float64)
            has_lw = vg.get("loop_weight") is not None
            if has_lw:
                arrays[pref + "loop_weight"] = np.asarray(vg["loop_weight"], dtype=np.float64)
            arrays[pref + "order"] = np.asarray(vg["order"], dtype=np.int64)
            has_sim = vg.get("site_index_map") is not None
            if has_sim:
                arrays[pref + "sim"] = np.asarray(vg["site_index_map"], dtype=np.int64)
            vg_meta.append({
                "shape": [int(p_csr.shape[0]), int(p_csr.shape[1])],
                "beta": float(vg["beta"]),
                "has_sim": has_sim,
                "has_clock": has_clock,
                "has_cyc": has_cyc,
                "has_lw": has_lw,
                "is_circular": bool(vg.get("is_circular", False)),
            })
        meta["_vg_meta"] = vg_meta

        with open(path, "wb") as stream:
            np.savez(stream, metadata=json.dumps(meta, default=lambda z: z.item()), **arrays)

    @classmethod
    def load(cls, path) -> "Rheon":
        """Restore a frozen estimator including velocity-projection graphs; conformal cache is recomputed lazily."""
        with np.load(path, allow_pickle=False) as record:
            state = json.loads(str(record["metadata"]))
            arrs = {key: record[key] for key in record.files if key != "metadata"}
        vg_meta = state.pop("_vg_meta", [])
        vel_graphs = []
        for idx_g, vm in enumerate(vg_meta):
            pref = f"_vg_{idx_g}_"
            p_csr = sparse.csr_matrix(
                (arrs.pop(pref + "data"), arrs.pop(pref + "indices"), arrs.pop(pref + "indptr")),
                shape=tuple(vm["shape"]),
            )
            sim = arrs.pop(pref + "sim") if vm.get("has_sim") else None
            vel_graphs.append(dict(
                orig_idx=arrs.pop(pref + "orig_idx"),
                p=p_csr,
                clock=arrs.pop(pref + "clock") if vm.get("has_clock", True) and (pref + "clock") in arrs else None,
                cyc_phase=arrs.pop(pref + "cyc_phase") if vm.get("has_cyc", False) and (pref + "cyc_phase") in arrs else None,
                loop_weight=arrs.pop(pref + "loop_weight") if vm.get("has_lw", False) and (pref + "loop_weight") in arrs else None,
                beta=float(vm["beta"]),
                order=arrs.pop(pref + "order"),
                site_index_map=sim,
                is_circular=bool(vm.get("is_circular", False)),
            ))
        state.update(arrs)
        mapping = {k[4:]: state.pop(k) for k in list(state) if k.startswith("map_")}
        if state.pop("_vel_factored", False):
            v_left = state.pop("velocity_left")
            v_right = state.pop("velocity_right", None)
            if v_right is None:
                v_right = mapping["axes"][:, :v_left.shape[1]]
            v_rows = state.pop("velocity_rows", None)
            state["velocity_"] = Velocity(v_left, v_right, v_rows)
        obj = cls(device=state.get("device", "auto"), random_state=state.get("random_state", 0))
        obj.__dict__.update(state)
        obj.__dict__.setdefault("circulation_identifiable_", False)
        obj._projection = Projection(**mapping)
        obj._calibration = None
        obj._vel_graphs = vel_graphs
        if len(vel_graphs) == 1 and len(getattr(obj, "components_", [])) <= 1:
            obj._graph = Transfer(None, vel_graphs[0]["p"], None, None, None)
            obj._clock = vel_graphs[0]["clock"]
            obj._beta = float(vel_graphs[0]["beta"])
        else:
            obj._graph = None
            obj._clock = None
            obj._beta = 0.0
        return obj
