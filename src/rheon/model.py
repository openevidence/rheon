"""Estimator interface for zero-tuning-knob manifold flow, cycles, and cell fates."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import partial
import gc
import json
import warnings
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .arrival import Axes, midrank, passages, unit_interval
from .counts_null import _ComponentDispatchedWhitener, _is_depth_split_single_group, _is_piecewise_compositional_null, _is_poisson_compositional_null, _whiten_compositional_null, _whiten_multigroup_compositional_null, dump_whitener_state, load_whitener_state, resolve_counts_matrix
from .device import action, blas_threads, cores, cuda_array, normalize_n_threads, one_thread_per_product, share, thread_scope, workspace
from .drivers import _trajectory_landmarks, rank_driver_genes, score_switch_genes
from .fate import absorb, endpoint_sets, fronts, mobility
from .field import Velocity
from .gaps import Groups, groups
from .geometry import BLOCK_BYTES, Projection, dense, observations, project
from .graph import Contacts, Transfer, mesh, nearest, neighborhood, tract_size, transport
from .kinetic import harmonics
from .locations import locations
from .online import Calibration, interpolation, projected_queries, shares
from ._pbx import extract_pbx_inputs, extract_pbx_query, is_pbx_source
from .orientation import Evidence, circular_flow, flow, orientation
from .support import Support, certify_together
from .tables import host, take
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
    return "cuda" if n * n * np.dtype(float).itemsize > BLOCK_BYTES and cuda_array("cuda") is not None else "cpu"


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
        if n > 1 and len(idx) >= n:
            raise ValueError(
                f"root selects all {n} cells; specify a strict subset of starting cells."
            )
        return [int(i) for i in idx]
    if arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"root indices must be integers or a boolean mask of shape ({n},), got dtype {arr.dtype}")
    idx = [int(i) for i in arr.ravel().tolist()]
    if not idx:
        raise ValueError("Root index array is empty")
    for r in idx:
        if not (0 <= r < n):
            raise ValueError(f"root index {r} out of bounds for n={n}")
    unique = list(dict.fromkeys(idx))
    if n > 1 and len(unique) >= n:
        raise ValueError(
            f"root selects all {n} cells; specify a strict subset of starting cells."
        )
    return unique


def _places(cells, at: np.ndarray | None, order: np.ndarray) -> list[int]:
    """Rows of the given cells among the places of a projection, each named once."""
    row = np.empty(len(order), dtype=np.int64)
    row[order] = np.arange(len(order))
    cells = np.asarray(cells, dtype=np.int64)
    return list(dict.fromkeys(row[cells if at is None else at[cells]].tolist()))


def _from_root(arrival: np.ndarray, start: list[int]) -> np.ndarray:
    """Averaged ranks of arrival from the root on a scale from 0, at the root, to 1."""
    distance = unit_interval(arrival)
    distance[start] = 0.0
    return distance


def _motion(y, device, near, rings=()):
    """Use the same contacts for the transition graph and for tract averages."""
    if near is not None and near.packed is not None:
        from ._motion import motion

        result = motion(near.packed, y, rings)
        if result is not None:
            return result
    y = host(y)
    local = neighborhood(y, device=device, near=near)
    graph = transport(y, local, consume_directed=True, rings=rings)
    duplicates = np.flatnonzero(local.squared[:, 0] == 0.0)
    local.squared = np.empty((0, 0), dtype=np.float64)
    return local, graph, duplicates


def _root_distance(X, population: Projection, root: list[int], device: str, near: Contacts | None = None, rings=()) -> np.ndarray:
    """How far every cell is from the root: ranks of arrival there, averaged over neighborhoods, on one graph of all cells.

    Pieces that no edge joins are joined at their closest pairs, so every cell has a distance, whether it takes part in an order or not.
    """
    places, at, one = locations(X, population, device=device)
    n, y, start = len(places.order), places.metric(), _places(root, at, places.order)
    if n < 3 or not y.shape[1]:
        distance = np.ones(n)
        distance[start] = 0.0
        distance = places.inverse_rows(distance)
    else:
        rings = [(phase if at is None else phase[one])[places.order] for phase in rings]
        local, graph, dup_idx = _motion(y, device, near, rings)
        walk = passages(graph, local, device=device)
        distance = places.inverse_rows(_from_root(local.average(walk.ranks(start) / (n + 1)), start))
        if at is None:
            _pool_duplicates({"root_distance_": distance}, dup_idx, y, places.order, set(root))
    return distance if at is None else distance[at]


def _pool_duplicates(result: dict, dup_idx: np.ndarray, y: np.ndarray, order: np.ndarray, root_set: set[int]) -> None:
    """Pool fields across exact duplicate rows so permutation symmetry holds identically."""
    if len(dup_idx) == 0:
        return
    y_sub = host(take(y, dup_idx))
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
                if vel.left.shape[1] > 0:
                    if vel.rows is None:
                        vel.left[orig_members] = np.mean(vel.left[orig_members], axis=0, keepdims=True)
                    else:
                        u_rows = vel.rows[orig_members]
                        vel.left[u_rows] = np.mean(vel.left[u_rows], axis=0, keepdims=True)
            else:
                vel[orig_members] = np.mean(vel[orig_members], axis=0, keepdims=True)
        cp = result.get("cyclic_phase_")
        if cp is not None and np.all(np.isfinite(cp[orig_members])):
            w = np.full(len(orig_members), 1.0 / len(orig_members), dtype=np.float64)
            cp[orig_members] = _phase_mean(cp[orig_members], w)


def _joined(near, eligible) -> np.ndarray:
    """The connected component of every site, if every eligible site is joined to these others.

    The rows of the other sites are empty. Eligible ones can still nominate them.
    """
    n, k = near.shape
    if not eligible.all():
        near = near[eligible]
    indptr = np.empty(n + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(eligible, out=indptr[1:])
    indptr *= k
    return connected_components(sparse.csr_matrix((np.ones(near.size, dtype=np.int8), near.ravel(), indptr), shape=(n, n)), directed=False)[1]


def _among(at, values):
    """These values in the rows `at`, and zero in all others."""
    out = np.zeros((len(at), *values.shape[1:]))
    out[at] = values
    return out


def _partition_components(X, population: Projection, *, device: str = "cpu", near: Contacts | None = None) -> list[np.ndarray]:
    """Partition observations into multiplicity-aware components of the nearest neighbors on the mesh.

    Sites are apart only if they are apart in their metric, whose contacts `near` may hold, and in the scores with all their noise as well.

    Collapses exact geometric duplicates first so a dense constant group (e.g., 80 identical
    cells) satisfies its own k-NN budget internally without reaching across space to a distant
    manifold, while a single continuous trajectory remains one connected component.
    """
    n = len(population.order)
    if n < 4 or population.scores.shape[1] == 0:
        return [np.arange(n, dtype=np.int64)]
    p_all, sim_all, _ = locations(X, population, device=device)
    n_sites = len(p_all.order)
    if n_sites <= 1:
        return [np.arange(n, dtype=np.int64)]
    k_sites = min(n_sites - 1, mesh(n_sites))
    freq = np.ones(n_sites, dtype=np.int64) if sim_all is None else np.bincount(sim_all, minlength=n_sites)[p_all.order]
    min_freq = max(int(np.min(freq)), 1)
    # Normalize multiplicity by minimum site frequency so uniform row replication is exact-invariant,
    # while an isolated collapsed point mass (e.g. 80 identical cells beside a 300-cell curve) satisfies
    # its own k-NN budget internally without linking across ambient space.
    eligible = freq <= k_sites * min_freq
    if near is not None and near.packed is not None:
        comp_labels = near.packed.components(eligible)
        if comp_labels is None:
            comp_labels = _joined(near.packed.ids(k_sites), eligible)
    else:
        ids = nearest(p_all.metric(), k_sites, device=device)[0] if near is None else near.index[:, :k_sites]
        comp_labels = _joined(ids, eligible)
    if comp_labels.any():
        other, cp = None, cuda_array(device)
        if cp is not None:
            from ._contacts import components

            other = components(cp, p_all.scores, k_sites, eligible)
        if other is None:
            other = _joined(nearest(p_all.scores, k_sites, device=device)[0], eligible)
        # Every component of one graph joins all components of the other that it meets.
        first = comp_labels.max() + 1
        size = first + other.max() + 1
        meet = sparse.csr_matrix((np.ones(n_sites, dtype=np.int8), (comp_labels, first + other)), shape=(size, size))
        comp_labels = np.unique(connected_components(meet, directed=False)[1][comp_labels], return_inverse=True)[1]
    if not comp_labels.any():
        return [np.arange(n, dtype=np.int64)]
    # Map site component labels back to original cell indices
    site_orig_comp = p_all.inverse_rows(comp_labels)
    cell_comp = site_orig_comp if sim_all is None else site_orig_comp[sim_all]
    # Largest first, then the earliest site in radial order. Equal-size
    # parts of a two-component sample always have antipodal centroids,
    # and hence equal centroid norms up to roundoff.
    comps = []
    inv_pop = np.empty(n, dtype=np.int64)
    inv_pop[population.order] = np.arange(n, dtype=np.int64)
    order = np.argsort(cell_comp, kind="stable")
    for idx in np.split(order, np.cumsum(np.bincount(cell_comp))[:-1]):
        comps.append((-len(idx), int(inv_pop[idx].min()), idx))
    comps.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in comps]


def _extract_branchpoints(graph: Transfer, fp_site: np.ndarray, fe_site: np.ndarray, order: np.ndarray, representatives: np.ndarray | None) -> np.ndarray:
    """Where the ways part: for every two fates that prevail in neighboring cells, the cell at their border whose fate is least certain."""
    if fp_site.shape[1] < 2:
        return np.empty(0, dtype=np.int64)
    chosen = np.unique(order[graph.borders(np.argmax(fp_site[order], axis=1), fe_site[order])])
    return np.asarray(chosen if representatives is None else [representatives[c] for c in chosen], dtype=np.int64)


def _all_of(jobs, together):
    """The results of these jobs, all at the same time or one after another."""
    return share(lambda job: job(), jobs, None if together else 1)


@dataclass
class _Part:
    """A connected component in its own coordinates: its cells, their distinct places, and the groups of these. If cells share places, `index` holds the
    place of every cell and `representatives` one cell at every place. `near` holds the contacts of the places in their metric, as long as they are needed.
    `loops` holds the number of loops, the phase of every place on one and how much it belongs to it, and the phases on each of them."""

    cells: Projection
    places: Projection
    index: np.ndarray | None = None
    representatives: np.ndarray | None = None
    tree: Groups | None = None
    near: Contacts | None = None
    loops: tuple[int, np.ndarray, np.ndarray, list[np.ndarray]] | None = None

    def meet(self, device):
        if len(self.places.order) > 3 and self.places.scores.shape[1]:
            self.near = Contacts.shared(self.places.metric(), device=device)

    def close(self, device):
        rings = []
        self.loops = *detect_cycles(self.places, tree=self.tree, device=device, return_weight=True, rings=rings), rings

    @property
    def visits(self):
        return None if self.index is None else np.bincount(self.index)[self.places.order]


def _part(X, cells=None, *, device="cpu") -> _Part:
    cells = project(X, device=device) if cells is None else cells
    if X.shape[0] < 3 or cells.scores.shape[1] == 0:
        return _Part(cells, cells)
    return _Part(cells, *locations(X, cells, device=device))


class Rheon:
    """Zero-tuning-knob manifold flow, cycle, and cell-fate estimator."""

    def __init__(self, device: str = "auto", random_state: int = 0, n_threads: Optional[int] = None):
        self.device = device
        self.random_state = int(random_state)
        self.n_threads = normalize_n_threads(n_threads)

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
        loops: tuple[int, np.ndarray, np.ndarray, list[np.ndarray]] | None = None,
        factored_velocity: bool | None = None,
        keep_local_for_align: bool = False,
        has_any_root: bool = False,
    ) -> dict:
        """Solve the active cells of a component.

        A cell is active if `support` shows an order there or if a loop runs through its group. A root is no evidence, but an order that is there begins in
        the group of the root. If only some cells are active, they are solved by themselves: `loops` then holds the number of loops, the phases of these cells
        and those on every ring, and all of them are active.
        """
        n_c, d = X_c.shape
        root_set = set(root_local) if root_local is not None else set()
        pop_c, p, site_index_map, representatives = part.cells, part.places, part.index, part.representatives
        if loops is None:
            if part.loops is None:
                part.close(device)
            n_cyc, cyc_phase, loop_weight, rings = part.loops
            # A closed loop has no first cell, so the certificate for an order can miss it. It counts by its own evidence.
            # Never force an uncertified static group containing `root` into `live`; leave it static so
            # rooted_static_warn fires honestly while root_distance_ is still computed on the full graph.
            live = (support.evidence >= 1) | np.isfinite(cyc_phase)
        else:
            n_cyc, phase_c, weight_c, rings = loops
            rings = [(phase if representatives is None else phase[representatives])[p.order] for phase in rings]
            cyc_phase = (phase_c if representatives is None else phase_c[representatives])[p.order]
            loop_weight = (weight_c if representatives is None else weight_c[representatives])[p.order]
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
        Xw_c = None
        whitener_c = None
        if loops is None and resolved_counts is not None and resolved_counts.mode != "non_count":
            X_sub_cn = host(pop_c.scores)
            c_idx = orig_idx[pop_c.order]
            sites_cn = None if site_index_map is None else site_index_map[pop_c.order]
            want_whiten = has_any_root or root_local is not None
            if is_active:
                poisson_meta = _is_poisson_compositional_null(
                    X_sub_cn, resolved_counts, counts_idx=c_idx, seed=self.random_state, device=device,
                    sites=sites_cn,
                )
                if not poisson_meta.get("is_null", False) and poisson_meta.get("poisson_mp_ratio", 0.0) > 1.0 and part.tree is not None and part.tree.leaves >= 2:
                    site_grp = p.inverse_rows(part.tree.label)
                    row_grp_cn = (site_grp if site_index_map is None else site_grp[site_index_map])[pop_c.order]
                    pw_meta = _is_piecewise_compositional_null(
                        X_sub_cn, resolved_counts, part.tree, counts_idx=c_idx, device=device, sites=sites_cn, row_group=row_grp_cn,
                    )
                    if pw_meta.get("is_null", False):
                        poisson_meta = pw_meta
                if poisson_meta.get("is_null", False):
                    is_active = False
                    live = np.zeros(len(p.order), dtype=bool)
                    n_cyc, rings = 0, []
                    cyc_phase = np.full(len(p.order), np.nan, dtype=np.float64)
                    loop_weight = np.zeros(len(p.order), dtype=np.float64)
                    static_reason = "poisson_compositional_null"
                    support = replace(
                        support,
                        bits=0.0,
                        lower=0.0,
                        upper=0.0,
                        evidence=np.zeros(len(p.order), dtype=np.float64),
                    )
            if not is_active and want_whiten and len(p.order) >= 8:
                if site_index_map is None:
                    if part.tree is None or part.tree.leaves < 2:
                        if _is_depth_split_single_group(
                            X_sub_cn, resolved_counts, counts_idx=c_idx, device=device, sites=None,
                        ):
                            Xw_ord, whitener_c = _whiten_compositional_null(
                                X_sub_cn, resolved_counts, counts_idx=c_idx, return_model=True,
                            )
                            if whitener_c is not None:
                                Xw_c = pop_c.inverse_rows(Xw_ord)
                    else:
                        site_grp_w = p.inverse_rows(part.tree.label)
                        row_grp_w = site_grp_w[pop_c.order]
                        Xw_ord, whitener_c = _whiten_multigroup_compositional_null(
                            X_sub_cn, resolved_counts, row_grp_w, counts_idx=c_idx, return_model=True, device=device,
                        )
                        if whitener_c is not None:
                            Xw_c = pop_c.inverse_rows(Xw_ord)
                else:
                    # Single-pass site-deduplicated whitening (zero redundant SVD/GCV on duplicate rows):
                    visits_p = np.bincount(site_index_map, minlength=len(p.order))[p.order]
                    rows_p = p.order if representatives is None else representatives[p.order]
                    X_p_host = host(p.scores)
                    if part.tree is None or part.tree.leaves < 2:
                        if _is_depth_split_single_group(
                            X_sub_cn, resolved_counts, counts_idx=c_idx, device=device, sites=sites_cn,
                        ):
                            Xw_sites, whitener_c = _whiten_compositional_null(
                                X_p_host, resolved_counts, counts_idx=orig_idx[rows_p], row_weights=visits_p, return_model=True,
                            )
                            if whitener_c is not None:
                                Xw_c = p.inverse_rows(Xw_sites)[site_index_map]
                    else:
                        Xw_sites, whitener_c = _whiten_multigroup_compositional_null(
                            X_p_host, resolved_counts, part.tree.label, counts_idx=orig_idx[rows_p], row_weights=visits_p, return_model=True, device=device,
                        )
                        if whitener_c is not None:
                            Xw_c = p.inverse_rows(Xw_sites)[site_index_map]


        n_sites = len(p.order)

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
            whitened_scores=Xw_c,
            whitener=whitener_c,
            comp_projection=pop_c,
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
            rings=[_expand(p.inverse_rows(phase)) for phase in rings],
        )

        if live.all():
            y = p.metric()
            if device == "cuda" and n_sites > 4096:
                gc.collect()
            anchor_list = None if root_local is None else _places(root_local, site_index_map, p.order)
            local, graph, dup_idx = _motion(y, device, part.near, rings)
            part.near = None
            # At the same time these would hold their tables of many cells all at once.
            together = device == "cpu" and n_sites <= 16384
            jobs = [lambda: harmonics(graph, graph.degree, graph.life), lambda: passages(graph, local, anchor_list, device=device)]
            if together:
                jobs.append(partial(fronts, local, p.resolved(), device))
            del y
            modes, walk, *beside = _all_of(jobs, together)
            graph.symmetric = None
            axes, rank, stem_anchor = Axes(walk, modes), None, None
            has_prior = (lbl_s is not None) or (pot_s is not None) or (vel_s is not None)
            if anchor_list is None:
                stem_hit = axes.stem(pot_s) if (pot_s is not None and lbl_s is None and n_cyc == 0) else None
                if stem_hit is not None:
                    stem_place, stem_pval = stem_hit
                    stem_anchor = axes.places[stem_place].tolist()
                    rank = walk.ranks(stem_anchor)
                    clock = local.average(rank / (n_sites + 1)) + axes.beside(stem_anchor)
                    axis_signed = clock
                else:
                    axis_signed = axes.main(need_sign=True)
                    axis_used = axes.main(need_sign=False) if (has_prior and not np.any(axis_signed)) else axis_signed
                    clock = midrank(axis_used, device=device) / (n_sites + 1)
            else:
                axis_signed = None
                rank = walk.ranks(anchor_list)
                clock = local.average(rank / (n_sites + 1))
                comp_out["root_distance"] = _expand(p.inverse_rows(_from_root(clock, anchor_list)))
                clock = clock + axes.beside(anchor_list)

            # On a multi-limb manifold where `axes.stem` rejected uniqueness, allow scalar
            # `potency_prior` on the 1D fallback axis only when potency has genuine Voronoi-block
            # correlation along `clock` (preserves convergent 2-root->1-sink forks while rejecting
            # symmetric high-tip ties and spatially smoothed noise).
            pot_for_1d = pot_s
            if anchor_list is None and stem_anchor is None and getattr(axes, "multilimb_", False):
                if not axes.main_block_significant(clock, pot_s):
                    pot_for_1d = None
            direction, tests, weight, circ_oriented = orientation(
                graph, clock, p, lbl_s, pot_for_1d, vel_s,
                cyclic_phase=cyc_phase if n_cyc > 0 else None,
                loop_weight=loop_weight if n_cyc > 0 else None,
                return_circ=True,
            )
            if stem_anchor is not None:
                vel_opposes = (
                    vel_s is not None
                    and "velocity" in tests
                    and tests["velocity"].sign < 0.0
                    and float(weight.get("velocity", 0.0)) > 0.0
                )
                if vel_opposes:
                    # Strongly opposing velocity_prior must not be silently overridden by potency stem.
                    stem_anchor = None
                    rank = None
                    axis_signed = axes.main(need_sign=True)
                    axis_used = axes.main(need_sign=False) if (has_prior and not np.any(axis_signed)) else axis_signed
                    clock = midrank(axis_used, device=device) / (n_sites + 1)
                    direction, tests, weight, circ_oriented = orientation(
                        graph, clock, p, lbl_s, pot_s, vel_s,
                        cyclic_phase=cyc_phase if n_cyc > 0 else None,
                        loop_weight=loop_weight if n_cyc > 0 else None,
                        return_circ=True,
                    )
                else:
                    prev_p = tests["potency"].pvalue if "potency" in tests else 1.0
                    tests["potency"] = Evidence(1.0, min(float(stem_pval), float(prev_p)))
                    weight["potency"] = max(float(weight.get("potency", 0.0)), max(0.0, 1.0 - (n_sites / tract_size(n_sites)) * float(stem_pval)))
            if anchor_list is None and stem_anchor is None:
                if direction < 0:
                    clock = 1.0 - clock
                elif direction == 0 and has_prior and not np.any(axis_signed):
                    clock = np.full(n_sites, 0.5)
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
                    loop_weight = np.zeros(n_sites, dtype=np.float64)

            clock_oriented = bool(anchor_list is not None or stem_anchor is not None or direction != 0)
            oriented = bool(clock_oriented)
            kinetic_rank = int(modes.rank)
            del modes
            y_end = p.metric()
            weight_fronts = beside[0] if beside else fronts(local, p.resolved(), device)
            eff_root = anchor_list or stem_anchor
            eff_rank = rank
            batch = endpoint_sets(
                walk, clock, weight_fronts, eff_root, eff_rank, clock_oriented,
                x=y_end, loop_weight=loop_weight if n_cyc > 0 else None,
            )
            del axes, jobs, beside, weight_fronts, y_end
            walk_alpha, walk_scale = walk.alpha, walk.scale
            del walk, rank
            fate = absorb(graph, batch, device)
            del batch
            # Displacements are those of one step over a tract.
            rate = graph.stride * mobility(graph, clock, graph.life)
            # For rooted acyclic fits, compute the continuous-time Einstein-Varadhan smooth diffusion
            # Helmholtz clock (I + diag(gamma * dt_i) - P) u = e_root on CPU or Resident GPU (CuPy & PyTorch).
            pt_clock = clock
            drv_clock = clock
            if anchor_list is not None and not np.isfinite(cyc_phase).any() and n_sites >= 3:
                from ._resident import Resident
                from .arrival import helmholtz_log_green
                from .tables import host as _host, norms as _norms

                ys_g = _host(local.average(p.metric()))
                y_sq = _norms(ys_g)
                if isinstance(graph, Resident):
                    py_g = graph @ ys_g
                    py_sq = graph @ y_sq
                else:
                    p_mat = graph.p
                    py_g = p_mat @ ys_g
                    py_sq = p_mat @ y_sq
                dt_ct = np.maximum(py_sq + y_sq - 2.0 * np.einsum("ij,ij->i", ys_g, py_g), 0.0)
                del ys_g, y_sq, py_g, py_sq
                pos_dt = dt_ct[dt_ct > 0.0]
                if len(pos_dt):
                    dt_scale = float(np.mean(pos_dt))
                    gamma_ct = -np.log(walk_alpha) / max(dt_scale, 1e-12)
                    alpha_max_cap = 0.5 * (1.0 + walk_alpha)
                    alpha_ct = np.minimum(1.0 / (1.0 + gamma_ct * dt_ct), alpha_max_cap)
                    alpha_max = float(np.max(alpha_ct))
                    r_ct = np.sqrt(alpha_ct / max(alpha_max, 1e-30))
                    sqrt_a = np.sqrt(alpha_ct)
                    s_rhs = np.zeros(n_sites, dtype=np.float64)
                    s_rhs[anchor_list] = walk_scale[anchor_list] / sqrt_a[anchor_list]
                    rhs_len = float(np.sqrt(s_rhs @ s_rhs))
                    start_vec = s_rhs / max(rhs_len, 1e-30)
                    z_norm = helmholtz_log_green(graph, r_ct, start_vec, alpha_max)
                    z_ct = z_norm + np.log(max(rhs_len, 1e-30)) + np.log(sqrt_a) - np.log(np.maximum(walk_scale, 1e-30))
                    src_ct = z_ct + np.log(alpha_ct)
                    if len(anchor_list) == 1:
                        r0 = int(anchor_list[0])
                        if isinstance(graph, Resident):
                            cols_r0, probs_r0 = graph.row(r0)
                        else:
                            p_mat = graph.p
                            rsl = slice(p_mat.indptr[r0], p_mat.indptr[r0 + 1])
                            cols_r0, probs_r0 = p_mat.indices[rsl], p_mat.data[rsl]
                        if len(cols_r0):
                            src_ct[r0] = np.logaddexp.reduce(z_ct[cols_r0] + np.log(probs_r0))
                    fin_s = np.isfinite(src_ct)
                    if np.any(fin_s):
                        hi_s = float(np.max(src_ct[fin_s]))
                        lo_s = float(np.min(src_ct[fin_s]))
                        src_safe = np.where(fin_s, src_ct, lo_s)
                        step_ct = (graph @ (hi_s - src_safe)) if isinstance(graph, Resident) else (graph.p @ (hi_s - src_safe))
                        wk_ct = _host(local.average(step_ct))
                        w_min, w_max = float(np.min(wk_ct)), float(np.max(wk_ct))
                        if w_max > w_min:
                            pt_clock = (wk_ct - w_min) / (w_max - w_min)
                            drv_clock = pt_clock
            graph = graph.for_flow()

            use_circular_vel = bool(n_cyc > 0 and (circ_oriented or (anchor_list is None and vel_s is None)))
            factored_v = (n_c * d * 8 > BLOCK_BYTES) if factored_velocity is None else bool(factored_velocity)
            if use_circular_vel:
                velocity_site, growth_site = circular_flow(
                    graph, cyc_phase, rate, p,
                    clock=clock, loop_weight=loop_weight, local=local, factored=factored_v, device=device,
                )
            else:
                velocity_site, growth_site = flow(graph, clock, rate, p, local=local, factored=factored_v, device=device)

            local_for_align = local if (keep_local_for_align and use_circular_vel and not circ_oriented) else None
            del local

            fp_site = p.inverse_rows(fate.probabilities)
            fe_site = p.inverse_rows(fate.entropy)
            sites_site = p.order[fate.sites]
            sites_local = sites_site if representatives is None else representatives[sites_site]
            sites_out = orig_idx[sites_local]
            fate_support_out = fate.excess
            bp_local = _extract_branchpoints(graph, fp_site, fe_site, p.order, representatives)
            bp_out = orig_idx[bp_local] if len(bp_local) else np.empty(0, dtype=np.int64)

            if anchor_list is not None:
                roots_out = orig_idx[np.asarray(root_local, dtype=np.int64)]
            elif n_cyc > 0 and len(sites_out) == 0:
                roots_out = np.empty(0, dtype=np.int64)
            else:
                r_site = int(p.order[int(np.argmin(clock))])
                r_local = r_site if representatives is None else int(representatives[r_site])
                roots_out = np.asarray([orig_idx[r_local]], dtype=np.int64)

            comp_out.update(
                pseudotime=_expand(p.inverse_rows(pt_clock)),
                driver_clock=_expand(p.inverse_rows(drv_clock)),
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
                    p=graph.saved_transition(),
                    clock=clock,
                    cyc_phase=cyc_phase if use_circular_vel else None,
                    loop_weight=loop_weight if use_circular_vel else None,
                    beta=float(rate),
                    order=p.order,
                    site_index_map=site_index_map,
                    is_circular=bool(use_circular_vel),
                    _proj=p,
                    _local=local_for_align,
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
                if len(dup_idx):
                    _pool_duplicates(tmp_res, dup_idx, p.metric(), p.order, root_set)
            del graph
            if device == "cuda" and n_sites > 4096:
                gc.collect()
        elif is_active:
            # The active cells are solved in their own coordinates.
            cells = np.flatnonzero(~comp_out["is_static"])
            active = _part(X_c[cells], device=device)
            active.meet(device)
            solved = self._fit_single_component(
                X_c[cells],
                orig_idx=orig_idx[cells],
                root_local=None if root_local is None else (np.flatnonzero(np.isin(cells, root_local)).tolist() or None),
                time_c=None if time_c is None else time_c[cells],
                potency_c=None if potency_c is None else potency_c[cells],
                vel_c=None if vel_c is None else (vel_c.tocsr() if sparse.issparse(vel_c) else np.asarray(vel_c))[cells],
                resolved_counts=None,
                device=device,
                comp_id=comp_id,
                part=active,
                support=replace(support, evidence=None),
                loops=(
                    n_cyc,
                    _expand(p.inverse_rows(cyc_phase))[cells],
                    _expand(p.inverse_rows(loop_weight))[cells],
                    [phase[cells] for phase in comp_out["rings"]],
                ),
                factored_velocity=factored_velocity,
                keep_local_for_align=keep_local_for_align,
                has_any_root=has_any_root,
            )
            for name in ("pseudotime", "fate_entropy", "cyclic_phase", "growth_rate"):
                comp_out[name][cells] = solved[name]
            s_vel = solved["velocity"]
            if isinstance(s_vel, Velocity):
                left_full = np.zeros((n_c, s_vel.left.shape[1]), dtype=np.float64)
                left_full[cells] = s_vel.left if s_vel.rows is None else s_vel.left[s_vel.rows]
                comp_out["velocity"] = Velocity(left_full, s_vel.right)
            elif isinstance(comp_out["velocity"], Velocity):
                vel_full = np.zeros((n_c, d), dtype=np.float64)
                vel_full[cells] = s_vel
                comp_out["velocity"] = vel_full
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
        with thread_scope(self.n_threads), one_thread_per_product():
            return self._fit_body(
                X,
                root=root,
                time_labels=time_labels,
                potency_prior=potency_prior,
                velocity_prior=velocity_prior,
                counts=counts,
            )

    def _fit_body(
        self,
        X,
        *,
        root: Optional[int | np.ndarray | list[int]] = None,
        time_labels=None,
        potency_prior=None,
        velocity_prior=None,
        counts=None,
    ) -> "Rheon":
        self._site_visits = None
        self._driver_clock_ = None
        self._pbx_embed_ = None
        self._h5ad_embed_ = None
        self._fate_names_ = None
        if is_pbx_source(X):
            X, counts, root, time_labels, potency_prior, self._pbx_embed_ = extract_pbx_inputs(
                X,
                counts=counts,
                root=root,
                time_labels=time_labels,
                potency_prior=potency_prior,
                random_state=self.random_state,
            )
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
            self._whitener = None
            self._site_visits = None
            self._driver_clock_ = None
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
                support_={"bits": 0.0, "lower": 0.0, "upper": 0.0, "modes": 0, "common": 0.0, "exposure_reliability": 0.0},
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

        priors = time_labels, potency_prior, velocity_prior
        if device == "cpu":
            return self._resolve(X, device, root_list, resolved_counts, count_mode, *priors)
        from ._prepare import prepare

        prepare(n, d, X.dtype)
        with workspace(cuda_array(device)):
            return self._resolve(X, device, root_list, resolved_counts, count_mode, *priors)

    def _resolve(self, X, device, root_list, resolved_counts, count_mode, time_labels, potency_prior, velocity_prior):
        """Fit what `fit` has checked."""
        n, d = X.shape
        population = project(X, device=device)
        whole = _part(X, population, device=device)
        whole.meet(device)
        comp_indices = _partition_components(X, population, device=device, near=whole.near)

        t_arr = None if time_labels is None else np.asarray(time_labels, dtype=np.float64).ravel()
        p_arr = None if potency_prior is None else np.asarray(potency_prior, dtype=np.float64).ravel()
        if t_arr is not None and len(t_arr) != n:
            raise ValueError("time_labels length must match the number of observations")
        if p_arr is not None and len(p_arr) != n:
            raise ValueError("potency_prior length must match the number of observations")

        # Whatever any group shows is weighed against all groups of all components.
        parts = [whole] if len(comp_indices) == 1 else [_part(X[ix], device=device) for ix in comp_indices]
        if root_list is None and len(parts) > 1:
            whole.near = None
        for part in parts:
            if part is not whole:
                part.meet(device)
            part.tree = groups(part.places, device=device, near=part.near, visits=part.visits)
        supports, *_ = _all_of([partial(certify_together, [(part.places, part.visits, part.tree) for part in parts], device=device),
                                *(partial(part.close, device) for part in parts)], device == "cpu")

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
                keep_local_for_align=(len(comp_indices) > 1),
                has_any_root=(root_list is not None),
            )
            if r_loc is not None and np.all(c_out["is_static"][r_loc]):
                rooted_static_warn = True
            comp_results.append(c_out)

        if rooted_static_warn:
            warnings.warn(
                "The supplied root lies among static cells: pseudotime_ is NaN there; root_distance_ is still computed from it.",
                UserWarning,
                stacklevel=3,
            )

        # Assemble global outputs across all components
        is_static = np.ones(n, dtype=bool)
        evidence = np.zeros(n, dtype=np.float64)
        pseudotime = np.full(n, np.nan, dtype=np.float64)
        driver_clock = np.full(n, np.nan, dtype=np.float64)
        fate_entropy = np.full(n, np.nan, dtype=np.float64)
        cyclic_phase = np.full(n, np.nan, dtype=np.float64)
        use_factored_all = any(isinstance(c["velocity"], Velocity) for c in comp_results)
        if use_factored_all and len(comp_results) > 1:
            total_r = sum(
                (c["velocity"].left.shape[1] if isinstance(c["velocity"], Velocity) else d)
                for c in comp_results
                if c["is_active"]
            )
            if total_r >= d:
                use_factored_all = False
        velocity = None if use_factored_all else np.zeros((n, d), dtype=np.float64)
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
            if c["is_active"]:
                any_active = True
                pseudotime[ix] = c["pseudotime"]
                driver_clock[ix] = c.get("driver_clock", c["pseudotime"])
                fate_entropy[ix] = c["fate_entropy"]
                cp_c = c["cyclic_phase"]
                if (
                    len(comp_results) > 1
                    and c["n_cycles"] > 0
                    and not c["circ_oriented"]
                    and population.scores.shape[1] >= 2
                ):
                    fin_cp = np.isfinite(cp_c)
                    if int(np.count_nonzero(fin_cp)) >= 3:
                        inv_pop = np.empty(n, dtype=np.int64)
                        inv_pop[population.order] = np.arange(n, dtype=np.int64)
                        u_c = host(take(population.scores, inv_pop[ix[fin_cp]]))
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
                                shift_ang = float(np.angle(beta))
                                cp_c[fin_cp] = np.mod(-phi_f + shift_ang, 2.0 * np.pi)
                                vg = c["vel_graph"]
                                if vg is not None and vg.get("is_circular"):
                                    old_cyc = vg.get("cyc_phase")
                                    if old_cyc is not None:
                                        fin_vg = np.isfinite(old_cyc)
                                        new_cyc = old_cyc.copy()
                                        new_cyc[fin_vg] = np.mod(-old_cyc[fin_vg] + shift_ang, 2.0 * np.pi)
                                        vg["cyc_phase"] = new_cyc
                                        p_vg = vg.get("_proj")
                                        loc_vg = vg.get("_local")
                                        if p_vg is not None:
                                            g_ref = Transfer(None, vg["p"], None, None, None)
                                            sim_vg = vg.get("site_index_map")
                                            v_new_site, g_new_site = circular_flow(
                                                g_ref, new_cyc, float(vg["beta"]), p_vg,
                                                clock=vg.get("clock"), loop_weight=vg.get("loop_weight"),
                                                local=loc_vg, factored=isinstance(c["velocity"], Velocity),
                                                device=device,
                                            )
                                            moves = np.isin(ix, vg["orig_idx"])     # A component can hold static cells beside the ring.
                                            if not isinstance(v_new_site, Velocity):
                                                c["velocity"] = _among(moves, v_new_site if sim_vg is None else v_new_site[sim_vg])
                                            elif moves.all():
                                                c["velocity"] = Velocity(v_new_site.left, v_new_site.right, sim_vg)
                                            else:
                                                c["velocity"] = Velocity(_among(moves, v_new_site.left if sim_vg is None else v_new_site.left[sim_vg]), v_new_site.right)
                                            c["growth_rate"] = _among(moves, g_new_site if sim_vg is None else g_new_site[sim_vg])
                                        else:
                                            c["velocity"] = Velocity(-c["velocity"].left, c["velocity"].right, c["velocity"].rows) if isinstance(c["velocity"], Velocity) else -c["velocity"]
                            else:
                                shift_ang = float(np.angle(alpha))
                                cp_c[fin_cp] = np.mod(phi_f + shift_ang, 2.0 * np.pi)
                                vg = c["vel_graph"]
                                if vg is not None and vg.get("is_circular") and vg.get("cyc_phase") is not None:
                                    old_cyc = vg["cyc_phase"]
                                    fin_vg = np.isfinite(old_cyc)
                                    new_cyc = old_cyc.copy()
                                    new_cyc[fin_vg] = np.mod(old_cyc[fin_vg] + shift_ang, 2.0 * np.pi)
                                    vg["cyc_phase"] = new_cyc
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
                    c["vel_graph"].pop("_proj", None)
                    c["vel_graph"].pop("_local", None)
                    vel_graphs.append(c["vel_graph"])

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

        if use_factored_all:
            if len(comp_results) == 1:
                velocity = comp_results[0]["velocity"]
            else:
                total_r = sum(
                    (c["velocity"].left.shape[1] if isinstance(c["velocity"], Velocity) else d)
                    for c in comp_results
                    if c["is_active"]
                )
                v_left = np.zeros((n, total_r), dtype=np.float64)
                v_right = np.zeros((d, total_r), dtype=np.float64)
                c_off = 0
                for c in comp_results:
                    if not c["is_active"]:
                        continue
                    ix = c["orig_idx"]
                    cv = c["velocity"]
                    if isinstance(cv, Velocity):
                        r_c = cv.left.shape[1]
                        v_left[ix, c_off:c_off + r_c] = cv.left if cv.rows is None else cv.left[cv.rows]
                        v_right[:, c_off:c_off + r_c] = cv.right
                    else:
                        r_c = d
                        v_left[ix, c_off:c_off + r_c] = cv
                        v_right[:, c_off:c_off + r_c] = np.eye(d, dtype=np.float64)
                    c_off += r_c
                velocity = Velocity(v_left, v_right)

                # One component whose cells all take part in an order has been solved on the graph of all cells already.
        root_distance = None if root_list is None else comp_results[0]["root_distance"] if len(comp_results) == 1 else None
        if root_list is not None and root_distance is None:
            rings = []
            for c in comp_results:
                for phase in c["rings"]:
                    rings.append(np.full(n, np.nan))
                    rings[-1][c["orig_idx"]] = phase
            if any(c["whitened_scores"] is not None for c in comp_results):
                X_rd = np.array(host(population.inverse_rows(population.scores)), dtype=np.float64, copy=True)
                for c in comp_results:
                    if c["whitened_scores"] is not None:
                        cw = c["whitened_scores"]
                        pc = c["projection"]
                        sim_c = c["site_index_map"]
                        sc_c = np.asarray(host(pc.scores), dtype=np.float64)
                        sc_rows = sc_c if sim_c is None else np.asarray(pc.inverse_rows(sc_c), dtype=np.float64)[sim_c]
                        orig_sq = float(np.mean(np.sum(sc_rows * sc_rows, axis=1)))
                        whit_sq = float(np.mean(np.sum(cw * cw, axis=1)))
                        rms_s = float(np.sqrt(orig_sq / max(whit_sq, float(np.finfo(np.float64).tiny)))) if whit_sq > 0.0 else 1.0
                        Xw_amb = pc.center + float(pc.scale) * ((cw * rms_s) @ pc.axes.T)
                        X_rd[c["orig_idx"]] = population.transform(Xw_amb)
                root_distance = _root_distance(X_rd, project(X_rd, device=device), root_list, device, None, rings)
            else:
                root_distance = _root_distance(X, population, root_list, device, whole.near, rings)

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
            has_fate = (~is_static) & (fate_probs.sum(axis=1) > 0.0)
            if np.any(has_fate):
                b_labels[has_fate] = np.argmax(fate_probs[has_fate], axis=1).astype(np.int64)
        elif any_active:
            b_labels[~is_static] = 0

        if len(comp_results) == 1:
            self._projection = comp_results[0]["projection"].stored()
            site_rows_out = comp_results[0]["representatives"]
            sim0 = comp_results[0]["site_index_map"]
            self._site_visits = None if sim0 is None else np.bincount(sim0, minlength=len(self._projection.order))[self._projection.order]
            if vel_graphs:
                self._graph = Transfer(None, vel_graphs[0]["p"], None, None, None)
                self._clock = vel_graphs[0]["clock"]
                self._beta = vel_graphs[0]["beta"]
            else:
                self._graph = None
                self._clock = None
                self._beta = 0.0
        else:
            p_glob, sim_glob, rep_glob = locations(X, population, device=device)
            self._projection = p_glob.stored()
            site_rows_out = rep_glob
            self._site_visits = None if sim_glob is None else np.bincount(sim_glob, minlength=len(p_glob.order))[p_glob.order]
            self._graph = None
            self._clock = None
            self._beta = 0.0

        self._vel_graphs = vel_graphs
        self._calibration = None
        if len(comp_results) == 1:
            self._whitener = comp_results[0]["whitener"] if root_list is not None else None
        elif root_list is not None and any(c["whitener"] is not None for c in comp_results):
            orig_rows_glob = p_glob.order if rep_glob is None else rep_glob[p_glob.order]
            X_rd_amb = np.array(dense(X), dtype=np.float64, copy=True)
            c_centroids_glob, c_centers, c_scales, c_axes, c_rms, c_whs = [], [], [], [], [], []
            for c in comp_results:
                pc = c["projection"]
                sim_c = c["site_index_map"]
                cw = c["whitened_scores"]
                c_centers.append(np.asarray(pc.center, dtype=np.float64))
                c_scales.append(float(pc.scale))
                c_axes.append(np.asarray(pc.axes, dtype=np.float64))
                c_centroids_glob.append(np.asarray(p_glob.transform(pc.center[None, :])[0], dtype=np.float64))
                if cw is not None and c["whitener"] is not None:
                    sc_c = np.asarray(host(pc.scores), dtype=np.float64)
                    sc_rows = sc_c if sim_c is None else np.asarray(pc.inverse_rows(sc_c), dtype=np.float64)[sim_c]
                    orig_sq = float(np.mean(np.sum(sc_rows * sc_rows, axis=1)))
                    whit_sq = float(np.mean(np.sum(cw * cw, axis=1)))
                    rms_s = float(np.sqrt(orig_sq / max(whit_sq, float(np.finfo(np.float64).tiny)))) if whit_sq > 0.0 else 1.0
                    Xw_amb = pc.center + float(pc.scale) * ((cw * rms_s) @ pc.axes.T)
                    X_rd_amb[c["orig_idx"]] = Xw_amb
                    c_rms.append(rms_s)
                    c_whs.append(c["whitener"])
                else:
                    c_rms.append(1.0)
                    c_whs.append(None)
            sw_glob = np.asarray(p_glob.transform(X_rd_amb[orig_rows_glob]), dtype=np.float64)
            self._whitener = _ComponentDispatchedWhitener(
                glob_center=np.asarray(p_glob.center, dtype=np.float64),
                glob_scale=float(p_glob.scale),
                glob_axes=np.asarray(p_glob.axes, dtype=np.float64),
                comp_centroids_glob=np.asarray(c_centroids_glob, dtype=np.float64),
                comp_centers=c_centers,
                comp_scales=c_scales,
                comp_axes=c_axes,
                comp_rms_scales=c_rms,
                comp_whiteners=c_whs,
                site_whitened=sw_glob,
            )
        else:
            self._whitener = None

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
            _driver_clock_=driver_clock,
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
        """Independently extend fitted fields and compute leave-one-out local distance-ratio conformal support p_id."""
        with thread_scope(self.n_threads), one_thread_per_product():
            return self._transform_body(X_new)

    def _transform_body(self, X_new) -> dict:
        p = self._fitted()
        if is_pbx_source(X_new):
            X_new = extract_pbx_query(X_new, getattr(self, "_pbx_embed_", None))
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
        visits_cal = getattr(self, "_site_visits", None)
        n_total = len(p.scores) if visits_cal is None else int(np.sum(visits_cal))
        if n_total < 4:
            probability = np.full(n, np.nan, dtype=np.float64)
        else:
            if self._calibration is None:
                self._calibration = Calibration.fit(p.scores, visits=visits_cal, device=self.device_)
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
        if not metric.shape[1] or len(rows) <= 1:
            mean[:] = table.mean(axis=0)
        elif len(rows) < 4:
            for row, near, mass in interpolation(metric, queries):
                mean[row], closest[row], share[row] = mass @ table[near], near[int(np.argmax(mass))], float(mass.max())
        else:
            for sl, index, weight in shares(metric, queries, device=self.device_):
                size = index.shape[1]
                clear = np.isfinite(weight[:, 0])
                sums = sparse.csr_matrix(
                    (np.where(clear[:, None], weight, 0.0).ravel(), index.ravel(), np.arange(0, index.size + 1, size)),
                    shape=(len(index), len(rows)),
                )
                mean[sl] = action(sums) @ table
                best = weight.argmax(axis=1)
                closest[sl], share[sl] = index[np.arange(len(index)), best], weight[np.arange(len(index)), best]
                rest = sl.start + np.flatnonzero(~clear)
                for row, near, mass in interpolation(metric, queries[rest]):
                    row = rest[row]
                    mean[row], closest[row], share[row] = mass @ table[near], near[int(np.argmax(mass))], float(mass.max())
        whitener = getattr(self, "_whitener", None)
        if whitener is not None and self.root_distance_ is not None and len(rows) >= 4:
            unseen = np.flatnonzero(share < 1.0)
            if len(unseen):
                q_host = host(scores)
                Xw_raw = whitener.transform_queries(q_host[unseen])
                Xw_ref = whitener.site_whitened
                alpha_c = (np.clip(share[unseen], 0.0, 1.0) ** 4)[:, None]
                Xw_q = (1.0 - alpha_c) * Xw_raw + alpha_c * Xw_ref[closest[unseen]]
                Mw_ref = host(self._projection.metric(Xw_ref))
                Mw_q = host(self._projection.metric(Xw_q))
                tab_rd = table[:, :2]
                mn_rd = np.zeros((len(unseen), 2), dtype=np.float64)
                for sl_u, idx_u, wt_u in shares(Mw_ref, Mw_q, device="cpu"):
                    sz_u = idx_u.shape[1]
                    clr_u = np.isfinite(wt_u[:, 0])
                    sums_u = sparse.csr_matrix(
                        (np.where(clr_u[:, None], wt_u, 0.0).ravel(), idx_u.ravel(), np.arange(0, idx_u.size + 1, sz_u)),
                        shape=(len(idx_u), len(rows)),
                    )
                    mn_rd[sl_u] = action(sums_u) @ tab_rd
                    rst_u = sl_u.start + np.flatnonzero(~clr_u)
                    for rw_u, nr_u, ms_u in interpolation(Mw_ref, Mw_q[rst_u]):
                        mn_rd[rst_u[rw_u]] = ms_u @ tab_rd[nr_u]
                mean[unseen, :2] = mn_rd
        static = self.is_static_[rows[closest]]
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

    def transition_matrix(self) -> sparse.csr_matrix:
        """Return the (N, N) row-stochastic CSR cell-to-cell Markov transition matrix.

        Active components export their directed (clock- or cycle-tilted) Markov transitions;
        static or abstained cells carry self-loops of weight 1.0 so every row sums to 1.0
        for direct CellRank 2 ``UserKernel`` and scVelo interoperability.
        """
        self._fitted()
        n = len(self.pseudotime_)
        if n == 0:
            return sparse.csr_matrix((0, 0), dtype=np.float64)
        vel_graphs = getattr(self, "_vel_graphs", None) or []
        if self.abstained_ or not vel_graphs:
            return sparse.eye(n, format="csr", dtype=np.float64)

        covered = np.zeros(n, dtype=bool)
        rows_all: list[np.ndarray] = []
        cols_all: list[np.ndarray] = []
        data_all: list[np.ndarray] = []

        for vg in vel_graphs:
            orig_idx = np.asarray(vg["orig_idx"], dtype=np.int64)
            order = np.asarray(vg["order"], dtype=np.int64)
            site_map = vg.get("site_index_map")
            p_csr = vg["p"].tocsr()
            n_sites = int(p_csr.shape[0])
            if n_sites == 0 or len(orig_idx) == 0:
                continue
            indptr = p_csr.indptr
            indices = p_csr.indices
            data = np.asarray(p_csr.data, dtype=np.float64)
            row_lens = np.diff(indptr)
            row_ids = np.repeat(np.arange(n_sites, dtype=np.int64), row_lens)

            delta = None
            if len(data):
                clock = vg.get("clock")
                beta = float(vg.get("beta", 0.0))
                if vg.get("is_circular", False) and vg.get("cyc_phase") is not None:
                    cyc_ph = np.asarray(vg["cyc_phase"], dtype=np.float64)
                    lw = vg.get("loop_weight")
                    w_loop = np.ones(n_sites, dtype=np.float64) if lw is None else np.asarray(lw, dtype=np.float64)
                    fin = np.isfinite(cyc_ph)
                    both_fin = fin[row_ids] & fin[indices]
                    dth = np.zeros(len(data), dtype=np.float64)
                    if np.any(both_fin):
                        diff = cyc_ph[indices[both_fin]] - cyc_ph[row_ids[both_fin]]
                        dth[both_fin] = np.arctan2(np.sin(diff), np.cos(diff))
                    rms_dth = float(np.sqrt(np.mean(dth[both_fin] ** 2))) if np.any(both_fin) else 0.0
                    tilt_c = (dth / rms_dth) if rms_dth > 0.0 else np.zeros_like(dth)
                    if clock is not None and beta > 0.0:
                        u = np.asarray(clock, dtype=np.float64)
                        tilt_g = 0.5 * beta * (u[indices] - u[row_ids])
                        wl_e = w_loop[row_ids]
                        delta = wl_e * tilt_c + (1.0 - wl_e) * tilt_g
                    else:
                        delta = tilt_c
                elif clock is not None and beta > 0.0:
                    u = np.asarray(clock, dtype=np.float64)
                    delta = 0.5 * beta * (u[indices] - u[row_ids])

            if delta is not None and len(data):
                row_max = np.full(n_sites, -np.inf, dtype=np.float64)
                np.maximum.at(row_max, row_ids, delta)
                w = data * np.exp(delta - row_max[row_ids])
                rsum = np.zeros(n_sites, dtype=np.float64)
                np.add.at(rsum, row_ids, w)
                bad = ~(rsum > 0.0) | ~np.isfinite(rsum)
                if np.any(bad):
                    w = np.where(bad[row_ids], data, w)
                    rsum = np.zeros(n_sites, dtype=np.float64)
                    np.add.at(rsum, row_ids, w)
                w = w / np.maximum(rsum[row_ids], 1e-300)
            else:
                rsum = np.zeros(n_sites, dtype=np.float64)
                np.add.at(rsum, row_ids, data)
                w = data / np.maximum(rsum[row_ids], 1e-300) if len(data) else data

            if site_map is None:
                global_of_row = orig_idx[order]
                rows_all.append(global_of_row[row_ids])
                cols_all.append(global_of_row[indices])
                data_all.append(w)
            else:
                sm = np.asarray(site_map, dtype=np.int64)
                inv_order = np.empty(n_sites, dtype=np.int64)
                inv_order[order] = np.arange(n_sites, dtype=np.int64)
                # Canonical first-occurrence representative cell per unique site
                rep = np.empty(n_sites, dtype=np.int64)
                rep[sm[::-1]] = np.arange(len(orig_idx) - 1, -1, -1, dtype=np.int64)
                target_global = orig_idx[rep[order]]
                row_of_cell = inv_order[sm]
                c_lens = row_lens[row_of_cell]
                tot = int(c_lens.sum())
                if tot > 0:
                    c_starts = indptr[row_of_cell]
                    cum = np.cumsum(c_lens)
                    intra = np.arange(tot, dtype=np.int64) - np.repeat(cum - c_lens, c_lens)
                    edge_idx = np.repeat(c_starts, c_lens) + intra
                    rows_all.append(np.repeat(orig_idx, c_lens))
                    cols_all.append(target_global[indices[edge_idx]])
                    data_all.append(w[edge_idx])
            covered[orig_idx] = True

        uncov = np.flatnonzero(~covered)
        if len(uncov):
            rows_all.append(uncov)
            cols_all.append(uncov)
            data_all.append(np.ones(len(uncov), dtype=np.float64))

        if not rows_all:
            return sparse.eye(n, format="csr", dtype=np.float64)
        p_out = sparse.csr_matrix(
            (np.concatenate(data_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
            shape=(n, n),
            dtype=np.float64,
        )
        p_out.sum_duplicates()
        p_out.sort_indices()
        return p_out

    def driver_genes(
        self,
        expr,
        gene_names: Optional[list[str]] = None,
        top_n: int = 20,
    ) -> dict:
        """Identify early bifurcation-switch driver genes using streaming O(nnz) trajectory-landmark aggregation."""
        self._fitted()
        n = len(self.pseudotime_)
        e_shape = getattr(expr, "shape", None)
        if e_shape is None:
            expr = np.asarray(expr)
            e_shape = expr.shape
        if len(e_shape) != 2 or int(e_shape[0]) != n:
            raise ValueError(f"expr must be 2D with {n} rows to match fitted model, got shape {e_shape}")
        g_dim = int(e_shape[1])
        if gene_names is not None and len(gene_names) != g_dim:
            raise ValueError(
                f"gene_names length ({len(gene_names)}) does not match expr columns ({g_dim})."
            )
        k_dim = int(self.fate_probs_.shape[1])
        if k_dim < 2:
            z = np.zeros((g_dim, k_dim), dtype=np.float64)
            ones = np.ones_like(z)
            return {
                "scores": z,
                "p_values": ones,
                "q_values": ones.copy(),
                "top_genes": rank_driver_genes(z, gene_names=gene_names, top_n=top_n),
            }
        drv_pt = self._driver_clock_ if getattr(self, "_driver_clock_", None) is not None else self.pseudotime_
        with thread_scope(self.n_threads), blas_threads(cores()):
            nh, phi_lm, fate_lm = _trajectory_landmarks(drv_pt, self.fate_probs_)
            scores, pvals, qvals = score_switch_genes(
                expr, nh, phi_lm, fate_lm, return_stats=True,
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
        skip = {"_projection", "_calibration", "_graph", "_clock", "_beta", "_vel_graphs", "_whitener"}
        values = {k: v for k, v in vars(self).items() if k not in skip and not k.startswith("_")}
        if getattr(self, "_site_visits", None) is not None:
            values["_site_visits"] = np.asarray(self._site_visits, dtype=np.int64)
        if getattr(self, "_driver_clock_", None) is not None:
            values["_driver_clock_"] = np.asarray(self._driver_clock_, dtype=np.float64)
        pbx_emb = getattr(self, "_pbx_embed_", None)
        if isinstance(pbx_emb, dict):
            meta_pbx = {k: v for k, v in pbx_emb.items() if not isinstance(v, np.ndarray)}
            values["_pbx_embed_meta"] = meta_pbx
            for k, v in pbx_emb.items():
                if isinstance(v, np.ndarray):
                    values[f"_pbx_embed_{k}"] = np.asarray(v, dtype=np.float64)
        h5_emb = getattr(self, "_h5ad_embed_", None)
        if isinstance(h5_emb, dict):
            meta_h5 = {k: v for k, v in h5_emb.items() if not isinstance(v, np.ndarray)}
            values["_h5ad_embed_meta"] = meta_h5
            for k, v in h5_emb.items():
                if isinstance(v, np.ndarray):
                    dt = np.int64 if np.issubdtype(v.dtype, np.integer) else np.float64
                    values[f"_h5ad_embed_{k}"] = np.asarray(v, dtype=dt)
        fate_names = getattr(self, "_fate_names_", None)
        if isinstance(fate_names, list):
            values["_fate_names_meta"] = list(fate_names)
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
        wh_meta, wh_arrs = dump_whitener_state(getattr(self, "_whitener", None))
        if wh_meta is not None:
            meta["_whitener_meta"] = wh_meta
            arrays.update(wh_arrs)

        with open(path, "wb") as stream:
            np.savez(stream, metadata=json.dumps(meta, default=lambda z: z.item()), **arrays)

    @classmethod
    def load(cls, path) -> "Rheon":
        """Restore a frozen estimator including velocity-projection graphs; conformal cache is recomputed lazily."""
        with np.load(path, allow_pickle=False) as record:
            state = json.loads(str(record["metadata"]))
            arrs = {key: record[key] for key in record.files if key != "metadata"}
        wh_meta = state.pop("_whitener_meta", None)
        whitener_restored = load_whitener_state(wh_meta, arrs)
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
        pbx_meta = state.pop("_pbx_embed_meta", None)
        pbx_extra = {k[len("_pbx_embed_"):]: state.pop(k) for k in list(state) if k.startswith("_pbx_embed_")}
        h5_meta = state.pop("_h5ad_embed_meta", None)
        h5_extra = {k[len("_h5ad_embed_"):]: state.pop(k) for k in list(state) if k.startswith("_h5ad_embed_")}
        fate_names_meta = state.pop("_fate_names_meta", None)
        obj = cls(device=state.get("device", "auto"), random_state=state.get("random_state", 0), n_threads=state.get("n_threads", None))
        obj.__dict__.update(state)
        obj.__dict__.setdefault("circulation_identifiable_", False)
        obj.__dict__.setdefault("_site_visits", None)
        obj.__dict__.setdefault("_driver_clock_", None)
        if isinstance(pbx_meta, dict):
            pbx_emb = dict(pbx_meta)
            pbx_emb.update(pbx_extra)
            obj._pbx_embed_ = pbx_emb
        else:
            obj._pbx_embed_ = None
        if isinstance(h5_meta, dict):
            h5_emb = dict(h5_meta)
            h5_emb.update(h5_extra)
            obj._h5ad_embed_ = h5_emb
        else:
            obj._h5ad_embed_ = None
        obj._fate_names_ = list(fate_names_meta) if isinstance(fate_names_meta, list) else None
        obj._projection = Projection(**mapping)
        obj._calibration = None
        obj._whitener = whitener_restored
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
