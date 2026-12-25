"""Finite-horizon causal terminal fate absorption with exact 0-D superlevel topological barrier."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import xlogy

from .arrival import _gpu_batched_cg
from .device import action
from .geometry import EPS, squared_norm
from .graph import Transfer, scale_csr_cols_inplace, scale_csr_rows_inplace, normalized
from .kinetic import Harmonics
from .solve import positive_factor


@dataclass
class Absorption:
    probabilities: np.ndarray
    sites: np.ndarray
    terminal_mass: np.ndarray
    rate: float

    @property
    def entropy(self):
        return -xlogy(self.probabilities, self.probabilities).sum(axis=1)


def _frame_error(modes):
    """Arithmetic resolution of the *whole* retained eigenspace.

    The Ritz solver resolves columns to n*eps. Against the omitted
    spectrum the sine for each column is bounded by its residual divided
    by its separation. The Frobenius norm combines those bounds; sqrt(2)
    turns a sine bound into a bound after optimal orthogonal alignment.
    Internal gaps and rotations are irrelevant for this comparison.
    """
    n = len(modes.degree)
    unit = n * EPS / (1.0 - n * EPS)
    distance = modes.values - modes.values[-1] + modes.edge_gap
    quotient = np.divide(unit, distance, out=np.ones_like(distance),
                         where=distance > unit)
    angle = min(1.0, np.linalg.norm(quotient))
    error = unit + np.sqrt(2.0) * angle
    # Duhamel on the Ritz frame: both heat semigroups are contractions.
    # The Frobenius residual of r columns is at most sqrt(r) times unit.
    thermal = error + modes.time * np.sqrt(modes.rank) * unit
    return error, thermal


def basins(modes: Harmonics, scalar):
    """Pivot profiles on the quotient distinguishable by observables."""
    sites, labels, _ = modes.observable(scalar)
    count = len(sites)
    n = len(labels)
    group = sparse.csr_matrix((np.ones(n), labels, np.arange(n + 1)), shape=(n, count))
    degree = group.T @ modes.degree
    # Normalized disjoint group indicators have operator norm one.
    frame = (group.T @ (modes.vectors * np.sqrt(modes.degree[:, None])))
    frame /= np.sqrt(degree[:, None])
    error, thermal = _frame_error(modes)
    norm = np.sqrt(squared_norm(frame))
    residual = frame.copy()
    pivots = []
    uncertainty = np.full(count, error)
    while len(pivots) < modes.rank:
        magnitude = np.sqrt(squared_norm(residual))
        best = np.max(magnitude - uncertainty)
        if pivots and best <= 0:
            break
        # Compare overlapping intervals, not the error in an arbitrary
        # individual frequency. Quotient order supplies the tie rule.
        j = int(np.flatnonzero(magnitude + uncertainty >= best)[0])
        pivots.append(j)
        if magnitude[j] <= uncertainty[j]:
            break
        unit = residual[j] / magnitude[j]
        residual -= (residual @ unit)[:, None] * unit
        # The distance to losing a selected direction is its least
        # singular value. Projecting rows into the remaining span can
        # amplify error by the inverse of this distance.
        least = np.linalg.svd(frame[pivots], compute_uv=False)[-1]
        uncertainty = error + norm * (error / max(error, least))
    heat = frame * modes.weights
    length = np.sqrt(squared_norm(heat))
    heat /= length[:, None]
    profiles = heat @ heat[pivots].T
    # A normalized row moves at most twice its relative perturbation.
    # A dot product of unit vectors moves by at most both row motions.
    radius = 2.0 * thermal / length
    delta = radius[:, None] + radius[pivots]
    high = (profiles - delta).max(axis=1, keepdims=True)
    chosen = (profiles + delta >= high).argmax(axis=1)
    used, chosen = np.unique(chosen, return_inverse=True)
    return chosen[labels], sites[np.array(pivots)[used]]


def mobility(graph: Transfer, u: np.ndarray, time: float):
    """Inverse rms displacement in one lifetime (stationary measure)."""
    w = graph.weight
    i = np.repeat(np.arange(len(u)), np.diff(w.indptr))
    du = u[w.indices] - u[i]
    variance = float(w.data @ (du * du) / graph.degree.sum())
    return 1.0 / np.sqrt(variance * time) if variance > 0 else 0.0


def tilted(graph: Transfer, u: np.ndarray, beta: float):
    """Tilt the edge midpoint distribution by a scalar potential."""
    z = beta * u / 2
    s = np.exp(z - z.max())
    w = graph.weight
    out = sparse.csr_matrix(
        (w.data.astype(np.float64, copy=True), w.indices, w.indptr),
        shape=w.shape,
        copy=False,
    )
    if out.nnz:
        scale_csr_cols_inplace(out.data, out.indices, s)
        scale_csr_rows_inplace(out.data, out.indptr, s)
    return out


def terminal_posterior(w, states, means, time):
    """Probability of seeing no forward exit in a Poisson interval."""
    flux = (states.T @ (w @ states)).toarray()
    change = means[None, :] - means[:, None]
    tol = EPS * len(means) * np.max(np.abs(means))
    advance = np.sum(flux * (change > tol), axis=1) / flux.sum(axis=1)
    return np.exp(-time * advance)


def terminals(mass):
    """Nearest integer posterior count, retaining every tied state."""
    number = max(1, int(np.rint(mass.sum())))
    last = np.partition(mass, -number)[-number]
    return np.flatnonzero(mass >= last - EPS * len(mass))


def _cell_graph_tip_barrier(phi: np.ndarray, graph_csr: sparse.csr_matrix, tips: dict[int, int], cand: np.ndarray) -> dict[int, float]:
    """How far the potential falls from every candidate tip to the pass that leads to a higher one (superlevel persistence on the cell graph).

    An internal stage on a monotone way up to a higher terminal has the barrier zero; a branch of its own has a positive one. The highest tip falls to the
    lowest potential. Every cell climbs to its highest neighbor, which leads to one summit. Between two summits only the highest pass matters.
    """
    lowest = float(np.min(phi)) if len(phi) else 0.0
    barrier = {int(k): float(phi[tips[int(k)]]) - lowest if len(cand) > 1 else float(np.max(phi)) - lowest if len(phi) else 0.0 for k in cand}
    if len(cand) <= 1:
        return barrier
    n, start, index = len(phi), graph_csr.indptr, graph_csr.indices
    tol = EPS * n * max(float(np.max(np.abs(phi))), 1.0)
    # Among equal potentials the lower index is higher, so that no two cells are equal.
    height = np.empty(n, dtype=np.int64)
    height[np.argsort(-phi, kind="stable")] = np.arange(n)[::-1]
    summit = np.arange(n)
    rows = np.flatnonzero(np.diff(start))
    best = np.maximum.reduceat(height[index], start[rows])
    cell = np.empty(n, dtype=np.int64)
    cell[height] = np.arange(n)
    summit[rows] = np.where(best > height[rows], cell[best], rows)
    while np.any(summit[summit] != summit):
        summit = summit[summit]
    # The highest pass between any two summits.
    row = np.repeat(np.arange(n), np.diff(start))
    cross = summit[row] != summit[index]
    a, b, level = summit[row[cross]], summit[index[cross]], np.minimum(height[row[cross]], height[index[cross]])
    order = np.argsort(-level, kind="stable")
    pair = np.minimum(a, b)[order] * n + np.maximum(a, b)[order]
    first = np.sort(order[np.unique(pair, return_index=True)[1]])
    first = first[np.argsort(-level[first], kind="stable")]
    passes = [(int(level[t]), 0, int(a[t]), int(b[t])) for t in first]
    # From the top down: a tip that appears where a higher one can be reached has the barrier zero.
    events = sorted(passes + [(int(height[tips[int(k)]]), 1, int(k), int(summit[tips[int(k)]])) for k in cand], reverse=True)
    parent, leader = {}, {}

    def root(v):
        while parent.setdefault(v, v) != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v
    for at, is_tip, u, v in events:
        if is_tip:
            v = root(v)
            if v not in leader:
                leader[v] = [u]
            else:
                top = leader[v][0]
                if phi[tips[u]] < phi[tips[top]] - tol:
                    barrier[u] = 0.0
                else:
                    leader[v].append(u)
            continue
        u, v = root(u), root(v)
        if u == v:
            continue
        if u in leader and v in leader:
            if (-phi[tips[leader[u][0]]], tips[leader[u][0]]) > (-phi[tips[leader[v][0]]], tips[leader[v][0]]):
                u, v = v, u
            low, high = tips[leader[v][0]], tips[leader[u][0]]
            if phi[low] < phi[high] - tol:
                for k in leader.pop(v):
                    barrier[k] = min(barrier[k], float(phi[tips[k]] - phi[cell[at]]))
            else:
                leader[u].extend(leader.pop(v))
        elif v in leader:
            u, v = v, u
        parent[v] = u
    return barrier


def _norms(x: np.ndarray) -> np.ndarray:
    """Lengths of columns whose squares may leave the range of floating point numbers."""
    scale = np.max(np.abs(x), axis=0, initial=0.0)
    usable = np.isfinite(scale) & (scale > 0)
    return np.where(usable, scale * np.sqrt(squared_norm((x / np.where(usable, scale, 1.0)).T)), scale)


def _normalized_cg(op, rhs: np.ndarray, tol: np.ndarray, maxiter: int) -> tuple[np.ndarray, np.ndarray]:
    """Conjugate gradients for several right sides at once, keeping unit residuals and directions. Returns the solutions and which of them converged."""
    solution = np.zeros_like(rhs, dtype=np.float64)
    converged = np.zeros(rhs.shape[1], dtype=bool)
    gamma = _norms(rhs)
    converged[gamma <= tol] = True
    column = np.flatnonzero(np.isfinite(gamma) & ~converged)
    gamma, x = gamma[column], np.zeros((len(rhs), len(column)))
    r_hat = rhs[:, column] / gamma
    q_hat, rho = r_hat.copy(), np.ones(len(column))
    for _ in range(maxiter):
        if not len(column):
            break
        aq = op @ q_hat
        delta = np.einsum("ij,ij->j", q_hat, aq)
        go = np.isfinite(delta) & (delta > 0)
        step = np.divide(rho, delta, out=np.zeros_like(rho), where=go)
        x += (gamma * step) * q_hat
        aq *= step
        w = r_hat - aq
        eta = _norms(w)
        go &= np.isfinite(eta)
        gamma = gamma * np.where(go, eta, 1.0)
        ready = go & ((gamma <= tol[column]) | (eta == 0.0))
        converged[column[ready]] = True
        r_hat = w / np.where(eta > 0, eta, 1.0)
        u = rho * r_hat + eta * q_hat
        nu = _norms(u)
        go &= ~ready & np.isfinite(nu) & (nu > 0)
        q_hat = u / np.where(nu > 0, nu, 1.0)
        rho = rho / np.where(nu > 0, nu, 1.0)
        if not go.all():
            solution[:, column[~go]] = x[:, ~go]
            column, gamma, rho = column[go], gamma[go], rho[go]
            x, r_hat, q_hat = x[:, go], r_hat[:, go], q_hat[:, go]
    solution[:, column] = x
    return solution, converged


def committors(weight, accept, time, *, device: str = "cpu"):
    """Absorb at rate 1/time in the accepting regions and nowhere else."""
    n, targets = accept.shape
    if targets == 1:
        return np.ones((n, 1))
    h, d = normalized(weight)
    root = np.sqrt(d)
    rates = accept.toarray() / time
    total_rate = rates.sum(axis=1)
    op = (sparse.diags(1.0 + total_rate) - h).tocsr()
    rhs = rates * root[:, None]
    w_csr = weight.tocsr()
    q_mat = sparse.csr_matrix(
        (w_csr.data.astype(np.float64, copy=True), w_csr.indices, w_csr.indptr),
        shape=w_csr.shape,
        copy=False,
    )
    if q_mat.nnz:
        scale_csr_rows_inplace(q_mat.data, q_mat.indptr, 1.0 / d)
    max_deg = int(np.max(np.diff(q_mat.indptr))) if n else 0
    gamma_row = (max_deg + 2) * EPS
    diag_phys = 1.0 + total_rate
    root_min = float(root.min())
    maxiter = max(n, 1) * max(max_deg, 2)

    lu = positive_factor(op)
    if lu is not None:
        answer = lu.solve(rhs)
    else:
        answer, ok = _gpu_batched_cg(op, rhs, tol=EPS) if device == "cuda" and n > 4096 else (np.zeros_like(rhs), np.zeros(targets, dtype=bool))
        op = action(op, "cpu")
        rest = np.flatnonzero(~ok)
        if len(rest):
            answer[:, rest], ok = _normalized_cg(op, rhs[:, rest], EPS * root_min * np.maximum(_norms(rates[:, rest]), 1.0), maxiter)
            if not ok.all():
                raise ArithmeticError("Absorption equation did not converge")
    answer /= root[:, None]

    # Physical-unit backward residual refinement (acts only when residual exceeds
    # floating-point roundoff for the longest row, repeating only while strictly decreasing).
    def state(field, j):
        """Residual, its largest entry, and the largest that rounding explains."""
        residual = rates[:, j] - diag_phys * field + q_mat @ field
        scale = float(np.max(diag_phys * np.abs(field) + (q_mat @ np.abs(field)) + np.abs(rates[:, j])))
        return residual, float(np.max(np.abs(residual))), gamma_row * max(scale, 1.0)

    for j in range(targets):
        residual, err, thresh = state(answer[:, j], j)
        while err > thresh:
            target = residual * root
            if lu is not None:
                change = lu.solve(target)
            else:
                change, ok = _normalized_cg(op, target[:, None], EPS * root_min * np.maximum(_norms(residual[:, None]), EPS), maxiter)
                if not ok[0]:
                    break
                change = change[:, 0]
            better = answer[:, j] + change / root
            residual, new, bound = state(better, j)
            if not np.isfinite(new) or new >= err:
                break
            answer[:, j], err, thresh = better, new, bound

    tol = np.sqrt(EPS)
    if (not np.isfinite(answer).all() or answer.min() < -tol
            or np.max(abs(answer.sum(axis=1) - 1.0)) > tol):
        raise ArithmeticError("Absorption solution failed mass conservation")
    np.maximum(answer, 0.0, out=answer)
    answer /= answer.sum(axis=1, keepdims=True)
    return answer


def fates(
    graph: Transfer,
    modes: Harmonics,
    potential: np.ndarray,
    *,
    oriented: bool,
    root_indices: list[int] | np.ndarray | None = None,
    device: str = "cpu",
) -> Absorption:
    """Causal forward finite-horizon absorption into topologically separated terminal basins.

    Internal stage clusters lying on a monotone uphill ramp into a downstream terminal
    have zero 0-D superlevel persistence barrier on the cell graph and are collapsed
    automatically before solving the forward absorption equations (zero magic constants).
    """
    n = len(potential)
    scalar = potential if oriented else abs(potential - 0.5)
    labels, leaders = basins(modes, scalar)
    count = len(leaders)
    one = sparse.csr_matrix((np.ones(n), labels, np.arange(n + 1)), shape=(n, count))
    means = np.asarray(one.T @ (graph.degree * potential)).ravel() / np.asarray(one.T @ graph.degree).ravel()
    beta = mobility(graph, potential, modes.time)
    w_coo = graph.weight.tocoo()
    prob = np.zeros((n, count))
    mass = np.zeros(count)
    used = np.zeros(count, bool)
    signs = (1.0,) if oriented else (-1.0, 1.0)
    root_basins: set[int] = set()
    if oriented and root_indices is not None:
        root_basins = {int(labels[int(r)]) for r in np.atleast_1d(root_indices)}
    for sign in signs:
        weight = tilted(graph, potential, sign * beta)
        s_means = sign * means
        s_phi = sign * potential
        posterior = terminal_posterior(weight, one, s_means, modes.time)
        flux_u = (one.T @ (graph.weight @ one)).toarray()
        np.fill_diagonal(flux_u, 0.0)
        flux_tot = flux_u.sum(axis=1)
        tol_m = EPS * count * max(float(np.max(np.abs(s_means))), 1.0)
        up_flux = np.sum(flux_u * ((s_means[None, :] - s_means[:, None]) > tol_m), axis=1)
        up_frac = np.divide(up_flux, flux_tot, out=np.zeros(count), where=flux_tot > 0.0)
        cand = np.flatnonzero((posterior > 0.5) & (up_frac < 0.5))
        if not len(cand):
            cand = np.array([int(np.argmax(posterior))], dtype=int)
        if len(cand) >= 2:
            has_higher = np.zeros(n, dtype=bool)
            if w_coo.nnz:
                np.logical_or.at(
                    has_higher,
                    w_coo.row,
                    s_means[labels[w_coo.col]] > s_means[labels[w_coo.row]] + tol_m,
                )
            tips = {}
            for k in cand:
                ki = int(k)
                in_k = np.flatnonzero(labels == ki)
                if len(in_k):
                    interior = in_k[~has_higher[in_k]]
                    pool = interior if len(interior) else in_k
                    tips[ki] = int(pool[int(np.argmax(s_phi[pool]))])
                else:
                    tips[ki] = int(leaders[ki])
            bar = _cell_graph_tip_barrier(s_phi, graph.weight, tips, cand)
            tol = EPS * n * max(float(np.max(np.abs(s_phi))), 1.0)
            selected = np.array([int(k) for k in cand if bar[int(k)] > tol], dtype=int)
            if len(selected) == 0:
                selected = np.array([int(cand[int(np.argmax(s_means[cand]))])], dtype=int)
        else:
            selected = cand
        if root_basins and len(selected) >= 2:
            sel_nr = np.array([k for k in selected if int(k) not in root_basins], dtype=int)
            if len(sel_nr) >= 1:
                selected = sel_nr
        prob[:, selected] += committors(weight, one[:, selected], modes.time, device=device)
        mass += posterior
        used[selected] = True
    return Absorption(prob[:, used] / len(signs), leaders[used], mass[used] / len(signs), beta)
