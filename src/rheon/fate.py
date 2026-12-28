"""Cell fates: the ends of the order, and the chance of every cell to arrive at each of them."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
from scipy.special import xlogy

from .arrival import Arrival, _gpu_batched_cg
from .device import DeviceCSR, action, cuda_array
from .geometry import EPS, midrank, squared_norm
from .graph import Transfer, connected, edge_blocks, neighborhood, normalized, scale_csr_cols_inplace, scale_csr_rows_inplace, tract_size
from .solve import positive_factor
from ._transit import Resident


@dataclass
class Absorption:
    probabilities: np.ndarray
    sites: np.ndarray
    excess: np.ndarray

    @property
    def entropy(self):
        return -xlogy(self.probabilities, self.probabilities).sum(axis=1)


@dataclass
class End:
    """An arm of the order that goes on to no later cell: its cells, the one whose neighborhood is latest, and its excess mass."""

    cells: np.ndarray
    tip: int
    excess: float


def mobility(graph: Transfer, u: np.ndarray, time: float):
    """Inverse rms displacement in one lifetime (stationary measure)."""
    result = graph.square(u) if isinstance(graph, Resident) else None
    if result is None:
        result = _quadratic(graph.weight, u)
    variance = float(result / graph.degree.sum())
    return 1.0 / np.sqrt(variance * time) if variance > 0 else 0.0


def _quadratic(w, u):
    # Build the same contiguous vector for the one original dot product;
    # no edge-length vector of row indices or displacements is retained.
    square = np.empty(w.nnz, dtype=u.dtype)
    for rows, edges in edge_blocks(w, 3):
        counts = np.diff(w.indptr[rows.start:rows.stop+1])
        du = u[w.indices[edges]] - np.repeat(u[rows], counts)
        np.multiply(du, du, out=square[edges])
    return w.data @ square


def tilted(graph: Transfer, u: np.ndarray, beta: float):
    """Tilt the edge midpoint distribution by a scalar potential."""
    z = beta * u / 2
    s = np.exp(z - z.max())
    w = graph.weight
    # A resident reader already receives a private copy.
    out = w if isinstance(graph, Resident) else sparse.csr_matrix(
        (w.data.astype(np.float64, copy=True), w.indices, w.indptr),
        shape=w.shape,
        copy=False,
    )
    if out.nnz:
        scale_csr_cols_inplace(out.data, out.indices, s)
        scale_csr_rows_inplace(out.data, out.indptr, s)
    return out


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
    from ._positive import refine, shifted, walk_product

    rates = accept.toarray() / time
    diag_phys = 1.0 + rates.sum(axis=1)
    w_csr = weight.tocsr()
    d = np.asarray(weight.sum(axis=1)).ravel()
    if np.any(d <= 0):
        raise ValueError("Zero degree in transfer operator")
    root = np.sqrt(d)
    rhs = rates * root[:, None]
    max_deg = int(np.max(np.diff(w_csr.indptr))) if n else 0
    gamma_row = (max_deg + 2) * EPS
    root_min = float(root.min())
    maxiter = max(n, 1) * max(max_deg, 2)

    op = shifted(w_csr, d, diag_phys, 1., device) if device == "cuda" and n > 4096 else None
    if op is None:
        h, _ = normalized(weight)
        op = (sparse.diags(diag_phys) - h).tocsr()
        del h
        lu = positive_factor(op)
    else:
        lu = None
    fallback = None

    def host_product():
        nonlocal fallback
        if fallback is None:
            fallback = action(op, "cpu")
        return fallback

    if lu is not None:
        answer = lu.solve(rhs)
    else:
        answer, ok = _gpu_batched_cg(op, rhs, tol=EPS) if device == "cuda" and n > 4096 else (np.zeros_like(rhs), np.zeros(targets, dtype=bool))
        rest = np.flatnonzero(~ok)
        if len(rest):
            answer[:, rest], ok = _normalized_cg(host_product(), rhs[:, rest], EPS * root_min * np.maximum(_norms(rates[:, rest]), 1.0), maxiter)
            if not ok.all():
                raise ArithmeticError("Absorption equation did not converge")
    answer /= root[:, None]

    # Physical-unit backward residual refinement (acts only when residual exceeds
    # floating-point roundoff for the longest row, repeating only while strictly decreasing).
    physical = walk_product(op.cp, w_csr, d) if isinstance(op, DeviceCSR) else None

    def drifts(field, positive):
        if physical is not None:
            products = physical(field)
            if products is not None:
                return products
        drift, absolute = np.empty(n), np.empty(n)
        # Form only the current rows of the physical Markov matrix. Its
        # sparse products keep the same row and accumulation order.
        ptr = w_csr.indptr
        for rows, edges in edge_blocks(w_csr, 2):
            index = ptr[rows.start:rows.stop+1] - ptr[rows.start]
            vals = w_csr.data[edges].astype(np.float64, copy=True)
            part = sparse.csr_matrix((vals, w_csr.indices[edges], index),
                                     shape=(rows.stop-rows.start, n), copy=False)
            scale_csr_rows_inplace(part.data, part.indptr, 1.0 / d[rows])
            drift[rows], absolute[rows] = part @ field, part @ positive
        return drift, absolute

    def state(field, j):
        """Residual, its largest entry, and the largest that rounding explains."""
        positive = np.abs(field)
        drift, absolute = drifts(field, positive)
        residual = rates[:, j] - diag_phys * field + drift
        scale = float(np.max(diag_phys * positive + absolute + np.abs(rates[:, j])))
        return residual, float(np.max(np.abs(residual))), gamma_row * max(scale, 1.0)

    for j in range(targets):
        residual, err, thresh = state(answer[:, j], j)
        while err > thresh:
            target = residual * root
            if lu is not None:
                change = lu.solve(target)
            else:
                limit = EPS * root_min * np.maximum(_norms(residual[:, None]), EPS)
                change = refine(op, target, limit[0], maxiter) if isinstance(op, DeviceCSR) else None
                if change is None:
                    change, ok = _normalized_cg(host_product(), target[:, None], limit, maxiter)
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


def _arm_tree(depth, weight, device):
    """The stable forest of passes, ordered as on a row-major edge list."""
    cp = cuda_array(device)
    if cp is not None:
        from ._mesh import terminal_forest

        result = terminal_forest(cp, depth, weight)
        if result is not None:
            return result
    edge = sparse.triu(weight, 1, format="coo")
    passes = sparse.csr_matrix((np.maximum(depth[edge.row], depth[edge.col]) + 1.0, (edge.row, edge.col)), shape=weight.shape)
    del edge, depth
    tree = minimum_spanning_tree(passes, overwrite=True).tocoo()
    order = np.argsort(tree.data, kind="stable")
    return tree.data[order], tree.row[order], tree.col[order]


def fronts(tracts, x: np.ndarray, device):
    """Which cells of an order lie side by side: neighbors among tracts, each at the mean of the means of its cells' tracts.

    Single cells of two arms mix where the arms are closer than the noise of one cell. The means of whole tracts do not, and where cells fill the space
    between two tracts without a gap the means do so as well.
    """
    y = tracts.average(tracts.average(x))
    cp = cuda_array(device)
    if cp is not None:
        from ._motion import sides

        found = sides(cp, y)
        if found is not None:
            return found
    local = neighborhood(y, device=device)
    return connected(y, local.directed.minimum(local.directed.T), local)[0]


def arms(rank: np.ndarray, weight, *, device="cpu") -> list[tuple[np.ndarray, float]]:
    """Cells and excess mass of every arm of an order, if it has at least two.

    Cells are added from the latest to the earliest. A group of later cells is an arm if it holds at least half a tract when it meets another one that does.
    The order is an average over tracts: a top that is there by chance is the top of one tract, and shares it with the cells beyond the pass. Who holds the
    larger half before that has the tract to itself. A smaller group is an unevenness of the front that it joins. The excess mass of an arm is the sum of
    (rank - r) / n over its cells, for the rank r of the pass.
    """
    n = len(rank)
    least = tract_size(n)
    # Twice a midrank is a whole number, so every sum and comparison is exact.
    height = np.rint(2 * rank).astype(np.int64)
    high = int(height.max())
    depth = high - height
    edges, row, col = _arm_tree(depth, weight, device)
    if device == 'cuda':
        from ._arms import recover

        result = recover(height, edges, row, col, least, device)
        if result is not None:
            return result
    level, first = np.unique(edges, return_index=True)
    stop = np.append(first[1:], len(edges)).tolist()
    row, col = row.tolist(), col.tolist()
    del depth, edges
    parent, size, total = list(range(n)), [1] * n, height.tolist()
    # A group is a chain of cells beginning at its representative. A join
    # only appends to that chain: every earlier group is still an interval
    # starting at its old representative and of its original length.
    last, following = parent.copy(), parent.copy()
    beside = parent.copy()
    found = {}

    def group(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for at, begin, end in zip(level.tolist(), first.tolist(), stop):
        # All passes at this height open at once. First link only the
        # representatives. Compare the groups as they were before the join.
        joined = {}
        for t in range(begin, end):
            a, b = group(row[t]), group(col[t])
            if size[a] < size[b]:
                a, b = b, a
            beside[joined.pop(a, a)] = b
            joined[a] = joined.pop(b, b)
            parent[b] = a
        low = high + 1 - int(at)
        for a, tail in joined.items():
            large, count, mass = [], 0, 0
            v = a
            while True:
                if 2 * size[v] >= least:
                    known = found.pop(v, None)
                    large.append(known or (v, size[v], at, total[v] - size[v] * low))
                count += size[v]
                mass += total[v]
                if v == tail:
                    break
                following[last[v]] = beside[v]
                v = beside[v]
            size[a], total[a], last[a] = count, mass, last[tail]
            if len(large) > 1:
                found[a] = large
            elif large and isinstance(large[0], list):
                found[a] = large[0]

    # Flatten the tree once. The stable height order also preserves the
    # order of arms discovered at the same pass.
    arms_left, intervals = list(reversed(found.values())), []
    while arms_left:
        item = arms_left.pop()
        if isinstance(item, list):
            arms_left.extend(reversed(item))
        else:
            intervals.append(item)
    out = []
    for v, length, _, excess in sorted(intervals, key=lambda arm: arm[2]):
        cells = np.empty(length, dtype=np.int64)
        for i in range(length):
            cells[i] = v
            v = following[v]
        cells.sort()
        out.append((cells, excess / (2 * n)))
    return out


def ends(walk: Arrival, order: np.ndarray, chart: np.ndarray, start, weight, x: np.ndarray | None = None) -> list[End]:
    """Where the order that begins at `start` ends.

    The start is an early cell, but not always the first: then the order runs through it, and one arm is the beginning. Such an arm is less than half as far
    from the start as the last end, and a way leads there from the start that goes away from the last end all along. The way to an early fate does not: it
    comes closer to the last end up to the cells where the two part.
    """
    found = [End(cells, int(cells[np.argmax(chart[cells])]), excess) for cells, excess in arms(order, weight, device=walk.device)]
    if not found:
        n = len(order)
        return [End(np.arange(n), int(np.argmax(chart)), float((order - order.min()).sum() / n))]
    tips = np.array([end.tip for end in found])
    depth = walk.local.average(walk.depth(tips))
    depth -= depth.min(axis=0)
    back = depth[start].min(axis=0)
    b_max = float(back.max())
    far = np.flatnonzero(back >= b_max - len(order) * EPS * max(b_max, 1.0))
    away = depth[:, far].mean(axis=1)
    near = 2 * back < b_max
    if near.any():
        away_arms = arms(midrank(away, device=walk.device), weight, device=walk.device)
        for cells, _ in away_arms:
            if not np.isin(start, cells).any():
                near &= ~np.isin(tips, cells)
        near &= away[tips] > away[start].min()
        # When fewer than 2 arms leave away from the farthest tip (e.g. an asymmetric V-fork
        # rooted at the vertex with no upstream stem), drop a shorter arm only when it continues
        # strictly opposite (antiparallel) to the farthest arm through `start`.
        if near.any() and not away_arms and x is not None:
            origin = np.asarray(x[start], dtype=np.float64).mean(axis=0)
            k_loc = 2 * tract_size(len(order))
            far_cells = np.concatenate([found[int(j)].cells for j in far])
            f_sub = far_cells[np.argsort(order[far_cells], kind="mergesort")[:min(len(far_cells), k_loc)]]
            u_far = np.asarray(x[f_sub], dtype=np.float64).mean(axis=0) - origin
            n_far = float(np.linalg.norm(u_far))
            if n_far > 0.0:
                u_far = u_far / n_far
                min_arm = tract_size(len(order))
                for idx in np.flatnonzero(near):
                    nc = found[int(idx)].cells
                    if len(nc) < min_arm:
                        continue
                    n_sub = nc[np.argsort(order[nc], kind="mergesort")[:min(len(nc), k_loc)]]
                    u_near = np.asarray(x[n_sub], dtype=np.float64).mean(axis=0) - origin
                    n_near = float(np.linalg.norm(u_near))
                    if n_near > 0.0 and float(np.dot(u_near / n_near, u_far)) >= 0.0:
                        near[idx] = False
    return [end for end, drop in zip(found, near) if not drop]


def fates(walk: Arrival, clock: np.ndarray, x: np.ndarray, *, root: list[int] | None = None, rank: np.ndarray | None = None, oriented: bool = True, device: str = "cpu") -> Absorption:
    """The ends of the order of cells at `x`, and the chance of every cell to arrive at each of them, in the last tract of the arm.

    The order begins at the root (`rank` holds the ranks of arrival from there), otherwise at the earliest cell of the clock. If the direction of the clock
    is not known, it may as well begin at the latest one: both orders count half, and an end whose latest tract is found in both is one end.
    """
    return absorb(walk.graph, endpoint_sets(walk, clock, fronts(walk.local, x, walk.device), root, rank, oriented, x=x), device)


def endpoint_sets(walk, clock, weight, root, rank, oriented, x=None):
    """End the arrival solves before creating any absorption systems: for one or two orders the way of every cell, the ends and the last tract of each. `weight`
    tells which cells lie side by side."""
    starts = [root] if root is not None else [[int(np.argmin(clock))], [int(np.argmax(clock))]][:1 if oriented else 2]
    batch = []
    for start in starts:
        if rank is None or root is None:
            rank = walk.ranks(start)
        chart = walk.local.average(rank / (walk.n + 1))
        order = midrank(chart, device=walk.device)
        found = ends(walk, order, chart, start, weight, x=x)
        batch.append((chart, found, [end.cells[np.argsort(-order[end.cells], kind="stable")[:tract_size(walk.n)]] for end in found]))
    return batch

def levelled(chart, weight, ends, device):
    """The chart without tops that are no ends: from every cell a way leads to an end on which it never falls.

    Such a top is an unevenness of the front, but walkers that climb the chart would stay there for ever. So it is cut down to the pass over which the best way
    leads on to an end: the one whose lowest place is the highest. All best ways run along the spanning tree of the passes.
    """
    n = len(chart)
    height = np.unique(chart, return_inverse=True)[1].astype(np.int64)
    passes, row, col = _arm_tree(int(height.max()) - height, weight, device)
    # The ends are one place: they hang on one more node, from which the tree is followed.
    tree = sparse.csr_matrix((np.r_[passes, np.full(len(ends), 0.5)], (np.r_[row, ends], np.r_[col, np.full(len(ends), n)])), shape=(n + 1, n + 1))
    before = breadth_first_order(minimum_spanning_tree(tree), n, directed=False)[1]
    before[n] = n
    # The lowest place on the way so far, which is twice as long after every step.
    level = np.r_[chart, np.inf]
    while np.any(before != n):
        level, before = np.minimum(level, level[before]), before[before]
    return level[:n]


def absorb(graph, batch, device):
    """Combine the same one or two orders, preserving their original order."""
    columns, sites, excess, tracts = [], [], [], []
    for chart, found, last in batch:
        if len(found) == 1:
            share = np.full((len(chart), 1), 1.0 / len(batch), dtype=np.float64)
        else:
            accept = np.zeros((len(chart), len(found)))
            for j, tract in enumerate(last):
                accept[tract, j] = 1
            level = levelled(chart, graph.structure() if isinstance(graph, Resident) else graph.weight, np.flatnonzero(accept.any(axis=1)), device)
            share = committors(tilted(graph, level, mobility(graph, chart, graph.life)), sparse.csr_matrix(accept), graph.life, device=device) / len(batch)
        for end, tract, column in zip(found, last, share.T):
            same = next((j for j, known in enumerate(tracts) if np.isin(tract, known).any()), None)
            if same is None:
                columns.append(column)
                sites.append(end.tip)
                excess.append(end.excess)
                tracts.append(tract)
            else:
                columns[same] = columns[same] + column
                excess[same] = max(excess[same], end.excess)
    return Absorption(np.stack(columns, axis=1), np.array(sites, dtype=np.int64), np.array(excess))
