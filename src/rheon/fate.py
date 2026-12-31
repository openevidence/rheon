"""Cell fates: the ends of the order, and the chance of every cell to arrive at each of them."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
from scipy.special import xlogy

from .arrival import Arrival
from .device import cuda_array
from .geometry import EPS, midrank
from .graph import Transfer, connected, edge_blocks, neighborhood, scale_csr_cols_inplace, scale_csr_rows_inplace, tract_size
from .tables import argsort, levels
from ._ending import Ending
from ._resident import Resident, Sides, Tilted


@dataclass
class Absorption:
    probabilities: np.ndarray
    sites: np.ndarray
    excess: np.ndarray

    @property
    def entropy(self):
        if self.probabilities.shape[1] == 0:
            return np.full(len(self.probabilities), np.nan, dtype=np.float64)
        return -xlogy(self.probabilities, self.probabilities).sum(axis=1)


@dataclass
class End:
    """An arm of the order that goes on to no later cell: its cells, the one whose neighborhood is latest, and its excess mass."""

    cells: np.ndarray
    tip: int
    excess: float


def mobility(graph: Transfer, u: np.ndarray, time: float):
    """Inverse rms displacement in one lifetime (stationary measure)."""
    result = graph.square(u) if isinstance(graph, Resident) else _quadratic(graph.weight, u)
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
    if isinstance(graph, Resident):
        return graph.tilted(u, beta)
    z = beta * u / 2
    s = np.exp(z - z.max())
    w = graph.weight
    out = sparse.csr_matrix((w.data.astype(np.float64, copy=True), w.indices, w.indptr), shape=w.shape, copy=False)
    if out.nnz:
        scale_csr_cols_inplace(out.data, out.indices, s)
        scale_csr_rows_inplace(out.data, out.indptr, s)
    return out


def committors(weight, accept, time, order=None):
    """Absorb at rate 1/time in the accepting regions and nowhere else."""
    if accept.shape[1] == 1:
        return np.ones(accept.shape)
    if isinstance(weight, Tilted):
        answer = weight.committors(accept, time)
        if answer is not None:
            return _conserved(answer)
        weight = weight.host()
    return _conserved(Ending(weight, accept.toarray() / time, order).solve())


def _conserved(answer):
    """The chances of all ends add up to one, and none is negative."""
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
    edge = sparse.triu(weight.host() if isinstance(weight, Sides) else weight, 1, format="coo")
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
    stop = [*first[1:].tolist(), len(edges)]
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


def ends(walk: Arrival, order: np.ndarray, chart: np.ndarray, start, weight, x=None) -> list[End]:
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
    depth = walk.mean_depth(tips)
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
        if near.any() and not away_arms and x is not None:
            from .tables import host as _host
            x_h = _host(x)
            origin = np.asarray(x_h[start], dtype=np.float64).mean(axis=0)
            k_loc = 2 * tract_size(len(order))
            far_cells = np.concatenate([found[int(j)].cells for j in far])
            f_sub = far_cells[np.argsort(order[far_cells], kind="mergesort")[:min(len(far_cells), k_loc)]]
            u_far = np.asarray(x_h[f_sub], dtype=np.float64).mean(axis=0) - origin
            n_far = float(np.linalg.norm(u_far))
            if n_far > 0.0:
                u_far = u_far / n_far
                min_arm = tract_size(len(order))
                for idx in np.flatnonzero(near):
                    nc = found[int(idx)].cells
                    if len(nc) < min_arm:
                        continue
                    n_sub = nc[np.argsort(order[nc], kind="mergesort")[:min(len(nc), k_loc)]]
                    u_near = np.asarray(x_h[n_sub], dtype=np.float64).mean(axis=0) - origin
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


def endpoint_sets(walk, clock, weight, root, rank, oriented, x=None, loop_weight=None):
    """End the arrival solves before creating any absorption systems: for one or two orders the way of every cell, the ends and the last tract of each. `weight`
    tells which cells lie side by side."""
    starts = [root] if root is not None else [[int(np.argmin(clock))], [int(np.argmax(clock))]][:1 if oriented else 2]
    batch = []
    lw = None if loop_weight is None else np.asarray(loop_weight, dtype=np.float64)
    k_tr = tract_size(walk.n)
    for start in starts:
        if rank is None or root is None:
            rank = walk.ranks(start)
        chart = walk.local.average(rank / (walk.n + 1))
        order = midrank(chart, device=walk.device)
        found = ends(walk, order, chart, start, weight, x=x)
        if not found:
            continue
        tracts = [end.cells[argsort(-order[end.cells], device=walk.device)[:k_tr]] for end in found]
        if lw is None:
            keep = [True] * len(found)
        else:
            keep = [bool(len(tr) > 0 and float(np.mean(lw[tr])) < 0.5) for tr in tracts]
        batch.append((chart, found, tracts, keep))
    return batch

def levelled(chart, weight, ends, device):
    """The chart without tops that are no ends: from every cell a way leads to an end on which it never falls.

    Such a top is an unevenness of the front, but walkers that climb the chart would stay there for ever. So it is cut down to the pass over which the best way
    leads on to an end: the one whose lowest place is the highest. All best ways run along the spanning tree of the passes.
    """
    n = len(chart)
    height = levels(chart, device)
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
    """Combine the same one or two orders, preserving their original order.

    When cyclic loop tracts are present (`keep` flags in `batch`), all geometric ends participate as
    absorbing boundaries in the Markov committor solve so walkers drifting back onto a loop do not
    distort off-loop branch probabilities; loop columns are then dropped and remaining non-loop
    terminal probabilities are conditionally renormalized.
    """
    n_nodes = len(graph.degree)
    empty = Absorption(
        np.empty((n_nodes, 0), dtype=np.float64),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
    )
    if not batch:
        return empty
    columns, sites, excess, tracts, kept = [], [], [], [], []
    for item in batch:
        if len(item) == 4:
            chart, found, last, keep_flags = item
        else:
            chart, found, last = item
            keep_flags = [True] * len(found)
        if len(found) == 1:
            share = np.full((len(chart), 1), 1.0 / len(batch), dtype=np.float64)
        else:
            accept = np.zeros((len(chart), len(found)))
            for j, tract in enumerate(last):
                accept[tract, j] = 1
            level = levelled(chart, graph.structure() if isinstance(graph, Resident) else graph.weight, np.flatnonzero(accept.any(axis=1)), device)
            share = committors(tilted(graph, level, mobility(graph, chart, graph.life)), sparse.csr_matrix(accept), graph.life, lambda: graph.far.order) / len(batch)
        for end, tract, column, k_flag in zip(found, last, share.T, keep_flags):
            same = next((j for j, known in enumerate(tracts) if np.isin(tract, known).any()), None)
            if same is None:
                columns.append(column)
                sites.append(end.tip)
                excess.append(end.excess)
                tracts.append(tract)
                kept.append(bool(k_flag))
            else:
                columns[same] = columns[same] + column
                excess[same] = max(excess[same], end.excess)
                kept[same] = bool(kept[same] and k_flag)
    if all(kept):
        return Absorption(np.stack(columns, axis=1), np.array(sites, dtype=np.int64), np.array(excess))
    keep_idx = [j for j, ok in enumerate(kept) if ok]
    if not keep_idx:
        return empty
    probs = np.stack([columns[j] for j in keep_idx], axis=1)
    row_sums = probs.sum(axis=1)
    pos = row_sums > 0.0
    if np.any(pos):
        probs[pos] /= row_sums[pos, None]
    if np.any(~pos):
        probs[~pos] = 1.0 / len(keep_idx)
    return Absorption(
        probs,
        np.array([sites[j] for j in keep_idx], dtype=np.int64),
        np.array([excess[j] for j in keep_idx], dtype=np.float64),
    )
