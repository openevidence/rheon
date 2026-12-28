"""Finite-mass local transfer, including exact ties and component interfaces."""
from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial.distance import cdist

from ._search import search
from .device import cuda_array, share
from .geometry import EPS, blocks, squared_norm
from .spectral import LARGE
from .tables import host


CACHE_BYTES = 1 << 20       # of temporary arrays that one core works on
TILE = 4096                 # cells that are multiplied with others at a time


def tract_size(n: int) -> int:
    """Balance the number of tracts n/k with the sample mass k per tract."""
    return min(n - 1, int(np.ceil(np.sqrt(n))))


def mesh(n: int) -> int:
    """Neighbors of every cell in the graphs that walkers move on. About log2 n of them keep all cells in one piece; with four times as many, walks do not
    depend on the number any more. Never more than a tract."""
    return min(tract_size(n), 4 * int(np.ceil(np.log2(n))))


def lifetime(n: int) -> float:
    """A diffusing particle survives a tract of k steps with probability 1/k."""
    k = tract_size(n)
    if k <= 1:
        raise ValueError("At least three observations are required")
    return float(k / np.log(k))


def _pieces(n, width):
    """Rows of a table in pieces that fit into the cache of a core."""
    step = max(1, CACHE_BYTES // (8 * width))
    return [slice(a, min(n, a + step)) for a in range(0, n, step)]


def nearest(x, k, query=None, *, device="cpu", radius_at=None):
    """Exact indices and squared distances of the `k` nearest points in `x`, excluding the point itself when `query` is omitted.

    With `radius_at=r`, also return the squared distance to the `r`-th nearest point without storing all `r` neighbors.
    """
    leave_out = query is None
    query = x if leave_out else query
    k = operator.index(k)
    available = len(x) - int(leave_out)
    if not 0 < k <= available:
        raise ValueError("Invalid neighborhood size")
    rank = k if radius_at is None else operator.index(radius_at)
    if not 0 < rank <= available:
        raise ValueError("Invalid radius rank")
    if device == "cuda":
        from ._contacts import accelerated

        result = accelerated(x, query, k, rank, leave_out)
        if result is not None:
            return result[:2] if radius_at is None else result
        x, query = host(x), host(query)
    index, square, far = search(x, k, None if leave_out else query, rank)
    return (index, square) if radius_at is None else (index, square, far)


def _kernel(d2, a, b):
    # Independent Gaussian localizations add their variances. The common
    # scale limit is exp(-distance² / radius²). The exponent of a directed
    # neighbor is never below -2, including an isolated point near an atom.
    scale = (a*a + b*b) / 2
    cost = np.divide(d2, scale, out=np.full_like(d2, np.inf), where=scale > 0)
    cost[d2 == 0] = 0.0
    return np.exp(-cost)


@dataclass
class Neighborhood:
    index: np.ndarray
    squared: np.ndarray
    radius: np.ndarray
    directed: sparse.csr_matrix
    tied: np.ndarray
    tie_mass: sparse.csr_matrix | None
    stride: float = 1.0

    def average(self, field):
        """Average over a tract: over the neighbors, as many times as steps between them lead to its edge."""
        whole = int(self.stride)
        for _ in range(whole):
            field = self._mean(field)
        part = self.stride - whole
        return (1 - part) * field + part * self._mean(field) if part else field

    def _mean(self, field):
        """Integrate over the neighbors including every tied one."""
        n, k = self.index.shape
        field, pieces = np.asarray(host(field), dtype=float), _pieces(n, 2 * k)
        out, one, ends = np.empty(field.shape), np.ones(k * pieces[0].stop), np.arange(0, k * pieces[0].stop + 1, k)

        def part(sl):
            own = self.index[sl]
            out[sl] = sparse.csr_matrix((one[:own.size], own.ravel(), ends[:len(own) + 1]), shape=(len(own), n)) @ field / k

        share(part, pieces)
        if len(self.tied):
            out[self.tied] = self.tie_mass @ field
        return out


@dataclass
class Contacts:
    """The nearest others of every cell, the closest first: those on the mesh and one more. `far` holds the squared distance to the edge of a tract, if a
    tract reaches farther."""

    index: np.ndarray | None
    squared: np.ndarray | None
    far: np.ndarray | None
    packed: object | None = None

    @property
    def width(self):
        return self.packed.width if self.packed is not None else self.index.shape[1]

    def prefix(self, x, count):
        if self.packed is not None:
            return self.packed.prefix(x, count)
        return self.index[:, :count], self.squared[:, :count]

    @classmethod
    def shared(cls, x, *, device):
        """Store only neighbor IDs between uses, when the search supports it."""
        cp = cuda_array(device)
        if cp is not None:
            from ._mesh import Packed

            table = Packed.of(cp, x)
            if table is not None:
                return cls(None, None, table.far, table)
        return cls.of(x, device=device)

    @classmethod
    def of(cls, x, *, device="cpu"):
        n = len(x)
        k, tract = mesh(n), tract_size(n)
        count = min(k + 1, n - 1)
        return cls(*(nearest(x, count, device=device, radius_at=tract) if k < tract else (*nearest(x, count, device=device), None)))


def neighborhood(x, k=None, *, device="cpu", mapped_error=0.0, near=None) -> Neighborhood:
    """A fractional last shell gives exactly k observations before weighting.

    Without k these are the neighbors on the mesh. Then `stride` is the number of steps between them that lead as far as one step to the cells of a whole
    tract: a walk covers ground with the square of its steps. `near` holds the contacts of these cells if they have been found already.
    """
    x = host(x)
    n, d = x.shape
    far, count = None, min((mesh(n) if k is None else k) + 1, n - 1)
    if k is None and near is None:
        near = Contacts.of(x, device=device)
    if near is not None and near.width >= count:
        idx, d2 = near.prefix(x, count)
        far = near.far if k is None else None
    else:
        idx, d2 = nearest(x, count, device=device)
    k = mesh(n) if k is None else k
    # Projection can map distinct observations to the same point. Before
    # normalizing by a local radius, collapse distances below the combined
    # error of the two coordinates (each a length-max(n,d) reduction).
    err = max(n, d) * EPS * np.sqrt(np.max(squared_norm(x))) + mapped_error
    zero = (2 * err) ** 2
    d2[d2 <= zero] = 0.0
    radius, stride = np.sqrt(d2[:, k - 1]), 1.0
    if far is not None and np.any(radius):
        near = radius > 0
        stride = float(np.exp(np.mean(np.log(far[near] / d2[near, k - 1]))))
    # A squared distance is at most 4 times the largest squared radius.
    # Compare *two* of them, allowing for subtraction, squaring and the
    # dimension-d reduction in the usual floating point gamma bound.
    gamma = (d + 2) * EPS / (1 - (d + 2) * EPS)
    tol = 2 * 4 * np.max(squared_norm(x)) * gamma
    ambiguous = (np.flatnonzero(d2[:, k] - d2[:, k - 1] <= tol)
                 if k < count else np.empty(0, dtype=np.int64))
    idx, d2 = np.ascontiguousarray(idx[:, :k]), np.ascontiguousarray(d2[:, :k])
    wt = np.empty((n, k), dtype=np.float64)
    for sl in blocks(n, k):
        wt[sl] = _kernel(d2[sl], radius[sl, None], radius[idx[sl]])
    wt[ambiguous] = 0.0
    indptr = np.arange(0, n * k + 1, k, dtype=np.int64 if n * k >= (1 << 31) else np.int32)
    edges = sparse.csr_matrix((wt.ravel(), idx.astype(np.int32).ravel(), indptr), shape=(n, n))
    del wt
    ties = None
    if len(ambiguous):
        ii, jj, data, shell_mass = [], [], [], []
        for row in ambiguous:
            dist = squared_norm(x - x[row])
            dist[dist <= zero] = 0.0
            dist[row] = np.inf
            cut = d2[row, -1]
            interior = dist < cut - tol
            shell = np.abs(dist - cut) <= tol
            fraction = (k - int(interior.sum())) / int(shell.sum())
            selected = np.flatnonzero(interior | shell)
            prob = _kernel(dist[selected], radius[row], radius[selected])
            mass = np.where(shell[selected], fraction, 1.0)
            prob *= mass
            shell_mass.append(mass / k)
            ii.append(np.full(len(selected), row, np.int32))
            jj.append(selected)
            data.append(prob)
        ids = np.concatenate(jj)
        edges += sparse.csr_matrix((np.concatenate(data), (np.concatenate(ii), ids)),
                                   shape=edges.shape)
        starts = np.cumsum([0] + list(map(len, jj)))
        ties = sparse.csr_matrix((np.concatenate(shell_mass), ids, starts),
                                 shape=(len(ambiguous), n))
    if len(ambiguous) or (edges.nnz and not np.all(edges.data)):
        edges.eliminate_zeros()
    if not edges.has_sorted_indices:
        edges.sort_indices()
    return Neighborhood(idx, d2, radius, edges, ambiguous, ties, stride)


def _near_any(x, y, limit, device):
    """Which rows of x may be as near to one of y as `limit` makes of the smallest squared distance between any two."""
    if device == "cuda":
        least = nearest(y, 1, x, device=device)[1][:, 0]
        return np.flatnonzero(least <= limit(least.min()) * (1 + float(np.sqrt(EPS))))
    # Products in single precision rule out nearly all.
    middle = y.mean(axis=0)
    x, y = x - middle, y - middle
    scale = max(np.abs(x).max(), np.abs(y).max()) or 1.0
    x, y = (x / scale).astype(np.float32), (y / scale).astype(np.float32)
    size, half = squared_norm(x), squared_norm(y) / 2

    def least(sl):
        found = np.full(sl.stop - sl.start, np.inf, dtype=np.float32)
        for a in range(0, len(y), TILE):
            far = x[sl] @ y[a:a + TILE].T
            np.subtract(half[a:a + TILE], far, out=far)
            np.minimum(found, far.min(axis=1), out=found)
        return 2 * found.astype(np.float64) + size[sl]
    square = np.concatenate(share(least, _pieces(len(x), TILE)))
    error = 4 * (x.shape[1] + 4) * 2.0**-24 * (np.sqrt(size.astype(np.float64)) + np.sqrt(2 * float(half.max())))**2
    unit = float(scale) ** 2
    return np.flatnonzero(square - error <= limit(max(0.0, np.min(square + error)) * unit) / unit)


def _closest_pairs(x, a, b, limit, *, device="cpu"):
    """All pairs between two disjoint sets of cells whose squared distance is at most `limit` of the smallest one: both cells and the distance."""
    here, there = x[a], x[b]

    def closest(y, point):
        """The row of y closest to a point, and how close it is."""
        square = np.concatenate(share(lambda sl: squared_norm(y[sl] - point), _pieces(*y.shape)))
        row = int(np.argmin(square))
        return row, float(square[row])
    i, bound = closest(here, there.mean(axis=0))[0], np.inf
    while True:
        # From one set to the other and back, as long as they come closer.
        j, _ = closest(there, here[i])
        i, new = closest(here, there[j])
        if not new < bound:
            break
        bound = new
    if bound > 0.0:
        # No two cells are closer than they are along any axis.
        along, reach = (there[j] - here[i]) / float(np.sqrt(bound)), float(np.sqrt(limit(bound))) * (1.0 + float(np.sqrt(EPS)))
        origin = here[i]
        first, second = (here - origin) @ along, (there - origin) @ along
        near, beside = first >= second.min() - reach, second <= first.max() + reach
        a, b, here, there = a[near], b[beside], here[near], there[beside]
    if len(a) * len(b) > 256 * TILE:
        # For fewer pairs the distances themselves are found as quickly.
        near = _near_any(here, there, limit, device)
        a, here = a[near], here[near]

    def within(sl):
        d = cdist(here[sl], there, "sqeuclidean")
        r, c = np.nonzero(d <= limit(d.min()))
        return a[sl][r], b[c], d[r, c]
    i, j, d = map(np.concatenate, zip(*share(within, _pieces(len(a), len(b)))))
    keep = d <= limit(d.min())
    return i[keep], j[keep], d[keep]


def _closest_pair(x, a, b, *, device="cpu"):
    """The closest two cells of two disjoint sets: the squared distance and both."""
    i, j, d = _closest_pairs(x, a, b, lambda square: square, device=device)
    first = np.lexsort((j, i, d))[0]
    return float(d[first]), int(i[first]), int(j[first])


def _interfaces(x, labels, groups, local):
    """All nearest outgoing pairs of each component, including ties.

    A contact i -> j is a candidate for *both* components. A still
    unknown pair must be absent from both lists: its distance must be
    at least the last listed distance at each end. Consequently only
    those rows, on both sides of a cut, need a geometric pair search.
    """
    n = len(x)

    def nominations(cap=None):
        for sl in blocks(n, local.index.shape[1], item_bytes=32):
            other = labels[local.index[sl]] != labels[sl, None]
            row, rank = np.nonzero(other)
            i = row + sl.start
            yield i, local.index[i, rank], local.squared[i, rank]

    best = np.full(groups, np.inf)
    for i, j, dist in nominations():
        np.minimum.at(best, labels[i], dist)
        np.minimum.at(best, labels[j], dist)
    return _complete_interfaces(x, labels, local.squared[:, -1], best, nominations)


def _complete_interfaces(x, labels, kth, best, nominations, *, device="cpu"):
    """Expand the shortlist by every other pair that can set an outgoing radius."""
    groups = len(best)
    n, d = x.shape
    error = 2 * max(n, d) * EPS * np.sqrt(np.max(squared_norm(x)))

    def limit(distance):
        # Each of two distances can move by the error of both endpoints.
        return (np.sqrt(distance) + 2 * error) ** 2

    cap = limit(best)
    source, target, values = [], [], []

    def collect(i, j, dist):
        keep = dist <= cap[labels[i]]
        source.append(i[keep])
        target.append(j[keep])
        values.append(dist[keep])

    for i, j, dist in nominations(cap):
        collect(i, j, dist)
        collect(j, i, dist)

    least = np.full(groups, np.inf)
    np.minimum.at(least, labels, kth)
    first = np.argmin(least)
    opposite = np.full(groups, least[first])
    opposite[first] = np.min(least[np.arange(groups) != first], initial=np.inf)
    # Expand once more for comparison of a listed and a recomputed distance.
    reach = limit(cap)
    need = np.flatnonzero(np.maximum(least, opposite) <= reach)
    if len(need):
        by_radius = np.argsort(kth, kind="stable")
        radii = kth[by_radius]
        for g in need:
            rows = by_radius[:np.searchsorted(radii, reach[g], side="right")]
            inside = labels[rows] == g
            a, b = rows[inside], rows[~inside]
            pairs = _closest_pairs(x, a, b, limit, device=device)
            best[g] = min(best[g], pairs[2].min())
            cap[g] = limit(best[g])
            collect(*pairs)
    i, j, dist = map(np.concatenate, (source, target, values))
    keep = dist <= cap[labels[i]]
    i, j, dist = i[keep], j[keep], dist[keep]
    # A pair may be listed at both ends, or also found by the pair search.
    # It contributes exactly once to each component's outgoing mass.
    order = np.lexsort((dist, j, i, labels[i]))
    new = np.ones(len(order), dtype=bool)
    new[1:] = (np.diff(i[order]) != 0) | (np.diff(j[order]) != 0)
    take = order[new]
    return i[take], j[take], dist[take]


def _bridging(pairs, labels, groups, radius):
    a, b, dist = pairs
    length = np.sqrt(dist)
    wt = _kernel(dist, np.maximum(radius[a], length), np.maximum(radius[b], length))
    # One unit of bridge mass per component, divided over the shell.
    wt /= np.bincount(labels[a], minlength=groups)[labels[a]]
    return a, b, wt


def connected(x, matrix, local):
    """Extend bandwidth only enough to make each required bridge reciprocal."""
    graph = matrix.tocsr()
    groups, labels = csgraph.connected_components(graph)
    initial = groups
    while groups > 1:
        pairs = _interfaces(x, labels, groups, local)
        a, b, wt = _bridging(pairs, labels, groups, local.radius)
        # Reciprocal nominations describe one edge, not two bridges.
        edge = sparse.csr_matrix((wt, (a, b)), shape=graph.shape)
        graph = graph + edge.maximum(edge.T)
        previous = groups
        groups, labels = csgraph.connected_components(graph)
        if groups >= previous:
            raise ArithmeticError("Unable to connect the observation geometry")
    return graph, initial


def closed(x, weight, radius, rings, *, device="cpu"):
    """Let walkers go all the way round every ring; `rings` holds the phases of its cells, nan for all others.

    Pieces of the graph are joined where they are nearest to each other. Such links form a tree, which leaves a ring open at its widest gap, and from there on
    its cells would be ordered in one direction. So a place of a ring that no edge leads across gets the link between the closest two cells on its two sides,
    each of which reaches as far as a quarter of the ring.
    """
    first, second, squares = [], [], []
    for phase in rings:
        on = np.flatnonzero(np.isfinite(phase))
        if len(on) < 3:
            continue
        by = on[np.argsort(phase[on], kind="stable")]
        turn, place, m = phase[by] / (2 * np.pi), np.full(len(x), -1), len(by)
        place[by] = np.arange(m)
        steps = np.zeros(m, dtype=np.int64)     # the edges that lead across the place behind a cell are the sum up to it

        def lead(a, b):
            """Edges from the cells a on to the cells b."""
            np.add.at(steps, a, 1)
            np.add.at(steps, b, -1)
            steps[0] += np.count_nonzero(a > b)

        for sl in blocks(m, max(1, weight.nnz // len(x))):
            part = weight[by[sl]]
            a, b = np.repeat(np.arange(m)[sl], np.diff(part.indptr)), place[part.indices]
            on = (b >= 0) & ((turn[b] - turn[a]) % 1.0 < 0.5)       # the shorter way round
            lead(a[on], b[on])
        idx_m = np.arange(m)
        while len(at := np.flatnonzero(np.cumsum(steps) == 0)):
            k0, k1 = int(at[0]), (int(at[0]) + 1) % m
            before, after = (turn[k0] - turn) % 1.0, (turn - turn[k1]) % 1.0
            left_arc = (idx_m == k0) | (((k0 - idx_m) % m <= m // 2) & (before <= 0.25))
            right_arc = (idx_m == k1) | (((idx_m - k1) % m < m - m // 2) & (after <= 0.25) & ~left_arc)
            near = _closest_pair(x, by[left_arc], by[right_arc], device=device)
            for held, value in zip((squares, first, second), near):
                held.append(value)
            lead(*place[[[near[1]], [near[2]]]])
    if not first:
        return weight
    a, b, squares = np.array(first), np.array(second), np.array(squares)
    length = np.sqrt(squares)
    link = sparse.csr_matrix((_kernel(squares, np.maximum(radius[a], length), np.maximum(radius[b], length)), (a, b)), shape=weight.shape)
    return weight.maximum(link.maximum(link.T)).tocsr()


def scale_csr_rows_inplace(data: np.ndarray, indptr: np.ndarray, scale: np.ndarray) -> None:
    """Multiply each CSR row i in data by scale[i] in bounded chunks (zero O(nnz) temp)."""
    n = len(scale)
    step = 4096
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        p0, p1 = int(indptr[i0]), int(indptr[i1])
        if p1 > p0:
            counts = np.diff(indptr[i0 : i1 + 1])
            data[p0:p1] *= np.repeat(scale[i0:i1], counts)


def scale_csr_cols_inplace(data: np.ndarray, indices: np.ndarray, scale: np.ndarray) -> None:
    """Multiply each CSR entry by scale[col] in bounded chunks (zero O(nnz) temp)."""
    nnz = len(data)
    step = 1 << 20
    for p0 in range(0, nnz, step):
        p1 = min(nnz, p0 + step)
        data[p0:p1] *= scale[indices[p0:p1]]


def normalized(w, *, inplace: bool = False):
    degree = np.asarray(w.sum(axis=1)).ravel()
    if np.any(degree <= 0):
        raise ValueError("Zero degree in transfer operator")
    inv_sqrt = 1.0 / np.sqrt(degree)
    if inplace and sparse.isspmatrix_csr(w):
        h = w
        if h.nnz:
            h.data = h.data.astype(np.float64, copy=False)
    else:
        src = w if sparse.isspmatrix_csr(w) else w.tocsr()
        h = sparse.csr_matrix(
            (src.data.astype(np.float64, copy=True), src.indices, src.indptr),
            shape=src.shape,
            copy=False,
        )
    if h.nnz:
        scale_csr_cols_inplace(h.data, h.indices, inv_sqrt)
        scale_csr_rows_inplace(h.data, h.indptr, inv_sqrt)
    return h, degree


def reversible(local):
    w = (local.directed + local.directed.T).tocsr()
    if w.nnz:
        w.data *= 0.5
    return w


LEVEL = 1e-12                   # by which heights differ that are equal but for rounding


@dataclass
class Transfer:
    weight: sparse.csr_matrix
    p: sparse.csr_matrix
    symmetric: sparse.csr_matrix
    degree: np.ndarray
    components: int
    stride: float = 1.0
    x: np.ndarray | None = None         # the places of the cells

    @cached_property
    def far(self):
        """A copy for long walks, which read the whole graph hundreds of times: cells that are near each other in space are near each other in memory."""
        from ._walks import far

        return far(self.weight, self.degree, self.x)

    def harmonics(self, count):
        """`_walks.slowest`; None if there are too few cells."""
        from ._walks import slowest

        return slowest(self.far, count) if len(self.degree) > LARGE else None

    def saved_transition(self):
        return self.p.tocsr()

    def for_flow(self):
        return self

    def borders(self, label, height):
        """For every two labels that meet at an edge, the cell there at which `height` is largest, and of cells for which it is equal the first."""
        w, kinds, found = self.p if self.weight is None else self.weight, int(label.max()) + 1, [np.empty(0, dtype=np.int64)]
        for rows, edges in edge_blocks(w, 4):
            here = np.repeat(np.arange(rows.start, rows.stop), np.diff(w.indptr[rows.start:rows.stop + 1]))
            there = label[w.indices[edges]]
            apart = there != label[here]
            found.append(np.unique(here[apart] * kinds + there[apart]))
        cell, other = np.divmod(np.concatenate(found), kinds)
        pair, most = np.minimum(label[cell], other) * kinds + np.maximum(label[cell], other), np.full(kinds**2, -np.inf)
        np.maximum.at(most, pair, height[cell])
        near = height[cell] >= most[pair] - LEVEL
        return cell[near][np.unique(pair[near], return_index=True)[1]]

    @property
    def life(self):
        """Steps that a walker lives."""
        return self.stride * lifetime(len(self.degree))


def transport(x, local, *, consume_directed: bool = False, rings=()) -> Transfer:
    """Mutual affinity and the symmetric Fokker-Planck density correction."""
    mutual = local.directed.minimum(local.directed.T)
    if consume_directed:
        local.directed = None
    w, components = connected(x, mutual, local)
    del mutual
    return _transfer(closed(x, w, local.radius, rings), components, local.stride, x)


def _transfer(w, components, stride, x=None):
    w, _ = normalized(w, inplace=True)
    h, degree = normalized(w)
    p = _transition(w, degree)
    return Transfer(w, p, h, degree, components, stride, x)


def _transition(w, degree):
    p = sparse.csr_matrix(
        (w.data.astype(np.float64, copy=True), w.indices, w.indptr),
        shape=w.shape,
        copy=False,
    )
    if p.nnz:
        scale_csr_rows_inplace(p.data, p.indptr, 1.0 / degree)
    return p


class StagedTransfer(Transfer):
    """An owned connected graph. Retain one host matrix until flow.

    The density-corrected affinity suffices for all three products. A
    fallback that needs a host transition or symmetric operator can
    materialize it on demand. Once the last affinity consumer finishes,
    reuse its storage for the transition saved with the fitted model.
    """

    def __init__(self, weight, components, stride, x=None):
        self.weight, _ = normalized(weight, inplace=True)
        self.degree = np.asarray(self.weight.sum(axis=1)).ravel()
        if np.any(self.degree <= 0):
            raise ValueError("Zero degree in transfer operator")
        self.components, self.stride, self.x = components, stride, x

    @cached_property
    def symmetric(self):
        return normalized(self.weight)[0]

    @cached_property
    def p(self):
        return _transition(self.weight, self.degree)

    def for_flow(self):
        """Consume the last affinity, reusing it as a Markov matrix."""
        self.__dict__.pop("far", None)
        if "p" not in self.__dict__:
            w = self.weight
            scale_csr_rows_inplace(w.data, w.indptr, 1.0 / self.degree)
            self.p = w
        self.weight = None
        return Transfer(None, self.p, None, self.degree, self.components, self.stride)


def edge_blocks(w, width):
    """Contiguous row ranges, bounded by an edge block or one long row."""
    from .geometry import rows_per_block

    count, ptr = rows_per_block(width), w.indptr
    lo = 0
    while lo < w.shape[0]:
        cap = int(ptr[lo]) + count
        hi = max(lo + 1, int(np.searchsorted(ptr, cap, side="right")) - 1)
        yield slice(lo, hi), slice(ptr[lo], ptr[hi])
        lo = hi
