"""First-passage ordering and uncertainty in a choice of boundary."""
from __future__ import annotations

from functools import cached_property, partial

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.special import softmax
from scipy.stats import t as student_t

from .device import action, share
from .geometry import EPS, blocks, midrank
from .graph import Neighborhood, StagedTransfer, Transfer, tract_size
from .kinetic import Harmonics
from .solve import positive_factor
from .tables import cross, even, host, products, scaled, sums, take


def unit_interval(x):
    """Return a monotone affine chart, constant zero at zero spread."""
    y = x - np.min(x)
    high = np.max(y)
    return y / high if high > 0 else np.zeros_like(y)


def _log_resolvent(p, index, decay):
    """Log-sum the discounted path measure for a single root or root set, including subnormal tails.

    A shortest path in negative log probability is a lower bound on the
    full path sum. Bellman updates add in all alternative paths. The linear
    equation is contractive in unlogged values because exp(-decay) < 1.
    """
    cost = p.copy()
    cost.data = decay - np.log(p.data)
    idx_arr = np.atleast_1d(np.asarray(index, dtype=np.int64))
    z = -dijkstra(cost.T.tocsr(), directed=True, indices=idx_arr, min_only=True)
    if not np.all(np.isfinite(z)):
        raise ArithmeticError("A root is unreachable in the transition graph")
    log_p = np.log(p.data) - decay
    while True:
        next_z = np.logaddexp.reduceat(log_p + z[p.indices], p.indptr[:-1])
        next_z[idx_arr] = np.logaddexp(0.0, next_z[idx_arr])
        tol = EPS * np.maximum(1.0, abs(next_z))
        if np.all(next_z <= z + tol):
            return next_z
        z = next_z


class _Waves:
    """Waves on a graph for `_settled`: the last two, their sum, and its log where it is settled. A walker dies with probability 1 - `alive` at every step."""

    def __init__(self, walk, start, alive):
        self.walk, self.alive, self.now, self.last, self.first = walk, alive, start, walk.cp.empty_like(start), True
        self.total, self.found = start.copy(), even(start, np.nan)

    def go(self, twice, q):
        self.walk.step(self.now, self.last, scale=twice * self.alive, first=self.first, total=self.total, fade=q)
        self.now, self.last, self.first = self.last, self.now, False

    def settle(self, *when):
        return self.walk.settle(self.total, self.found, *when)


def _settled(waves, gap):
    """Log of the solutions u of (1 - a H) u = start, also where they are too small for a double. The eigenvalues of H are in [-1, 1] and a = 1 - gap.

    With q + 1/q = 2/a they are (1 + 2 sum_k q^k T_k(H)) start / sqrt(1 - a^2). These waves T_k(H) start travel through the graph, and nowhere is one larger
    than the start is long, here at most one. So all that come after the k-th add less than q^(k+1) / (1 - q), and a cell is settled once that is less than the
    rounding of k sums. A wave comes to a cell when q^k is about as small as the value there: nothing cancels. (The steps of conjugate gradients fit most of the spectrum.
    What lies apart from it, as a pair of cells with hardly a link to all others, first grows by orders of magnitude and is then lost to rounding.) The sum is
    kept in units of q^k.
    """
    a = 1 - gap
    root = np.sqrt(gap * (1 + a))
    q = a / (1 + root)
    waves.go(1 / a, 2 * q)                      # The first wave is half as large as the rule for all others has it, and the start counts half.
    left, steps = True, 1
    while left:
        for _ in range(16):
            waves.go(2 / a, q)
        steps += 16
        left = waves.settle(q / (1 - q) / (steps * EPS), steps * np.log(q) + np.log(2 / root), steps > len(waves.now))
    return waves.found


def helmholtz_log_green(graph, r: np.ndarray, start_vec: np.ndarray, alpha_max: float) -> np.ndarray:
    """Log solution of (I - alpha_max * diag(r) H diag(r)) u = start_vec on CPU or Resident GPU (CuPy & PyTorch)."""
    from . import _resident, _walks
    from .device import upload, workspace

    gap_ct = float(1.0 - alpha_max)
    if gap_ct >= 1.0:
        return np.log(start_vec, out=np.full(len(start_vec), np.nan), where=start_vec > 0)
    if isinstance(graph, _resident.Resident):
        cp, walk, n = graph.cp, graph.far, graph.n
        with workspace(cp):
            col_ct = cp.empty_like(walk.col)
            w_ct = cp.empty_like(walk.weight)
            _walks.by_rows(
                "rearrange", n, upload(cp, graph.indptr, np.int32), graph.col, graph.data,
                upload(cp, r / np.sqrt(graph.degree)), walk.order, walk.place, walk.ptr, col_ct, w_ct, np.int32(n),
            )
            class _ScaledStored(_walks.Graph):
                def __init__(self):
                    self.cp, self.n, self.parts = cp, n, 1
                    self.ptr, self.col, self.weight = walk.ptr, col_ct, w_ct
                def settle(self, total, found, enough, offset, everywhere):
                    return walk.settle(total, found, enough, offset, everywhere)
            start_ord = np.ascontiguousarray(np.column_stack([start_vec[walk.order.get()], start_vec[walk.order.get()]]))
            logs = _settled(_Waves(_ScaledStored(), _walks.placed(cp, upload(cp, start_ord)), alpha_max), gap_ct)
            return logs[:, 0].get()[walk.rows]
    walk_ct = _walks.Here(graph.weight, None, by=r / np.sqrt(graph.degree))
    return _scaled_green(walk_ct, start_vec[:, None], gap_ct)[:, 0]


def _scaled_green(walk, start, gap):
    """Log of the solutions u of (1 - (1 - gap) H) u = start for the symmetric form H of a walk on the host. No column of `start` has a negative value or is
    longer than one. What cannot be reached is nan."""
    if gap >= 1.0:
        return np.log(start, out=np.full(start.shape, np.nan), where=start > 0)
    parts = blocks(start.shape[1], len(start))
    return np.concatenate([_settled(_Waves(walk, start[:, sl][walk.order], 1 - gap), gap) for sl in parts], axis=1)[walk.place]


def _log_error(p, index, decay, z, product):
    """Largest log-relative mismatch of the killed walk equation. `product` multiplies by p."""
    height = z.max()
    if z.min() - height >= np.log(np.finfo(float).tiny):
        u = np.exp(z - height)
        expected = np.exp(-decay) * (product @ u)
        expected[index] += np.exp(-height)
        return float(np.max(abs(np.log(expected / u))))
    value = np.log(p.data) - decay + z[p.indices]
    expected = np.logaddexp.reduceat(value, p.indptr[:-1])
    expected[index] = np.logaddexp(0.0, expected[index])
    return float(np.max(abs(expected - z)))


class Arrival:
    """A killed random walk that reaches a place: a cell, or an array of cells of which any will do. The `start` will be asked for, and if it is a single cell it
    is looked for together with others."""

    def __init__(self, graph: Transfer, local: Neighborhood, start=None, *, device: str = "cpu"):
        self.graph = graph
        self.local = local
        self.device = device
        self.n = len(graph.degree)
        self.start, self.known = [] if start is None or len(start) > 1 else [int(start[0])], None
        self.decay = 1.0 / graph.life
        self.alpha = np.exp(-self.decay)
        self.scale = np.sqrt(graph.degree)
        self.log_scale = np.log(self.scale)
        # A single memory-accounted sparse elimination serves every arrival query.
        self.factor = positive_factor((sparse.eye(self.n, format="csr") - self.alpha * graph.symmetric).tocsr())

    @cached_property
    def _transition(self):
        return action(self.graph.p)

    def _resolved(self, z, place):
        return np.all(np.isfinite(z)) and _log_error(self.graph.p, place, self.decay, z, self._transition) <= np.sqrt(EPS)

    def _begin(self, places):
        """Where walks to these places begin in the symmetric form, as a list of cells and one of values for each, and what all values were divided by."""
        cells = [np.atleast_1d(np.asarray(place, dtype=np.int64)) for place in places]
        size = [self.scale[c[0]] if len(c) == 1 else np.linalg.norm(self.scale[c]) for c in cells]
        return cells, [self.scale[c] / s for c, s in zip(cells, size)], np.array(size)

    def log_green(self, place) -> np.ndarray:
        return self.log_green_batch([place])[:, 0]

    def log_green_batch(self, places) -> np.ndarray:
        """Log of the visits that a walker from every cell pays to each of these places: by the factor if there is one, otherwise as sums of waves. So is what is
        too small for the factor. What fails the equation of the killed walk even then is summed path by path on the logarithmic scale."""
        cells, values, size = self._begin(places)
        start, shift = np.zeros((self.n, len(cells))), np.log(size) - self.log_scale[:, None]
        for j, (c, v) in enumerate(zip(cells, values)):
            start[c, j] = v
        if self.factor is None:
            out = _scaled_green(self.graph.far, start, 1.0 - self.alpha) + shift
        else:
            u = self.factor.solve(start)
            u[:, ~np.all(u > 0, axis=0)] = np.nan
            out = np.log(u) + shift
        failed = [j for j, c in enumerate(cells) if not self._resolved(out[:, j], c)]
        if failed and self.factor is not None:
            out[:, failed] = _scaled_green(self.graph.far, start[:, failed], 1.0 - self.alpha) + shift[:, failed]
            failed = [j for j in failed if not self._resolved(out[:, j], cells[j])]
        for j in failed:
            out[:, j] = _log_resolvent(self.graph.p, cells[j], self.decay)
        return out

    def _arriving(self, z: np.ndarray, index: int) -> np.ndarray:
        """Log chance to be there after the next step. At the pole itself this is the average over its neighbors, not the pole."""
        staged = isinstance(self.graph, StagedTransfer)
        p = self.graph.weight if staged else self.graph.p
        row = slice(p.indptr[index], p.indptr[index + 1])
        columns, values = p.indices[row], p.data[row]
        if staged:
            values = values * (1.0 / self.graph.degree[index])
        source = z + self.decay
        source[index] = np.logaddexp.reduce(z[columns] + np.log(values))
        return source

    def depth(self, places) -> np.ndarray:
        """How far every cell is from each of these places: the fall of the log chance of arriving there, from its highest value on."""
        z = self.log_green_batch(places)
        for j, place in enumerate(places):
            source = self._arriving(z[:, j], int(np.ravel(place)[0])) if np.size(place) == 1 else z[:, j]
            z[:, j] = source.max() - source
        return z

    def mean_depth(self, places) -> np.ndarray:
        """The same, averaged over tracts."""
        return self.local.average(self.depth(places))

    def charts(self, places):
        """The walks to each of these places: the ranks of arrival, and how much deeper than there each walk is at every other one. What counts is the mean depth
        of every cell's neighbors, and both are averaged over tracts."""
        m, walks = len(places), [*places, *self.start]
        if not walks:
            return np.empty((self.n, 0)), np.empty((0, 0))
        work = self._transition @ self.depth(walks)
        rank = np.stack(share(partial(midrank, device=self.device), work.T), axis=1)
        if self.start:
            self.known = rank[:, m]
        both = self.local.average(np.concatenate((rank[:, :m] / (self.n + 1), work[:, :m]), axis=1))
        way = np.array([both[place, m:].reshape(-1, m).mean(axis=0) for place in places]).reshape(m, m).T
        return both[:, :m], way - np.diag(way)[:, None]

    def ranks(self, indices) -> np.ndarray:
        """Ranks of arrival at the nearest of the given cells, not averaged over tracts."""
        start = np.asarray(indices, dtype=np.int64)
        if self.known is not None and list(start) == self.start:
            return self.known
        return midrank(self._transition @ self.depth([start])[:, 0], device=self.device)


def passages(graph: Transfer, local, start=None, *, device: str = "cpu"):
    """The walk to every cell, where the graph is. The `start` will be asked for."""
    from ._resident import Passages, Resident

    return Passages(graph, local, start) if isinstance(graph, Resident) else Arrival(graph, local, start, device=device)


class Axes:
    """The axes between the ends of the slow modes.

    Any two ends span an axis: a cell lies on it where the difference of its ranks of arrival at both says. How badly the cell itself is connected is in both
    ranks and not in their difference. No axis is chosen. Each counts by the time the way between its ends takes, e times as much if the way is one nat longer:
    so much deeper is the walk from one end around the other than around itself. That holds nothing of how isolated the two cells are that happen to be the
    ends. Cells at the same end share one vote, the more so the nearer they are to each other.
    """

    def __init__(self, arrival: Arrival, modes: Harmonics):
        self.places = modes.places
        self.poles, (self.charts, way) = modes.poles, arrival.charts(self.places)
        way = (way + way.T) / 2
        crowd = np.log(np.exp(-np.maximum(way, 0.0)).sum(axis=1))
        way -= crowd + crowd[:, None]
        self.span = np.maximum(way, 0.0)
        np.fill_diagonal(self.span, 0.0)
        np.fill_diagonal(way, -np.inf)
        self.count = 2 * softmax(way) if len(way) > 1 else np.zeros_like(way)

    def beside(self, root) -> np.ndarray:
        """How far every cell is from these on the axes. One that has them in its middle tells nothing."""
        place = host(take(self.charts, np.asarray(root))).mean(axis=0)
        return host(products(self.charts, np.sum(self.count * (place - place[:, None]), axis=1)[:, None]))[:, 0] / 2

    def main(self, *, need_sign: bool = True) -> np.ndarray:
        """Without a root: the order on which most of all axes agree. There is none if another agrees as well, to within one rank. It starts on the side that
        reaches farther out, and in a figure with a mirror there is no such side unless an external prior orients it."""
        y = np.zeros(len(self.charts))
        if len(self.count) < 2:
            return y
        values, turn = np.linalg.eigh(np.diag(self.count.sum(axis=1)) - self.count)
        part = products(scaled(self.charts, less=sums(self.charts) / len(y)), turn * np.sqrt(np.maximum(values, 0.0)))
        values, turn = np.linalg.eigh(cross(part, part))
        if values[-1] - values[-2] > values[-1] / len(y):
            y = host(products(part, turn[:, -1:]))[:, 0]
            farther = y[self.poles].max() + y[self.poles].min()
            if abs(farther) > np.sqrt(EPS) * np.ptp(y):
                y *= -np.sign(farther)
            elif need_sign:
                y = np.zeros_like(y)
        return y

    def stem(self, potency: np.ndarray) -> tuple[int, float] | None:
        """Among slow-axis boundary places and interior arrival centers, the unique place where potency is highest and falls radially across Voronoi blocks."""
        self.multilimb_ = False
        n = len(self.charts)
        if len(self.span) < 3 or n < 16:
            return None
        values, turn = np.linalg.eigh(np.diag(self.span.sum(axis=1)) - self.span)
        charts = host(self.charts)
        part = products(scaled(self.charts, less=sums(self.charts) / n), turn * np.sqrt(np.maximum(values, 0.0)))
        eig, vec = np.linalg.eigh(cross(part, part))
        keep = np.flatnonzero(eig > float(eig.mean()))
        if not len(keep):
            return None
        modes = host(products(part, vec[:, keep[::-1]]))
        k_tr = min(tract_size(n), max(8, n // 4))
        boundary = []
        for col in range(modes.shape[1]):
            u = modes[:, col]
            for cell in (int(np.argmin(u)), int(np.argmax(u))):
                near = int(np.argmin(charts[cell]))
                tract = np.argsort(charts[:, near])[:k_tr]
                if not any(np.isin(tract, prev).any() for _, prev in boundary):
                    boundary.append((near, tract))
        n_boundary = len(boundary)
        if n_boundary < 2:
            return None
        self.multilimb_ = True

        ok = np.isfinite(potency)
        if int(ok.sum()) < 12:
            return None
        pl_lbl = np.argmin(charts[ok], axis=1)
        valid_pl = [pl for pl in range(charts.shape[1]) if int(np.sum(pl_lbl == pl)) >= 4]
        n_blk = len(valid_pl)
        if n_blk < 4:
            return None
        pot_ok = potency[ok]
        bp = np.array([float(np.mean(pot_ok[pl_lbl == pl])) for pl in valid_pl])
        bc = bp - float(np.mean(bp))
        bc_norm2 = float(bc @ bc)
        if bc_norm2 <= 0.0:
            return None
        df_blk = float(n_blk - 2)

        def _certify(cands: list[tuple[int, np.ndarray]], target: int, rivals: list[int], mult_rad: float, pairs: float) -> tuple[int, float] | None:
            pl_best, tr_best = cands[target]
            ch_ok = charts[ok, pl_best]
            bd = np.array([float(np.mean(ch_ok[pl_lbl == pl])) for pl in valid_pl])
            dc = bd - float(np.mean(bd))
            dc_norm2 = float(dc @ dc)
            denom = float(np.sqrt(max(bc_norm2 * dc_norm2, 0.0)))
            if denom <= 0.0:
                return None
            r_blk = float(-(bc @ dc) / denom)
            if r_blk <= 0.0:
                return None
            t_rad = r_blk * float(np.sqrt(df_blk / max(1.0 - r_blk * r_blk, EPS)))
            pvalue = float(2.0 * student_t.sf(t_rad, df=df_blk) * mult_rad)
            beta = float((bc @ dc) / max(dc_norm2, EPS))
            res_blk = bc - beta * dc
            blk_var = float((res_blk @ res_blk) / df_blk)
            for j in rivals:
                cb = np.setdiff1d(tr_best, cands[j][1])
                cj = np.setdiff1d(cands[j][1], tr_best)
                vb = potency[cb]; vb = vb[np.isfinite(vb)]
                vj = potency[cj]; vj = vj[np.isfinite(vj)]
                if len(vb) < 4 or len(vj) < 4:
                    return None
                diff = float(np.mean(vb) - np.mean(vj))
                if diff <= 0.0:
                    return None
                se2_iid = float(np.var(vb, ddof=1) / len(vb) + np.var(vj, ddof=1) / len(vj))
                se2 = max(se2_iid, 2.0 * blk_var)
                if se2 <= 0.0:
                    return None
                p_j = float(2.0 * student_t.sf(diff / np.sqrt(se2), df=df_blk) * pairs)
                pvalue = max(pvalue, p_j)
            if (n / tract_size(n)) * pvalue < 1.0:
                return pl_best, pvalue
            return None

        # Stage 1: Canonical geometric landmarks (slow-axis boundary places + arrival medoid; zero data-snooping).
        landmarks = list(boundary)
        medoid = int(np.argmin(charts.mean(axis=0)))
        medoid_tract = np.argsort(charts[:, medoid])[:k_tr]
        if not any(np.isin(medoid_tract, prev).any() for _, prev in boundary):
            landmarks.append((medoid, medoid_tract))
        means_lm = np.full(len(landmarks), np.nan)
        for j, (_, tract) in enumerate(landmarks):
            v = potency[tract]; v = v[np.isfinite(v)]
            if len(v) >= 4:
                means_lm[j] = float(np.mean(v))
        fin_lm = [j for j in range(len(landmarks)) if np.isfinite(means_lm[j])]
        if len(fin_lm) >= 3:
            best_lm = max(fin_lm, key=lambda j: means_lm[j])
            res_lm = _certify(
                landmarks,
                best_lm,
                [j for j in fin_lm if j != best_lm],
                float(len(fin_lm)),
                float(len(fin_lm) * (len(fin_lm) - 1) / 2.0),
            )
            if res_lm is not None:
                return res_lm

        # Stage 2: General off-medoid interior arrival center disjoint from boundary places (charged exact n_interior_pool search multiplicity).
        fin_bnd = [j for j in range(n_boundary) if j in fin_lm]
        if len(fin_bnd) < 2:
            return None
        n_interior_pool = 0
        best_pl = None
        best_pl_mean = -np.inf
        for pl in range(charts.shape[1]):
            tr_p = np.argsort(charts[:, pl])[:k_tr]
            if any(np.isin(tr_p, prev).any() for _, prev in boundary):
                continue
            vp = potency[tr_p]; vp = vp[np.isfinite(vp)]
            if len(vp) >= 4:
                n_interior_pool += 1
                mp = float(np.mean(vp))
                if mp > best_pl_mean:
                    best_pl_mean, best_pl = mp, pl
        if best_pl is None or n_interior_pool < 1:
            return None
        aug = list(boundary) + [(best_pl, np.argsort(charts[:, best_pl])[:k_tr])]
        return _certify(
            aug,
            n_boundary,
            fin_bnd,
            float(max(len(fin_bnd) + 1, n_interior_pool)),
            float(len(fin_bnd) * max(len(fin_bnd), n_interior_pool)),
        )

    def main_block_significant(self, axis: np.ndarray, potency: np.ndarray) -> bool:
        """Exact Voronoi-block correlation check of `potency` along `axis` (guards multi-limb 1D fallback against spatial autocorrelation and symmetric ties)."""
        charts = host(self.charts)
        n = len(charts)
        ok = np.isfinite(potency) & np.isfinite(axis)
        if int(ok.sum()) < 12:
            return False
        pl_lbl = np.argmin(charts[ok], axis=1)
        valid_pl = [pl for pl in range(charts.shape[1]) if int(np.sum(pl_lbl == pl)) >= 4]
        n_blk = len(valid_pl)
        if n_blk < 4:
            return False
        pot_ok, ax_ok = potency[ok], axis[ok]
        bp = np.array([float(np.mean(pot_ok[pl_lbl == pl])) for pl in valid_pl])
        ba = np.array([float(np.mean(ax_ok[pl_lbl == pl])) for pl in valid_pl])
        bc, ac = bp - float(np.mean(bp)), ba - float(np.mean(ba))
        denom = float(np.sqrt(max(float(bc @ bc) * float(ac @ ac), 0.0)))
        if denom <= 0.0:
            return False
        r_blk = abs(float((bc @ ac) / denom))
        df_blk = float(n_blk - 2)
        t_rad = r_blk * float(np.sqrt(df_blk / max(1.0 - r_blk * r_blk, EPS)))
        p_rad = float(2.0 * student_t.sf(t_rad, df=df_blk))
        return bool((n / tract_size(n)) * p_rad < 1.0)
