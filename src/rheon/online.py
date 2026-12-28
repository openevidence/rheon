"""Frozen local interpolation and multiplicity-preserving local distance-ratio conformal calibration."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .geometry import EPS, Projection, blocks, dense, observations, squared_norm
from .graph import nearest, tract_size


def _fractional_shell(dist, k, tolerance):
    """Indices, unit-mass weights and boundary of a k-point empirical ball."""
    high = np.partition(dist, k - 1)[k - 1]
    core = dist < high - tolerance
    shell = np.abs(dist - high) <= tolerance
    idx = np.flatnonzero(core | shell)
    fraction = (k - int(core.sum())) / int(shell.sum())
    weights = np.where(core[idx], 1.0, fraction) / k
    return idx, weights, high


def _weighted_median_1d(vals: np.ndarray, counts: np.ndarray, total: int) -> float:
    """Exact unweighted-equivalent median of `total` observations given `(vals, counts)`."""
    order = np.argsort(vals, kind="mergesort")
    v = vals[order]
    c = np.cumsum(counts[order])
    hi_pos = total // 2
    lo_pos = (total - 1) // 2
    v_hi = float(v[int(np.searchsorted(c, hi_pos, side="right"))])
    if hi_pos == lo_pos:
        return v_hi
    v_lo = float(v[int(np.searchsorted(c, lo_pos, side="right"))])
    return 0.5 * (v_lo + v_hi)


def _expand_neighbors_weighted(indices: np.ndarray, dists: np.ndarray, visits: np.ndarray,
                               m: int, self_extra: np.ndarray | None):
    """Compute exact multiplicity-preserving m-NN mean distance and neighbor counts per row."""
    n_rows = dists.shape[0]
    k_cols = dists.shape[1]
    if k_cols > 1:
        ord_k = np.argsort(dists, axis=1, kind="mergesort")
        dists = np.take_along_axis(dists, ord_k, axis=1)
        indices = np.take_along_axis(indices, ord_k, axis=1)
    dm = np.empty(n_rows, dtype=np.float64)
    nb_ids = []
    nb_cnts = []
    for i in range(n_rows):
        rem = m
        acc_d = 0.0
        ids_i = []
        cnt_i = []
        if self_extra is not None and self_extra[i] > 0:
            take = min(int(self_extra[i]), rem)
            ids_i.append(i)
            cnt_i.append(take)
            rem -= take
        for t in range(k_cols):
            if rem <= 0:
                break
            j = int(indices[i, t])
            take = min(int(visits[j]), rem)
            acc_d += take * float(dists[i, t])
            ids_i.append(j)
            cnt_i.append(take)
            rem -= take
        dm[i] = acc_d / m
        nb_ids.append(np.asarray(ids_i, dtype=np.int64))
        nb_cnts.append(np.asarray(cnt_i, dtype=np.int64))
    return dm, nb_ids, nb_cnts


@dataclass
class Calibration:
    x: np.ndarray
    visits: np.ndarray
    total: int
    k: int
    dm: np.ndarray
    score: np.ndarray
    sorted_score: np.ndarray
    sorted_cum_visits: np.ndarray
    inf_visits: int
    error: float

    @classmethod
    def fit(cls, x, *, visits=None, device="cpu"):
        """Precompute multiplicity-preserving local distance-ratio nonconformity scores."""
        x = np.ascontiguousarray(x, dtype=np.float64)
        n_sites, d = x.shape
        if visits is None:
            v = np.ones(n_sites, dtype=np.int64)
        else:
            v = np.asarray(visits, dtype=np.int64)
            if v.shape != (n_sites,) or np.any(v <= 0):
                raise ValueError("Expected positive integer site multiplicities matching rows of x")
        total = int(v.sum())
        if total < 4:
            raise ValueError("Conformal calibration needs at least four reference observations")
        m = min(max(2, int(np.ceil(np.log2(total + 1)))), total - 1)
        scale2 = float(np.max(squared_norm(x))) if n_sites and d else 0.0
        if not np.isfinite(scale2):
            scale2 = 0.0
        error = 8.0 * EPS * (d + 2) * max(scale2, 1.0)
        if n_sites == 1 or d == 0:
            dm = np.zeros(n_sites, dtype=np.float64)
            score = np.ones(n_sites, dtype=np.float64)
            return cls(x, v, total, m, dm, score, score.copy(), np.cumsum(v), 0, error)

        k_site = min(m, n_sites - 1)
        idx, dist2 = nearest(x, k_site, device=device)
        dist = np.where(dist2 <= error, 0.0, np.sqrt(np.maximum(dist2, 0.0)))
        if np.all(v == 1):
            dm = dist.mean(axis=1)
            loc = np.median(dm[idx], axis=1)
        else:
            dm, nb_ids, nb_cnts = _expand_neighbors_weighted(idx, dist, v, m, v - 1)
            loc = np.array([_weighted_median_1d(dm[ids_i], cnt_i, m) for ids_i, cnt_i in zip(nb_ids, nb_cnts)], dtype=np.float64)

        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(loc > 0.0, dm / loc, np.where(dm == 0.0, 1.0, np.inf))
        fin = np.isfinite(score)
        inf_visits = int(v[~fin].sum())
        if np.any(fin):
            s_fin = score[fin]
            v_fin = v[fin]
            ord_f = np.argsort(s_fin, kind="mergesort")
            s_sorted = s_fin[ord_f]
            c_sorted = np.cumsum(v_fin[ord_f])
        else:
            s_sorted = np.empty(0, dtype=np.float64)
            c_sorted = np.empty(0, dtype=np.int64)
        return cls(x, v, total, m, dm, score, s_sorted, c_sorted, inf_visits, error)

    def pvalues(self, queries, residual2, *, device="cpu") -> np.ndarray:
        """Conformal in-distribution p-values via multiplicity-preserving local distance ratios."""
        queries = np.ascontiguousarray(queries, dtype=np.float64)
        residual2 = np.maximum(np.asarray(residual2, dtype=np.float64), 0.0)
        n_q = len(queries)
        if not n_q:
            return np.empty(0, dtype=np.float64)
        n_sites, d = self.x.shape
        m = self.k
        tol = 8.0 * EPS * (d + m + 2)

        if n_sites == 1 or d == 0:
            if d == 0:
                d_q = np.sqrt(residual2)
            else:
                d_q = np.sqrt(squared_norm(queries - self.x[0]) + residual2)
            s_q = np.where(d_q <= np.sqrt(self.error), 1.0, np.inf)
        else:
            k_site = min(m, n_sites)
            idx, dist2 = nearest(self.x, k_site, query=queries, device=device)
            with np.errstate(over="ignore", invalid="ignore"):
                d2_q = dist2 + residual2[:, None]
                dist = np.where(np.isfinite(d2_q) & (d2_q <= self.error), 0.0, np.sqrt(np.maximum(d2_q, 0.0)))
            if np.all(self.visits == 1):
                dq = dist.mean(axis=1)
                loc_q = np.median(self.dm[idx], axis=1)
            else:
                dq, nb_ids, nb_cnts = _expand_neighbors_weighted(idx, dist, self.visits, m, None)
                loc_q = np.array([_weighted_median_1d(self.dm[ids_i], cnt_i, m) for ids_i, cnt_i in zip(nb_ids, nb_cnts)], dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                s_q = np.where(loc_q > 0.0, dq / loc_q, np.where(dq <= np.sqrt(self.error), 1.0, np.inf))

        fin_total = int(self.sorted_cum_visits[-1]) if len(self.sorted_cum_visits) else 0
        out = np.empty(n_q, dtype=np.float64)
        inf_mask = ~np.isfinite(s_q)
        if np.any(inf_mask):
            out[inf_mask] = (1.0 + self.inf_visits) / (self.total + 1.0)
        if np.any(~inf_mask):
            sq_f = s_q[~inf_mask]
            # Count reference cells with score >= sq_f - tol (larger score = more nonconforming / OOD)
            pos = np.searchsorted(self.sorted_score, sq_f - tol, side="left")
            below = np.where(pos > 0, self.sorted_cum_visits[np.maximum(pos - 1, 0)], 0)
            ge_cnt = (fin_total - below) + self.inf_visits
            out[~inf_mask] = (1.0 + ge_cnt) / (self.total + 1.0)
        return out


def projected_queries(projection: Projection, x):
    """Separate new coordinates from distance outside the fitted span."""
    x = observations(x)
    n, d = x.shape
    if d != len(projection.center):
        raise ValueError("Expected the fitted number of features")
    if d == 0:
        return np.empty((n, 0), dtype=np.float64), np.zeros(n, dtype=np.float64)
    scores = np.empty((n, len(projection.values)))
    residual = np.empty(n)
    for sl in blocks(n, d):
        if not len(projection.values):
            residual[sl] = np.any(dense(x[sl]) != projection.center, axis=1)
            continue
        raw = projection.standardize(x[sl])
        scores[sl] = raw @ projection.axes
        if len(projection.values) == d:
            residual[sl] = 0.0
        else:
            fitted = scores[sl] @ projection.axes.T
            length = (d + len(projection.values)) * EPS
            gamma = length / (1 - length)
            distance = squared_norm(raw - fitted)
            residual[sl] = np.where(distance <= gamma**2 * squared_norm(raw),
                                    0.0, distance)
    return scores, residual


def interpolation(metric, queries):
    """Yield local Shepard weights, singular at a fitted observation."""
    n, d = metric.shape
    radius2 = np.max(squared_norm(metric))
    k = tract_size(n)
    gamma = EPS * max(n, d)
    for sl in blocks(len(queries), n):
        with np.errstate(over="ignore", invalid="ignore"):
            cost = cdist(queries[sl], metric, "sqeuclidean")
        for offset, dist in enumerate(cost):
            if not np.all(np.isfinite(dist)):
                q_row = queries[sl.start + offset]
                mag = max(float(np.max(np.abs(q_row))) if q_row.size else 0.0, float(np.max(np.abs(metric))) if metric.size else 0.0)
                if mag > 0.0 and np.isfinite(mag):
                    _, exp = np.frexp(mag)
                    sc = float(np.ldexp(1.0, -int(exp)))
                    m_sc = metric * sc
                    q_sc = q_row * sc
                    dist = cdist(q_sc[None, :], m_sc, "sqeuclidean")[0]
                    r2_sc = float(np.max(squared_norm(m_sc))) if len(m_sc) else 0.0
                    copy_sc = 4 * gamma**2 * r2_sc
                    err_sc = 8 * EPS * (d + 2) * max(r2_sc, float(np.max(dist)))
                else:
                    copy_sc, err_sc = 4 * gamma**2 * radius2, 8 * EPS * (d + 2) * radius2
            else:
                copy_sc, err_sc = 4 * gamma**2 * radius2, 8 * EPS * (d + 2) * radius2
            exact = np.flatnonzero(dist <= copy_sc)
            if len(exact):
                if np.all(metric[exact] == metric[exact[0]]):
                    exact = exact[:1]
                yield sl.start + offset, exact, np.full(len(exact), 1 / len(exact))
                continue
            ix, w, _ = _fractional_shell(dist, k, err_sc)
            w /= dist[ix]
            yield sl.start + offset, ix, w / w.sum()


def shares(metric, queries, *, device="cpu"):
    """Yield, for blocks of queries, the k nearest fitted rows and their weights: inverse squared distances, or one for an exact copy."""
    n, d = metric.shape
    k = tract_size(n)
    radius2 = np.max(squared_norm(metric))
    error, copy = 8 * EPS * (d + 2) * radius2, 4 * (EPS * max(n, d))**2 * radius2
    for sl in blocks(len(queries), 8 * (k + 1)):
        index, distance = nearest(metric, min(k + 1, n), query=queries[sl], device=device)
        same = distance <= copy
        unclear = np.count_nonzero(same, axis=1) > 1
        with np.errstate(invalid="ignore"):
            unclear |= ~np.all(np.isfinite(distance[:, :min(k + 1, distance.shape[1])]), axis=1)
            for j in (1, k):
                if j < distance.shape[1]:
                    unclear |= (distance[:, j] - distance[:, j - 1]) <= error
        index, distance, same = index[:, :k], distance[:, :k], same[:, :k]
        with np.errstate(divide="ignore", invalid="ignore"):
            weight = np.where(same.any(axis=1)[:, None], same, 1 / distance)
            weight /= weight.sum(axis=1)[:, None]
        weight[unclear] = np.nan
        yield sl, index, weight
