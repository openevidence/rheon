"""How surely cells belong together.

Two halves of the components agree whenever cells fall into three or more separate groups, because both halves carry the group. Such agreement is no
order, and separate groups around an empty middle are no loop. So the density peaks are found, and at the pass between two of them two questions are
asked. Does the density dip? If it does, are the two sides apart, with nothing between them but cells that scatter or stray there, or does a way lead
across, however thin? The answers are probabilities. Whatever is said about a group is averaged over all levels of doubt at which it could be cut off.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .device import cuda_array
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.spatial import cKDTree
from scipy.special import betainc, betaln, expit, log_ndtr, logsumexp

from .geometry import EPS, squared_norm
from .graph import _closest_pair, neighborhood

WAY = 64                            # steps in which the density along the way between two groups is resolved
SAME = 1 - float(np.sqrt(EPS))      # distances whose squares differ by less than this factor are equal but for rounding


def gap(count, blur, inside=None):
    """Log odds that the cells on a ring leave a gap against that they do not, if both were equally likely before the cells were seen.

    `count` holds the cells at every step of the ring. The log density along it is a random walk: it may change everywhere, but it does not jump. How
    strongly it changes is not known, so all strengths count alike on a logarithmic scale, from one that n cells cannot tell from none to one that leaves
    the steps independent. A thin stretch is a dip of the walk. A gap may begin anywhere, and widths count alike on a logarithmic scale, from the smallest
    that the cells and their scatter along the ring (standard deviation `blur`, in steps) can show to half the ring. It is empty but for the cells that
    scatter carries over its edges. If only a stretch of the ring is of interest, `inside` marks its steps.
    """
    steps = len(count)
    inside = np.ones(steps) if inside is None else inside.astype(float)
    count = count * inside
    n, size = count.sum(), int(inside.sum())
    # In this order steps next to each other on the ring are at most two apart.
    fold = np.stack([np.arange(steps // 2), np.arange(steps - 1, steps // 2 - 1, -1)], axis=1).ravel()
    width = np.arange(1, steps // 2 + 1)[:, None]
    away = (np.arange(steps) + 0.5 - width / 2 + steps / 2) % steps - steps / 2         # from the middle of a gap that begins at step 0
    # A gap lies inside the stretch if the steps up to its end do.
    ends = np.cumsum(np.r_[0.0, inside, inside])
    fits = ends[np.arange(steps) + width] - ends[np.arange(steps)] == width
    prior = np.where(fits & (width >= max(blur, size / n)), 1.0 / width, 0.0)
    if not prior.any():
        return -np.inf
    prior = np.log(np.maximum(prior / prior.sum(), np.finfo(float).tiny))
    edge = np.sqrt(blur**2 + 1 / 12)                                                    # scatter, and rounding to a step
    seen = np.minimum(np.logaddexp(log_ndtr((away - width / 2) / edge), log_ndtr((-away - width / 2) / edge)), 0.0)
    wave = np.fft.rfft(count), np.conj(np.fft.rfft(seen, axis=1)), np.conj(np.fft.rfft(np.exp(seen) - 1, axis=1))

    def gains(density):
        """Log likelihood of every gap (width, begin) against none at this log density."""
        return np.fft.irfft(wave[0] * wave[1] - np.fft.rfft(np.exp(density) * inside) * wave[2], steps, axis=1)

    def walk(keep, stiff, f):
        """Most likely log density if the share `keep` of the cells is seen, and the log evidence but for the gap itself (Newton's method, Laplace)."""
        band = np.zeros((3, steps))
        band[0, 2:] = band[1, [1, -1]] = -stiff

        def value(f, keep):
            return float(count @ f - keep @ np.exp(np.minimum(f, 700.0)) - stiff / 2 * squared_norm((f - np.roll(f, 1))[None])[0])
        best = value(f, keep)
        while True:
            mean = keep * np.exp(f)
            band[2] = mean[fold] + 2 * stiff
            root = cholesky_banded(band)
            step = np.empty(steps)
            step[fold] = cho_solve_banded((root, False), (count - mean - stiff * (2 * f - np.roll(f, 1) - np.roll(f, -1)))[fold])
            part = 1.0
            while (new := value(f + part * step, keep)) < best and part > EPS:
                part /= 2
            if not new > best + np.sqrt(EPS) * n:
                return f, value(f, inside) - np.log(root[2]).sum() + (steps - 1) / 2 * np.log(stiff)
            f, best = f + part * step, new

    density, last, without, some, strength = np.full(steps, np.log(n / size)), None, [], [], 1 / n
    while strength < 2 * steps:
        density, evidence = walk(inside, steps / strength, density)
        gain = gains(density)
        without.append(evidence)
        each = evidence + gain
        for k in dict.fromkeys((int(np.argmax(gain)), last)):
            f = density
            while k is not None:
                f, evidence = walk(inside * np.exp(np.roll(seen[k // steps], k % steps)), steps / strength, f)
                gain = gains(f)
                new = int(np.argmax(gain))
                if not gain.flat[new] > gain.flat[k] + np.sqrt(EPS) * n:
                    each = np.maximum(each, evidence + gain)
                    break
                k = new
        # Expanded around any density the evidence of a gap comes out too small, so the largest value is the best.
        last = int(np.argmax(each))
        some.append(logsumexp(each + prior))
        strength *= 4
    return float(logsumexp(some) - logsumexp(without))


def _dip(few, many, n, small):
    """Log odds that the density at a pass is lower than at the peaks beside it, from the cells at the pass and those in equal volumes at the lower peak:
    the share of every volume in them.

    The counts are Poisson. If it is lower, then by a factor that may be anything between zero and one. Chance has many tries to make a difference:
    among n cells, volumes that hold m of them fit into n / m places, and the pass is the emptiest; the smaller group has `small` / m places, and the
    peak is the fullest. So one dip is expected among all the tries, and each of the volumes is as likely as the others to show it.
    """
    a, b = np.asarray(few, dtype=float), np.maximum(many, 2.0)
    tries = n / (a + b) * np.maximum(small / (a + b), 1.0)
    odds = (a + b) * np.log(2) + betaln(a + 1, b - 1) + np.log(np.maximum(betainc(a + 1, b - 1, 0.5), np.finfo(float).tiny)) - np.log(tries * len(a))
    return np.where(np.asarray(many) > 1, odds, -np.inf)


def _strays(between, peak, n):
    """Log odds that the cells between two separate populations are strays, against a way that leads from one to the other.

    A way may be filled to any part of the density at the lower peak, all parts alike. Strays are doublets and damaged cells and may lie anywhere. Their
    share is small but not known, so it counts alike on a logarithmic scale from one of all n cells to one. `between` and `peak` are the cells in equal
    volumes at the pass and at the lower peak.
    """
    a, b = int(between), max(int(peak), 1)
    way = betainc(a + 1, b, 0.5) / b
    if a:
        stray = (betainc(a, b + 1, 0.5) - betainc(a, b + 1, 1 / (n + 1))) / a
    else:
        j = np.arange(1, b + 1)
        stray = np.log((n + 1) / 2) - np.sum(((1 - 1 / (n + 1))**j - 0.5**j) / j)
    tiny = np.finfo(float).tiny
    return float(np.log(max(stray, tiny) / np.log(n)) - np.log(max(way, tiny)))


def _bridges(x, label):
    """Shortest links that join all groups (Boruvka). Two groups are compared only if their enclosing balls are closer than the best link so far."""
    order = np.argsort(label, kind="stable")
    member = np.split(order, np.flatnonzero(np.diff(label[order])) + 1)
    groups = len(member)
    center = np.array([x[m].mean(axis=0) for m in member])
    radius = np.array([np.sqrt(squared_norm(x[m] - c).max()) for m, c in zip(member, center)])
    known, links, joined = {}, [], np.arange(groups)
    while joined.max() > 0:
        best = {}
        for g in range(groups):
            floor = np.maximum(0.0, np.sqrt(squared_norm(center - center[g])) - radius - radius[g]) * (1 - float(np.sqrt(EPS)))
            other = np.flatnonzero(joined != joined[g])
            for h in other[np.argsort(floor[other], kind="stable")].tolist():
                if floor[h]**2 >= best.get(joined[g], (np.inf,))[0]:
                    break
                key = (min(g, h), max(g, h))
                if key not in known:
                    known[key] = _closest_pair(x, member[key[0]], member[key[1]])
                link = known[key] + key
                for side in (joined[g], joined[h]):
                    if link < best.get(side, (np.inf,)):
                        best[side] = link
        for link in sorted(set(best.values())):
            u, v = joined[link[3]], joined[link[4]]
            if u != v:
                links.append(link[:3])
                joined[joined == max(u, v)] = min(u, v)
        _, joined = np.unique(joined, return_inverse=True)
    return sorted(links)


def _basins(local):
    """Steepest ascent on the neighbor graph, and the highest pass between touching basins."""
    n, k = local.index.shape
    order = np.argsort(local.radius, kind="stable")
    rank = np.empty(n, np.int64)
    rank[order] = np.arange(n)
    a, b = np.repeat(np.arange(n), k), local.index.ravel()
    late, early = np.where(rank[a] > rank[b], a, b), np.where(rank[a] > rank[b], b, a)
    best = rank.copy()
    np.minimum.at(best, late, rank[early])
    up = order[best]
    while True:
        step = up[up]
        if np.array_equal(step, up):
            break
        up = step
    p, q = up[late], up[early]
    cross = np.flatnonzero(p != q)
    late, early, p, q = late[cross], early[cross], p[cross], q[cross]
    pair = np.minimum(p, q) * n + np.maximum(p, q)
    by = np.lexsort((rank[early], rank[late], pair))
    first = by[np.r_[True, np.diff(pair[by]) > 0]] if len(by) else by
    first = first[np.lexsort((rank[early[first]], rank[late[first]]))]
    return rank, up, late[first], p[first], q[first]


def _passes(x, basin, at, p, q):
    """The passes that join all density peaks, highest first: the two cells the way leads between, and the peak on either side."""
    parent = np.arange(len(x))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    found = []
    for s, a, b in zip(at.tolist(), p.tolist(), q.tolist()):
        u, v = find(a), find(b)
        if u != v:
            parent[max(u, v)] = min(u, v)
            found.append((s, s, a, b))
    # Groups that share no neighbor meet halfway between their closest cells.
    _, label = np.unique([find(i) for i in basin.tolist()], return_inverse=True)
    if label.max() > 0:
        found += [(i, j, int(basin[i]), int(basin[j])) for _, i, j in _bridges(x, label)]
    return found


def _axis(x):
    """First principal axis of a set of points."""
    x = x - x.mean(axis=0)
    return np.linalg.eigh(x.T @ x)[1][:, -1]


class _Cells:
    """Cells in space, the variance of their noise in every coordinate up to a common factor, and the piece each belongs to so far."""

    def __init__(self, x, noise, piece, *, device="cpu"):
        self.x, self.noise, self.piece = x, noise, piece
        self._tree = None
        self._torch = None
        self._x_g = None
        self._piece_g = None
        self._own_cells = None
        if device == "cuda" and len(x) >= 8192 and cuda_array(device) is None:
            try:
                import torch

                if torch.cuda.is_available():
                    with torch.no_grad():
                        self._x_g = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64, device="cuda")
                        self._norm_g = (self._x_g * self._x_g).sum(dim=1)
                        self._piece_g = torch.as_tensor(np.ascontiguousarray(piece), dtype=torch.int64, device="cuda")
                    self._torch = torch
            except Exception:
                self._torch = self._x_g = self._norm_g = self._piece_g = None

    def relabel(self, members, label):
        self.piece[members] = label
        if self._piece_g is not None:
            with self._torch.no_grad():
                idx_g = self._torch.as_tensor(np.ascontiguousarray(members), dtype=self._torch.int64, device="cuda")
                self._piece_g[idx_g] = int(label)

    def release(self):
        self._x_g = self._norm_g = self._piece_g = self._torch = None

    @property
    def space(self):
        if self._tree is None:
            self._tree = cKDTree(self.x)
        return self._tree

    def within(self, point, squared, *, small=None):
        """Cells no farther from the point than this, closest first."""
        # For low-D tiny balls (e.g. 2D uniform disc tiny local peaks), cKDTree visits only O(small) cells vs O(n) GPU scan.
        use_gpu_within = self._x_g is not None and not (small is not None and small < 512 and self.x.shape[1] <= 4)
        if use_gpu_within:
            torch = self._torch
            with torch.no_grad():
                pt_g = torch.as_tensor(np.ascontiguousarray(point), dtype=torch.float64, device="cuda")
                pt_n2 = (pt_g * pt_g).sum()
                d2_est = self._norm_g + pt_n2 - 2.0 * torch.mv(self._x_g, pt_g)
                # Certified FP64 rounding margin on ||x||^2 + ||p||^2 - 2 x.p before exact shortlist check.
                tol = 32.0 * (self._x_g.shape[1] + 2) * EPS * (self._norm_g + pt_n2 + 1.0)
                cand = torch.nonzero(d2_est <= float(squared) + tol, as_tuple=False).view(-1)
                if cand.numel() == 0:
                    return np.empty(0, dtype=np.int64)
                diff = self._x_g[cand] - pt_g
                d2_ex = (diff * diff).sum(dim=1)
                m_ex = d2_ex <= float(squared)
                if not bool(m_ex.any()):
                    return np.empty(0, dtype=np.int64)
                keep = cand[m_ex]
                _, ord_k = torch.sort(d2_ex[m_ex], stable=True)
                return keep[ord_k].cpu().numpy()
        cells = np.array(self.space.query_ball_point(point, np.sqrt(squared) / SAME), dtype=np.int64)
        d = squared_norm(self.x[cells] - point)
        order = np.lexsort((cells, d))
        return cells[order[d[order] <= squared]]

    def reach(self, point, count, sides):
        """Squared radius of the ball around the point that holds this many cells of these pieces."""
        if self._x_g is not None:
            torch = self._torch
            with torch.no_grad():
                pt_g = torch.as_tensor(np.ascontiguousarray(point), dtype=torch.float64, device="cuda")
                pt_n2 = (pt_g * pt_g).sum()
                d2_all = self._norm_g + pt_n2 - 2.0 * torch.mv(self._x_g, pt_g)
                mask = (self._piece_g == int(sides[0])) | (self._piece_g == int(sides[1]))
                own_idx = torch.nonzero(mask, as_tuple=False).view(-1)
                d2_est = d2_all[own_idx]
                k_eff = min(int(count), int(d2_est.numel()))
                val_est = float(torch.kthvalue(d2_est, k_eff).values.item())
                tol_g = 32.0 * (self._x_g.shape[1] + 2) * EPS * (self._norm_g[own_idx] + pt_n2 + 1.0)
                below = own_idx[d2_est < val_est - tol_g]
                band = own_idx[(d2_est >= val_est - tol_g) & (d2_est <= val_est + tol_g)]
                if band.numel() > 0:
                    diff_b = self._x_g[band] - pt_g
                    d2_b = (diff_b * diff_b).sum(dim=1)
                    need = k_eff - int(below.numel())
                    if 1 <= need <= int(d2_b.numel()):
                        return float(torch.kthvalue(d2_b, need).values.item()) / SAME
                diff_f = self._x_g[own_idx] - pt_g
                d2_own = (diff_f * diff_f).sum(dim=1)
                return float(torch.kthvalue(d2_own, k_eff).values.item()) / SAME
        m = 2 * count
        while True:
            m = min(m, len(self.x))
            cells = np.atleast_1d(self.space.query(point, m)[1])
            cells = cells[np.isin(self.piece[cells], sides)]
            if len(cells) >= count or m == len(self.x):
                return squared_norm(self.x[cells[:count]] - point).max() / SAME
            m *= 2

    def look(self, i, j, k, sides, small, peaks, *, balls=None):
        """Probability that a way leads from one piece to another across the pass between cells i and j; one if the density does not dip there.

        The ball around the pass holds twice as many cells of the two pieces as the smaller one has, `small`. In it the way runs from the middle of one
        piece to the middle of the other, and the emptiest slices across it that hold none, k, 2k, 4k ... cells are found. Beside the way there may be
        other pieces, whether they fill the same space or lie apart. So a slice reaches from its own middle only as far as no cell of another piece is
        found. A volume as thick and as wide is laid on both peaks. There the way is the first principal axis of the piece in an equal ball, so that a
        bend does not matter.
        """
        from ._passes import Measurements

        frame = most = None
        for c in sides:
            if c == sides[0] and isinstance(balls, Measurements):
                few, most = balls.few, balls.most.copy()
            else:
                if frame is None:
                    query = balls.balls() if isinstance(balls, Measurements) else balls
                    frame = self._slices(i, j, k, sides, small, query, own_cells=self._own_cells)
                    if frame is None:
                        return 1.0
                    squared, lower, y, side, middle, volumes = frame
                    few = np.array([v[0] for v in volumes])
                    if most is None:
                        most = np.full(len(volumes), np.inf)
                peak = self.x[peaks[c]]
                z = lower if lower is not None and c == sides[0] else self.within(peak, squared, small=small)
                z = self.x[z[self.piece[z] == c]] - peak
                direction = _axis(z)
                from_peak = np.abs(z @ direction)
                for t, (_, half, across, _) in enumerate(volumes):
                    inner = z[from_peak <= half * SAME]
                    # The peak itself does not count.
                    number = np.count_nonzero(_across(inner - inner.mean(axis=0), direction) < across)
                    most[t] = min(most[t], number - 1)
            shown = _dip(few, np.maximum(most, 0), len(self.x), small)
            if logsumexp(shown) <= 0:
                return 1.0
        # The slice with the clearest dip shows where the way would lead. What lies between separate populations is scatter or strays, one as likely as
        # the other.
        best = int(np.argmax(shown))
        scatter = self.empty(y, side, middle, volumes[best][3])
        apart = np.logaddexp(scatter, _strays(few[best], most[best], len(self.x))) - np.log(2)
        return float(1 - expit(logsumexp(shown)) * expit(apart))

    def _slices(self, i, j, k, sides, small, balls, *, own_cells=None):
        """Positions on the way and the empty volumes at the pass."""
        point = (self.x[i] + self.x[j]) / 2
        lower = None
        if balls is None:
            if own_cells is not None:
                d_own = squared_norm(self.x[own_cells] - point)
                k_eff = min(2 * small, len(d_own))
                squared = float(np.partition(d_own, k_eff - 1)[k_eff - 1]) / SAME
            else:
                squared = self.reach(point, 2 * small, sides)
            ball = self.within(point, squared, small=small)
        else:
            squared, ball, lower = balls
        own = np.isin(self.piece[ball], sides)
        y, other, side = self.x[ball[own]] - point, self.x[ball[~own]] - point, self.piece[ball[own]] == sides[1]
        if side.all() or not side.any():
            return None
        middle = np.stack([y[~side].mean(axis=0), y[side].mean(axis=0)])
        length = np.linalg.norm(middle[1] - middle[0])
        if not length > 0:
            return None
        axis = (middle[1] - middle[0]) / length
        along, beside = (y - middle[0]) @ axis, (other - middle[0]) @ axis
        order = np.argsort(along, kind="stable")
        line, volumes, count = along[order], [], 0
        while count <= small:
            left, right = line[:-count - 1], line[count + 1:]
            wide = np.where((left + right >= 0) & (left + right <= 2 * length), right - left, 0.0)
            t = int(np.argmax(wide))
            if wide[t] > 0:
                center, few, across = None, 0, np.inf
                if count:
                    inner = y[order[t + 1:t + 1 + count]]
                    center = inner.mean(axis=0)
                    near = other[(beside > left[t]) & (beside < right[t])]
                    if len(near):
                        across = _across(near - center, axis).min() * SAME
                    few = np.count_nonzero(_across(inner - center, axis) < across)
                volumes.append((few, wide[t] / 2, across, center))
            count = 2 * count if count else k
        return (squared, lower, y, side, middle, volumes) if volumes else None

    def empty(self, y, side, middle, center):
        """Log odds of a gap on the way from the middle of one side through the middle of the emptiest slice to the middle of the other.

        Scatter carries cells over the edges of a gap no farther than the cells of either side spread along the way, and no farther than noise that
        would explain their spread across it.
        """
        stops = np.stack([middle[0], middle[1]] if center is None else [middle[0], center, middle[1]])
        way = np.diff(stops, axis=0)
        length = np.linalg.norm(way, axis=1)
        way, begin = way / np.maximum(length, np.finfo(float).tiny)[:, None], np.r_[0.0, np.cumsum(length)]
        # Every cell is taken at the closest point of the way. Cells beyond either end are not on it.
        along = [np.clip((y - a) @ w, 0.0, l) for a, w, l in zip(stops, way, length)]
        off = np.array([squared_norm(y - a - t[:, None] * w) for a, w, t in zip(stops, way, along)])
        part = np.argmin(off, axis=0)
        place = begin[part] + np.array(along)[part, np.arange(len(y))]
        count = np.bincount((place / begin[-1] * WAY)[(place > 0) & (place < begin[-1])].astype(np.int64), minlength=2 * WAY)[:2 * WAY]
        spread = []
        for z, axis in ((y[~side] - middle[0], way[0]), (y[side] - middle[1], way[-1])):
            spread.append(np.mean((z @ axis)**2))
            noise = self.noise @ axis**2
            rest = self.noise.sum() - noise
            if rest > EPS * noise:
                spread.append((squared_norm(z) - (z @ axis)**2).sum() / max(len(z) - 1, 1) * noise / rest)
        return gap(count, np.sqrt(min(spread)) / begin[-1] * WAY, np.arange(2 * WAY) < WAY) if count.any() else np.inf


def _across(off, axis):
    """Squared distance from an axis."""
    return squared_norm(off) - (off @ axis)**2


@dataclass
class Groups:
    """Density peaks joined into ever larger groups, the surest way first.

    Nodes 0 .. leaves-1 are pieces of filled space with one density peak each. Every later node joins two earlier ones, `left` and `right`, by a way that
    exists with probability `way`. `label` holds the piece of every cell, `size` the cells of every node.
    """

    label: np.ndarray
    left: np.ndarray
    right: np.ndarray
    way: np.ndarray
    size: np.ndarray

    @property
    def leaves(self):
        return len(self.size) - len(self.left)

    def pieces(self, node):
        stack, found = [node], []
        while stack:
            v = stack.pop()
            if v < self.leaves:
                found.append(v)
            else:
                stack += [int(self.left[v - self.leaves]), int(self.right[v - self.leaves])]
        return found

    def cells(self, node):
        return np.flatnonzero(np.isin(self.label, self.pieces(node)))

    def likely(self):
        """The group of every cell if every way is cut that is less likely than not."""
        group = np.arange(self.leaves)
        for v in range(self.leaves, len(self.size)):
            if self.way[v - self.leaves] >= 0.5:
                found = self.pieces(v)
                group[found] = min(found)
        return np.unique(group[self.label], return_inverse=True)[1]


def _landscape(x, k, device, near):
    if near is not None and near.packed is not None:
        from ._mesh import forest

        result = forest(near.packed, x, k)
        if result is not None:
            rank, basin, found, separate = result
            if separate is not None:
                found += [(i, j, int(basin[i]), int(basin[j])) for _, i, j in _bridges(x, separate)]
            return rank, basin, found
    rank, basin, at, p, q = _basins(neighborhood(x, k, device=device, near=near))
    return rank, basin, _passes(x, basin, at, p, q)


def _can_dip(small, n):
    return small * np.log(2) > np.log(n)


def groups(projection, *, device="cpu", near=None) -> Groups:
    """Pieces of filled space, and how surely ways lead from one to the other.

    Density peaks on the graph of log2 n neighbors are visited from the highest pass between two of them down. If a dip at the pass is less likely than
    not, its two sides are one piece. Next to a gap a cell sees one side only, and in a path filled at random a gap outlasts k spacings with probability
    2^-k, so this is the number of neighbors at which about one false cut is left in n cells. At every pass only the two pieces that meet there are
    looked at: the space between them may run through a third. `near` holds the contacts of the cells in their metric if they are known.
    """
    n = len(projection.order)
    if n < 4 or not projection.concentration:
        return Groups(np.zeros(n, dtype=np.int64), *np.zeros((2, 0), dtype=np.int64), np.zeros(0), np.array([float(n)]))
    x = projection.metric()
    k = min(n - 1, int(np.ceil(np.log2(n))))
    rank, basin, found = _landscape(x, k, device, near)
    # In these coordinates the variance of the noise is proportional to the reliability.
    cells = _Cells(x, projection.reliability[projection.reliability > 0], basin.copy(), device=device)
    by = np.argsort(basin, kind="stable")
    member = {int(basin[c[0]]): [c] for c in np.split(by, np.flatnonzero(np.diff(basin[by])) + 1)}
    count, peak, passes = {c: len(m[0]) for c, m in member.items()}, {c: c for c in member}, []
    queries = None
    if found and near is not None and near.packed is not None:
        from ._passes import Passes

        queries = Passes(near.packed.cp, x, rank, basin, found, count, _can_dip, SAME, slices=(k, _axis))
    for step, (i, j, a, b) in enumerate(found):
        # The lower peak first: it settles most cases.
        low, high = sorted((int(cells.piece[a]), int(cells.piece[b])), key=lambda c: -rank[peak[c]])
        small, way = min(count[low], count[high]), 1.0
        if _can_dip(small, n):  # fewer cells cannot show a gap
            sides = low, high
            balls = None if queries is None else queries.balls(step, cells.piece, sides, peak, count)
            cells._own_cells = np.concatenate(member[low] + member[high]) if (balls is None and count[low] + count[high] <= 4096) else None
            way = cells.look(i, j, k, sides, small, peak, balls=balls)
            cells._own_cells = None
        if way < 1:
            passes.append((way, a, b))
            continue
        less, more = sorted((low, high), key=count.get)
        cells.relabel(np.concatenate(member[less]), more)
        member[more] += member.pop(less)
        count[more] += count.pop(less)
        peak[more] = peak[high]
        peak.pop(less)

    cells.release()
    # Join the pieces again, the surest way first.
    label = np.unique(cells.piece, return_inverse=True)[1]
    size, left, right, way = np.bincount(label).tolist(), [], [], []
    node = np.arange(len(size))                                 # the largest node so far that holds a piece
    for w, a, b in sorted(passes, key=lambda t: -t[0]):
        u, v = sorted((int(node[label[a]]), int(node[label[b]])))
        node[(node == u) | (node == v)] = len(size)
        left.append(u)
        right.append(v)
        way.append(w)
        size.append(size[u] + size[v])
    return Groups(label, np.array(left, dtype=np.int64), np.array(right, dtype=np.int64), np.array(way), np.array(size, dtype=float))


def together(trees) -> Groups:
    """One forest of several trees. No way joins them."""
    leaves = np.cumsum([0] + [t.leaves for t in trees])
    inner = leaves[-1] + np.cumsum([0] + [len(t.left) for t in trees])
    new = [np.r_[a + np.arange(t.leaves), b + np.arange(len(t.left))] for t, a, b in zip(trees, leaves, inner)]
    return Groups(*(np.concatenate(v) for v in (
        [t.label + a for t, a in zip(trees, leaves)], [v[t.left] for t, v in zip(trees, new)], [v[t.right] for t, v in zip(trees, new)],
        [t.way for t in trees], [t.size[:t.leaves] for t in trees] + [t.size[t.leaves:] for t in trees])))


def averaged(forest: Groups, share, refine, *, decide=1.0):
    """Bounds on the evidence at every piece, averaged over all levels of doubt.

    At level c every way is cut that exists with a probability below c, and a piece has the evidence of the group that holds it then. The average over all
    levels from 0 to 1 leaves none to be chosen.

    B shared bits tell x = 2^B - 1 positions more apart than a group without an order has. But where many groups are looked at, some show a little by chance.
    So x counts only as far as it is shared: if the groups with at least x hold the share F of all cells, the evidence is log2(1 + x F), and a group takes
    the best of these over all x up to its own. Alone among groups without an order it pays for being singled out; among groups with as much order as its
    own it pays nothing. At any one level, the cells called wrongly are then expected to be no larger a share of those called than the mean x of a group
    without an order, however many groups there are (the e-BH rule of Wang and Ramdas, weighted by cells). `share` holds the share of the cells in every
    piece.

    `refine(node)` returns ever tighter bounds on the bits two views share inside one group, and the best estimate so far. n cells cannot be told apart by
    more than log2(n) bits, which bounds a group not looked at yet. Groups are refined until every piece is decided. Returns both bounds and the estimate.
    """
    m, total = forest.leaves, len(forest.size)
    inner = m + np.argsort(-forest.way, kind="stable")
    left, right = forest.left[inner - m], forest.right[inner - m]
    # Row r holds the groups while only the r surest ways are open: for the levels from level[r] down to level[r + 1].
    level = np.r_[1.0, forest.way[inner - m], 0.0]
    step = level[:-1] - level[1:]
    group = np.empty((len(inner) + 1, m), dtype=np.int64)
    group[0] = np.arange(m)
    for r, v in enumerate(inner):
        group[r + 1] = np.where((group[r] == left[r]) | (group[r] == right[r]), v, group[r])
    begin, end = np.zeros(total, dtype=np.int64), np.full(total, len(group))
    begin[inner] = end[left] = end[right] = 1 + np.arange(len(inner))

    def shared(bits, rows):
        more = np.exp2(bits[group[rows]]) - 1
        by = np.argsort(-more, axis=1, kind="stable")
        most = np.take_along_axis(more, by, axis=1) * np.cumsum(share[by], axis=1)
        most = np.maximum.accumulate(most[:, ::-1], axis=1)[:, ::-1]
        np.put_along_axis(more, by, most, axis=1)
        return step[rows, None] * np.log2(1 + more)

    lo, hi, best = np.zeros(total), np.where(forest.size < 4, 0.0, np.log2(np.maximum(forest.size, 1.0))), np.zeros(total)
    lower, upper = shared(lo, slice(None)), shared(hi, slice(None))
    while True:
        a, b = lower.sum(axis=0), upper.sum(axis=0)
        waiting = (a < decide) & (b >= decide) & (b - a > 1.0 / len(forest.label))
        if not waiting.any():
            return a, b, np.clip(shared(best, slice(None)).sum(axis=0), a, b)
        # The group in whose rows most is still open for the cells that wait. If their own groups are known, others decide, but none that surely shows more
        # than they do: it counts for them either way.
        open_ = (upper - lower) * waiting * forest.size[:m]
        gain = np.bincount(group.ravel(), open_.ravel(), minlength=total) * (hi > lo)
        if not gain.any():
            row = np.r_[0.0, np.cumsum(open_.sum(axis=1))]
            gain = (row[end] - row[begin]) * forest.size * (hi > lo) * (lo < hi[group[open_ > 0]].max())
        # Equal unanswered mass has no preferred component. Refining one
        # tie and exiting early gives a different estimate when reversing
        # two groups of the same size, even if both decisions agree.
        unit = max(group.shape) * EPS
        best_gain = gain.max()
        if best_gain > 0:
            tied = np.flatnonzero(gain >= best_gain * (1 - 2 * unit / (1 - unit)))
        else:
            tied = np.array([int(np.argmax(gain))])
        for v in tied:
            a, b, best[v] = refine(v)
            lo[v] = max(lo[v], a)
            hi[v] = max(lo[v], min(hi[v], b))
        rows = slice(begin[tied].min(), end[tied].max())
        lower[rows], upper[rows] = shared(lo, rows), shared(hi, rows)
