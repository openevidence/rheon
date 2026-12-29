"""How surely cells belong together.

Two halves of the components agree whenever cells fall into three or more separate groups, because both halves carry the group. Such agreement is no
order, and separate groups around an empty middle are no loop. So the density peaks are found, and at the pass between two of them two questions are
asked. Does the density dip? If it does, are the two sides apart, with nothing between them but cells that scatter or stray there, or does a way lead
across, however thin? The answers are probabilities. Whatever is said about a group is averaged over all levels of doubt at which it could be cut off.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from scipy import sparse
from scipy.fft import next_fast_len
from scipy.linalg.lapack import dptsv
from scipy.sparse.csgraph import connected_components
from scipy.special import betainc, betaln, expit, log_ndtr, logsumexp

from .device import pieces, share, upload
from .geometry import EPS, SAME, blocks, project, squared_norm
from .graph import Contacts, _closest_pair, nearest, neighborhood
from .tables import argsort, beside, counting, host, norms, numbered, on_device, scaled, sums, take, whole

WAY = 64                            # steps, at most, in which the density along the way between two groups is resolved
SQUARE_BITS = 16                    # of the whole numbers whose products are summed


def gap(count, blur, inside=None):
    """Log odds that the cells on a ring leave a gap against that they do not, if both were equally likely before the cells were seen.

    `count` holds the cells at every step of the ring. The log density along it is a random walk: it may change everywhere, but it does not jump. How
    strongly it changes is not known, so all strengths count alike on a logarithmic scale, from one that n cells cannot tell from none to one that leaves
    the steps independent. A thin stretch is a dip of the walk. A gap may begin anywhere, and widths count alike on a logarithmic scale, from the smallest
    that the cells and their scatter along the ring (standard deviation `blur`, in steps) can show to half the ring. It is empty but for the cells that
    scatter carries over its edges. If only a stretch of the ring is of interest, `inside` marks its steps. Several rings of as many steps each are the rows
    of `count`, with one `blur` each. If some cells scatter more than others, a ring has one row of counts and one `blur` for every kind.
    """
    if np.ndim(count) == 1:
        return float(gap(count[None], np.array([blur]), inside)[0])
    if np.ndim(count) == 2:
        count, blur = count[:, None], np.asarray(blur)[:, None]
    rings, kinds, steps = count.shape
    inside = np.ones(steps, dtype=bool) if inside is None else np.asarray(inside, dtype=bool)
    # The stretch is turned to the first steps. The walk around the rest of the ring is one step, as loose as it is long.
    size, first = np.count_nonzero(inside), int(np.argmax(inside & ~np.roll(inside, 1)))
    if size < 2:
        return np.full(rings, -np.inf)
    count, link = np.roll(count, -first, axis=2)[:, :, :size].astype(float), 1 / (steps - size + 1)
    share = count.sum(axis=2)
    n = share.sum(axis=1)
    begin, width = np.arange(size), np.arange(1, steps // 2 + 1)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        least = np.maximum(blur, size / share).min(axis=1)
        prior = np.where((width >= least[:, None, None]) & ((width + begin <= size) | (size == steps)), 1 / width, 0.0)
        prior = np.log(prior / prior.sum(axis=(1, 2), keepdims=True))
    odds, live = np.full(rings, -np.inf), np.flatnonzero(np.isfinite(prior).any(axis=(1, 2)))
    if not len(live):
        return odds
    count, n, prior, edge = count[live], n[live], prior[live], np.sqrt(blur[live]**2 + 1 / 12)        # scatter, and rounding to a step
    share = share[live] / n[:, None]
    # Of the cells at `place`, counted from where a gap begins, those are seen that scatter carries there over one of its edges.
    tail = log_ndtr((np.arange(-2 * steps, 2 * steps) + 0.5) / edge[:, :, None])
    # Exact periodic step survival kernel on the ring, shared by `seen` and `rise` so
    # Gibbs' inequality log(1 - p_in) + p_in <= 0 holds identically at every blur in (0, +inf):
    # 3 spatial images for edge < steps / 6 (error < 1e-9), and exact 12-mode wrapped-normal
    # Fourier series for edge >= steps / 6 (machine-exact < 1e-16 for all large blurs).
    j_bins = np.arange(steps, dtype=np.float64)
    rise_3img = np.exp(tail[:, :, 2 * steps:3 * steps]) + np.exp(tail[:, :, steps:2 * steps]) - np.exp(tail[:, :, steps - 1::-1]) - (j_bins + 0.5) / steps
    large_edge = edge >= (steps / 6.0)
    if np.any(large_edge):
        k_harm = np.arange(1, 13, dtype=np.float64)
        e_lg = edge[large_edge][:, None]
        decay = np.exp(-2.0 * (np.pi * k_harm[None, :] * e_lg / steps) ** 2) / (np.pi * k_harm[None, :])
        basis = np.sin(2.0 * np.pi * k_harm[:, None] * (j_bins[None, :] + 0.5) / steps)
        rise_space = rise_3img.copy()
        rise_space[large_edge] = 0.5 + decay @ basis
    else:
        rise_space = rise_3img
    place = np.arange(steps) - steps * (2 * np.arange(steps) + 1 >= steps + width)
    seen_1img = np.minimum(np.logaddexp(tail[:, :, place - width + 2 * steps], tail[:, :, 2 * steps - 1 - place]), 0.0)
    j_idx = np.arange(steps)[None, :]
    p_in = width / steps + rise_space[:, :, j_idx] - rise_space[:, :, (j_idx - width) % steps]
    with np.errstate(divide="ignore", invalid="ignore"):
        seen = np.where(p_in <= 0.99, np.log1p(-np.clip(p_in, 0.0, 0.99)), seen_1img)
    known = np.fft.irfft(np.einsum("ijk,ijlk->ilk", np.fft.rfft(count, steps), np.conj(np.fft.rfft(seen))), steps)[:, :, :size]
    known[np.isinf(prior)] = -np.inf
    with np.errstate(divide="ignore"):
        seen, count = np.log(np.einsum("ij,ijkl->ikl", share, np.exp(seen))) if kinds > 1 else seen[:, 0], count.sum(axis=1)
    # The others lie between two smooth steps. On a ring a step has to come down again, and does so evenly.
    rise = np.conj(np.fft.rfft(np.einsum("ij,ijk->ik", share, rise_space)))
    # Every pair of a ring and a strength is one walk. The weakest walks are the stiffest.
    many = np.ceil(np.log2(2 * steps * n) / 2).astype(int)
    ring = np.repeat(np.arange(len(n)), many)
    stiff = steps * n[ring] / 4.0**np.concatenate([np.arange(m) for m in many])
    weaker = np.where(np.r_[True, ring[1:] != ring[:-1]], np.arange(len(ring)), np.arange(len(ring)) - 1)

    def gains(row, mean):
        """Log likelihood of every gap (width, begin) against none if so many cells are expected."""
        step = np.fft.irfft(np.fft.rfft(mean, steps) * rise[ring[row]], steps)
        ends = np.lib.stride_tricks.sliding_window_view(np.concatenate((step, step), axis=1), size, axis=1)[:, 1:len(width) + 1]
        return (known[ring[row]] + (mean.sum(axis=1)[:, None, None] * (width / steps) + step[:, None, :size] - ends)).reshape(len(row), -1)

    def solve(diagonal, stiff, right):
        """Solutions for one walk after the other. They are one system, in which none knows of the others. The link between both ends is added afterwards."""
        beside = np.repeat(-stiff, size)
        beside[size - 1::size] = 0.0
        ends = np.zeros_like(diagonal)
        ends[:, 0], ends[:, -1] = 1.0, ends[:, -1] - 1.0
        diagonal = diagonal + 2 * stiff[:, None] - stiff[:, None] * abs(ends)
        pivot, _, x, _ = dptsv(diagonal.ravel(), beside[:-1], np.stack((right, ends), axis=-1).reshape(-1, 2), overwrite_d=1, overwrite_e=1)
        x, turn = x.T.reshape(2, *right.shape)
        closed = 1 + stiff * link * (turn[:, 0] - turn[:, -1])
        return (x - turn * (stiff * link * (x[:, 0] - x[:, -1]) / closed)[:, None],
                np.log(pivot).reshape(right.shape).sum(axis=1) + np.log(closed / link) - (size - 1) * np.log(stiff))

    def walk(row, f, keep=1.0):
        """Most likely log densities if the share `keep` of the cells is seen, and their log evidence but for the gap itself (Newton's method, Laplace)."""
        found, evidence, left = np.empty_like(f), np.empty(len(f)), np.arange(len(f))
        keep, own, hard = np.broadcast_to(keep, f.shape), count[ring[row]], stiff[row]
        slack = np.sqrt(EPS) * n[ring[row]]

        def value(at, part, f):
            mean, bend = part * np.exp(np.minimum(f, 700.0)), f[:, 1:] - f[:, :-1]
            return np.einsum("ij,ij->i", own[at], f) - mean.sum(axis=1) - hard[at] / 2 * (squared_norm(bend) + link * (f[:, 0] - f[:, -1])**2), mean
        best, mean = value(left, keep, f)
        while len(left):
            bend = np.diff(f, prepend=f[:, -1:], append=f[:, :1])
            bend[:, [0, -1]] *= link
            pull = own[left] - mean + hard[left, None] * (bend[:, 1:] - bend[:, :-1])
            move, volume = solve(mean, hard[left], pull)
            on = np.einsum("ij,ij->i", pull, move) > slack[left]
            if not on.all():
                done = left[~on]
                found[done], evidence[done] = f[~on], value(done, 1.0, f[~on])[0] - volume[~on] / 2
                left, f, move, best = left[on], f[on], move[on], best[on]
            step = np.ones((len(left), 1))
            new, mean = value(left, keep[left], f + move)
            while (over := new < best - slack[left]).any():
                step[over] /= 2
                new[over], mean[over] = value(left[over], keep[left[over]], f[over] + step[over] * move[over])
            f, best = f + step * move, new
        return found, evidence

    # A walk begins as the log of the counts, smoothed as far as its strength does it if they are all alike.
    level = np.repeat((n / size)[ring, None], size, axis=1)
    plain, without = walk(np.arange(len(ring)), np.log(np.maximum(level * solve(level, stiff, count[ring])[0], np.finfo(float).tiny)))
    # Expanded around any density the evidence of a gap comes out too small, so the largest value is the best. At every strength it is expanded around the
    # gap that gains most without any, and around the best one of the strength before, and from either on to better ones.
    gain = gains(np.arange(len(ring)), np.exp(plain))
    each, tried, start = without[:, None] + gain, [set() for _ in ring], np.argmax(gain, axis=1)
    while rows := [j for j, k in enumerate(start.tolist()) if k not in tried[j]]:
        j = np.array(rows)
        k, f = start[j], plain[j]
        while len(j):
            for i, g in zip(j.tolist(), k.tolist()):
                tried[i].add(g)
            f, evidence = walk(j, f, np.exp(seen[ring[j, None], (k // size)[:, None], (begin - (k % size)[:, None]) % steps]))
            gain = gains(j, np.exp(f))
            best, own = np.argmax(gain, axis=1), np.arange(len(j))
            fresh = np.array([int(b) not in tried[int(r)] for r, b in zip(j.tolist(), best.tolist())], dtype=bool)
            on = (gain[own, best] > gain[own, k] + np.sqrt(EPS) * n[ring[j]]) & fresh
            for i in np.flatnonzero(~on):
                np.maximum(each[j[i]], gain[i] + evidence[i], out=each[j[i]])
            j, k, f = j[on], best[on], f[on]
        start = np.argmax(each, axis=1)[weaker]
    each += prior.reshape(len(n), -1)[ring]
    top = each.max(axis=1)
    each = top + np.log(np.exp(each - top[:, None]).sum(axis=1))
    for i, r in enumerate(live):
        odds[r] = logsumexp(each[ring == i]) - logsumexp(without[ring == i])
    return odds


def resolution(most, *seen):
    """In how many steps, but no more than `most`, a gap is looked for. The narrowest that n cells can show if scatter carries them as far as `blur` is four
    steps wide. `seen` holds blur, in shares of the whole length, and n."""
    return min(most, next_fast_len(int(np.ceil(4 / min(max(blur, 1 / n) for blur, n in seen)))))


def _lower(few, many, share=0.5):
    """Log odds that the density in one volume is lower than in another, from the cells in both. The first has this `share` of the two.

    The counts are Poisson. If it is lower, then by a factor that may be anything between zero and one.
    """
    a, b = np.asarray(few, dtype=float), np.maximum(many, 2.0)
    with np.errstate(divide="ignore"):                          # far too many cells in the first: an underflow to no odds at all
        odds = betaln(a + 1, b - 1) + np.log(betainc(a + 1, b - 1, share)) - (a + 1) * np.log(share) - (b - 1) * np.log1p(-share)
    return np.where(np.asarray(many) > 1, odds, -np.inf)


def _dip(few, many, n, small, volumes):
    """Log odds that the density at a pass is lower than at the peaks beside it, from the cells at the pass and those in equal volumes at the lower peak:
    the share of every volume in them.

    Chance has many tries to make a difference: among n cells, volumes that hold m of them fit into n / m places, and the pass is the emptiest; the
    smaller group has `small` / m places, and the peak is the fullest. So one dip is expected among all the tries, and each of the `volumes` is as likely
    as the others to show it.
    """
    both = few + np.maximum(many, 2.0)
    return _lower(few, many) - np.log(n / both * np.maximum(small / both, 1.0) * max(volumes, 1))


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


def _bridges(x, label, *, device="cpu"):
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
                    known[key] = _closest_pair(x, member[key[0]], member[key[1]], device=device)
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


def _passes(x, basin, at, p, q, *, device="cpu"):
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
        found += [(i, j, int(basin[i]), int(basin[j])) for _, i, j in _bridges(x, label, device=device)]
    return found


def _unit(squared, bits):
    """The power of two that turns coordinates in a ball of this squared radius into whole numbers of so many bits."""
    return np.ldexp(1.0, bits - np.frexp(np.sqrt(squared))[1])


def mean_bits(n):
    """The sum of n whole numbers of so many bits is below 2^62."""
    return 62 - int(n).bit_length()


def _mean(z, unit, part=None):
    """The mean of these rows, or of those marked in `part`, in whole numbers of a unit: the same in every order and on every device."""
    return whole(z, unit, part) / ((len(z) if part is None else np.count_nonzero(part)) * unit)


def _axis(z, squared):
    """First principal axis of the points of a ball around the origin. It rests on whole numbers too: 2^21 squares of 16 bits have an exact sum in a double."""
    square, total, z = 0, 0, host(z)
    for sl in blocks(len(z), max(4, z.shape[1])):
        q = np.rint(z[sl] * _unit(squared, SQUARE_BITS))
        square, total = square + (q.T @ q).astype(np.int64), total + q.sum(axis=0).astype(np.int64)
    return principal(square, total, len(z))


def principal(square, total, n):
    """The first principal axis of n cells from the sums of the products of their coordinates and of these; or those of many sets of cells."""
    total = np.asarray(total, dtype=float)
    return np.linalg.eigh(square - total[..., :, None] * total[..., None, :] / np.asarray(n)[..., None, None])[1][..., -1]


class _Cells:
    """Cells in space, the variance of their noise in every coordinate up to a common factor, and the number of the basin of each. `own` holds how much more
    noise than the average every cell has."""

    def __init__(self, x, noise, basin, *, own=None):
        self.table, self.noise, self.basin, self.own = x, noise, basin, own
        self.basins = int(basin.max()) + 1
        self._image = self._names = self._tiles = None

    @cached_property
    def x(self):
        return host(self.table)

    def moved(self, basin):
        """The same cells in other basins."""
        new = copy(self)
        new.basin, new._names = basin, None
        return new

    def image(self, cp):
        """The coordinates and the basins on the device."""
        if self._image is None:
            self._image = upload(cp, self.table)
        if self._names is None:
            self._names = upload(cp, self.basin, np.int32)
        return self._image, self._names

    def tiles(self, cp):
        """The coordinates in an order in which cells near each other follow each other, this order, and the box around every tile of them."""
        if self._tiles is None:
            from ._near import Tree, boxes

            tree = Tree.over(cp, self.table)
            x, order = (upload(cp, self.table), counting(len(self.table))) if tree is None else (tree.x, tree.order)
            self._tiles = x, order, *boxes(cp, x)
        return self._tiles

    def within(self, point, squared):
        """Cells no farther from the point than this."""
        return np.flatnonzero(norms(self.table, center=point) <= squared)

    def ball(self, point, count, own):
        """The ball around the point that holds so many cells of the basins marked in `own`: its squared radius, and all cells in it."""
        far = norms(self.table, center=point)
        near = far[own[self.basin]]
        last = min(count, len(near)) - 1
        squared = float(np.partition(near, last)[last]) / SAME
        return squared, np.flatnonzero(far <= squared)


class _Pieces:
    """Which basins are taken for one piece so far."""

    def __init__(self, count, peak, rank):
        m = len(count)
        self.name, self.member, self.size = list(range(m)), [[b] for b in range(m)], count.tolist()
        self.peak, self.rank = peak.tolist(), rank      # the cell on top of every piece, and the order of all cells from the densest

    def join(self, a, b):
        less, more = sorted((self.name[a], self.name[b]), key=lambda u: (self.size[u], -self.rank[self.peak[u]]))
        for c in self.member[less]:
            self.name[c] = more
        self.member[more] += self.member[less]
        self.size[more] += self.size[less]


@dataclass
class Plan:
    """What the sides of these passes are if all of them join, one after the other.

    The basins are numbered so that every side is an interval: at a pass [first, middle) and [middle, last) meet, that with the lower peak first.
    """

    number: np.ndarray          # of every basin
    between: np.ndarray         # the two cells of every pass between which the way leads
    peak: np.ndarray            # the cells on top of its two sides
    size: np.ndarray            # and how many cells they have
    edge: np.ndarray            # first, middle, last

    @classmethod
    def of(cls, pieces, passes):
        names = sorted({pieces.name[c] for p in passes for c in p[2:]})
        local, m = {u: i for i, u in enumerate(names)}, len(names)
        parent, node, top, size = list(range(m)), list(range(m)), [pieces.peak[u] for u in names], [pieces.size[u] for u in names]
        tree, peak, sizes = [], [], []

        def find(u):
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        for r, (_, _, a, b) in enumerate(passes):
            low, high = find(local[pieces.name[a]]), find(local[pieces.name[b]])
            if pieces.rank[top[low]] < pieces.rank[top[high]]:
                low, high = high, low
            tree.append((node[low], node[high]))
            peak.append((top[low], top[high]))
            sizes.append((size[low], size[high]))
            less, more = (low, high) if size[low] <= size[high] else (high, low)
            parent[less] = more
            size[more] += size[less]
            node[more] = m + r
        # A stack, since a tree can be a chain, with one new piece at each pass.
        first, last, leaf = [0] * (m + len(tree)), [0] * (m + len(tree)), 0
        stack = [node[u] for u in range(m) if parent[u] == u]
        while stack:
            p = stack.pop()
            if p < m:
                first[p], last[p] = leaf, leaf + 1
                leaf += 1
            else:
                stack += tree[p - m][::-1]
        for p, (a, b) in enumerate(tree, m):
            first[p], last[p] = first[a], last[b]
        number = np.full(len(pieces.name), m)
        for i, u in enumerate(names):
            number[pieces.member[u]] = first[i]
        edge = np.array([(first[a], first[b], last[b]) for a, b in tree])
        return cls(number, np.array([p[:2] for p in passes]), np.array(peak), np.array(sizes), edge)

    def turned(self):
        """The same with the higher peak first."""
        most = int(self.number.max()) + 1
        return Plan(most - 1 - self.number, self.between, self.peak[:, ::-1], self.size[:, ::-1], most - self.edge[:, ::-1])


@dataclass
class _Line:
    """The cells in the ball around a pass, relative to its center, and the line through the middles of its two pieces."""

    squared: float
    unit: float                 # of the whole numbers in which means are taken
    y: np.ndarray               # cells of the two pieces, a table that may be on the device
    own: np.ndarray             # the variance of the noise of each, as a multiple of the average
    side: np.ndarray            # whether they are of the second one
    others: object              # gives the cells of all other pieces
    middle: np.ndarray
    axis: np.ndarray
    length: float
    on: np.ndarray              # where the cells of the two pieces are on the line
    width: float                # and their mean squared distance from it

    @cached_property
    def order(self):
        return argsort(self.on, device="cuda" if on_device(self.y) else "cpu")

    @cached_property
    def along(self):
        return self.on[self.order]

    @cached_property
    def beside(self):
        """The cells of all other pieces in the order in which they lie along the line, and where that is."""
        z = self.others()
        place = beside(z, self.axis, self.middle[0])[0]
        by = np.argsort(place, kind="stable")
        return take(z, by), place[by]

    def cut(self, count):
        """The emptiest slice across the line with so many cells of the two pieces: these, and where it begins and ends."""
        left, right = self.along[:-count - 1], self.along[count + 1:]
        wide = (right - left) * ((left + right >= 0) & (left + right <= 2 * self.length))
        t = int(np.argmax(wide))
        return (take(self.y, self.order[t + 1:t + 1 + count]), left[t], right[t]) if wide[t] > 0 else None

    def even(self, cuts, n):
        """The widest of these slices that holds nothing of the two sides. There the cells lie evenly. A slice that reaches into a side holds a thinner one that
        is emptier than chance would have it, even if this is the emptiest place among all n cells."""
        found = [t for t, cut in enumerate(cuts) if cut is not None]
        if not found:
            return None
        count = np.array([len(cuts[t][0]) for t in found])
        left, right = np.array([cuts[t][1:] for t in found]).T
        for t in range(len(found))[::-1]:
            low, high = np.maximum(left[:t], left[t]), np.minimum(right[:t], right[t])
            shared = np.maximum(np.searchsorted(self.along, high) - np.searchsorted(self.along, low, side="right"), 0)
            thin, rest = right[:t] - left[:t], right[t] - left[t] - np.maximum(high - low, 0)
            has = rest > 0
            share = np.where(has, thin / np.where(has, thin + rest, 1.0), 0.5)
            if not np.any(np.where(has, _lower(count[:t], np.where(has, count[t] - shared, 0), share), -np.inf) > np.log(n * max(t, 1))):
                return found[t]

    def slice(self, count):
        """How many cells the two volumes of this slice hold, half its width, and the squared reach of each volume."""
        found = self.cut(count)
        if found is None:
            return None
        inner, left, right = found
        other, place = self.beside
        others = other[np.searchsorted(place, left, side="right"):np.searchsorted(place, right, side="left")]
        center, here = (_mean(inner, self.unit), _crossing(inner, self.axis, self.unit)) if count else (self.middle[0], np.zeros(inner.shape[1]))
        own, near = (beside(z, self.axis, center)[1] for z in (inner, others))
        across = float(near.min()) * SAME if len(near) else np.inf
        few = np.count_nonzero(own < across), sum(np.count_nonzero(beside(z, self.axis, here)[1] < self.width) for z in (inner, others))
        return few, float(right - left) / 2, (across, self.width)


class Looks:
    """What is seen of the cells at every pass.

    The ball around the pass holds twice as many cells of the two pieces as the smaller one has. In it a line runs from the middle of one piece to the
    middle of the other, and the emptiest slices across it that hold none, k, 2k, 4k ... cells of the two are found. Beside them there may be other pieces,
    whether they fill the same space or lie apart. So the density is looked at in two ways. One volume reaches from the middle of a slice only as far as no
    cell of another piece is found. The other is as wide as the two pieces are about the line, and there all cells count, whichever piece they belong to. It
    lies where a way would cross the slice, which is not on the line if the way is bent, nor in the middle of the slice if strays lie beside it. Volumes as
    thick and as wide are laid on both peaks, where only the cells of the piece count. There the line is its first principal axis in an equal ball, so that a
    bend does not matter.
    """

    def __init__(self, cells, plan, k, *, cp=None):
        self.cells, self.plan, self.k, self.n = cells, plan, k, len(cells.table)
        self.small = plan.size.min(axis=1)
        self.batches, self.last = None, (None, None)
        if cp is not None:
            from ._passes import Passes

            # The second peak is asked for only where the density dips against the first.
            self.batches = Passes(cp, cells, plan, k), Passes(cp, cells, plan.turned(), k, most=1)

    def line(self, r):
        if self.last[0] != r:
            self.last = r, self._line(r)
        return self.last[1]

    def _line(self, r):
        x, basin, number, (first, middle, last) = self.cells.table, self.cells.basin, self.plan.number, self.plan.edge[r]
        point, count = host(take(x, self.plan.between[r])).sum(axis=0) / 2, 2 * int(self.small[r])
        found = self.batches[0].ball(r) if self.batches else None
        squared, ball = self.cells.ball(point, count, (number >= first) & (number < last)) if found is None else found
        group = number[basin[ball]]
        own = (group >= first) & (group < last)
        at, side = ball[own], group[own] >= middle
        if side.all() or not side.any():
            return None
        y, unit = _around(x, at, point), _unit(squared, mean_bits(self.n))
        middle = np.stack([_mean(y, unit, part) for part in (~side, side)])
        length = float(np.linalg.norm(middle[1] - middle[0]))
        if not length > 0:
            return None
        axis = (middle[1] - middle[0]) / length
        on, across = beside(y, axis, middle[0])
        noisy = np.ones(len(y)) if self.cells.own is None else self.cells.own[at]               # their own noise, not the mask of these cells
        return _Line(squared, unit, y, noisy, side, lambda: _around(x, ball[~own], point), middle, axis, length, on, float(across.mean()))

    def levels(self, r):
        """The numbers of cells in the slices."""
        count = [0, self.k]
        while 2 * count[-1] <= self.small[r]:
            count.append(2 * count[-1])
        return count if self.k <= self.small[r] else count[:1]

    def counts(self, r, c):
        """The cells in every volume at the pass, and in an equal one at the peak of the first (0) or second (1) piece, but for the peak itself."""
        levels = self.levels(r)
        found = self.batches[c].counts(r) if self.batches else None
        if found is not None:
            return found[0, :, :len(levels)].ravel(), found[1, :, :len(levels)].ravel()
        line = self.line(r)
        few = most = np.full((2, len(levels)), -1)
        if line is None:
            return few.ravel(), most.ravel()
        few, most = few.copy(), most.copy()
        x, (first, last) = self.cells.table, self.plan.edge[r, c:c + 2]
        peak = host(take(x, self.plan.peak[r, c:c + 1]))[0]
        z = self.batches[c].summit(r, line.squared) if self.batches else None
        if z is None:
            z = self.cells.within(peak, line.squared)
            group = self.plan.number[self.cells.basin[z]]
            z = z[(group >= first) & (group < last)]
        z = _around(x, z, peak)
        direction = _axis(z, line.squared)
        from_peak = np.abs(beside(z, direction)[0])
        for t, count in enumerate(levels):
            found = line.slice(count)
            if found is not None:
                few[:, t], half, across = found
                inner = take(z, np.flatnonzero(from_peak <= half * SAME))
                off = beside(inner, direction, _mean(inner, line.unit))[1]
                most[:, t] = [np.count_nonzero(off < a) - 1 for a in across]
        return few.ravel(), most.ravel()

    def dip(self, r):
        """Log odds that the density dips at the pass, for every volume, and the cells it holds at the pass and at the lower peak; None if it does not."""
        # Fewer cells cannot show a gap.
        if not _can_dip(self.small[r], self.n):
            return None
        most = np.inf
        for c in (0, 1):                                        # The lower peak settles most cases.
            few, many = self.counts(r, c)
            most = np.minimum(most, many)
            odds = _dip(np.maximum(few, 0), np.maximum(most, 0), self.n, self.small[r], np.count_nonzero(few >= 0))
            shown = np.where(few < 0, -np.inf, odds)
            if not logsumexp(shown) > 0:
                return None
        return shown, few, most

    def way(self, r):
        """Probability that a way leads from one piece to the other across the pass; one if the density does not dip there."""
        found = self.dip(r)
        if found is None:
            return 1.0
        # What lies between separate populations is scatter or strays, one as likely as the other. A slice that holds the gap and nothing else shows it, in that
        # of the two volumes in which the dip is clearer.
        shown, few, most = found
        line = self.line(r)
        cuts = [line.cut(count) for count in self.levels(r)]
        even = line.even(cuts, self.n)
        best = max(even, even + len(cuts), key=shown.__getitem__)
        apart = np.logaddexp(self.empty(line, cuts[even][0]), _strays(few[best], most[best], self.n)) - np.log(2)
        return float(1 - expit(logsumexp(shown)) * expit(apart))

    def empty(self, line, between):
        """Log odds of a gap between the middles of the two pieces, against a way of any width.

        A path that is not broken has an unbroken shadow on the line. But a way may be thinner than the pieces, and then their cells beside it hide it. So it
        is looked for in tubes along the line, laid through the place where the cells `between` the pieces lie closest, from as wide as these lie apart from
        each other, in steps of two, to as wide as the pieces. All widths count alike. A narrow tube could have been laid in as many places as the slice holds
        times its own cells, and somewhere among strays there is always a way: so the odds of a way are divided by that number.
        """
        center, width, found = line.middle[0], np.inf, []
        if len(between):
            center = _crossing(between, line.axis, line.unit)
            width = float(beside(between, line.axis, center)[1][_nearer(beside(between, line.axis)[1])].mean())
            width = max(width, len(center) / line.unit**2)      # The center is given in whole numbers of a unit.
        far, away = beside(line.y, line.axis, center)[1], beside(between, line.axis, center)[1]
        while True:
            near = far <= width
            found.append((*self._shadow(line, near), len(between) / max(np.count_nonzero(away <= width), 1)))
            if near.all():
                break
            width = max(2 * width, float(far[~near].min()))     # Every tube holds more cells than the one before.
        place, blur, kind, places = zip(*found)
        odds, some = np.full(len(found), np.inf), [t for t, at in enumerate(place) if len(at)]
        if some:
            kinds, sizes = max(len(blur[t]) for t in some), [np.bincount(kind[t], minlength=len(blur[t])) for t in some]
            steps = resolution(WAY, *((b, m) for t, size in zip(some, sizes) for b, m in zip(blur[t], size) if m))
            count = np.zeros((len(some), kinds, 2 * steps), dtype=np.int64)
            for i, t in enumerate(some):
                np.add.at(count[i], (kind[t], np.clip((place[t] * steps).astype(np.int64), 0, steps - 1)), 1)
            scatter = np.array([np.r_[blur[t], np.full(kinds - len(blur[t]), np.inf)] for t in some])
            odds[some] = gap(count, scatter * steps, np.arange(2 * steps) < steps)
        odds = np.minimum(odds + np.log(np.maximum(places, 1.0)), 700.0)
        return float(np.log(len(odds)) - logsumexp(-odds))

    def _shadow(self, line, near):
        """Where these cells are on the line, how far scatter carries them along it, in shares of its length, for each kind of cells, and the kind of every cell.

        Scatter carries cells over the edges of a gap no farther than the cells of either side spread along the line, and no farther than noise that would
        explain their spread across it. A cell with more noise is carried farther: cells whose variance is the same but for a factor of two are of one kind.
        """
        on, edge = line.on, (len(line.axis) + 1) / line.unit    # A knot of copies is its own middle, not between the two, whichever way that is rounded.
        between = near & (on > edge) & (on < line.length - edge)
        spread, noise = [], self.cells.noise @ line.axis**2
        rest = self.cells.noise.sum() - noise
        for side, from_middle in ((~line.side & near, on), (line.side & near, on - line.length)):
            if np.count_nonzero(side) > 1:                      # One cell tells no spread.
                level = float(np.mean(line.own[side]))
                if level <= 0.0:
                    continue
                spread.append(float(np.mean(from_middle[side]**2)) / level)
                if rest > EPS * noise:
                    spread.append(_scatter(line.y, line.axis, side) * noise / rest / level)
        own = line.own[between]
        kind = np.maximum(np.rint(np.log2(own)), 0).astype(np.int64)
        many = np.maximum(np.bincount(kind), 1)
        return on[between] / line.length, np.sqrt(min(spread, default=noise) * np.bincount(kind, own) / many) / line.length, kind


def _around(x, rows, point):
    """These cells as seen from a point."""
    if on_device(x):
        return scaled(take(x, rows), less=point, own=True)
    z = np.empty((len(rows), x.shape[1]))
    share(lambda sl: np.subtract(x[rows[sl]], point, out=z[sl]), pieces(*z.shape))
    return z


def _scatter(z, axis, part):
    """The variance of the cells marked in `part` across this axis, in all directions together."""
    count = np.count_nonzero(part)
    return float(beside(z, axis, sums(z, weight=part.astype(float)) / count)[1][part].sum()) / max(count - 1, 1)


def _crossing(z, axis, unit):
    """Where a way crosses a slice: the mean of those of its cells that are nearer to the line through the pass than they are on average."""
    return _mean(z, unit, _nearer(beside(z, axis)[1]))


def _nearer(off):
    """Which are no farther than all are on average. Of copies of one cell rounding can put all beyond their mean, but the nearest is never farther."""
    return off <= max(off.mean(), off.min())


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

    @property
    def close(self):
        """How close bounds on the bits of every node have to be: two standard errors to either side of the best estimate that n cells allow. What one cell tells
        about two normal views that share so many bits varies by sqrt(1 - 4^-bits) log2(e), which is 1.25 for a single bit."""
        return 4 * np.sqrt(3 / 4) * np.log2(np.e) / np.sqrt(self.size)

    @property
    def entropy(self):
        """The entropy of the pieces inside every node given that its own merge is open, each earlier merge counted by its `way`."""
        m = self.leaves
        places = np.zeros(len(self.size))
        places[:m] = np.bincount(self.label, minlength=m)
        mean, given = np.zeros(len(self.size)), np.zeros(len(self.size))
        for q, (one, two, w) in enumerate(zip(self.left, self.right, self.way)):
            v = m + q
            places[v] = places[one] + places[two]
            if places[v] > 0:
                p = places[one] / places[v]
                step = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p)) if 0.0 < p < 1.0 else 0.0
                sub = (places[one] * mean[one] + places[two] * mean[two]) / places[v]
                mean[v] = sub + w * step
                given[v] = sub + step
        return given

    def guessed(self, known):
        """For every node what is known of it, or else of the smallest one that holds it, or if there is none of the largest inside that. NaN is not known."""
        held, inside = known.copy(), known.copy()
        span = np.where(np.isnan(known), -1.0, self.size)
        joined = list(zip(range(self.leaves, len(self.size)), self.left, self.right))
        for v, *both in reversed(joined):
            for u in both:
                if np.isnan(held[u]):
                    held[u] = held[v]
        for v, one, two in joined:
            if np.isnan(inside[v]):
                pick = one if (span[one], -one) >= (span[two], -two) else two
                span[v], inside[v] = span[pick], inside[pick]
        out = np.where(np.isnan(held), inside, held)
        for v, *both in reversed(joined):
            for u in both:
                if np.isnan(out[u]):
                    out[u] = out[v]
        return np.nan_to_num(out)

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
                found += [(i, j, int(basin[i]), int(basin[j])) for _, i, j in _bridges(host(x), separate, device=device)]
            return rank, basin, found
    x = host(x)
    rank, basin, at, p, q = _basins(neighborhood(x, k, device=device, near=near))
    return rank, basin, _passes(x, basin, at, p, q, device=device)


def _can_dip(small, n):
    return small * np.log(2) > np.log(n)


def _vote(label, index, squared, own):
    """The label with the largest share of these neighbors, weighted by inverse squared distances. If others have as much, the own one stays."""
    near, weight = label[index], 1 / np.maximum(squared, np.finfo(float).tiny)
    share = np.einsum("ij,ikj->ik", weight, near[:, :, None] == near[:, None, :])
    best, at = share.argmax(axis=1), np.arange(len(near))
    return np.where(share[at, best] * SAME > np.sum(weight * (near == own[:, None]), axis=1), near[at, best], own)


def _settled(x, label, device, near=None):
    """The piece of every cell, given that of the peak it climbs to.

    Between pieces that is often the wrong one, and then a cell lies in the middle of the way between two others. So a cell with a neighbor in another piece
    goes to the piece with the largest share of its nearest cells.
    """
    k = min(len(x) - 1, int(np.ceil(np.log2(len(x)))))
    index, squared = nearest(x, k, device=device) if near is None else near.prefix(x, k)
    border = np.flatnonzero(np.any(label[index] != label[:, None], axis=1))
    new = label.copy()
    for sl in blocks(len(border), k * k):
        cells = border[sl]
        new[cells] = _vote(label, index[cells], squared[cells], label[cells])
    return new


def _own_noise(projection):
    """The variance of the noise of every cell as a multiple of the average; None if nothing tells it.

    It is read from the axes that hold little else: all but the first two, each the less the more it holds. A sum of squares over few axes varies by chance as
    well, and what else they hold says nothing about noise. So it counts only as far as it varies more than by chance, and as far as it is noise.
    """
    v, noise, x = projection.values, projection.noise, projection.scores
    if not noise > 0 or len(v) < 3:
        return None
    weight = np.where(v > 0.0, np.minimum(1.0, noise / np.where(v > 0.0, v, noise))**2 / np.maximum(v, noise), 0.0)
    weight[:2] = 0.0
    power, energy = weight * v, norms(x, weight)
    mean, spread = energy.mean(), energy.var()
    if not spread > 0:
        return None
    sure = max(0.0, 1 - 2 * float(power @ power) / spread) * float(weight @ np.minimum(v, noise) / power.sum())
    return 1 + sure * (energy / mean - 1)


def _groups_level(projection, *, device="cpu", near=None) -> Groups:
    """Single-level density peaks and pass probabilities in ``projection.metric()``."""
    n = len(projection.order)
    if n < 4 or not projection.concentration:
        return Groups(np.zeros(n, dtype=np.int64), *np.zeros((2, 0), dtype=np.int64), np.zeros(0), np.array([float(n)]))
    x = projection.metric()
    k = min(n - 1, int(np.ceil(np.log2(n))))
    rank, basin, found = _landscape(x, k, device, near)
    roots, basin, count = numbered(basin)
    m, way = len(roots), np.ones(len(found))
    if m > 1:
        found = np.column_stack((np.array(found)[:, :2], np.searchsorted(roots, np.array(found)[:, 2:]))).tolist()
        # In these coordinates the variance of the noise is proportional to the reliability.
        cells = _Cells(x, projection.reliability[projection.reliability > 0], basin, own=_own_noise(projection))
        pieces, cp = _Pieces(count, roots, rank), None if near is None or near.packed is None else near.packed.cp

        def looks(passes):
            return Looks(cells, Plan.of(pieces, passes), k, cp=cp)

        planned, begin, dips = looks(found), 0, []
        for r, p in enumerate(found):
            # After a dip a side can be a part of what was planned, and is it if it is smaller. Then all passes that are left are planned again.
            if planned.plan.size[r - begin].sum() != sum(pieces.size[pieces.name[c]] for c in p[2:]):
                planned, begin = looks(found[r:]), r
            if planned.dip(r - begin) is None:
                pieces.join(*p[2:])
            else:
                dips.append(r)
        # Up to now many cells beside a way belonged to one of its sides without being joined to it. So every pass that is left is looked at again, each by
        # itself, between pieces that are complete.
        if dips:
            basin, name = _settled(x, np.array(pieces.name)[basin], device, near), np.unique(pieces.name)
            basin[np.array(pieces.peak)[name]] = name           # No piece loses its peak, so none is left without a cell.
            cells, pieces.size = cells.moved(basin), np.bincount(basin, minlength=m).tolist()
        for r in dips:
            way[r] = looks([found[r]]).way(0)
        if cp is not None:
            from .device import release_unused

            planned = cells = None                              # the cells on the device
            release_unused()
    # Join the pieces again, the surest way first.
    sure = [p[2:] for p, w in zip(found, way) if w == 1]
    a, b = np.array(sure, dtype=np.int64).reshape(-1, 2).T
    part = connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(m, m)), directed=False)[1]
    label = part[basin]
    size, left, right, ways = np.bincount(label).tolist(), [], [], []
    node = np.arange(len(size))                                 # the largest node so far that holds a piece
    for r in np.argsort(-way, kind="stable").tolist():
        if way[r] < 1:
            u, v = sorted(int(node[part[c]]) for c in found[r][2:])
            node[(node == u) | (node == v)] = len(size)
            left.append(u)
            right.append(v)
            ways.append(way[r])
            size.append(size[u] + size[v])
    return Groups(label, np.array(left, dtype=np.int64), np.array(right, dtype=np.int64), np.array(ways), np.array(size, dtype=float))


@dataclass
class _SubspaceFrame:
    proj: object
    visits: np.ndarray | None
    g: Groups
    r_cut: int
    roots: list
    next_grp: int
    subs: list
    parent: tuple | None = None


def _likely_roots(g: Groups) -> tuple[int, list[int]]:
    """Return ``(r_cut, roots)`` for the maximal connected ``way >= 0.5`` subtrees of ``g``."""
    m = g.leaves
    r_cut = m - (int(g.likely().max(initial=0)) + 1)
    is_child = np.zeros(m + r_cut, dtype=bool)
    for q in range(r_cut):
        is_child[int(g.left[q])] = True
        is_child[int(g.right[q])] = True
    return r_cut, [int(v) for v in range(m + r_cut) if not is_child[v]]


def _subtree_merges(g: Groups, root_v: int) -> list[int]:
    """Return internal merge indices ``q`` strictly under ``root_v`` in bottom-up order."""
    m = g.leaves
    if root_v < m:
        return []
    stack, found = [root_v], []
    while stack:
        v = stack.pop()
        if v >= m:
            q = v - m
            found.append(q)
            stack.append(int(g.left[q]))
            stack.append(int(g.right[q]))
    found.sort()
    return found


def _splice_likely_subtrees(g0: Groups, r_cut: int, roots: list[int], sub_trees: list[tuple[np.ndarray, Groups | None]]) -> Groups:
    """Splice refined ``likely()`` maximal subtrees into ``g0``, preserving unsplit ``way >= 0.5`` subtrees verbatim."""
    n, m0 = len(g0.label), g0.leaves
    new_label = np.empty(n, dtype=np.int64)
    leaf_sizes: list[float] = []
    cur_leaf = 0
    leaf_map: dict[int, int] = {}
    sub_leaf_off: list[int] = []
    unsplit_merges: list[list[int]] = []

    for k, root_v in enumerate(roots):
        cells_k, st = sub_trees[k]
        sub_leaf_off.append(cur_leaf)
        if st is None:
            orig_lvs = sorted(g0.pieces(root_v))
            for ol in orig_lvs:
                leaf_map[ol] = cur_leaf
                new_label[g0.label == ol] = cur_leaf
                leaf_sizes.append(float(g0.size[ol]))
                cur_leaf += 1
            unsplit_merges.append(_subtree_merges(g0, root_v))
        else:
            new_label[cells_k] = cur_leaf + st.label
            for slf in range(st.leaves):
                leaf_sizes.append(float(st.size[slf]))
            cur_leaf += st.leaves
            unsplit_merges.append([])

    m_tot = cur_leaf
    left_list: list[int] = []
    right_list: list[int] = []
    way_list: list[float] = []
    inner_sizes: list[float] = []
    root_rep: dict[int, int] = {}

    for k, root_v in enumerate(roots):
        _, st = sub_trees[k]
        if st is None:
            qs = unsplit_merges[k]
            if not qs:
                root_rep[root_v] = leaf_map[root_v]
            else:
                q_map: dict[int, int] = {}
                for q in qs:
                    lu, ru = int(g0.left[q]), int(g0.right[q])
                    um = leaf_map[lu] if lu < m0 else q_map[lu - m0]
                    vm = leaf_map[ru] if ru < m0 else q_map[ru - m0]
                    node_id = m_tot + len(left_list)
                    q_map[q] = node_id
                    left_list.append(min(um, vm))
                    right_list.append(max(um, vm))
                    way_list.append(float(g0.way[q]))
                    inner_sizes.append(float(g0.size[m0 + q]))
                root_rep[root_v] = q_map[root_v - m0]
        else:
            off_l = sub_leaf_off[k]
            off_in = m_tot + len(left_list)
            for q in range(len(st.left)):
                lu, ru = int(st.left[q]), int(st.right[q])
                um = (off_l + lu) if lu < st.leaves else (off_in + (lu - st.leaves))
                vm = (off_l + ru) if ru < st.leaves else (off_in + (ru - st.leaves))
                left_list.append(min(um, vm))
                right_list.append(max(um, vm))
                way_list.append(float(st.way[q]))
                inner_sizes.append(float(st.size[st.leaves + q]))
            root_rep[root_v] = m_tot + len(left_list) - 1

    outer_base = m_tot + len(left_list)
    for q in range(r_cut, len(g0.left)):
        lu, ru = int(g0.left[q]), int(g0.right[q])
        um = root_rep[lu] if lu < m0 + r_cut else (outer_base + (lu - (m0 + r_cut)))
        vm = root_rep[ru] if ru < m0 + r_cut else (outer_base + (ru - (m0 + r_cut)))
        left_list.append(min(um, vm))
        right_list.append(max(um, vm))
        way_list.append(float(g0.way[q]))
        inner_sizes.append(float(g0.size[m0 + q]))

    left_arr = np.array(left_list, dtype=np.int64)
    right_arr = np.array(right_list, dtype=np.int64)
    way_arr = np.array(way_list, dtype=np.float64)
    for q in range(len(way_arr)):
        lu, ru = int(left_arr[q]), int(right_arr[q])
        if lu >= m_tot:
            way_arr[q] = min(way_arr[q], way_arr[lu - m_tot])
        if ru >= m_tot:
            way_arr[q] = min(way_arr[q], way_arr[ru - m_tot])
    topo_ord = np.lexsort((np.arange(len(way_arr)), -way_arr))
    old_to_new = np.arange(m_tot + len(way_arr), dtype=np.int64)
    for new_q, old_q in enumerate(topo_ord):
        old_to_new[m_tot + int(old_q)] = m_tot + new_q
    new_left = np.empty_like(left_arr)
    new_right = np.empty_like(right_arr)
    new_way = way_arr[topo_ord]
    new_inner_sizes = [inner_sizes[int(oq)] for oq in topo_ord]
    for new_q, old_q in enumerate(topo_ord):
        u_n = int(old_to_new[left_arr[int(old_q)]])
        v_n = int(old_to_new[right_arr[int(old_q)]])
        new_left[new_q] = min(u_n, v_n)
        new_right[new_q] = max(u_n, v_n)
    return Groups(new_label, new_left, new_right, new_way, np.array(leaf_sizes + new_inner_sizes, dtype=np.float64))


def groups(projection, *, device="cpu", near=None, visits=None) -> Groups:
    """Pieces of filled space, and how surely ways lead from one to the other.

    Density peaks on the graph of log2 n neighbors are visited from the highest pass between two of them down. If a dip at the pass is less likely than
    not, its two sides are one piece. Whenever multiple ``likely()`` pieces emerge, each maximal connected subtree is re-projected into its own local
    subspace via ``project`` and refined iteratively whenever ``likely()`` resolves further separated sub-populations masked by inter-lineage variance.
    """
    g_root = _groups_level(projection, device=device, near=near)
    if g_root.likely().max(initial=0) == 0:
        return g_root

    r_cut0, roots0 = _likely_roots(g_root)
    stack = [_SubspaceFrame(projection, visits, g_root, r_cut0, roots0, 0, [None] * len(roots0), None)]
    out_root = g_root
    while stack:
        fr = stack[-1]
        if fr.next_grp < len(fr.roots):
            k_idx = fr.next_grp
            fr.next_grp = k_idx + 1
            cells_k = fr.g.cells(fr.roots[k_idx])
            vis_k = None if fr.visits is None else fr.visits[cells_k]
            sub_p = project(take(fr.proj.scores, cells_k), visits=vis_k, device=device)
            sub_near = (
                Contacts.shared(sub_p.metric(), device=device)
                if device == "cuda" and len(cells_k) >= 4 and sub_p.scores.shape[1] and sub_p.concentration
                else None
            )
            sub_g = _groups_level(sub_p, device=device, near=sub_near)
            del sub_near
            if sub_g.likely().max(initial=0) > 0:
                sub_vis = None if vis_k is None else vis_k[sub_p.order]
                rc_s, rt_s = _likely_roots(sub_g)
                stack.append(_SubspaceFrame(sub_p, sub_vis, sub_g, rc_s, rt_s, 0, [None] * len(rt_s), (fr, k_idx, cells_k, sub_p)))
            else:
                fr.subs[k_idx] = (cells_k, None)
        else:
            stack.pop()
            assembled = _splice_likely_subtrees(fr.g, fr.r_cut, fr.roots, fr.subs) if any(st is not None for _, st in fr.subs) else fr.g
            if fr.parent is None:
                out_root = assembled
            else:
                p_fr, p_k, p_cells, sub_p = fr.parent
                lbl_mapped = sub_p.inverse_rows(assembled.label)
                p_fr.subs[p_k] = (p_cells, Groups(lbl_mapped, assembled.left, assembled.right, assembled.way, assembled.size))
    return out_root


def together(trees) -> Groups:
    """One forest of several trees. No way joins them."""
    leaves = np.cumsum([0] + [t.leaves for t in trees])
    inner = leaves[-1] + np.cumsum([0] + [len(t.left) for t in trees])
    new = [np.r_[a + np.arange(t.leaves), b + np.arange(len(t.left))] for t, a, b in zip(trees, leaves, inner)]
    return Groups(*(np.concatenate(v) for v in (
        [t.label + a for t, a in zip(trees, leaves)], [v[t.left] for t, v in zip(trees, new)], [v[t.right] for t, v in zip(trees, new)],
        [t.way for t in trees], [t.size[:t.leaves] for t in trees] + [t.size[t.leaves:] for t in trees])))


def averaged(forest: Groups, share, refine, time=None, *, decide=1.0):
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
    more than log2(n) bits, which bounds a group not looked at yet. Groups are refined until every piece is decided, or its bounds are as close as the bits of
    all its groups can be known (`Groups.close`), those first that may tell most for the `time(node)` that it takes. Returns both bounds and the estimate, in
    which a group that was never looked at shows as much as its nearest relative (`Groups.guessed`).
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

    close = step @ forest.close[group]
    lo, hi = np.zeros(total), np.where(forest.size < 4, 0.0, np.log2(np.maximum(forest.size, 1.0)))
    best = np.where(hi > 0, np.nan, 0.0)        # not looked at yet
    lower, upper = shared(lo, slice(None)), shared(hi, slice(None))
    while True:
        a, b = lower.sum(axis=0), upper.sum(axis=0)
        waiting = (a < decide) & (b >= decide) & (b - a > close)
        if not waiting.any():
            return a, b, np.clip(shared(forest.guessed(best), slice(None)).sum(axis=0), a, b)
        # The group in whose rows most is still open for the cells that wait. If their own groups are known, others decide, but none that surely shows more
        # than they do: it counts for them either way.
        open_ = (upper - lower) * waiting * forest.size[:m]
        gain = np.bincount(group.ravel(), open_.ravel(), minlength=total) * (hi > lo)
        if not gain.any():
            row = np.r_[0.0, np.cumsum(open_.sum(axis=1))]
            gain = (row[end] - row[begin]) * forest.size * (hi > lo) * (lo < hi[group[open_ > 0]].max())
        if time is not None:
            gain[gain > 0] /= [time(v) for v in np.flatnonzero(gain > 0)]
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
