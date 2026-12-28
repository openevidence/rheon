"""Exact nearest neighbors on the host, by a search tree or by matrix products."""
from __future__ import annotations

import threading

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .device import share
from .geometry import squared_norm

LEAF, LOOK = 32, 256        # cells in a leaf of a search tree, and cells that ask it at a time
SIDE, WIDE = 512, 2048      # cells that ask for products at a time, and cells that they look at at a time: a million products are worth the calls for them
SOME = 4096                 # cells in the sample at most
SPACE = 1 << 30             # bytes for all finds at the same time
UNIT = 2.0**-24             # of rounding in single precision


def by_tree(x, count, query, tree):
    """The nearest cells of every row and the squares of their distances, those as far as each other by their index."""
    own, m = query is None, len(x if query is None else query)
    index, square = np.empty((m, count), np.int64), np.empty((m, count))

    n_ref = len(x)

    def look(rows):
        q_blk = x[rows] if own else query[rows]
        k_ask = count + int(own)
        distance, name = (a.reshape(len(rows), -1) for a in tree.query(q_blk, k=k_ask))
        bad = bool(np.any((name >= n_ref) | ~np.isfinite(distance)))
        if bad:
            bad_pos = np.flatnonzero(np.any((name >= n_ref) | ~np.isfinite(distance), axis=1))
            q_bad = q_blk[bad_pos]
            peak = max(float(np.max(np.abs(q_bad))), float(np.max(np.abs(x))) if x.size else 1.0)
            scale = float(np.ldexp(1.0, int(np.frexp(peak)[1]))) if (peak > 0.0 and np.isfinite(peak)) else 1.0
            d2_sc = cdist(q_bad / scale, x / scale, "sqeuclidean")
            names_all = np.broadcast_to(np.arange(n_ref, dtype=np.int64), d2_sc.shape)
            by = np.lexsort((names_all, d2_sc))
            name[bad_pos] = np.take_along_axis(names_all, by, axis=1)[:, :k_ask]
            with np.errstate(over="ignore"):
                distance[bad_pos] = np.sqrt(np.take_along_axis(d2_sc, by, axis=1)[:, :k_ask]) * scale
        same = np.flatnonzero((distance[:, 1:] == distance[:, :-1]).any(axis=1))
        name[same] = np.take_along_axis(name[same], np.lexsort((name[same], distance[same])), axis=1)
        if own:
            keep = name != rows[:, None]
            keep[:, -1] &= keep.sum(axis=1) <= count
            distance, name = (a[keep].reshape(len(rows), count) for a in (distance, name))
        with np.errstate(over="ignore"):
            index[rows], square[rows] = name, distance**2
    # Cells that are near each other look into the same leaves.
    share(look, np.split(tree.indices if own else np.arange(m), np.arange(LOOK, m, LOOK)))
    return index, square


class Products:
    """All cells, and those that ask for their neighbors, ready for products in single precision.

    The product for two cells is half the square of their distance. Every one that asks has a radius, and all products within it are its finds. Those that may
    be among the nearest, with all rounding, are measured exactly. If there are as many as were asked for within the radius, none is missed. If not, it is
    looked for again within a larger one. A sample of all cells tells the first radius: so many of them are within it that hardly ever fewer than `most` of
    all cells are.

    If the cells themselves ask, a product serves both of them. Cells that ask at the same time are near each other, in the order of a tree, and all are seen
    from their middle: so rounding is small where the neighbors are, however far all other cells lie. Only few and long calls are made, since the cores wait
    for each other between them.
    """

    def __init__(self, x, count, rank, query, tree):
        n, d = x.shape
        # A cell that asks finds itself as well.
        self.own = query is None
        self.count, self.rank, self.most = count + self.own, rank + self.own, max(count, rank) + self.own
        self.order = np.arange(n) if tree is None else tree.indices
        self.x = x[self.order]
        self.middle = self.x.mean(axis=0)
        shift = self.x - self.middle
        peak = float(np.max(np.abs(shift))) or 1.0
        self.unit = peak * float(np.sqrt(np.max(squared_norm(shift / peak)))) or 1.0
        self._pow2 = float(np.ldexp(1.0, int(np.frexp(self.unit)[1]))) if (self.unit > 0.0 and np.isfinite(self.unit)) else 1.0
        self.near = self._seen(self.x)
        self.gamma = 2 * (d + 4) * UNIT
        self.asking = self.order if self.own else np.arange(len(query)) if len(query) <= SIDE else cKDTree(query, leafsize=LEAF).indices
        self.query = self.x if self.own else query[self.asking]
        self.seen = self.near if self.own else self._seen(self.query)
        # No cell is farther than 1 from the middle of all, but those that only ask may be.
        with np.errstate(over="ignore", invalid="ignore"):
            self.away = np.ones(len(self.seen)) if self.own else np.maximum(np.linalg.norm((self.query - self.middle) / self.unit, axis=1), 1.0)
        step = max(8, -(-n // SOME))
        self.sample = self.near[step // 2::step]
        self.blocks = [slice(a, min(a + WIDE, n)) for a in range(0, n, WIDE)]
        self.low, self.high = (f.reduceat(self.near, np.arange(0, n, WIDE)) for f in (np.minimum, np.maximum))
        self.kept = threading.local()

    def _seen(self, x):
        with np.errstate(over="ignore", invalid="ignore"):
            return np.ascontiguousarray((x - self.middle) / self.unit, dtype=np.float32)

    def _buffer(self, name, shape, dtype):
        """A table that this thread uses again and again."""
        size, held = int(np.prod(shape)), getattr(self.kept, name, None)
        if held is None or len(held) < size:
            held = np.empty(size, dtype)
            setattr(self.kept, name, held)
        return held[:size].reshape(shape)

    # Rounding: if two cells are no farther than `off` and `off` + r from the middle of those that ask, and the one that asks is `away` from the middle of all,
    # the distance r changes by no more than `_shift`, and half its square by no more than `_margin` in a product.
    def _shift(self, radius, off, away):
        return 2 * UNIT * (1 + away + off + radius)

    def _margin(self, radius, off):
        return self.gamma * (2 * off + radius)**2

    def _bound(self, radius, off, away=1.0):
        """The largest product of a pair no farther than this radius."""
        bound = (radius + self._shift(radius, off, away))**2 / 2 + self._margin(radius, off)
        return np.minimum(bound * (1 + 4 * UNIT), np.finfo(np.float32).max).astype(np.float32)

    @staticmethod
    def _left(z):
        """Those that ask as the left side of products, seen from their middle; how far they are from it; and the middle."""
        center = (z.min(axis=0) + z.max(axis=0)) / 2
        out = np.empty((len(z), z.shape[1] + 2), np.float32)
        np.subtract(center, z, out=out[:, :-2])
        half = squared_norm(out[:, :-2]) / 2
        out[:, -2], out[:, -1] = half, 0.5
        return out, np.sqrt(2 * half.astype(np.float64)), center

    def _products(self, left, cells, center):
        """Half the squares of all distances between those that ask and these cells."""
        right = self._buffer("right", (len(cells), cells.shape[1] + 2), np.float32)
        np.subtract(cells, center, out=right[:, :-2])
        right[:, -2] = 1
        np.einsum("ij,ij->i", right[:, :-2], right[:, :-2], out=right[:, -1])
        return np.matmul(left, right.T, out=self._buffer("table", (len(left), len(cells)), np.float32))

    def _finds(self, table, level):
        """The places in a table where a product is no larger than the level of its row or of its column."""
        return np.flatnonzero(np.less_equal(table, level, out=self._buffer("mask", table.shape, bool)))

    def _reached(self, z, radius):
        """The blocks that have cells within a radius of these."""
        gap = np.maximum(np.maximum(self.low - z.max(axis=0), z.min(axis=0) - self.high), 0)
        return np.flatnonzero(np.sqrt(squared_norm(gap)) <= radius * (1 + 1e-6) + 16 * UNIT)

    def _guess(self, rows, rank):
        """The radius within which so many cells of the sample are, or somewhat more: its smallest products are looked for among the smallest of groups."""
        some = self.sample
        if 2 * rank >= len(some):
            return np.full(len(rows), np.inf)
        left, _, center = self._left(self.seen[rows])
        table, groups = self._products(left, some, center), max(64, 16 * (rank + 1))
        if 2 * groups <= len(some):
            table = table[:, :len(some) // groups * groups].reshape(len(rows), -1, groups).min(axis=1)
        return np.sqrt(2 * np.maximum(np.partition(table, rank, axis=1)[:, rank], 0).astype(np.float64))

    def _measure(self, rows, hit, cells):
        """The exact squares of the distances from these rows to the cells of a table that are hit, one beside the other, and these cells."""
        size = np.count_nonzero(hit, axis=1)
        there = np.arange(int(size.max(initial=1))) < size[:, None]
        cell = np.zeros(there.shape, np.int64)
        cell[there] = cells[hit]
        far = self._buffer("far", (*cell.shape, self.x.shape[1]), np.float64)
        np.take(self.x, cell, axis=0, out=far, mode="clip")
        far -= self.query[rows, None]
        far /= self._pow2
        return np.where(there, np.einsum("ijk,ijk->ij", far, far), np.inf), np.where(there, self.order[cell], len(self.x))

    def _nearest(self, rows, who, cell, value, radius, off):
        """The nearest of all finds of these rows, those as far as each other by their index, and the square of the distance asked for by its number. `who`
        tells the row of every find."""
        m, count = len(rows), self.count
        index, square, last = np.full((m, count), len(self.x), np.int64), np.full((m, count), np.inf), np.full(m, np.inf)
        size, by, away = np.bincount(who, minlength=m), np.argsort(who, kind="stable"), self.away[rows]
        cell, value, start = cell[by], value[by], np.cumsum(size) - size
        radius = np.minimum(radius, 1 + away)       # nothing is farther
        shift, margin = self._shift(radius, off, away), self._margin(radius, off)
        by, end = np.argsort(size, kind="stable"), m
        while end:
            # Rows with about as many finds, as many as a table in the cache has room for.
            width = int(size[by[end - 1]])
            if not width:
                break
            begin = max(0, end - max(16, (1 << 18) // width))
            some, end = by[begin:end], begin
            there = np.arange(width) < size[some, None]
            table, cells = np.full(there.shape, np.inf, np.float32), np.zeros(there.shape, np.int32)
            at = np.repeat(start[some] - np.r_[0, np.cumsum(size[some])[:-1]], size[some]) + np.arange(size[some].sum())
            table[there], cells[there] = value[at], cell[at]
            level = np.partition(table, sorted({min(number, width) - 1 for number in (count, self.rank)}), axis=1)

            def window(number):
                """The products between which that of the find with this number lies, whatever rounding did to all of them."""
                middle = level[:, min(number, width) - 1].astype(np.float64)
                far = np.sqrt(2 * (middle + margin[some])) + shift[some]
                near = np.maximum(np.sqrt(2 * np.maximum(middle - margin[some], 0)) - 2 * shift[some], 0)**2 / 2 - margin[some]
                return (near * (1 - 4 * UNIT * np.sign(near))).astype(np.float32)[:, None], self._bound(far, off, away[some])[:, None]
            exact, name = self._measure(rows[some], table <= window(count)[1], cells)
            by_ = np.argsort(exact, axis=1)
            near = np.take_along_axis(exact, by_, axis=1)
            same = np.flatnonzero(((near[:, 1:] == near[:, :-1]) & np.isfinite(near[:, 1:])).any(axis=1))
            by_[same] = np.lexsort((name[same], exact[same]))
            w = min(count, exact.shape[1])
            with np.errstate(over="ignore", under="ignore"):
                u2 = self._pow2 * self._pow2
                square[some, :w] = near[:, :w] * u2
            index[some, :w] = np.take_along_axis(name, by_, axis=1)[:, :w]
            if self.rank <= count:
                last[some] = square[some, self.rank - 1]
            else:
                low, high = window(self.rank)
                nearer, enough = np.count_nonzero(table < low, axis=1), np.flatnonzero(size[some] >= self.rank)
                exact = np.sort(self._measure(rows[some], (table >= low) & (table <= high), cells)[0], axis=1)
                with np.errstate(over="ignore", under="ignore"):
                    last[some[enough]] = exact[enough, self.rank - 1 - nearer[enough]] * u2
        return index, square, last

    def _alone(self, rows, radius):
        """`_nearest` for rows that look at all cells within their radius themselves."""
        z = self.seen[rows]
        left, off, center = self._left(z)
        level, finds = self._bound(radius, off, self.away[rows])[:, None], [(np.empty(0, np.uint16), np.empty(0, np.int32), np.empty(0, np.float32))]
        for b in self._reached(z, radius.max()):
            block = self.blocks[b]
            table = self._products(left, self.near[block], center)
            who, cell = np.divmod(self._finds(table, level), table.shape[1])
            finds.append((who.astype(np.uint16), (cell + block.start).astype(np.int32), table[who, cell]))
        return self._nearest(rows, *map(np.concatenate, zip(*finds)), radius, off.max())

    def _together(self, parts, radius):
        """`_alone` for all cells, block by block. Every product serves both of its cells."""
        finds, reach, off = [[] for _ in self.blocks], np.array([radius[block].max() for block in self.blocks]), np.zeros(len(parts))

        def add(b, who, cell, value):
            finds[b].append(((who - self.blocks[b].start).astype(np.uint16), cell.astype(np.int32), value))

        def pairs(k):
            rows = parts[k]
            first, after, home, z = rows[0], rows[-1] + 1, rows[0] // WIDE, self.near[rows]
            left, away, center = self._left(z)
            mine, off[k] = self._bound(radius[rows], away)[:, None], away.max()
            for b in self._reached(z, np.maximum(radius[rows].max(), reach)):
                if b < home:
                    continue
                begin, end = max(first, self.blocks[b].start), self.blocks[b].stop
                table = self._products(left, self.near[begin:end], center)
                who, cell = np.divmod(self._finds(table, mine), end - begin)
                add(home, who + first, cell + begin, table[who, cell])
                if end > after:
                    # The cells behind those that ask are looking for them as well.
                    behind = max(after, begin)
                    table = table[:, behind - begin:]
                    cell, who = np.divmod(self._finds(table, self._bound(radius[behind:end], off[k])), end - behind)
                    add(b, who + behind, cell + first, table[cell, who])
        share(pairs, range(len(parts)))

        def finish(b):
            rows, found = np.arange(self.blocks[b].start, self.blocks[b].stop), finds[b]
            finds[b] = None
            return self._nearest(rows, *map(np.concatenate, zip(*found)), radius[rows], off.max())
        return share(finish, range(len(self.blocks)))

    def _distant(self, rows):
        """Exact double-precision search for query cells so far away (`away > 1e18`) that single-precision squared norms overflow."""
        index = np.empty((len(rows), self.count), np.int64)
        square = np.empty((len(rows), self.count), np.float64)
        last = np.empty(len(rows), np.float64)
        for a in range(0, len(rows), LOOK):
            q = self.query[rows[a:a + LOOK]]
            peak = max(float(np.max(np.abs(q))), float(np.max(np.abs(self.x))) if self.x.size else 1.0)
            scale = float(np.ldexp(1.0, int(np.frexp(peak)[1]))) if (peak > 0.0 and np.isfinite(peak)) else 1.0
            d2_sc = cdist(q / scale, (self.x - self.middle) / scale + self.middle / scale, "sqeuclidean")
            names = np.broadcast_to(self.order, d2_sc.shape)
            by = np.lexsort((names, d2_sc))
            near_sc = np.take_along_axis(d2_sc, by, axis=1)
            index[a:a + LOOK] = np.take_along_axis(names, by, axis=1)[:, :self.count]
            with np.errstate(over="ignore", under="ignore"):
                s2 = scale * scale
                square[a:a + LOOK] = near_sc[:, :self.count] * s2
                last[a:a + LOOK] = near_sc[:, self.rank - 1] * s2
        return index, square, last

    def solve(self):
        """The nearest cells of all that ask, the squares of their distances, and that of number `rank`."""
        n, m = len(self.x), len(self.query)
        far = np.flatnonzero(self.away > 1e18)
        if len(far) == m:
            index, square, last = self._distant(far)
            out = np.empty_like(index), np.empty_like(square), np.empty_like(last)
            for a, b in zip(out, (index, square, last)):
                a[self.asking] = b
            return out
        expected = self.most * len(self.sample) / n
        rank = int(np.ceil(expected + 2 * np.sqrt(expected)))
        near_rows = np.flatnonzero(self.away <= 1e18) if len(far) else np.arange(m)
        parts = [near_rows[a:a + SIDE] for a in range(0, len(near_rows), SIDE)]
        radius = np.full(m, np.inf)
        radius[near_rows] = np.concatenate(share(lambda rows: self._guess(rows, rank), parts))
        both = self.own and m > WIDE and 24 * m * self.most <= SPACE
        index, square, last = np.empty((m, self.count), np.int64), np.empty((m, self.count), np.float64), np.empty(m, np.float64)
        if both:
            index[:], square[:], last[:] = map(np.concatenate, zip(*self._together(parts, radius)))
        else:
            got = share(lambda rows: self._alone(rows, radius[rows]), parts)
            index[near_rows], square[near_rows], last[near_rows] = map(np.concatenate, zip(*got))
        if len(far):
            index[far], square[far], last[far] = self._distant(far)
        wait = near_rows
        while True:
            reached = np.sqrt(np.maximum(last[wait], square[wait, -1])) / self.unit * (1 + 4 * UNIT)
            short = np.isfinite(radius[wait]) & ~(reached <= radius[wait])
            wait, reached = wait[short], reached[short]
            if not len(wait):
                break
            # Those with enough finds know a radius that holds as many. All others look for more in the sample.
            rank = 4 * rank + 4

            def again(part):
                rows, new = wait[part], reached[part]
                few = ~np.isfinite(new)
                if few.any():
                    new[few] = np.maximum(self._guess(rows[few], rank), 2 * radius[rows[few]])
                radius[rows] = new
                index[rows], square[rows], last[rows] = self._alone(rows, new)
            share(again, [slice(a, a + LOOK) for a in range(0, len(wait), LOOK)])
        if self.own:
            # The cell itself is not its neighbor. Among more copies of it than were asked for it may be missing.
            keep = index != self.order[:, None]
            keep[:, -1] &= keep.sum(axis=1) < self.count
            index, square = (a[keep].reshape(m, self.count - 1) for a in (index, square))
        out = np.empty_like(index), np.empty_like(square), np.empty_like(last)
        for a, b in zip(out, (index, square, last)):
            a[self.asking] = b
        return out


def _by_tree_is_quicker(x, count, tree):
    """A tree has to look into all leaves that hold a place as near as the last neighbor, and a few cells tell how many these are. Both sides are measured times
    for one cell, in that for one axis of a leaf: products take longer for every cell, and to put every neighbor in its place, but a tree does if the cells do
    not fit into the cache: it reads them from all over the memory."""
    n, d = x.shape
    peak = float(np.max(np.abs(x))) if x.size else 1.0
    scale = float(np.ldexp(1.0, int(np.frexp(peak)[1]))) if (peak > 0.0 and np.isfinite(peak)) else 1.0
    xs = x / scale
    begin, some = np.arange(0, n, LEAF), xs[np.linspace(0, n - 1, min(n, 32)).astype(np.int64)]
    far = np.partition(squared_norm(xs) + squared_norm(some)[:, None] - 2 * some @ xs.T, min(count, n - 1), axis=1)[:, min(count, n - 1), None]
    low, high = (extreme.reduceat(xs[tree.indices], begin) for extreme in (np.minimum, np.maximum))
    leaves = 0
    for a in range(0, len(low), 4096):
        off = np.maximum(low[a:a + 4096] - some[:, None], some[:, None] - high[a:a + 4096]).clip(0)
        leaves += np.count_nonzero(np.einsum("ijk,ijk->ij", off, off) <= far)
    return leaves / len(some) * d * (1 + x.size / 2**20) < 375 + n * (d + 48) / 800 + 5 * count


def search(x, k, query=None, rank=None):
    """`graph.nearest` on the host: neighbors, squared distances, and that of neighbor number `rank`. Both ways find the same."""
    if not x.shape[1]:
        x, query = np.zeros((len(x), 1)), None if query is None else np.zeros((len(query), 1))
    rank = k if rank is None else rank
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if query is not None and query.size:
        peak = max(peak, float(np.max(np.abs(query))))
    exp = int(np.frexp(peak)[1]) if (peak > 0.0 and np.isfinite(peak)) else 0
    if exp < -400 or exp > 400:
        x = np.ldexp(x, -exp)
        if query is not None:
            query = np.ldexp(query, -exp)
    n, d = x.shape
    quick = query is not None and 2 ** min(d, n.bit_length()) < n
    # A few cells look at all others in less time than it takes to put these into a tree.
    tree = cKDTree(x, leafsize=LEAF) if quick or query is None or 16 * len(query) > n else None
    if quick or query is None and _by_tree_is_quicker(x, max(k, rank), tree):
        index, square = by_tree(x, max(k, rank), query, tree)
        index, square, last = index[:, :k], square[:, :k], square[:, rank - 1]
    else:
        index, square, last = Products(x, k, rank, query, tree).solve()
    if exp < -400 or exp > 400:
        with np.errstate(over="ignore", under="ignore"):
            square = np.ldexp(square, 2 * exp)
            last = np.ldexp(last, 2 * exp)
    return index.astype(np.int32), square, last
