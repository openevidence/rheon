"""Fates are the arms of the order that go on to no later cell."""
import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr

from rheon import Rheon
from rheon.fate import arms, levelled
from rheon.graph import tract_size


def _arms_one_by_one(rank, weight):
    """The definition: cells are added one level at a time, and groups are compared where they meet."""
    n, w = len(rank), weight.toarray() > 0
    groups, found = [], []
    for level in np.unique(rank)[::-1]:
        new = [({int(v)}, []) for v in np.flatnonzero(rank == level)]
        groups += new
        changed = True
        parts = [[g] for g in groups]
        while changed:
            changed = False
            for a in range(len(parts)):
                for b in range(a):
                    x = sorted(v for g in parts[a] for v in g[0])
                    y = sorted(v for g in parts[b] for v in g[0])
                    if w[np.ix_(x, y)].any():
                        parts[b] += parts.pop(a)
                        changed = True
                        break
                if changed:
                    break
        groups = []
        for part in parts:
            large = [g for g in part if 2 * len(g[0]) >= tract_size(n)]
            cells = set().union(*(g[0] for g in part))
            if len(large) > 1:
                groups.append((cells, [arm for g in large for arm in g[1] or [g[0]]]))
            else:
                groups.append((cells, large[0][1] if large else []))
    for _, known in groups:
        found += known
    return sorted(sorted(arm) for arm in found)


@pytest.mark.parametrize("seed", range(12))
def test_arms_follow_the_definition(seed):
    rng = np.random.default_rng([31, seed])
    n = int(rng.integers(30, 120))
    x = rng.uniform(size=(n, 2))
    d = cdist(x, x)
    w = (d < 1.4 * np.sqrt(np.log(n) / n)).astype(float)
    link = minimum_spanning_tree(sparse.csr_matrix(d)).toarray() > 0
    w = sparse.csr_matrix(np.maximum(w, link | link.T) * (1 - np.eye(n)))
    height = np.sin(rng.uniform(2, 9) * x[:, 0]) + np.cos(rng.uniform(2, 9) * x[:, 1])
    if seed % 3 == 0:
        height = np.round(4 * height)
    rank = rankdata(height)
    mine = sorted(cells.tolist() for cells, _ in arms(rank, w))
    assert mine == _arms_one_by_one(rank, w)
    order = rng.permutation(n)
    again = sorted(sorted(order[cells].tolist()) for cells, _ in arms(rank[order], w[order][:, order].tocsr()))
    assert again == mine


def test_half_a_tract_on_either_side_is_the_smallest_fork():
    """Whoever holds the larger half of a tract before it meets the cells beyond the pass has that tract to itself, however long the way to the pass is."""
    k = 12
    for m in (k * k, 40 * k * k):
        least = (tract_size(m) + 1) // 2
        for side, number in ((least, 2), (least - 1, 0)):
            trunk = m - 2 * side
            link = [(a, a + 1) for a in range(trunk - 1)] + [(trunk - 1, trunk), (trunk - 1, trunk + 1)] + [(a, a + 2) for a in range(trunk, m - 2)]
            row, col = np.array(link).T
            w = sparse.csr_matrix((np.ones(len(row)), (row, col)), shape=(m, m))
            found = arms(np.arange(1.0, m + 1), w + w.T)
            assert [len(c) for c, _ in found] == [side] * number
            assert all(np.isclose(e, (side * side + d) / m) for e, d in zip(sorted(e for _, e in found), (0, side)))


def _chain(m, n):
    i = np.arange(m - 1)
    w = sparse.csr_matrix((np.ones(m - 1), (i, i + 1)), shape=(n, n))
    return w + w.T


def _bent(z, rng, noise=1.0, dims=20):
    """Coordinates bent through many dimensions, with noise in all of them."""
    omega = rng.standard_normal((z.shape[1], dims)) / 10
    return 10 * np.sqrt(2 / dims) * np.cos(z @ omega + rng.uniform(0, 2 * np.pi, dims)) + noise * rng.standard_normal((len(z), dims))


def _path(kind, n, rng):
    """Cells, time and arm of a path of length 30; `kind` says how it ends or begins."""
    t = rng.uniform(0, 1, n)
    z = np.zeros((n, 5))
    arm = np.zeros(n, int)
    z[:, 0] = 30 * t
    if kind == "strip":
        z[:, 1] = 7.5 * rng.uniform(0, 1, n)
    elif kind == "round end":
        m = n // 2
        z[:m] = 3 * rng.standard_normal((m, 5))
        z[:m, 0] += 30
        t[:m] = np.maximum(1, z[:m, 0] / 30)
    elif kind == "fork":
        arm = np.where(t > 0.4, 1 + rng.integers(0, 2, n), 0)
        v = 30 * np.maximum(t - 0.4, 0)
        z[:, 0] = 30 * np.minimum(t, 0.4) + v * np.cos(0.6)
        z[:, 1] = np.choose(arm, [0, 1, -1]) * v * np.sin(0.6)
    return z, t, arm


@pytest.mark.parametrize("kind, number", [("path", 1), ("strip", 1), ("round end", 1), ("fork", 2)])
@pytest.mark.parametrize("early", [0.0, 0.1])
def test_number_of_ends(kind, number, early):
    """Broad fronts, round last clusters, and roots that are early cells but not the first add no fates."""
    for seed in range(3):
        rng = np.random.default_rng([47, seed, number, len(kind)])
        z, t, arm = _path(kind, 900, rng)
        m = Rheon(device="cpu").fit(_bent(z, rng, noise=0.8), root=int(np.argmin(abs(t - np.quantile(t, early)))))
        assert not m.abstained_
        assert m.n_fates_ == number, (kind, seed, m.n_fates_)
        if number == 2:
            late = (arm > 0) & (t > 0.7)
            side = np.argmax(m.fate_probs_[late], axis=1)
            assert max(np.mean(side == arm[late] - 1), np.mean(side == 2 - arm[late])) > 0.95


def test_arms_that_leave_at_the_root_are_fates_whatever_their_size():
    rng = np.random.default_rng(8)
    n = 1200
    arm = rng.choice(3, n, p=[0.15, 0.3, 0.55])
    t = rng.uniform(0, 1, n)
    z = np.zeros((n, 5))
    z[np.arange(n), arm] = 21 * t
    m = Rheon(device="cpu").fit(_bent(z, rng), root=int(np.argmin(t)))
    assert m.n_fates_ == 3
    best = [np.argmax(m.fate_probs_[(arm == a) & (t > 0.7)].mean(axis=0)) for a in range(3)]
    assert sorted(best) == [0, 1, 2]


def test_ends_of_an_order_without_direction():
    """Without a root or a direction both ends of a path may be the last one; a fork has three."""
    rng = np.random.default_rng(3)
    for kind, number in (("path", 2), ("fork", 3)):
        z, t, arm = _path(kind, 900, rng)
        m = Rheon(device="cpu").fit(_bent(z, rng))
        assert not m.abstained_ and not m.orientation_identifiable_
        assert m.n_fates_ == number
        np.testing.assert_allclose(m.fate_probs_.sum(axis=1), 1, atol=1e-12)
        assert len(set(m.fate_sites_)) == number
        assert np.all(m.fate_support_ >= 1)


def test_several_roots_and_the_order_of_cells():
    rng = np.random.default_rng(12)
    z, t, arm = _path("fork", 700, rng)
    x = _bent(z, rng)
    root = np.argsort(t)[:15]
    a = Rheon(device="cpu").fit(x, root=root)
    order = rng.permutation(len(x))
    turn = np.linalg.qr(rng.standard_normal((20, 20)))[0]
    b = Rheon(device="cpu").fit(7 * x[order] @ turn + 3, root=np.argsort(order)[root])
    assert a.n_fates_ == b.n_fates_ == 2
    p, q = a.fate_probs_[order], b.fate_probs_
    assert min(np.max(abs(p - q)), np.max(abs(p - q[:, ::-1]))) < 1e-9
    assert set(order[b.fate_sites_]) == set(a.fate_sites_)


def test_exact_symmetry_and_repeated_eigenspace_invariance():
    """Exact 3-fold symmetric star (repeated eigenspaces & tied tips) preserves exact
    permutation and orthogonal-rotation invariance of fate_probs_ (up to arm column order)."""
    # Construct an exact 3-fold symmetric Y-star in 2D embedded into 8D (zero asymmetric noise!)
    pts = [[0.0, 0.0]]
    for k in range(3):
        ang = 2.0 * np.pi * k / 3.0
        d = np.array([np.cos(ang), np.sin(ang)])
        p = np.array([-d[1], d[0]])
        for r in np.linspace(0.2, 3.0, 45):
            for w in (-0.08, 0.0, 0.08):
                pts.append((r * d + w * p).tolist())
    Z = np.asarray(pts, dtype=np.float64)
    rng = np.random.default_rng(123)
    Q, _ = np.linalg.qr(rng.standard_normal((8, 2)))
    X = Z @ Q.T
    m0 = Rheon(device="cpu", random_state=0).fit(X, root=0)
    assert not m0.abstained_
    assert m0.n_fates_ == 3
    # Row permutation invariance (exact up to column permutation of identical symmetric arms)
    perm = rng.permutation(len(X))
    inv = np.argsort(perm)
    mp = Rheon(device="cpu", random_state=0).fit(X[perm], root=int(inv[0]))
    assert mp.n_fates_ == 3
    # Match columns by Hungarian / greedy max correlation
    P0 = m0.fate_probs_
    Pp = mp.fate_probs_[inv]
    errs = [min(float(np.max(np.abs(P0[:, j] - Pp[:, k]))) for k in range(3)) for j in range(3)]
    assert max(errs) < 1e-8, errs
    # Orthogonal rotation invariance
    R, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    mr = Rheon(device="cpu", random_state=0).fit(X @ R, root=0)
    assert mr.n_fates_ == 3
    Pr = mr.fate_probs_
    errs_r = [min(float(np.max(np.abs(P0[:, j] - Pr[:, k]))) for k in range(3)) for j in range(3)]
    assert max(errs_r) < 1e-7, errs_r


def _ring(n, dims, seed, noise, thin):
    """A closed ring with two opposite stretches that hold only this share of the cells of the others, and one of its cells."""
    rng = np.random.default_rng([seed, n, dims])
    t = []
    while len(t) < n:
        u = rng.uniform(0, 1, 4 * n)
        beside = np.min([np.abs((u - at + 0.5) % 1 - 0.5) for at in (0.13, 0.62)], axis=0)
        t += u[rng.uniform(0, 1, 4 * n) < np.where(beside < 0.05, thin, 1.0)].tolist()
    t, turn = np.array(t[:n]), np.linalg.qr(rng.standard_normal((dims, 3)))[0].T
    x = np.c_[np.cos(2 * np.pi * t), np.sin(2 * np.pi * t), 0.25 * np.sin(4 * np.pi * t)] @ turn
    return x + noise * rng.standard_normal((n, dims)), t, int(rng.integers(n))


def test_levelled_charts_fall_nowhere_on_the_best_way_to_an_end():
    rng = np.random.default_rng(7)
    for _ in range(40):
        n = int(rng.integers(5, 60))
        w = np.triu(rng.random((n, n)) < 0.1, 1)
        w[rng.integers(0, np.arange(1, n)), np.arange(1, n)] = True
        chart, ends = np.round(rng.random(n), int(rng.integers(1, 4))), np.unique(rng.integers(0, n, 3))
        # The lowest place on the best way, found by going on from all ends at once until nothing gets better.
        best = np.where(np.isin(np.arange(n), ends), chart, -np.inf)
        for _ in range(n):
            best = np.maximum(best, np.minimum(chart, np.where(w | w.T, best, -np.inf).max(axis=1)))
        np.testing.assert_array_equal(levelled(chart, sparse.csr_matrix((w | w.T) * 1.0), ends, "cpu"), best)


def test_walkers_are_not_caught_at_a_top_that_is_no_end():
    """Both arms of this ring lead to the same end, across a gap over which no two cells are neighbors of each other."""
    x, t, root = _ring(3000, 50, 6, 0.025, 0.1)
    m = Rheon(device="cpu", random_state=0).fit(x, root=root)
    np.testing.assert_allclose(m.fate_probs_.sum(axis=1), 1.0, atol=1e-9)
    if m.n_fates_ > 1:
        way = np.abs((t[:, None] - t[m.fate_sites_] + 0.5) % 1 - 0.5)
        across = np.abs((t - t[root] + 0.5) % 1 - 0.5) > 0.45
        assert np.mean(m.fate_probs_[across, np.argmin(way[across], axis=1)]) > 0.9


@pytest.mark.parametrize("dims, seed, noise", [(10, 0, 0.04), (50, 1, 0.025)])
def test_a_closed_ring_leads_away_from_the_root_on_both_sides(dims, seed, noise):
    """Neighbors join the pieces of a ring like a tree: they leave one gap open, and all cells would follow each other in one direction from there on."""
    x, t, root = _ring(1000, dims, seed, noise, 0.05)
    m = Rheon(device="cpu", random_state=0).fit(x, root=root)
    assert m.n_cycles_ == 1
    assert spearmanr(m.root_distance_, np.abs((t - t[root] + 0.5) % 1 - 0.5))[0] > 0.98
