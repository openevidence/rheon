"""Separate groups are no order, a thin way is one, and what one group shows is weighed against all others."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gammaln
from scipy.stats import spearmanr

from rheon import Rheon
from rheon.gaps import Groups, Looks, Plan, _bridges, _Cells, _crossing, _dip, _Line, _lower, _own_noise, _Pieces, _strays, averaged, gap, groups, together
from rheon.geometry import project
from rheon.support import certify


def _clusters(rng, k, distance, per, dim=20):
    centers = np.linalg.qr(rng.standard_normal((dim, k)))[0].T * distance / np.sqrt(2)
    return np.vstack([c + rng.standard_normal((per, dim)) for c in centers])


def _sizes(x):
    return sorted(np.bincount(groups(project(x)).likely()).tolist())


@pytest.mark.parametrize("k", [3, 5, 8])
def test_separate_clusters_are_not_an_order(k):
    for seed in range(3):
        report = certify(project(_clusters(np.random.default_rng(seed), k, 12.0, 150)))
        assert report.groups == k
        assert not report.active, (k, seed, report)


@pytest.mark.parametrize("distance", [6.0, 8.0])
def test_small_clusters_close_to_each_other_are_not_an_order(distance):
    """In four signal dimensions a ball that holds a few cells is as wide as these clusters of a hundred cells, and other clusters lie between any two."""
    for seed in range(8):
        m = Rheon(device="cpu", random_state=0).fit(_clusters(np.random.default_rng([31, seed]), 5, distance, 100))
        assert m.abstained_, (seed, m.support_)


def _stages(rng, way):
    """Three arms of dense stages, with `way` cells spread evenly along each arm."""
    points = [rng.normal(0.0, 0.15, (200, 2))]
    for angle in 2 * np.pi / 3 * np.arange(3):
        along = np.array([np.cos(angle), np.sin(angle)])
        across = np.array([-along[1], along[0]])
        for stage in (1.5, 3.2):
            points.append((stage + rng.normal(0.0, 0.22, (200, 1))) * along + rng.normal(0.0, 0.08, (200, 1)) * across)
        points.append(rng.uniform(0.0, 3.4, (way, 1)) * along + rng.normal(0.0, 0.08, (way, 1)) * across)
    x = np.vstack(points)
    return x @ np.linalg.qr(rng.standard_normal((16, 2)))[0].T + rng.normal(0.0, 0.03, (len(x), 16))


def test_a_thin_bridge_is_a_way_and_an_empty_one_is_a_gap():
    for seed in range(4):
        assert certify(project(_stages(np.random.default_rng([32, seed]), 80))).active
        assert not certify(project(_stages(np.random.default_rng([32, seed]), 0))).active


def _arc(rng, n, dim=10):
    s = rng.uniform(size=n)
    return np.c_[3 * s, 0.8 * np.sin(np.pi * s), np.zeros((n, dim - 2))] + rng.normal(0, 0.03, (n, dim)), s


def test_a_far_static_cluster_does_not_hide_an_arc():
    rng = np.random.default_rng(7)
    arc = _arc(rng, 300)[0]
    blob = rng.normal(0, 0.3, (300, 10)) + np.r_[np.zeros(4), 25.0, np.zeros(5)]
    assert certify(project(arc)).active and not certify(project(blob)).active
    p = project(np.vstack([arc, blob]))
    report = certify(p)
    assert report.active and report.groups == 2
    evidence = p.inverse_rows(report.evidence)
    assert np.all(evidence[:300] >= 1) and np.all(evidence[300:] < 1)


def test_every_one_of_many_paths_is_found_and_static_groups_are_not():
    """Eight components far apart. Six are arcs: no one of them is a lucky find among eight."""
    rng = np.random.default_rng(12)
    parts = [_arc(rng, 150, 20)[0] @ np.linalg.qr(rng.standard_normal((20, 20)))[0] for _ in range(6)]
    parts += [rng.normal(0, 0.3, (150, 20)) for _ in range(2)]
    x = np.vstack([part + 40 * np.eye(20)[k] for k, part in enumerate(parts)])
    m = Rheon(device="cpu", random_state=0).fit(x)
    active = ~m.is_static_.reshape(8, 150)
    assert active[:6].all() and not active[6:].any()
    np.testing.assert_array_equal(m.evidence_ >= 1, active.ravel())


def test_a_filled_line_has_no_gap_and_a_cut_one_has():
    rng = np.random.default_rng(3)
    t = rng.uniform(size=2000)
    line = np.c_[np.cos(3 * t), np.sin(3 * t), t] + rng.normal(0, 0.05, (2000, 3))
    assert _sizes(line) == [2000]
    assert _sizes(line[(t < 0.4) | (t > 0.7)]) == sorted([np.sum(t < 0.4), np.sum(t > 0.7)])


def test_odds_of_a_gap_on_a_ring_and_on_a_stretch_of_it():
    def odds(depth, seed, inside=None):
        rate = np.where(np.abs(np.arange(256) - 63.5) < 20, depth, 1.0)
        return gap(np.random.default_rng([8, seed]).multinomial(600, rate / rate.sum()), 4.0, inside)
    even, thin, empty = np.array([[odds(depth, seed) for seed in range(12)] for depth in (1.0, 0.3, 0.0)])
    assert np.median(even) < -1 and np.mean(even > 0) < 0.1
    assert np.median(thin) < 1 and np.all(empty > 15)
    for seed in range(3):
        assert odds(0.0, seed, np.arange(256) < 128) > 5 and odds(0.0, seed, np.arange(256) >= 128) < 0
    count = np.random.default_rng(8).multinomial(600, np.full(256, 1 / 256))
    assert abs(gap(np.roll(count, 77), 4.0) - gap(count, 4.0)) < 1e-6


def test_cells_of_each_kind_scatter_as_far_as_their_own_noise():
    rng = np.random.default_rng(5)
    steps, inside = 128, np.arange(128) < 64
    count = np.array([rng.multinomial(300, np.where(inside, 1, 0) / 64), rng.multinomial(60, np.where(inside, 1, 0) / 64)])
    # Two kinds that scatter alike are one.
    both = gap(count[None], np.array([[2.0, 2.0]]), inside)[0]
    assert both == pytest.approx(gap(count.sum(axis=0), 2.0, inside), abs=1e-9)
    # A stretch in which only noisy cells lie, close to the others, is a gap if they are known to be noisy. If not, it is thinly filled.
    quiet, noisy = np.zeros(steps, int), np.zeros(steps, int)
    quiet[:24] = quiet[40:64] = 8
    noisy[24:28] = noisy[36:40] = 1
    known = gap(np.array([[quiet, noisy]]), np.array([[1.0, 4.0]]), inside)[0]
    assert known > gap(quiet + noisy, 1.0, inside) + 5 and known > 3


def test_a_dip_must_be_deeper_than_chance_makes_it():
    def odds(few, most, n, small):
        return np.logaddexp.reduce(_dip(np.array(few, dtype=float), np.array(most, dtype=float), n, small, len(few)))
    assert odds([5], [1], 1000, 200) == -np.inf
    for few, most in ((8, 12), (12, 8), (0, 6)):
        assert odds([few], [most], 1000, 200) < 0
    assert odds([0], [30], 1000, 200) > 0 and odds([1e5], [1e6], 1e7, 1e6) > 1e4
    assert odds([9, 9], [40, 12], 1000, 200) < odds([9], [40], 1000, 200)            # the more volumes are tried, the less one of them shows
    assert odds([5], [30], 10000, 200) < odds([5], [30], 1000, 200)                  # the more places there are, the emptier is the emptiest
    for few, most in ((1500, 600), (5120, 1317), (163840, 109214), (1e6, 3e5)):      # however many cells there are
        assert odds([few], [most], 1e7, 1e6) < 0


@pytest.mark.parametrize("few, many, share", [(0, 20, 0.5), (3, 40, 0.5), (30, 25, 0.5), (0, 11, 0.36), (40, 300, 0.2), (5, 7, 0.9)])
def test_odds_of_a_lower_density_are_the_mean_over_all_factors(few, many, share):
    """Of all cells in both volumes the first gets the share f q / (f q + 1 - q) if its density is f times that of the other; f is anything from zero to one."""
    def ratio(f):
        p = f * share / (f * share + 1 - share)
        return np.exp(few * np.log(np.maximum(p, 1e-300) / share) + many * np.log((1 - p) / (1 - share)))
    assert _lower(few, many, share) == pytest.approx(np.log(quad(ratio, 0, 1, epsabs=0, limit=200)[0]), abs=1e-6)


def _line(place):
    """A line from 0 to 1 with cells at these places and nothing beside it."""
    n = len(place)
    return _Line(1.0, 2.0**40, place[:, None], np.ones(n), np.arange(n) >= n // 2, lambda: np.zeros((0, 1)), np.array([[0.0], [1.0]]), np.ones(1), 1.0, place, 1.0)


def test_a_slice_is_even_unless_it_reaches_into_a_side():
    """Between 0.3 and 0.7 there are 60 cells, on both sides of that ten times as many in the same space. If all is filled alike the widest slice is even."""
    rng = np.random.default_rng(0)
    counts, alike = [0, 11, 22, 44, 88, 176, 352], 0
    for _ in range(40):
        line = _line(np.sort(np.concatenate((rng.uniform(-0.2, 0.3, 750), rng.uniform(0.3, 0.7, 60), rng.uniform(0.7, 1.2, 750)))))
        cuts = [line.cut(count) for count in counts]
        _, begin, end = cuts[line.even(cuts, 1560)]
        assert 0.25 < begin and end < 0.75 and end - begin > 0.2
        line = _line(np.sort(rng.uniform(-0.2, 1.2, 700)))
        alike += line.even([line.cut(count) for count in counts], 700) == len(counts) - 1
    assert alike > 36


@pytest.mark.parametrize("n", [150, 400])
def test_a_long_ring_is_one_group(n):
    """It has few cells for its length, so there is always a slice without any."""
    for seed in range(6):
        rng = np.random.default_rng([seed, n])
        angle = rng.uniform(0, 2 * np.pi, n)
        ring = np.column_stack((4 * np.cos(angle), np.sin(angle))) @ np.linalg.qr(rng.standard_normal((20, 2)))[0].T
        assert groups(project(ring + 0.06 * rng.standard_normal((n, 20)))).likely().max() == 0


@pytest.mark.parametrize("between, peak, n", [(0, 14, 150), (1, 40, 600), (7, 95, 2000), (30, 45, 600), (12, 900, 20000)])
def test_odds_of_strays_are_the_ratio_of_two_integrals_over_the_filling(between, peak, n):
    """The counts at pass and peak are Poisson with rates f r and r; r counts alike on a logarithmic scale, and the peak has one cell more than counted."""
    def likelihood(f):
        return np.exp(gammaln(between + peak + 1) - gammaln(between + 1) - gammaln(peak + 1) + between * np.log(f) - (between + peak + 1) * np.log1p(f))
    split = [1e-3, 1e-2, 0.1, 0.5]
    way = quad(likelihood, 0, 1, points=split, epsabs=0)[0]
    stray = quad(lambda u: likelihood(np.exp(u)), -np.log(n), 0, points=np.log([v for v in split if v > 1 / n]), epsabs=0)[0] / np.log(n)
    assert abs(_strays(between, peak, n) - np.log(stray / way)) < 1e-6


def test_links_between_groups_are_the_minimum_spanning_tree():
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.spatial.distance import cdist

    rng = np.random.default_rng(5)
    for count, dim in ((2, 3), (12, 2), (60, 6)):
        label = np.r_[np.arange(count), rng.integers(0, count, 900 - count)]
        x = rng.standard_normal((count, dim))[label] * 4 + 0.3 * rng.standard_normal((900, dim))
        d = cdist(x, x, "sqeuclidean")
        between = np.array([[d[np.ix_(label == a, label == b)].min() for b in range(count)] for a in range(count)])
        np.fill_diagonal(between, 0.0)
        links = _bridges(x, label)
        assert len(links) == count - 1
        np.testing.assert_allclose(sum(v[0] for v in links), minimum_spanning_tree(between).data.sum(), rtol=1e-12)


def _tree(rng, leaves):
    """Random groups: pieces joined two by two, the surest way first."""
    cells = rng.integers(4, 200, leaves)
    size, left, right, free = cells.tolist(), [], [], list(range(leaves))
    while len(free) > 1:
        a, b = sorted(free.pop(int(rng.integers(len(free)))) for _ in range(2))
        free.append(len(size))
        left.append(a)
        right.append(b)
        size.append(size[a] + size[b])
    return Groups(np.repeat(np.arange(leaves), cells), np.array(left, dtype=int), np.array(right, dtype=int), np.sort(rng.random(leaves - 1))[::-1],
                  np.array(size, dtype=float))


def _literal(trees, bits, share):
    """The evidence as it is defined: at every level the groups, at every group the best x F(x), and the average over the levels."""
    cut = np.unique(np.concatenate([[0.0, 1.0], *[t.way for t in trees]]))
    out = np.zeros(sum(t.leaves for t in trees))
    for low, high in zip(cut[:-1], cut[1:]):
        x, first = np.empty(len(out)), 0
        for tree, b in zip(trees, bits):
            group = np.arange(tree.leaves)
            for v in range(tree.leaves, len(tree.size)):
                if tree.way[v - tree.leaves] >= high:
                    group[tree.pieces(v)] = v
            x[first:first + tree.leaves] = 2.0**b[group] - 1
            first += tree.leaves
        for i, own in enumerate(x):
            out[i] += (high - low) * np.log2(1 + max(v * share[x >= v].sum() for v in x if v <= own))
    return out


def _closeness(trees):
    """How close the bits of the groups that hold every piece can be known (`Groups.close`), averaged over the levels."""
    out = []
    for tree in trees:
        cut, close = np.r_[1.0, tree.way, 0.0], tree.close
        for piece in range(tree.leaves):
            v, total = piece, 0.0
            for r, (high, low) in enumerate(zip(cut[:-1], cut[1:])):
                if r and piece in tree.pieces(tree.leaves + r - 1):
                    v = tree.leaves + r - 1
                total += (high - low) * close[v]
            out.append(total)
    return np.array(out)


def test_the_shared_evidence_is_the_average_over_levels_that_its_text_defines():
    rng = np.random.default_rng(9)
    for leaves in ([1], [5], [12], [1, 1, 1], [4, 7, 1], [9, 3]):
        trees = [_tree(rng, m) for m in leaves]
        bits = [np.minimum(rng.gamma(0.7, 1.5, len(t.size)), np.log2(t.size)) for t in trees]
        forest = together(trees)
        node = np.concatenate([b[:t.leaves] for t, b in zip(trees, bits)] + [b[t.leaves:] for t, b in zip(trees, bits)])
        share = np.concatenate([t.size[:t.leaves] for t in trees])
        share /= share.sum()
        literal, width, looks = _literal(trees, bits, share), np.full(len(node), 4.0), []

        def closer(v):
            width[v] /= 4
            looks.append(v)
            return node[v] - width[v], node[v] + width[v], node[v]

        assert np.array_equal(forest.label, np.concatenate([t.label + a for t, a in zip(trees, np.cumsum([0] + leaves))]))
        for decide in (np.median(literal), 1.0):
            lower, upper, best = averaged(forest, share, closer, decide=decide)
            assert np.all(lower <= literal + 1e-9) and np.all(upper >= literal - 1e-9) and np.all((lower <= best) & (best <= upper))
            # A piece nearer to the decision than its groups can be known may be left as it is.
            close = _closeness(trees)
            assert np.all((lower >= decide) | (upper < decide) | (upper - lower <= close + 1e-12))
            sure = np.abs(literal - decide) > close + 1e-9
            np.testing.assert_array_equal((lower >= decide)[sure], (literal >= decide)[sure])
        width[:] = 0
        exact = averaged(forest, share, lambda v: (node[v], node[v], node[v]), decide=np.inf)[0]
        assert np.all(exact <= literal + 1e-9)


def test_the_bits_of_a_group_are_asked_for_as_closely_as_its_cells_can_tell_them():
    """Two standard errors of the mean of what a cell tells about two normal views that share one bit."""
    rng, n, square = np.random.default_rng(3), 400_000, 1 - 4.0**-1
    x = rng.standard_normal(n)
    y = np.sqrt(square) * x + np.sqrt(1 - square) * rng.standard_normal(n)
    told = -0.5 * np.log2(1 - square) + (x * x + y * y - (x * x - 2 * np.sqrt(square) * x * y + y * y) / (1 - square)) / 2 * np.log2(np.e)
    assert told.mean() == pytest.approx(1, abs=0.01)
    tree = Groups(np.zeros(n, dtype=int), np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0), np.array([float(n)]))
    assert tree.close[0] == pytest.approx(4 * told.std() / np.sqrt(n), rel=0.01)


def test_a_group_that_was_not_looked_at_is_like_its_nearest_relative():
    x = np.nan
    #    0   1      5       0, 1 -> 4; 4, 2 -> 5; 5, 3 -> 6
    tree = Groups(np.repeat(np.arange(4), [5, 4, 3, 2]), np.array([0, 4, 5]), np.array([1, 2, 3]), np.array([0.9, 0.5, 0.1]), np.array([5, 4, 3, 2, 9, 12, 14.0]))
    np.testing.assert_array_equal(tree.guessed(np.array([1, x, x, x, 2, x, 3])), [1, 2, 3, 3, 2, 3, 3])
    np.testing.assert_array_equal(tree.guessed(np.array([1, x, x, x, x, x, x])), np.ones(7))
    np.testing.assert_array_equal(tree.guessed(np.array([x, 1, x, x, x, x, x])), np.ones(7))
    np.testing.assert_array_equal(tree.guessed(np.array([x, 1, 2, x, x, x, x])), [1, 1, 2, 1, 1, 1, 1])
    np.testing.assert_array_equal(tree.guessed(np.full(7, x)), np.zeros(7))


def test_order_rotation_shift_and_scale_do_not_matter():
    rng = np.random.default_rng(4)
    x = _clusters(rng, 5, 6.0, 90, dim=8)
    p = project(x)
    label, base = p.inverse_rows(groups(p).likely()), certify(p, exact=True)
    assert base.groups > 1
    q = np.linalg.qr(rng.standard_normal((8, 8)))[0]
    mix = rng.permutation(len(x))
    for z, back in ((x[mix], np.argsort(mix)), (x @ q, slice(None)), (x + 1e3, slice(None)), (x * 1e-5, slice(None)), (-x, slice(None))):
        p = project(z)
        other, same = certify(p, exact=True), p.inverse_rows(groups(p).likely())[back]
        assert other.groups == base.groups == len(np.unique(np.c_[label, same], axis=0))
        np.testing.assert_allclose([other.lower, other.upper], [base.lower, base.upper], rtol=1e-9)


def test_atoms_and_tiny_inputs():
    rng = np.random.default_rng(6)
    for x in (np.repeat(rng.standard_normal((3, 5)), 60, axis=0), rng.standard_normal((5, 3)), rng.standard_normal((4, 6)), np.ones((30, 4)),
              np.repeat(rng.standard_normal((2, 5)), 50, axis=0), np.r_[rng.standard_normal((6, 3)), rng.standard_normal((6, 3)) + 50]):
        report = certify(project(x))
        assert np.isfinite(report.lower) and np.isfinite(report.upper) and not report.active


def test_the_noise_of_every_cell_is_told_by_the_axes_that_hold_only_noise():
    rng = np.random.default_rng(12)
    t, size = rng.uniform(0, 8, 2000), np.where(np.arange(2000) % 4, 1.0, 2.5)
    x = rng.standard_normal((2000, 25))
    x[:, 0] += 3 * t
    even, uneven = _own_noise(project(x)), _own_noise(project(x * size[:, None]))
    assert np.mean(even) == pytest.approx(1.0) and np.max(abs(even - 1)) < 0.2
    p = project(x * size[:, None])
    order = np.asarray(p.order)
    loud, soft = uneven[size[order] > 1], uneven[size[order] == 1]
    assert np.median(loud) > 3 * np.median(soft) and np.mean(uneven) == pytest.approx(1.0)
    assert _own_noise(project(x[:, :1])) is None


@pytest.mark.parametrize("types", [3, 5])
def test_types_of_cells_whose_depth_varies_widely_are_not_an_order(types):
    """Shallow cells of any type lie between the types, but no farther out than their noise carries them."""
    for seed in range(3):
        rng = np.random.default_rng([90, types, seed])
        rate = np.exp(rng.normal(0, 1, 600) + rng.normal(0, 0.8, (types, 600)))[rng.integers(0, types, 1200)]
        rate *= 2000 * np.exp(rng.standard_normal((1200, 1))) / rate.sum(axis=1, keepdims=True)
        counts = rng.poisson(rate)
        counts = counts[counts.sum(axis=1) > 0]
        y = np.log1p(1e4 * counts / counts.sum(axis=1, keepdims=True))
        u, s, _ = np.linalg.svd(y - y.mean(axis=0), full_matrices=False)
        m = Rheon(device="cpu", random_state=0).fit(u[:, :20] * s[:20])
        assert m.abstained_, (seed, m.support_)


def test_static_mixture_abstains_through_fit():
    m = Rheon(device="cpu", random_state=0).fit(_clusters(np.random.default_rng(11), 5, 12.0, 120))
    assert m.abstained_ and np.isnan(m.pseudotime_).all() and np.all(m.evidence_ < 1)
    assert m.support_["groups"] == 5


def _path_beside_types(rng):
    """An arc of 300 cells and two mature types of 100 cells, each seven noise SD from it."""
    s = np.sort(rng.random(300))
    arc = np.c_[15 * np.sin(2.2 * (s - 0.5)), 15 * (1 - np.cos(2.2 * (s - 0.5))), np.zeros((300, 10))]
    types = [np.tile(arc[at] + 7.0 * np.eye(12)[2 + t], (100, 1)) for t, at in enumerate((75, 225))]
    return np.vstack([arc, *types]) + rng.standard_normal((500, 12)), s


def test_static_types_beside_a_path_keep_out_of_its_order():
    called = 0
    for seed in range(4):
        x, s = _path_beside_types(np.random.default_rng([33, seed]))
        m = Rheon(device="cpu", random_state=0).fit(x, root=0)
        path = ~m.is_static_[:300]
        assert not m.abstained_ and path.mean() > 0.9
        assert spearmanr(m.pseudotime_[:300][path], s[path])[0] > 0.97
        np.testing.assert_array_equal(np.isnan(m.pseudotime_), m.is_static_)
        np.testing.assert_array_equal(m.evidence_ >= 1, ~m.is_static_)
        assert np.all(m.fate_probs_[m.is_static_] == 0) and np.all(m.velocity_[m.is_static_] == 0)
        np.testing.assert_allclose(m.fate_probs_[~m.is_static_].sum(axis=1), 1.0)
        called += np.sum(~m.is_static_[300:])
    assert called <= 200


def test_an_order_begins_in_the_group_of_the_root_even_if_a_gap_follows():
    """The first stage of a path lies apart from the rest, but for two strays. It has no order of its own. A root there changes no evidence, but the order
    that the rest shows begins with it."""
    apart = 0
    for seed in range(8):
        rng = np.random.default_rng([34, seed])
        s = np.r_[np.zeros(80), [0.125, 0.125], rng.uniform(0.25, 1.0, 300)]
        x = np.c_[12 * np.cos(3 * s), 12 * np.sin(3 * s), np.zeros((382, 10))] + rng.standard_normal((382, 12))
        free, rooted = (Rheon(device="cpu", random_state=0).fit(x, root=root) for root in (None, 0))
        np.testing.assert_array_equal(free.evidence_, rooted.evidence_)
        assert not free.is_static_[82:].any() and not rooted.is_static_[82:].any()
        if len(rooted.components_) == 1:                        # or else no way leads from the root to the rest
            # Root placed inside an uncertified static cluster keeps that cluster static while ordering the active trajectory.
            assert rooted.is_static_[:80].all() == free.is_static_[:80].all()
            assert spearmanr(rooted.root_distance_, s, nan_policy="omit")[0] > 0.95, seed
            apart += free.is_static_[:80].all()
    assert apart >= 4


def test_a_root_makes_no_order_of_separate_clusters():
    for seed in range(4):
        m = Rheon(device="cpu", random_state=0).fit(_clusters(np.random.default_rng([35, seed]), 5, 10.0, 120), root=0)
        assert m.abstained_, seed


def _bent(n, dim, noise, seed):
    """Cells spread evenly along an S."""
    rng = np.random.default_rng(seed)
    way = np.sort(rng.uniform(0, 1, n))
    z = np.zeros((n, dim))
    z[:, 0], z[:, 1] = 3 * way, np.sin(2 * np.pi * way)
    return z + noise * rng.standard_normal((n, dim))


@pytest.mark.parametrize("dim,noise,seed", [(3, 0.1, 0), (3, 0.25, 1), (8, 0.25, 1)])
def test_an_unbroken_path_of_many_cells_stays_whole(dim, noise, seed):
    """Small pieces beside a way once left only an empty volume to be looked at, however many cells there were."""
    tree = groups(project(_bent(10000, dim, noise, seed)))
    assert tree.likely().max() == 0 and tree.way.min(initial=1.0) > 0.8


def test_many_clusters_are_told_apart():
    """The nearest cell of a third cluster must not decide how wide a slice is, nor may one wrong answer lead to the next."""
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((20, 30)) * 8 / np.sqrt(60)
    kind = rng.integers(0, 20, 3000)
    p = project(centers[kind] + rng.standard_normal((3000, 30)))
    found = groups(p).likely()
    table = np.zeros((20, found.max() + 1))
    np.add.at(table, (kind[p.order], found), 1)
    assert found.max() + 1 == 20 and table.max(axis=1).sum() > 0.97 * 3000


def test_a_plan_holds_the_sides_of_every_pass_if_all_join():
    rng = np.random.default_rng(6)
    for m in (2, 9, 40):
        size, rank = rng.integers(1, 50, m), rng.permutation(1000)
        peak = rng.choice(1000, m, replace=False)
        edges = [(a, b) for a, b in zip(rng.permutation(m)[1:], range(m)) if a != b]
        # The basins of every piece, and the peak: that of the larger of two that join, or of the denser one if they are equal.
        pieces, passes, side = _Pieces(size, peak, rank), [], {b: ({b}, peak[b]) for b in range(m)}

        def join(a, b):
            held = side[a][0] | side[b][0]
            top = max((side[a], side[b]), key=lambda s: (size[list(s[0])].sum(), -rank[s[1]]))[1]
            for c in held:
                side[c] = held, top

        if m == 40:                 # Some pieces already hold several basins.
            for a, b in ((3, 7), (7, 21), (30, 2)):
                pieces.join(a, b)
                join(a, b)
        want = []
        for a, b in edges:
            if b in side[a][0]:
                continue
            passes.append((0, 1, a, b))
            want.append(sorted((side[a], side[b]), key=lambda s: -rank[s[1]]))
            join(a, b)
        for plan, order in ((Plan.of(pieces, passes), 1), (Plan.of(pieces, passes).turned(), -1)):
            for r, sides in enumerate(want):
                first, middle, last = plan.edge[r]
                for c, (held, top) in enumerate(sides[::order]):
                    lo, hi = ((first, middle), (middle, last))[c]
                    assert set(np.flatnonzero((plan.number >= lo) & (plan.number < hi))) == held
                    assert plan.size[r, c] == size[list(held)].sum()
                    assert plan.peak[r, c] == top


def test_the_wide_volume_lies_where_a_way_crosses():
    """Strays beside the line are no part of a way: neither do they move the place where it crosses, nor do they fill the volume there."""
    rng = np.random.default_rng(0)
    axis, unit = np.eye(5)[0], 2.0**30
    way = 0.1 * rng.normal(size=(40, 5)) + 0.3 * np.eye(5)[1]
    far = 0.1 * rng.normal(size=(12, 5)) - 6 * np.eye(5)[2]
    np.testing.assert_allclose(_crossing(np.r_[way, far], axis, unit), way.mean(axis=0), atol=1e-8)
    np.testing.assert_allclose(_crossing(way[:1], axis, unit), way[0], atol=1e-8)


def test_a_way_can_be_as_thin_as_no_cell_or_one():
    """The narrowest tube has no width if the cells between two pieces are none, one, or many at one place."""
    rng = np.random.default_rng(1)
    side = np.repeat([False, True], 60)
    y = 0.2 * rng.normal(size=(120, 4)) + np.where(side, 1.0, 0.0)[:, None] * np.eye(4)[0]
    cells = _Cells(y, np.ones(4), np.zeros(120, dtype=np.int64))
    middle, along = np.stack([y[~side].mean(axis=0), y[side].mean(axis=0)]), y[:, 0] - y[~side, 0].mean()
    line = _Line(9.0, 2.0**30, y, np.ones(120), side, lambda: y[:0], middle, np.eye(4)[0], 1.0, along, 0.16)
    looks = object.__new__(Looks)                       # only the cells are asked for
    looks.cells = cells
    for between in (y[:0], y[:1], np.repeat(y[:1], 9, axis=0)):
        assert np.isfinite(looks.empty(line, between))


def test_the_nearest_of_copies_is_near():
    """Rounding can put copies of one cell beyond the mean of their own distances, and then a way would cross them nowhere."""
    rng = np.random.default_rng(2)
    for _ in range(300):
        n, d = int(rng.integers(2, 40)), int(rng.integers(2, 6))
        cell, axis = 0.3 * rng.standard_normal(d), rng.standard_normal(d)
        np.testing.assert_allclose(_crossing(np.tile(cell, (n, 1)), axis / np.linalg.norm(axis), 2.0**40), cell, atol=1e-11)


@pytest.mark.parametrize("bridge", [False, True])
def test_knots_of_copies_look_the_same_from_everywhere(bridge):
    """A knot of copies between two groups is its own middle and has no width: what is found must not hang on how that is rounded."""
    for seed in range(5):
        rng = np.random.default_rng([seed, 9])
        d, n = int(rng.integers(2, 8)), int(rng.integers(20, 150))
        first = np.eye(d)[0]
        x = [rng.standard_normal((200, d)) - 5 * first, rng.standard_normal((200, d)) + 5 * first, np.tile(0.3 * rng.standard_normal(d), (n, 1))]
        if bridge:
            x.append(np.linspace(-4, 4, 40)[:, None] * first + 1.2 * np.eye(d)[1] + 0.1 * rng.standard_normal((40, d)))
        x, found = np.vstack(x), []
        for turn in range(4):
            q, order = np.linalg.qr(rng.standard_normal((d, d)))[0], rng.permutation(len(x))
            tree = groups(project(x[order] @ q) if turn else project(x))
            found.append((np.sort(tree.way), np.sort(np.bincount(tree.likely()))))
        for way, size in found[1:]:
            np.testing.assert_allclose(way, found[0][0], atol=1e-7)
            np.testing.assert_array_equal(size, found[0][1])


def test_tree_entropy_telescopes_to_shannon_entropy_when_ways_are_open_and_vanishes_when_closed():
    label = np.repeat(np.arange(4), [5, 3, 6, 2])
    left, right, size = np.array([0, 4, 5]), np.array([1, 2, 3]), np.array([5, 3, 6, 2, 8, 14, 16.0])
    open_tree = Groups(label, left, right, np.ones(3), size)
    closed_tree = Groups(label, left, right, np.zeros(3), size)
    share = np.array([5, 3, 6, 2]) / 16.0
    full_entropy = -float(share @ np.log2(share))
    root_step = -((14 / 16) * np.log2(14 / 16) + (2 / 16) * np.log2(2 / 16))
    assert open_tree.entropy[-1] == pytest.approx(full_entropy, rel=1e-12)
    assert closed_tree.entropy[4] == pytest.approx(-((5 / 8) * np.log2(5 / 8) + (3 / 8) * np.log2(3 / 8)), rel=1e-12)
    assert closed_tree.entropy[-1] == pytest.approx(root_step, rel=1e-12)


def test_subspace_refinement_resolves_masked_subclusters_strictly():
    """Mutant-killing test: heteroscedastic inter-lineage spread masks 4 subclusters at depth 0; iterative subspace refinement resolves all 5 strictly (> single-level) with perm/rot/zero-pad/4x-copy invariance."""
    from rheon import Rheon
    from rheon.gaps import _groups_level

    rng = np.random.default_rng(2026)
    x_lin0 = rng.standard_normal((1200, 40)) * 8.0
    x_lin0[:, 0] -= 80.0
    sub_parts = []
    for k in range(4):
        xk = rng.standard_normal((80, 40)) * 0.25
        xk[:, 0] += 80.0
        xk[:, 1 + k] += 1.8
        sub_parts.append(xk)
    X = np.vstack([x_lin0, *sub_parts])

    p = project(X)
    g_single = _groups_level(p)
    g_iter = groups(p)
    assert g_single.likely().max() + 1 < 5
    assert g_iter.likely().max() + 1 == 5
    assert g_iter.leaves > g_single.leaves

    # Verify strict ultrametric monotonicity & parent-after-children topological order
    m_lf = g_iter.leaves
    assert np.all(np.diff(g_iter.way) <= 0.0)
    for q in range(len(g_iter.way)):
        lu, ru = int(g_iter.left[q]), int(g_iter.right[q])
        assert 0 <= lu < ru < m_lf + q
        if lu >= m_lf:
            assert g_iter.way[q] <= g_iter.way[lu - m_lf] + 1e-15
        if ru >= m_lf:
            assert g_iter.way[q] <= g_iter.way[ru - m_lf] + 1e-15

    m = Rheon("cpu", random_state=0).fit(X)
    assert m.abstained_ is True
    assert m.support_["groups"] == 5

    perm = rng.permutation(len(X))
    q_orth, _ = np.linalg.qr(rng.standard_normal((40, 40)))
    m_pr = Rheon("cpu", random_state=0).fit((X[perm]) @ q_orth)
    assert m_pr.abstained_ is True
    assert m_pr.support_["groups"] == 5
    np.testing.assert_allclose(m_pr.evidence_, m.evidence_[perm], rtol=0, atol=1e-12)

    m_pad = Rheon("cpu", random_state=0).fit(np.hstack([X, np.zeros((len(X), 16))]))
    np.testing.assert_allclose(m_pad.evidence_, m.evidence_, rtol=0, atol=1e-12)

    m_4x = Rheon("cpu", random_state=0).fit(np.repeat(X, 4, axis=0))
    assert m_4x.abstained_ is True
    np.testing.assert_allclose(m_4x.evidence_[::4], m.evidence_, rtol=0, atol=1e-12)


def test_subspace_refinement_depth2_asymmetric_visits_alignment(monkeypatch):
    """Mutant-killing test: at depth >= 2 with non-uniform visit multiplicities, visits stay exactly aligned to sub_p.order (no scrambling across sibling subclusters)."""
    import rheon.gaps as gp
    from rheon.locations import locations

    rng = np.random.default_rng(42)
    D = 40
    X_A = rng.standard_normal((600, D)) * 8.0
    X_A[:, 0] -= 80.0
    X_B1 = rng.standard_normal((300, D)) * 2.5
    X_B1[:, 0] += 80.0
    X_B1[:, 1] -= 20.0
    sub_b2 = []
    for dx2, dx3 in [(1.8, 0.0), (-1.8, 0.0), (0.0, 1.8), (0.0, -1.8)]:
        pts = rng.standard_normal((50, D)) * 0.25
        pts[:, 0] = 80.0
        pts[:, 1] = 20.0
        pts[:, 2] += dx2
        pts[:, 3] += dx3
        sub_b2.append(pts)
    X_u = np.vstack([*sub_b2, X_B1, X_A])
    mult = np.ones(len(X_u), dtype=int)
    mult[:50] = 5  # ONLY subcluster 0 (50 unique sites) carries visit multiplicity 5
    X_exp = np.repeat(X_u, mult, axis=0)

    n50_visits = []
    orig_p = gp.project

    def spy_project(x, *, visits=None, device="cpu"):
        if len(x) == 50 and visits is not None:
            n50_visits.append({int(k): int(v) for k, v in zip(*np.unique(visits, return_counts=True))})
        return orig_p(x, visits=visits, device=device)

    monkeypatch.setattr(gp, "project", spy_project)
    pop = orig_p(X_exp)
    pl, im, _ = locations(X_exp, pop)
    g = gp.groups(pl, visits=np.bincount(im)[pl.order])
    assert g.likely().max() + 1 >= 6
    assert len(n50_visits) == 4
    assert sorted(n50_visits, key=lambda d: sorted(d.items())) == [{1: 50}, {1: 50}, {1: 50}, {5: 50}]


def test_subspace_refinement_preserves_connected_trajectory_beside_static_cluster():
    """Mutant-killing test: maximal likely() subtree refinement never severs a connected (way >= 0.5) trajectory sitting beside a large static cluster."""
    from rheon import Rheon

    rng = np.random.default_rng(7)
    D = 40
    # 3,500-cell static niche at x0=-18
    X_stat = rng.standard_normal((3500, D)) * 0.9
    X_stat[:, 0] -= 18.0
    # 1,240-cell curved trajectory (2 Gaussian density bumps + 240-cell bridge) at x0=+18 with an orthogonal 60-cell sub-state in bump 1
    t_b1 = np.clip(rng.normal(0.15, 0.06, 500), 0.0, 1.0)
    t_br = rng.uniform(0.18, 0.82, 240)
    t_b2 = np.clip(rng.normal(0.85, 0.06, 500), 0.0, 1.0)
    t_all = np.concatenate([t_b1, t_br, t_b2])
    X_traj = rng.standard_normal((len(t_all), D)) * 0.35
    X_traj[:, 0] += 18.0
    X_traj[:, 1] += 8.0 * np.cos(np.pi * t_all)
    X_traj[:, 2] += 8.0 * np.sin(np.pi * t_all)
    X_traj[:60, 3] += 3.2
    # 4 ambient doublet cells keep ncomp == 1
    u_dbl = np.linspace(0.2, 0.8, 4)
    X_dbl = rng.standard_normal((4, D)) * 0.2
    X_dbl[:, 0] = -18.0 + 36.0 * u_dbl
    X = np.vstack([X_stat, X_traj, X_dbl])

    m = Rheon("cpu", random_state=0).fit(X)
    assert m.abstained_ is False
    assert float(m.support_["bits"]) > 2.5
    traj_ev = m.evidence_[3500:3500 + len(t_all)]
    assert float(np.mean(traj_ev >= 1.0)) > 0.90
