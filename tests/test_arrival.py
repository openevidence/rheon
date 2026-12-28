import numpy as np
import pytest
from scipy import sparse
from scipy.stats import rankdata, spearmanr

from rheon import Rheon
from rheon._walks import Here
from rheon.arrival import Arrival, Axes, _log_resolvent, _scaled_green
from rheon.graph import Transfer, neighborhood, tract_size, transport
from rheon.kinetic import harmonics


@pytest.mark.parametrize("n", [41, 180])
def test_first_passage(n):
    rng = np.random.default_rng(5507)
    x = rng.normal(size=(n, 7))
    x[n//2:] += 1.7
    local = neighborhood(x, tract_size(n))
    g = transport(x, local)
    a = Arrival(g, local)
    p = g.p.toarray()
    ref = np.linalg.inv(np.eye(n) - a.alpha * p)
    for index in (0, 4, n-1):
        z = np.log(ref[:, index])
        np.testing.assert_allclose(a.log_green(index), z, atol=1e-9, rtol=0)
        slow = _log_resolvent(g.p, index, a.decay)
        np.testing.assert_allclose(slow, z, atol=1e-12, rtol=0)
        charts, way = a.charts([index, 7])
        work = p @ (-np.log(p @ np.exp(z)))
        np.testing.assert_allclose(charts[:, 0], local.average(rankdata(work) / (n + 1)), atol=1e-13)
        np.testing.assert_allclose(way[0], local.average(work)[[index, 7]] - local.average(work)[index], atol=1e-9)


def test_a_place_of_several_cells():
    """The walk to it is the one that stops at any of them, and what other walks say there is the mean over them."""
    rng = np.random.default_rng(51)
    x = rng.normal(size=(300, 4))
    local = neighborhood(x)
    graph = transport(x, local)
    walk, place = Arrival(graph, local), np.array([3, 40, 77])
    visits = np.linalg.inv(np.eye(300) - walk.alpha * graph.p.toarray())
    for factor in (walk.factor, None):
        walk.factor = factor
        np.testing.assert_allclose(walk.log_green_batch([place, 5]), np.log(np.column_stack((visits[:, place].sum(axis=1), visits[:, 5]))), rtol=0, atol=1e-9)
        _, way = walk.charts([place, 5])
        np.testing.assert_allclose(way[1, 0], np.mean([walk.charts([cell, 5])[1][1, 0] for cell in place]), rtol=1e-12)


def test_deep_log_tail():
    n = 210
    p = sparse.diags([np.ones(n-1), np.ones(n-1)], [-1, 1])
    p = (sparse.diags(1 / np.asarray(p.sum(axis=1)).ravel()) @ p).tocsr()
    z = _log_resolvent(p, 0, 4)
    assert np.isfinite(z).all() and z[-1] < np.log(np.finfo(float).tiny)
    assert np.all(np.diff(z) < 0)
    expected = np.logaddexp(z[:-2], z[2:]) - np.log(2) - 4
    assert np.max(abs(expected - z[1:-1])) < 1e-11


@pytest.mark.parametrize("link", [1e-3, 1e-30, 1e-60])
def test_a_pair_of_cells_with_hardly_a_link(link):
    """The chance to come there is as exact as elsewhere. It would be lost to rounding if the steps of the solver fitted the other cells."""
    n, decay, poles = 400, 1 / 20, np.array([0, 200])
    rng, w = np.random.default_rng(1), np.zeros((n, n))
    for k in range(1, 41):
        w[np.arange(n - 2 - k), np.arange(k, n - 2)] = rng.uniform(0.2, 1, n - 2 - k) * np.exp(-(k / 20)**2)
    w[10, n - 2], w[n - 2, n - 1] = link, 1.0
    w += w.T
    degree = w.sum(axis=1)
    true = np.column_stack([_log_resolvent(sparse.csr_matrix(w / degree[:, None]), i, decay) for i in poles])
    walk = Here(sparse.csr_matrix(w / np.sqrt(np.outer(degree, degree))), None, order=rng.permutation(n))
    z = _scaled_green(walk, np.eye(n)[:, poles], -np.expm1(-decay))
    np.testing.assert_allclose(z + np.log(degree)[poles] / 2 - np.log(degree)[:, None] / 2, true, atol=1e-10, rtol=0)


def test_what_no_walker_reaches_has_no_value():
    """And it does not keep the solver going."""
    p = sparse.block_diag([sparse.csr_matrix(np.full((40, 40), 1 / 40)), sparse.csr_matrix(np.full((9, 9), 1 / 9))], format="csr")
    z = _scaled_green(Here(p, None), np.eye(49)[:, 3:4], 0.1)
    assert np.isfinite(z[:40]).all() and np.isnan(z[40:]).all()


def _axes(x):
    local = neighborhood(x, tract_size(len(x)))
    graph = transport(x, local)
    return Axes(Arrival(graph, local), harmonics(graph.symmetric, graph.degree))


def test_axes_of_a_path():
    """From either side of it, and up to the direction also without a root. From one end to the other it is as long as a rank."""
    rng = np.random.default_rng(553)
    n = 335
    t = np.sort(rng.random(n))
    axes = _axes(np.column_stack((t, t * t)) + rng.normal(size=(n, 2)) / 100)
    assert abs(spearmanr(axes.main(), t)[0]) > 0.99
    for root, sign in ((0, 1), (n - 1, -1)):
        late = axes.beside([root])
        assert sign * spearmanr(late, t)[0] > 0.99
        assert 0.8 < np.ptp(late) < 1.0


def test_without_a_root_an_order_starts_on_the_same_side():
    """However the rows are ordered and the space is turned. Only a figure with a mirror has no side to start on."""
    rng = np.random.default_rng(12)
    s = np.sort(rng.random(300))
    u = np.linspace(-1, 1, 301)
    for x, sided in ((np.column_stack((s, s**2)) + rng.normal(size=(300, 2)) / 50, True), (np.column_stack((u, u**2)), False)):
        order, turn = rng.permutation(len(x)), np.linalg.qr(rng.normal(size=(2, 2)))[0]
        y, z = _axes(x).main(), _axes(x[order] @ turn).main()
        np.testing.assert_allclose(y[order], z, atol=1e-9)
        assert np.any(y) == sided


def test_a_star_has_no_axis():
    """Its center is in the middle of all of them, and none of its equal arms can be the main one."""
    turn = np.exp(2j * np.pi * np.arange(3) / 3)
    arm = (np.linspace(0.2, 3, 45)[:, None] + 1j * np.array([-0.08, 0, 0.08])).ravel()
    z = np.r_[0, (turn[:, None] * arm).ravel()]
    axes = _axes(np.column_stack((z.real, z.imag)))
    assert len(axes.poles) >= 3
    assert np.max(np.abs(axes.beside([0]))) < 0.1 / len(z)
    np.testing.assert_array_equal(axes.main(), 0)


def test_how_isolated_an_end_is_does_not_count():
    """A path, and before its first cell one more that hangs on it by a thread."""
    n = 150
    near = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    counts = []
    for thread in (1e-2, 1e-8):
        w = np.where((near > 0) & (near < 4), np.exp(-(near / 3.0) ** 2), 0.0)
        w[0, 1:], w[1:, 0] = 0, 0
        w[0, 1] = w[1, 0] = thread
        degree = w.sum(axis=1)
        h, p = w / np.sqrt(np.outer(degree, degree)), w / degree[:, None]
        graph = Transfer(*map(sparse.csr_matrix, (w, p, h)), degree, 1)
        axes = Axes(Arrival(graph, neighborhood(np.arange(n)[:, None] * 1.0, 6)), harmonics(graph.symmetric, degree))
        assert axes.poles[0] == 0 and axes.poles[-1] == n - 1
        counts.append(axes.count[0, -1])
    assert counts[0] == pytest.approx(counts[1], rel=1e-3) and counts[0] > 0.9


@pytest.mark.parametrize("seed", range(3))
def test_no_arm_of_a_fork_is_preferred(seed):
    """Both are equally late, and the last cell of one of them does not decide about all others."""
    rng, s = np.random.default_rng(seed), np.linspace(0, 1, 500)
    x = np.zeros((1500, 12))
    x[:, 0], x[:, 1] = np.r_[3 * s, 3 + 3 * s, 3 + 3 * s], np.r_[0 * s, 3 * s, -3 * s]
    x += rng.normal(0, 0.35, x.shape)
    t = np.r_[s, 1 + s, 1 + s]
    whole, less = (Rheon(device="cpu").fit(y, root=0).pseudotime_ for y in (x, x[:-1]))
    assert spearmanr(whole, t)[0] > 0.96
    assert np.max(np.abs(whole[:-1] - less)) < 0.05
