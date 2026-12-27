"""Closed loops: chance holes, open arcs, meeting branches, dense populations, sparse rings in large data, and invariance."""
import numpy as np
import pytest

from rheon import Rheon, model
from rheon.gaps import gap, groups
from rheon.geometry import project
from rheon.topology import GRID, SAMPLE, detect_cycles


def _embed(z, noise, rng, dim=20):
    q = np.linalg.qr(rng.standard_normal((dim, z.shape[1])))[0]
    return z @ q.T + noise * rng.standard_normal((len(z), dim))


def _loops(x):
    return detect_cycles(project(x))[0]


def _circle(t):
    return np.c_[np.cos(t), np.sin(t)]


def _agreement(x, t):
    """Number of loops, and how well the phase follows the true angle of the cells that have one (1: perfectly)."""
    p = project(x)
    count, phase = detect_cycles(p)
    on = np.isfinite(t)
    f = p.inverse_rows(phase)[on]
    return count, max(abs(np.exp(1j * (f - s * t[on])).mean()) for s in (-1, 1))


@pytest.mark.parametrize("n", [600, 3000])
def test_closed_rings_are_found(n):
    for seed in range(3):
        rng = np.random.default_rng([1, n, seed])
        t = rng.uniform(0, 2 * np.pi, n)
        assert _loops(_embed(_circle(t), 0.08, rng)) == 1
        assert _loops(_embed(np.c_[1.35 * np.cos(t), 0.65 * np.sin(t)], 0.05, rng)) == 1


def test_most_small_rings_are_found():
    """Of 150 cells chance puts so few on a stretch of some rings that they cannot be told from open ones, the more the wider they scatter."""
    found = np.empty((3, 30))
    for seed in range(30):
        rng = np.random.default_rng([1, 150, seed])
        t = rng.uniform(0, 2 * np.pi, 150)
        found[:, seed] = [_loops(_embed(_circle(t), 0.08, rng)), _loops(_embed(np.c_[1.35 * np.cos(t), 0.65 * np.sin(t)], 0.05, rng)),
                          _loops(_embed(_circle(t), 0.2, rng, 5))]
    # In the long run 95, 93 and 70 % of them are found.
    assert np.all((found == 1).mean(axis=1) >= [0.8, 0.8, 0.5])


def test_a_figure_eight_has_two_loops():
    rng = np.random.default_rng(2)
    t = rng.uniform(0, 2 * np.pi, 900)
    z = _circle(t) + np.where(rng.random(900) < 0.5, 1.0, -1.0)[:, None] * [1.0, 0.0]
    assert _loops(_embed(z, 0.05, rng)) == 2


@pytest.mark.parametrize("n", [200, 1000, 4000])
def test_structureless_clouds_have_no_loop(n):
    for seed in range(4):
        rng = np.random.default_rng([3, n, seed])
        r, t = np.sqrt(rng.random(n)), rng.uniform(0, 2 * np.pi, n)
        clouds = [rng.standard_normal((n, 2)), rng.standard_normal((n, 8)), rng.standard_t(3, (n, 5)), rng.random((n, 3)), r[:, None] * _circle(t),
                  _embed(r[:, None] * _circle(t), 0.05, rng)]
        for x in clouds:
            assert _loops(x) == 0


def test_an_open_arc_is_no_loop():
    for seed in range(5):
        rng = np.random.default_rng([4, seed])
        assert _loops(_embed(_circle(rng.uniform(0.35, 2 * np.pi - 0.35, 1000)), 0.05, rng)) == 0


@pytest.mark.parametrize("dim, n", [(2, 1000), (2, 5000), (20, 5000)])
def test_more_cells_do_not_blur_the_difference_between_a_ring_and_an_arc(dim, n):
    """In two dimensions the noise is not known, and in dense data an edge of the ring is shorter than the noise: the scatter has to be measured."""
    for seed in range(3):
        rng = np.random.default_rng([10, dim, n, seed])
        for end, loops in ((2 * np.pi, 1), (2 * np.pi - 0.5, 0)):
            z = _circle(rng.uniform(0, end, n))
            x = z + 0.08 * rng.standard_normal(z.shape) if dim == 2 else _embed(z, 0.08, rng, dim)
            assert _loops(x) == loops, (end, seed)


def test_a_tip_that_comes_close_to_the_start_is_no_loop():
    """The hole is large and real, but eight noise SD of empty space separate the two ends of the path."""
    for seed in range(5):
        rng = np.random.default_rng([5, seed])
        s = rng.random(900)
        z = (1 + 0.32 * s)[:, None] * _circle(2 * np.pi * s)
        assert _loops(_embed(z, 0.04, rng)) == 0


def test_a_path_that_passes_itself_makes_no_loop():
    """A path comes in, turns round once and leaves seven noise SD away from where it came in. The hole is real and the jump too short to prove a gap, but
    the path goes on where the ring would turn: the ring tears when it follows the cells."""
    for seed in range(4):
        rng = np.random.default_rng([12, seed])
        s = rng.uniform(-2.0, 2 * np.pi + 2.0, 4000)
        t = np.clip(s, 0, 2 * np.pi)
        assert _loops(_embed(np.c_[np.sin(t) + s - t, -np.cos(t), 0.35 * t / (2 * np.pi)], 0.05, rng)) == 0


@pytest.mark.parametrize("m", [15, 20, 45])
def test_lattices_have_no_loop(m):
    """Above the landmark budget a point that is no landmark leaves a hole among the landmarks, and all other loops are alike."""
    a, b = np.meshgrid(np.arange(-m, m + 1.0), np.arange(-m, m + 1.0))
    for z in (np.c_[a.ravel(), b.ravel()], np.c_[(a + 0.5 * (b % 2)).ravel(), b.ravel() * np.sqrt(3) / 2]):
        assert _loops(z / m) == 0
        assert _loops(z[np.sum(z**2, axis=1) <= m * m] / m) == 0


@pytest.mark.parametrize("n", [4000, 12000])
def test_a_dense_population_neither_hides_a_ring_nor_bends_its_phase(n):
    for seed in range(3):
        rng = np.random.default_rng([11, n, seed])
        # Half of the cells beside the ring; nine tenths of them on it.
        for m, middle, width in ((n // 2, [1.55, 0.0], 0.12), (n // 10, [-1.0, 0.0], 0.25)):
            t = np.r_[rng.uniform(0, 2 * np.pi, m), np.full(n - m, np.nan)]
            z = np.r_[_circle(t[:m]), middle + width * rng.standard_normal((n - m, 2))]
            count, agreement = _agreement(_embed(z, 0.05, rng), t)
            assert count == 1 and agreement > 0.99, (seed, m, count, agreement)


def test_landmarks_find_a_sparse_ring_in_large_data():
    """Landmarks chosen farthest first cover a ring that holds a twentieth of the cells."""
    n = 30000
    for seed in range(2):
        rng = np.random.default_rng([6, seed])
        m = n // 20
        z = np.r_[_circle(rng.uniform(0, 2 * np.pi, m)), 0.12 * rng.standard_normal((n - m, 2))]
        assert _loops(_embed(z, 0.05, rng)) == 1


@pytest.mark.parametrize("seed", [4, 6])
def test_a_very_dense_ring_is_not_torn_by_a_bump_of_its_curve(seed):
    """Among 150,000 cells the landmarks lie several noise SD off the ring. A narrow bump of the curve there keeps few cells and looks like a gap."""
    rng = np.random.default_rng([13, 150000, 3, seed])
    t = rng.uniform(0, 2 * np.pi, 150000)
    count, agreement = _agreement(_embed(_circle(t), 0.08, rng, 3), t)
    assert count == 1 and agreement > 0.99, (count, agreement)


@pytest.mark.parametrize("count, distance", [(4, 6.0), (5, 5.0), (8, 6.0), (12, 8.0)])
def test_separate_clusters_around_an_empty_middle_are_no_loop(count, distance):
    """The hole is real, but there are gaps between the clusters."""
    for seed in range(4):
        rng = np.random.default_rng([18, count, seed])
        center = _circle(2 * np.pi * np.arange(count) / count) * distance / 2 / np.sin(np.pi / count)
        z = np.repeat(center, 100, axis=0) + rng.standard_normal((100 * count, 2))
        assert _loops(z) == 0, seed
        assert _loops(_embed(z, 1.0, rng)) == 0, seed


@pytest.mark.parametrize("ratio", [2.0, 5.0, 8.0])
def test_thin_sides_of_an_ellipse_are_no_gaps(ratio):
    """Cells spread evenly in angle are `ratio` times as dense at the tips as on the long sides."""
    for seed in range(3):
        rng = np.random.default_rng([19, int(ratio), seed])
        t = rng.uniform(0, 2 * np.pi, 1400)
        assert _loops(_embed(np.c_[ratio * np.cos(t), np.sin(t)], 0.06, rng, 30)) == 1, seed


def test_the_groups_of_the_certificate_can_be_used_again():
    rng = np.random.default_rng(14)
    p = project(_embed(np.r_[_circle(rng.uniform(0, 2 * np.pi, 500)), [6.0, 0.0] + 0.3 * rng.standard_normal((500, 2))], 0.08, rng))
    count, phase = detect_cycles(p)
    again, same = detect_cycles(p, tree=groups(p))
    assert count == again == 1 and np.array_equal(phase, same, equal_nan=True)
    # The phase belongs to the ring and not to the cluster beside it.
    assert np.isfinite(p.inverse_rows(phase)[:500]).all() and np.isnan(p.inverse_rows(phase)[500:]).all()


@pytest.mark.parametrize("n, dim, noise", [(180, 12, 0.15), (400, 20, 0.2), (1400, 50, 0.2)])
def test_a_noisy_ring_is_active_by_the_evidence_of_its_loop(n, dim, noise):
    """The two views agree on less than one bit of order here, but the hole is no accident."""
    for seed in range(3):
        rng = np.random.default_rng([15, n, dim, seed])
        t = rng.uniform(0, 2 * np.pi, n)
        m = Rheon(device="cpu", random_state=0).fit(_embed(_circle(t), noise, rng, dim))
        assert m.n_cycles_ == 1 and not m.abstained_ and np.isfinite(m.cyclic_phase_).all()
        assert max(abs(np.exp(1j * (m.cyclic_phase_ - s * t)).mean()) for s in (-1, 1)) > 0.95


def test_an_undecided_hole_is_settled_by_more_landmarks():
    """With SAMPLE landmarks this hole lives hardly longer than twice their distance from the farthest cell; it might be filled by other cells."""
    found = [_loops(_embed(_circle(np.random.default_rng([16, s]).uniform(0, 2 * np.pi, 1400)), 0.2, np.random.default_rng([17, s]), 50)) for s in range(6)]
    assert sum(found) >= 5


def test_calls_and_phases_do_not_depend_on_order_axes_scale_or_seed_above_the_landmark_budget():
    rng = np.random.default_rng(7)
    n = 6 * SAMPLE
    x = _embed(_circle(rng.uniform(0, 2 * np.pi, n)), 0.08, rng)
    count, phase = detect_cycles(project(x))
    assert count == 1
    perm, turn = rng.permutation(n), np.linalg.qr(rng.standard_normal((20, 20)))[0]
    for y, back in ((x[perm], np.argsort(perm)), (x @ turn, slice(None)), (-3.7 * x + 11.0, slice(None))):
        c, f = detect_cycles(project(y))
        assert c == 1
        p, q = project(x).inverse_rows(phase), project(y).inverse_rows(f)[back]
        same = min(np.abs(np.angle(np.exp(1j * (p - s * q)))).max() for s in (-1, 1))
        assert same < 1e-6, same
    a, b = (Rheon(device="cpu", random_state=s).fit(x).cyclic_phase_ for s in (0, 1))
    assert np.array_equal(a, b)


def _odds(share, blur):
    """Log odds of a gap between points on a circle of length 1."""
    return gap(np.bincount((share * GRID).astype(int) % GRID, minlength=GRID), blur * GRID)


@pytest.mark.parametrize("blur", [0.0, 0.01])
def test_gap_odds_tell_a_gap_from_a_thin_stretch_and_from_none(blur):
    rng = np.random.default_rng(8)
    for n in (300, 2000, 20000):
        u, noise = rng.random(20 * n), blur * rng.standard_normal(n)
        hole = np.abs(u - 0.5) < 0.05
        assert _odds((rng.random(n) + noise) % 1.0, blur) < 0
        assert _odds((u[~hole][:n] + noise) % 1.0, blur) > 3
    # At 2000 cells about sixty are left in the stretch, enough to see that it is not empty.
    assert _odds(u[~hole | (rng.random(len(u)) < 0.3)][:2000], 0.0) < 0
    # A population that holds most of the cells is no gap, however steep it is.
    crowd = (0.5 + 0.03 * rng.standard_normal(15000)) % 1.0
    assert _odds(np.r_[rng.random(3000), crowd], 0.01) < 0


def test_gap_odds_do_not_depend_on_where_the_circle_begins_or_on_its_direction():
    rng = np.random.default_rng(9)
    u = np.floor(np.r_[0.1 * rng.random(150), 0.3 + 0.1 * rng.random(150), 0.7 + 0.05 * rng.random(150)] * 512) / 512 + 0.5 / 512
    odds = _odds(u, 0.004)
    assert odds > 0
    for v in ((u + 100 / 512) % 1.0, 1.0 - u):
        assert abs(_odds(v, 0.004) - odds) < 1e-3


@pytest.mark.parametrize("dims, factors", [(6, False), (80, False), (400, True)])
def test_a_ring_beside_static_cells_can_be_turned_round(dims, factors, monkeypatch):
    """A few static cells near a closed ring are in its component but not on it. Which way round the ring goes is chosen later, once other components are known,
    and only its own cells move."""
    if factors:
        monkeypatch.setattr(model, "BLOCK_BYTES", 1 << 12)      # as for many cells
    for seed in range(8):
        rng = np.random.default_rng(seed)
        t = rng.uniform(0, 2 * np.pi, 180)
        x = 0.36 / np.sqrt(dims) * rng.standard_normal((274, dims))
        x[:180, 0] += 4 * np.cos(t)
        x[:180, 1] += 4 * np.sin(t)
        x[180:194, 2] += 12
        x[194:, 3] -= 60
        m = Rheon(device="cpu").fit(x)
        assert isinstance(m.velocity_, np.ndarray) != factors
        velocity = m.velocity_.toarray() if factors else m.velocity_
        assert m.velocity_.shape == x.shape and not velocity[m.is_static_].any() and not m.growth_rate_[m.is_static_].any()
        assert np.all(m.is_static_[180:]) and not np.any(m.is_static_[:180])
        assert np.all(np.any(velocity[:180] != 0, axis=1))
