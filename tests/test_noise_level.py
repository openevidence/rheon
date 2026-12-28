"""The noise along an axis is what is left of it once the cells that are near along the other half of the axes have told where a cell is."""
from dataclasses import replace

import numpy as np
import pytest

from rheon import Rheon, geometry
from rheon.gaps import groups
from rheon.geometry import noise_level, project, tail_level, unexplained


def clusters(n, k, seed, sep=9.0):
    """As many clusters, all at the same distance from each other, as there are axes. All but one axis tell them apart."""
    rng = np.random.default_rng(seed)
    return sep / np.sqrt(2) * np.eye(k)[np.arange(n) % k] + rng.standard_normal((n, k)), rng


def level(x):
    p = project(x)
    return p.noise * float(p.scale)**2


@pytest.mark.parametrize("n, k", [(900, 8), (1200, 12), (3000, 30), (6000, 12)])
def test_axes_that_tell_clusters_apart_are_no_noise(n, k):
    x, _ = clusters(n, k, 0, sep=10.0)
    p = project(x)
    assert level(x) < 2.1
    assert tail_level(p.values, n) * float(p.scale)**2 > 2.2
    label = p.inverse_rows(groups(p).likely())
    assert label.max() + 1 == k and all(len(np.unique(label[np.arange(n) % k == c])) == 1 for c in range(k))
    assert Rheon(device="cpu").fit(x).abstained_


@pytest.mark.parametrize("bend", [0.0, 4.0])
def test_nothing_changes_where_the_tail_is_noise(bend):
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 1, 2000)
    x = rng.standard_normal((2000, 30))
    x[:, :3] += bend * np.c_[np.cos(4 * t), np.sin(4 * t), t]
    p = project(x)
    assert p.noise == pytest.approx(tail_level(p.values, 2000), rel=0.03) and level(x) == pytest.approx(1.0, abs=0.04)


def test_copies_of_a_cell_are_no_neighbors():
    """They have its noise as well: a level measured against them would be zero."""
    for x in (np.random.default_rng(2).standard_normal((300, 12)), clusters(480, 12, 3)[0]):
        assert level(np.repeat(x, 4, axis=0)) == pytest.approx(level(x), rel=1e-9) and level(x) > 0.9


def test_rows_count_by_their_weights():
    rng = np.random.default_rng(4)
    x, size = clusters(600, 6, 4)[0], rng.integers(1, 5, 600)
    p, q = project(x), project(np.repeat(x, size, axis=0))
    once = replace(q, scores=q.transform(x), order=np.arange(len(x)))
    assert noise_level(once, weight=size / size.sum()) == pytest.approx(q.noise, rel=1e-9)
    assert np.all(unexplained(p.scores, p.noise) < p.values * 1.2)


@pytest.mark.parametrize("n, m", [(16, 3), (12, 5)])
def test_ties_do_not_matter(n, m):
    """Orbits of a rotation: many neighbors of a cell are equally far, and rounding decides which of them are listed."""
    rng = np.random.default_rng(6)
    turn = (2 * np.pi * (np.arange(n)[:, None] / n + rng.random(m))).reshape(-1)
    size = np.tile(rng.random(m) + 1, n)
    x = np.column_stack([f(k * turn) * size**k / k for k in (1, 2, 3) for f in (np.cos, np.sin)])
    q = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    for y in (x[rng.permutation(len(x))], x @ q * np.sqrt(13) + 3):
        assert project(y).noise == pytest.approx(project(x).noise, rel=1e-10)


@pytest.mark.parametrize("gap", [0.0, 1e-11, 1e-8, 1e-5])
def test_axes_of_nearly_the_same_variance(gap):
    """Rounding turns such axes into each other, and with them what either half of the axes tells."""
    rng = np.random.default_rng(6)
    t = rng.uniform(0, 2 * np.pi, 107)
    h = np.column_stack([f(k * t) for k in range(1, 5) for f in (np.cos, np.sin)])
    q = np.linalg.qr(rng.standard_normal((8, 8)))[0]

    def noise(gap, turn=q):
        length = np.r_[1.0, 0.7, 0.15 * (1 + gap * np.linspace(1, 0, 6))]
        return project(np.linalg.qr(h - h.mean(axis=0))[0] * length @ turn).noise

    assert noise(gap) == pytest.approx(noise(gap, np.eye(8)), rel=1e-10)
    assert noise(gap) == pytest.approx(noise(0.0), rel=10 * gap + 1e-10)


@pytest.mark.parametrize("seed", range(3))
def test_a_curve_without_noise_stays_in_one_piece(seed):
    t = np.random.default_rng(seed).uniform(0, 2 * np.pi, 370)
    x = np.column_stack((2 * np.cos(t), 2 * np.sin(t), np.sin(3 * t)))
    assert groups(project(x / np.linalg.norm(x, axis=1, keepdims=True))).likely().max() == 0


def test_only_axes_that_hold_more_than_noise_tell_which_cells_are_near():
    """What small axes have in common, as the rays of a few outlying genes do, makes them no signal."""
    rng = np.random.default_rng(7)
    s, group = rng.uniform(-1, 1, 3000), rng.integers(0, 40, 3000)
    x = np.column_stack((10 * s, 10 * s**3, rng.standard_normal((40, 8))[group] + 0.1 * rng.standard_normal((3000, 8))))
    x -= x.mean(axis=0)
    all_tell, two_tell, variance = unexplained(x, 0.0), unexplained(x, 2.0), np.mean(x**2, axis=0)
    assert np.all(two_tell[2:] > 0.95 * variance[2:]) and np.all(all_tell[2:] < 0.6 * variance[2:])
    assert np.all(two_tell[:2] < 0.01 * variance[:2])


def test_some_cells_tell_how_the_level_moves(monkeypatch):
    """All of them, asked again and again, find the same one as closely as it can be known."""
    rng = np.random.default_rng(8)
    t, y = rng.uniform(0, 1, 6000), rng.standard_normal((6000, 24))
    curve = np.column_stack((5 * np.cos(5 * t), 5 * np.sin(5 * t), 0.1 * y[:, 0], y[:, 1:]))
    for x in (curve, clusters(6000, 12, 9, sep=12.0)[0]):
        monkeypatch.setattr(geometry, "MANY", 10**9)
        whole = level(x)
        for many in (600, 4096):
            monkeypatch.setattr(geometry, "MANY", many)
            assert level(x) == pytest.approx(whole, rel=1.5 * np.sqrt(2 / 6000))
    assert whole == pytest.approx(1.35, rel=0.05)


@pytest.mark.parametrize("n", [3000, 4096, 4097, 9000])
def test_a_loop_along_all_axes_is_no_noise(n):
    """Every axis varies as much as any other, and none is noise, however many cells there are."""
    t = np.random.default_rng(3).uniform(0, 2 * np.pi, n)
    x = np.column_stack([f(k * t) for k in range(1, 5) for f in (np.cos, np.sin)])
    assert level(x + 0.05 * np.random.default_rng(4).standard_normal(x.shape)) < 0.01


@pytest.mark.parametrize("copies", [1, 3])
def test_all_cells_tell_the_same_level_across_copies_and_order(copies):
    """Every cell is asked (zero row striding), copies do not distort the level, and row order does not matter."""
    x = np.repeat(clusters(1200, 12, 5)[0], copies, axis=0)
    whole = level(x)
    assert level(x[np.random.default_rng(0).permutation(len(x))]) == pytest.approx(whole, rel=1e-10)
