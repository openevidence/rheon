"""An exposure moves all cells along one line and changes their noise with their place on it. A path does so too only by accident."""
import numpy as np
import pytest

from rheon.geometry import EPS, midrank, project
from rheon.support import _responses, _told, certify


def components(x, k):
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    return u[:, :k] * s[:k]


def test_correlation_with_the_exposure_by_rank():
    rng = np.random.default_rng(6028)
    n = 248
    x = rng.normal(size=(n, 8))
    x[1:9, 2] = x[0, 2]
    x[:5, 4] = np.arange(5) * 3.0 * n * EPS
    x[:n // 2, 6] = 1.0
    x[n // 2:, 6] = -1.0
    x[:, -1] = 0.0
    energy = x[:, 0] + x[:, 4]

    def direction(y, error=None):
        z = midrank(y, error)
        z -= z.mean()
        return z / np.linalg.norm(z) if z.any() else z

    expected = np.array([direction(energy, EPS * n) @ direction(column) for column in x.T])
    np.testing.assert_allclose(_responses(x, energy, EPS * n), expected, rtol=n * EPS, atol=n * EPS)


def test_close_values_do_not_chain():
    """Ranks compare values themselves, so that none of them collapses when many cells lie close together."""
    x = np.arange(12.0)
    np.testing.assert_array_equal(midrank(x, 0.6), x + 1 + np.r_[0.5, np.zeros(10), -0.5])
    np.testing.assert_array_equal(midrank(np.array([3.0, 1.0, 3.0, 2.0, 3.0]), 0.0), [4, 1, 4, 2, 4])


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
def test_the_share_of_the_exposure_that_the_place_tells(share):
    rng = np.random.default_rng(3)
    n = 20000
    place = rng.normal(size=n)
    exposure = np.sqrt(share) * place + np.sqrt(1 - share) * rng.normal(size=n)
    # Two readings with errors as large as what they measure.
    energy = [exposure + rng.normal(size=n) for _ in range(2)]
    assert abs(_told(place, energy, 0.0) - share) < 0.03
    by = rng.permutation(n)
    assert _told(place[by], [e[by] for e in energy], 0.0) == pytest.approx(_told(place, energy, 0.0), abs=1e-12)
    # It need not rise with the place.
    assert abs(_told(np.abs(place), [e**2 for e in energy], 0.0) - _told(place, [e**2 for e in energy], 0.0)) < 0.05


@pytest.mark.parametrize("n", [300, 3000])
def test_noise_that_is_the_same_everywhere_is_no_exposure(n):
    """Its two readings have nothing in common but error, whatever the ratio of two errors may be."""
    told = []
    for seed in range(200):
        rng = np.random.default_rng([4, seed])
        told.append(_told(rng.normal(size=n), [rng.chisquare(5, n) for _ in range(2)], 0.0))
    assert np.mean(told) < 0.01 and np.mean(np.array(told) > 0.1) < 0.02


def test_without_noise_axes_every_line_may_be_an_exposure():
    rng = np.random.default_rng(0)
    assert _told(rng.normal(size=500), [np.zeros(500), np.zeros(500)], 0.0) == 1.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_ramp_of_depth_is_no_order_however_many_cells_show_it(seed):
    """Log counts that are not normalized bend a little, so that both views see the depth."""
    rng = np.random.default_rng(seed)
    gene, depth = rng.dirichlet(np.ones(300)), np.linspace(500, 10000, 1200)
    x = components(np.log1p(rng.poisson(depth[:, None] * gene)), 20)
    assert certify(project(x)).bits < 0.5


@pytest.mark.parametrize("seed", [0, 1])
def test_a_straight_path_is_an_order(seed):
    """Every gene changes at a constant rate, and the noise does not."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 1, 2000)
    mean = np.exp(rng.normal(0, 1.2, 800) + rng.normal(0, 1.0, 800) * (t[:, None] - 0.5))
    count = rng.poisson(5000 * mean / mean.sum(axis=1, keepdims=True))
    x = components(np.log1p(1e4 * count / count.sum(axis=1, keepdims=True)), 15)
    assert certify(project(x)).bits > 1.2


def test_a_group_too_small_to_tell_goes_by_all_cells():
    """As many cells as axes and one always lie on a sphere, as 0/1 counts do. That says nothing. So a small set may be no more than an exposure, but a small
    group in larger data is measured like all other cells, and these tell."""
    for seed in range(3):
        rng = np.random.default_rng([seed, 40])
        t = rng.uniform(0, 1, 40)
        arc = np.c_[2 * np.cos(4 * t), 2 * np.sin(4 * t), 2 * t, np.zeros((40, 47))] + 0.15 * rng.standard_normal((40, 50))
        cloud = 12 * np.eye(50)[3] + 0.3 * rng.standard_normal((400, 50))
        p = project(np.vstack([arc, cloud]))
        # Evidence for one of several groups counts in proportion to its cells.
        assert certify(project(arc)).bits < 1 < 440 / 40 * p.inverse_rows(certify(p).evidence)[:40].max()
