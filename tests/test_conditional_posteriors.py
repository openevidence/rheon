"""Independent checks of the cell and center normalizations."""
from functools import reduce

import numpy as np
import pytest
from scipy.special import logsumexp

from rheon import conditional as mixture
from rheon.device import upload
from rheon.tables import host


@pytest.mark.parametrize("blocks", [1, 3, 43])
def test_center_statistics_at_different_log_scales(blocks):
    rng = np.random.default_rng(3417)
    x = rng.standard_normal((43, 7))
    scaled = rng.standard_normal((6, x.shape[1]))
    bias = np.array([0., -1., -4., -40., -730., -900.])
    # Include a center with zero representable membership in every cell.
    score = x @ scaled.T + bias
    density = logsumexp(score, axis=1)
    log_p = score - density[:, None]
    total = logsumexp(log_p, axis=0)
    means = np.exp(log_p - total).T @ x
    stats = (mixture._statistics(part, scaled, np.zeros_like(bias), bias) for part in np.array_split(x, blocks))
    likelihood, shift, mass, moment = reduce(mixture._combine, stats)
    np.testing.assert_allclose(likelihood, density.sum(), rtol=1e-14)
    np.testing.assert_allclose(shift + np.log(mass), total, atol=1e-12, rtol=0)
    np.testing.assert_allclose(moment / mass[:, None], means, atol=1e-12, rtol=0)


def test_equal_likelihoods_still_average_within_a_remote_center():
    # At this distance a log normalizer cannot distinguish adding 1 or
    # adding the entire cell count. The conditional mean remains finite.
    x = np.arange(24, dtype=float).reshape(8, 3)
    _, _, mass, moment = mixture._statistics(x, np.zeros((2, 3)), np.zeros(2), np.array([0., -1e20]))
    np.testing.assert_array_equal(moment[1] / mass[1], x.mean(axis=0))


def test_same_posterior_across_tiles_and_threads(monkeypatch):
    rng = np.random.default_rng(39)
    x = rng.normal(size=(173, 4))
    initial = (x, .6, x[:4].copy(), np.full(4, .25))
    expected, score = mixture._fit(*initial)
    monkeypatch.setattr(mixture, "blocks", lambda n, k: (slice(i, min(n, i + 43)) for i in range(0, n, 43)))
    found, actual = mixture._fit(*initial)
    np.testing.assert_allclose(actual, score, rtol=0, atol=1e-12)
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("where", ["host", "device"])
def test_resolved_prior_odds_under_a_large_common_score(where, request):
    # At either site the two coincident centers have prior odds 1:3.
    # Their common geometric score dwarfs both log priors and log(2).
    x = np.repeat([[-1., 0.], [1., 0.]], 8, axis=0)
    centers = x[[0, 1, -2, -1]]
    prior = np.array([1., 3., 1., 3.]) / 8
    p, _ = mixture._fit(x if where == "host" else upload(request.getfixturevalue("cp"), x), 2.**-62, centers, prior)
    expected = np.repeat([[.25, .75, 0., 0.], [0., 0., .25, .75]], 8, axis=0)
    np.testing.assert_allclose(host(p), expected, rtol=0, atol=1e-15)


def test_the_same_fit_on_the_device(cp):
    rng = np.random.default_rng(628)
    x = rng.standard_normal((9109, 7))
    x[:5000, 0] += 4
    centers = np.stack([x[:5000].mean(0), x[5000:].mean(0)])
    reference, score = mixture._fit(x, 0.4, centers, np.array([0.3, 0.7]))
    actual, ours = mixture._fit(upload(cp, x), 0.4, centers, np.array([0.3, 0.7]))
    np.testing.assert_allclose(host(actual), reference, rtol=0, atol=1e-11)
    assert abs(ours - score) < 1e-12
