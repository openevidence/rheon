"""Check time ordering against an independent unordered-centers model."""
from dataclasses import replace
import warnings

import numpy as np
import pytest
from scipy.special import digamma, expit, polygamma, softmax
from scipy.spatial.distance import cdist
from scipy.stats import gamma

from rheon import Rheon
from rheon.conditional import _corners, _fit, _log_density, _moments, _weight, condition
from rheon.device import upload
from rheon.geometry import project
from rheon.support import _Comparison
from rheon.tables import host


def _cloud(seed):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(5, 20))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    return np.vstack([rng.normal(size=(n, 20)) * .8 + 2.8 * c
                      for n, c in zip([100, 80, 60, 50, 40], centers)])


@pytest.mark.parametrize("seed", [202600, 202604])
def test_overlapping_clouds_do_not_define_an_order(seed):
    x = _cloud(seed)
    m = Rheon(device="cpu").fit(x)
    assert m.abstained_ and m.is_static_.all()
    assert np.max(m.evidence_) < 1


def test_center_basis_and_posteriors():
    # Except for sampling error, a full-rank affine simplex has orthogonal
    # rows after whitening and inclusion of the constant coordinate.
    rng = np.random.default_rng(9862)
    centers = rng.normal(size=(6, 5))
    p = project(np.repeat(centers, np.arange(2, 8), axis=0))
    # Contracting along the rarest vertex resolves that vertex, but all
    # other vertices have the SAME contraction eigenvalue of -1.
    moment = _moments(p.scores, p.values, 0.)
    rare = p.scores[np.argmax((p.scores**2 / p.values).sum(axis=1))]
    assert np.linalg.norm(moment[0] - rare, axis=1).min() < 1e-10
    np.testing.assert_allclose(moment[1].min(), 2 / len(p.scores))
    mean, prior = _corners(p.scores, 5)
    assert np.max(np.min(cdist(p.scores, mean), axis=1)) < 1e-10
    fits = [_fit(p.scores, .00001, *s) for s in (moment, (mean, prior))]
    best = max(fits, key=lambda fit: fit[1])[0]
    np.testing.assert_allclose(np.sort(best.sum(axis=0)), np.arange(2, 8))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # The final component is well beyond the underflow point.
        prob, _ = _fit(p.scores, .00001, np.vstack((mean, np.full(5, 100.0))), np.full(7, 1 / 7))
    dist = cdist(p.scores, mean, "sqeuclidean")
    np.testing.assert_allclose(prob, softmax(-dist / .00002 + np.log(prior), axis=1), atol=1e-11)


@pytest.mark.parametrize("length", [3, 4, 225])
def test_two_axis_shape_density(length):
    for gap in (.001, .25, 1.0):
        exact = np.log(length - 1) - (length - 2) * gap
        np.testing.assert_allclose(_log_density(gap, 2, length), exact, atol=1e-9)


def _shape_weight(x, p, features):
    # Tensor reference: form the random outer product at each site for
    # each possible assignment rather than contracting center distances.
    mass = p.sum(axis=0)
    means = (p / mass).T @ x
    y = x[:, None, :] - means[None, :, :]
    outer = y[..., :, None] * y[..., None, :]
    mean = np.einsum("ij,ijkl->ikl", p, outer)
    scatter = mean.sum(axis=0)
    d = min(x.shape[1], len(x) - len(mass))
    basis = np.linalg.eigh(scatter)[1][:, -d:]
    scatter = basis.T @ scatter @ basis
    delta = basis.T @ (outer - mean[:, None]) @ basis
    left = np.linalg.inv(scatter) @ delta
    logdet = np.sum(p * np.trace(left @ left, axis1=2, axis2=3))
    logtrace = np.sum(p * (np.trace(delta, axis1=2, axis2=3) / np.trace(scatter))**2)
    gap = np.log(np.trace(scatter) / d) - np.linalg.slogdet(scatter)[1] / d
    gap += (logdet / d - logtrace) / 2
    r = np.eye(len(x)) - (p / mass) @ p.T
    length = max(features, np.trace(r)**2 / np.sum(r**2))
    j = (length - np.arange(d)) / 2
    mean = digamma(d * length / 2) - np.log(d) - digamma(j).mean()
    var = polygamma(1, j).sum() / d**2 - polygamma(1, length * d / 2)
    return expit(gamma.logpdf(gap, mean**2 / var, scale=var / mean) + gap)


@pytest.mark.parametrize("n, d", [(71, 2), (49, 7), (10, 12)])
def test_conditional_scatter_at_uncertain_sites(n, d):
    rng = np.random.default_rng(12201)
    x = rng.normal(size=(n, d))
    x -= x.mean(axis=0)
    p = rng.dirichlet(np.arange(1, 5), size=n)
    # Two labels with the same conditional mean.
    p = np.column_stack((p[:, 0] / 2, p[:, 0] / 2, p[:, 1:]))
    for prob in (p, np.eye(5)[np.arange(n) % 5]):
        expected = _shape_weight(x, prob, d)
        np.testing.assert_allclose(_weight(x, prob, d), expected, rtol=1e-9, atol=1e-12)


def test_symmetric_cloud_of_uncertain_centers():
    rng = np.random.default_rng(145770752)
    centers = np.eye(5, 10) * (4 / np.sqrt(2))
    x = np.repeat(centers, 100, axis=0) + rng.normal(size=(500, 10))
    m = Rheon(device="cpu").fit(x)
    assert m.abstained_ and m.is_static_.all()
    assert np.max(m.evidence_) < 1


def test_tied_likelihoods_use_a_common_start(monkeypatch):
    import rheon.conditional as mixture

    # A single rounding step in a sum of hundreds of terms cannot
    # distinguish equally good fits with permuted center labels.
    p = project(_cloud(202601))
    n = len(p.order)
    first = np.eye(2)[np.arange(n) % 2]
    other = first[:, ::-1]
    fits = iter([(first, 1.), (other, np.nextafter(1., np.inf))])
    monkeypatch.setattr(mixture, "_fit", lambda *args, **kw: next(fits))
    np.testing.assert_array_equal(condition(p).membership, first)
    fits = iter([(first, 1.), (other, 2.)])
    np.testing.assert_array_equal(condition(p).membership, other)


def test_fractional_assignment_intervals():
    p = project(_cloud(202601))
    model = condition(p)
    np.testing.assert_allclose(model.membership.sum(axis=1), 1.0, atol=1e-13)
    assert 0.0 < model.weight < 1.0
    exact = _Comparison(p, "cpu", exact=True).refine().bits
    for count in (len(p.order) // 9, 2 * _Comparison.begin(len(p.order))[0]):
        comparison = _Comparison(p, "cpu")
        comparison.count = count
        found = comparison.refine()
        assert found.lower - 0.015 <= exact <= found.upper + 0.015


@pytest.mark.parametrize("seed", [202600, 202604])
def test_centers_of_a_table_on_the_device(cp, seed):
    p = project(_cloud(seed))
    reference = condition(p)
    there = condition(replace(p, scores=upload(cp, p.scores)), device="cuda")
    np.testing.assert_allclose(reference.membership, host(there.membership), rtol=0, atol=1e-12)
    np.testing.assert_allclose(reference.weight, there.weight, rtol=0, atol=1e-12)
