"""Both listed and unlisted directed nominations participate in bridge finding."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from rheon import graph


def _all_pairs(x, labels, k, module=graph):
    n, d = x.shape
    groups = labels.max() + 1
    dist = cdist(x, x, "sqeuclidean")
    np.fill_diagonal(dist, np.inf)
    by = np.argsort(dist, kind="stable")[:, :k]
    local = SimpleNamespace(index=by, squared=np.take_along_axis(dist, by, axis=1))
    other = labels[:, None] != labels
    least = np.full(groups, np.inf)
    np.minimum.at(least, labels, np.where(other, dist, np.inf).min(axis=1))
    error = 2 * max(n, d) * graph.EPS * np.sqrt(graph.squared_norm(x).max())
    inside = dist <= ((np.sqrt(least[labels]) + 2 * error) ** 2)[:, None]
    left, right = np.nonzero(inside & other)
    i, j, delta = module._interfaces(x, labels, groups, local)
    assert len(i) == len(left)
    order = np.lexsort((j, i))
    np.testing.assert_array_equal(i[order], left)
    np.testing.assert_array_equal(j[order], right)
    np.testing.assert_allclose(delta[order], dist[left, right], rtol=1e-13, atol=0)


def test_reverse_nominations_certify_the_large_component(monkeypatch):
    # No one lists the outlier; it lists a unique nearest endpoint and
    # its third neighbor is farther than the known minimum in either direction.
    x = np.array([0., 1., 2., 3., 5., 11.])[:, None]
    labels = np.array([0, 0, 0, 0, 0, 1])
    def redundant(*args, **options):
        raise AssertionError("The shortlist proves all contacts between these components")
    monkeypatch.setattr(graph, "_closest_pairs", redundant)
    _all_pairs(x, labels, 3)


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_all_pairs_not_just_the_shortlists(k):
    for seeds in (4, 8, 16):
        rng = np.random.default_rng(seeds)
        y = rng.standard_normal((73, 5))
        labels = np.repeat(np.arange(4), [22, 31, 19, 1])
        _all_pairs(y, labels, k)
        _all_pairs(y + 20 * labels[:, None], labels, k)
        _all_pairs(np.round(y), labels, k)
        _all_pairs(np.eye(73), labels, k)
        _all_pairs(np.zeros((73, 2)), labels, k)
        _all_pairs(y[rng.integers(0, 8, len(y))], labels, k)
