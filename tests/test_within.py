"""Batched within-block distances and the resulting variance bound."""
from itertools import chain
import math
import numpy as np
import pytest
from scipy.spatial.distance import pdist
from rheon import _order_bounds as bounds
from rheon.device import upload


@pytest.mark.parametrize('n, d, k, scale', [(105, 3, 2, -150), (2049, 43, 6, 0), (9500, 4, 19, 120)])
def test_block_costs(cp, n, d, k, scale, monkeypatch):
    rng = np.random.default_rng(918)
    x = np.ldexp(rng.standard_normal((n, d)), scale)
    x[::7] = x[0]
    x = x[::-1, ::-1]
    blocks = math.ceil(n / (k * (n-1).bit_length()))
    original = [x[j::blocks] for j in range(blocks)]
    expected = np.array([bounds._block_cost(a, k) for a in original])
    tiny = bounds.rows_per_block
    with cp.cuda.Stream(non_blocking=True):
        for j, a in enumerate(chain.from_iterable(bounds._slabs(x, blocks))):
            np.testing.assert_array_equal(a, original[j])
        j = 0
        for a in bounds._slabs(x, blocks):
            got = bounds._distances(cp, a).get()
            for row in got:
                np.testing.assert_allclose(row, pdist(original[j], 'sqeuclidean'), rtol=d*np.finfo(float).eps, atol=0)
                j += 1
        assert j == len(expected)
        found = np.array(list(bounds._costs(cp, x, blocks, k)))
        np.testing.assert_allclose(found, expected, atol=0, rtol=n*np.finfo(float).eps)
        host = bounds._trace(x, k)
        # Request the same batches on this small input.
        monkeypatch.setattr(bounds, 'rows_per_block', lambda w: 1 if w == d else tiny(w))
        monkeypatch.setattr(bounds, 'cores', lambda: 1)
        np.testing.assert_allclose(bounds._trace(x, k, device='cuda'), host, rtol=n*np.finfo(float).eps, atol=0)


def test_byte_selection_at_ties_and_exponent_changes(cp):
    rng = np.random.default_rng(264)
    values = rng.uniform(size=(5, 46321))
    values[0] = 0.
    values[1] = np.ldexp(values[1], rng.integers(-500, 450, len(values[1])))
    values[2, ::2] = 0.
    values[3] = np.round(values[3], 1)
    values[4, :3] = [np.nextafter(0., 1.), 0., np.finfo(float).tiny]
    for rank in [1, 2, 13, 21000, values.shape[1]]:
        exact = np.partition(values, rank-1, axis=1)[:, rank-1]
        pivot, short = bounds._shortfalls(cp, upload(cp, values), rank)
        np.testing.assert_array_equal(pivot, exact)
        squared = (np.maximum(exact[:, None] - values, 0.)**2).sum(axis=1)
        np.testing.assert_allclose(short, squared, rtol=values.shape[1]*np.finfo(float).eps, atol=0)
