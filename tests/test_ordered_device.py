"""The GPU comparisons preserve the exact choice, including boundary ties."""
import numpy as np
import pytest

from rheon import geometry, topology


@pytest.mark.parametrize('kind', ['random', 'tied', 'negative', 'replicated', 'small'])
def test_site_order(kind):
    rng = np.random.default_rng(13)
    x = rng.normal(size=(3587, 9))
    w = np.asarray([0., 0., .21, 0., .32, .78, 1., 0., .79])
    if kind == 'tied':
        x[:, 2] = np.round(x[:, 2])
    if kind == 'negative':
        x = x.T.copy().T[::-1, ::-1]
    if kind == 'replicated':
        x[::3] = x[1]
    if kind == 'small':
        x[:, 2] *= np.nextafter(0., 1.)
    a = np.unique(x[:, w > 0] * w[w > 0], axis=0, return_index=True, return_inverse=True)
    b = topology._sites(x, w)
    for left, right in zip(a, b):
        assert left.dtype == right.dtype
        assert left.tobytes() == right.tobytes()


@pytest.mark.parametrize('n, d, size', [(33, 1, 32), (265, 2, 4), (2013, 37, 177), (13511, 59, 31)])
def test_unique_greedy_cover(cp, n, d, size):
    from rheon import _ordered

    y = np.random.default_rng(464).standard_normal((n, d))
    with cp.cuda.Stream(non_blocking=True):
        for x in (y, y[::-1, ::-1], y.T.copy().T, y * 2.**-400, y * 2.**400):
            expected = topology._landmarks(x, size)
            actual = _ordered.landmarks(x, geometry.squared_norm(x), size, 'cuda')
            assert actual is not None
            np.testing.assert_array_equal(actual[0], expected[0])
            assert actual[1].hex() == expected[1].hex()


def test_equal_farthest_and_subnormal(cp):
    from rheon import _ordered

    a = np.arange(10, dtype=float).reshape(5, 2)
    for y in (np.repeat(a, 2, axis=0), np.ones_like(a), a * np.nextafter(0., 1.)):
        host = topology._landmarks(y, 2)
        assert _ordered.landmarks(y, geometry.squared_norm(y), 2, 'cuda') is None
        other = topology._landmarks(y, 2, device='cuda')
        np.testing.assert_array_equal(other[0], host[0])
        assert other[1] == host[1]


@pytest.mark.parametrize('n', [1, 37, 512, 4113, 82663])
def test_interval_endpoints(cp, n):
    from rheon import _ordered

    rng = np.random.default_rng(9613)
    x = rng.standard_normal(n)
    grid = 2.**-51
    with cp.cuda.Stream(non_blocking=True):
        for arr, eps in ((x, 0.), (x[::2], .2), (x.round(1), 0.), (x * np.nextafter(0., 1.), 0.),
                         (np.zeros(n), 0.), (np.copysign(1., x), .875),
                         (1 + rng.permutation(n)*grid, np.nextafter(grid/2, -np.inf))):
            expected = geometry.midrank(arr, eps)
            actual = _ordered.midrank(arr, eps, 'cuda')
            assert actual is not None
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(geometry.midrank(arr, device='cuda'), geometry.midrank(arr))
    assert _ordered.midrank(np.array([1., np.nan]), 0., 'cuda') is None


def test_allocation_failure(cp, monkeypatch):
    from rheon import _ordered

    y = np.random.default_rng(11).standard_normal((915, 12))
    calls = []

    def refuse():
        calls.append(True)
        raise cp.cuda.memory.OutOfMemoryError(10, 1)

    monkeypatch.setattr(_ordered, 'kernels', refuse)
    reference = topology._landmarks(y, 23)
    actual = topology._landmarks(y, 23, 'cuda')
    np.testing.assert_array_equal(actual[0], reference[0])
    assert actual[1] == reference[1]
    np.testing.assert_array_equal(geometry.midrank(y[:, 0], device='cuda'), geometry.midrank(y[:, 0]))
    assert len(calls) == 2
