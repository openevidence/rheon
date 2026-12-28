"""The bounded representation spans the same two exposure frames."""
import numpy as np
import pytest

from rheon import support
from rheon.geometry import EPS, project


def test_unresolved_chart_requires_original_basis():
    from rheon._cosine import _maps

    # A rank defect; then a repeated canonical angle and a singular
    # value indistinguishable from the permutation floor.
    n, d = 512, 3
    floor = np.sqrt(d/(n-1))
    gram = np.diag([n/2] * (2*d) + [n])
    def mapped(a):
        gram[:d, d:2*d] = gram[d:2*d, :d] = np.diag(a) * n/2
        return _maps(gram, n, d, floor, n*EPS)
    assert mapped([.9, .4, .2]) is not None
    assert mapped([.9, .9, .2]) is None
    assert mapped([.9, floor, .01]) is None
    gram[0, 0] = 0.
    assert mapped([0., .4, .2]) is None


@pytest.mark.parametrize('ties', [False, True])
def test_column_pairs_and_empty_charts(cp, ties):
    from rheon._cosine import factor

    n, d = 2048, 12
    rng = np.random.default_rng(8)
    first, second = rng.normal(size=(2, n))
    second += first / 2
    if ties:
        first = np.round(first, 1)
        second = np.round(second, 1)
    floor = np.sqrt(d/(n-1))
    with cp.cuda.Stream(non_blocking=True):
        table = factor(cp, [first, second], d, 0., floor)
        assert table is not None
        a, b = np.column_stack(tuple(table.panels())).T.reshape(2, d, n)
        assert factor(cp, [first, first], d, 0., floor) is None
        assert factor(cp, [first, (first > 0.).astype(float)], d, 0., floor) is None
        assert factor(cp, [first, np.zeros(n)], d, 0., floor) is None
    q, z = (support._contrasts(x, d, 0.) for x in (first, second))
    u, s, vt = np.linalg.svd(z.T @ q, full_matrices=False)
    left, right = q @ vt.T, z @ u
    signs = np.sign(np.einsum('ij,ji->j', left, a))
    tolerance = n * EPS / min(-np.diff(s))
    np.testing.assert_allclose(table.paired, s, atol=n*EPS, rtol=0.)
    np.testing.assert_allclose(a.T * signs, left, atol=tolerance, rtol=0.)
    np.testing.assert_allclose(b.T * signs, right, atol=tolerance, rtol=0.)


@pytest.mark.parametrize('with_centers', [False, True])
def test_paired_walk_uses_every_column(cp, with_centers, monkeypatch):
    from rheon.conditional import condition
    rng = np.random.default_rng(42)
    n = 513
    x = rng.normal(size=(n, 13))
    x += rng.normal(size=(n, 1)) * np.arange(13)**.25
    p = project(x)
    second = support._Comparison(p, 'cuda')
    assert second.prepared[1].table is not None
    monkeypatch.setattr(support, 'factor', lambda *args: None)
    first = support._Comparison(p, 'cuda')
    assert first.prepared[1].table is None
    centers = condition(p, device='cuda') if with_centers else None
    assert (centers is not None) == with_centers
    first.centers = second.centers = centers
    for count in [7, 14, n]:
        first.count = second.count = count
        a, b = first.refine(), second.refine()
        assert a.active == b.active and a.modes == b.modes
        np.testing.assert_allclose([a.bits, a.lower, a.upper, a.nuisance_share],
                                   [b.bits, b.lower, b.upper, b.nuisance_share],
                                   atol=n*EPS, rtol=n*EPS)
        for p1, p2 in zip(first.carried, second.carried):
            np.testing.assert_allclose(p1, p2, atol=n*EPS, rtol=n*EPS)
