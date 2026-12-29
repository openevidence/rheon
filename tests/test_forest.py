"""The parallel spanning forest must retain the exact passing order."""
import numpy as np
import pytest

from rheon import gaps, graph
from rheon.geometry import project


def _inputs():
    rng = np.random.default_rng(79845)
    x = rng.normal(size=(883, 5))
    y = x.copy()
    y[:, 0] += np.arange(len(y))%9*39
    p = np.linspace(0., 2*np.pi, 255, endpoint=False)
    u = rng.normal(size=(2400, 26))
    return [x, np.c_[np.cos(p), np.sin(p)], y, np.round(x*2), np.zeros((147, 4)), u, u[:803]*2.**-92]


@pytest.mark.parametrize('x', _inputs(), ids=['random', 'ring', 'separate', 'tied', 'same', 'wide', 'tiny'])
def test_minimum_forest(cp, x):
    k = (len(x)-1).bit_length()
    ref = graph.Contacts.of(x, device='cuda')
    near = graph.Contacts.shared(x, device='cuda')
    assert near.packed is not None
    original = gaps._landscape(x, k, 'cuda', ref)
    with cp.cuda.Stream(non_blocking=True):
        from rheon._mesh import forest

        assert forest(near.packed, x, k) is not None
        actual = gaps._landscape(x, k, 'cuda', near)
    for a, b in zip(original, actual, strict=True):
        np.testing.assert_array_equal(a, b)
    assert len(original[2]) == len(np.unique(original[1])) - 1


def test_retained_cuts(pool, cp, monkeypatch):
    from rheon import _mesh

    rng = np.random.default_rng(4681)
    x = rng.normal(size=(992, 7))
    x[:, 0] += np.arange(len(x)) % 4*21
    p = project(x)
    ref = graph.Contacts.of(p.metric(), device='cuda')
    table = graph.Contacts.shared(p.metric(), device='cuda')
    assert table.packed is not None
    old = gaps.groups(p, near=ref, device='cuda')
    assert old.leaves > 1
    kept = pool.used_bytes()

    def check():
        result = gaps.groups(p, near=table, device='cuda')
        for key, value in vars(old).items():
            np.testing.assert_array_equal(value, getattr(result, key))
        assert pool.used_bytes() == kept

    check()
    original = _mesh._forest
    seen = []

    def reject(*args):
        seen.append(len(original(*args)[1]))
        raise cp.cuda.memory.OutOfMemoryError(1, 1)

    monkeypatch.setattr(_mesh, '_forest', reject)
    check()
    assert seen and seen[0] == len(x) and all(0 < s <= len(x) for s in seen)


@pytest.mark.parametrize('where', ['cpu', 'cuda'])
def test_closest_pairs_of_two_large_groups(where, request):
    """Rows are ruled out if they are farther from the other group than the closest one. All pairs that are as close, but for rounding, are found."""
    if where == 'cuda':
        request.getfixturevalue('cp')
    rng = np.random.default_rng(5)
    a, b = np.arange(0, 4000, 2), np.arange(1, 4000, 2)
    for x in (rng.normal(size=(4000, 6)), np.round(rng.normal(size=(4000, 3)), 1), np.round(rng.normal(size=(4000, 2))), rng.normal(size=(4000, 6)) * 2.0**-90):
        x[a, 0] -= x[a, 0].max() - x[b, 0].min() + 1.5 * 2.0**np.round(np.log2(np.ptp(x[b, 0])))
        square = ((x[a][:, None] - x[b])**2).sum(axis=2)
        i, j, d = graph._closest_pairs(x, a, b, lambda least: least * (1 + 1e-9), device=where)
        left, right = np.nonzero(square <= square.min() * (1 + 1e-9))
        assert set(zip(i, j)) == set(zip(a[left], b[right])) and len(i) == len(left)
        np.testing.assert_allclose(d, square.min(), rtol=1e-8)
        least, i, j = graph._closest_pair(x, a, b, device=where)
        assert least == pytest.approx(square.min(), rel=1e-12) and square[i // 2, j // 2] == pytest.approx(square.min(), rel=1e-12)


def test_the_closest_cell_is_found_far_from_the_origin():
    """Rounding there is larger than the distances: it must not rule out the closest cell itself."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x = np.column_stack((rng.random((201, 2)), np.zeros(201)))
        x[200] = [*x[17, :2], 1e-3]
        x = x @ np.linalg.qr(rng.normal(size=(3, 3)))[0] + 1e6 * rng.normal(size=3)
        square = ((x[:200] - x[200])**2).sum(axis=1)
        least, i, _ = graph._closest_pair(x, np.arange(200), np.arange(200, 201))
        assert least == pytest.approx(square.min(), rel=1e-12) and square[i] == square.min()
