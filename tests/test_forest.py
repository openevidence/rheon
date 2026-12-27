"""The parallel spanning forest must retain the exact passing order."""
import numpy as np
import pytest

from rheon import gaps, graph
from rheon.geometry import project


@pytest.fixture
def gpu():
    cp = pytest.importorskip('cupy')
    if not cp.is_available() or cp.cuda.runtime.is_hip or int(cp.cuda.Device().compute_capability) < 80:
        pytest.skip('integer matrix instructions required')
    return cp


def _inputs():
    rng = np.random.default_rng(79845)
    x = rng.normal(size=(883, 5))
    y = x.copy()
    y[:, 0] += np.arange(len(y))%9*39
    p = np.linspace(0., 2*np.pi, 255, endpoint=False)
    u = rng.normal(size=(2400, 26))
    return [x, np.c_[np.cos(p), np.sin(p)], y, np.round(x*2), np.zeros((147, 4)), u, u[:803]*2.**-92]


@pytest.mark.parametrize('x', _inputs(), ids=['random', 'ring', 'separate', 'tied', 'same', 'wide', 'tiny'])
def test_minimum_forest(gpu, x):
    k = (len(x)-1).bit_length()
    ref = graph.Contacts.of(x, device='cuda')
    near = graph.Contacts.shared(x, device='cuda')
    assert near.packed is not None
    original = gaps._landscape(x, k, 'cuda', ref)
    with gpu.cuda.Stream(non_blocking=True):
        from rheon._mesh import forest

        assert forest(near.packed, x, k) is not None
        actual = gaps._landscape(x, k, 'cuda', near)
    for a, b in zip(original, actual, strict=True):
        np.testing.assert_array_equal(a, b)
    assert len(original[2]) == len(np.unique(original[1])) - 1


def test_retained_cuts(gpu, monkeypatch):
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
    pool = gpu.cuda.MemoryPool()
    monkeypatch.setattr(gpu.cuda, 'MemoryPool', lambda: pool)

    def check():
        result = gaps.groups(p, near=table, device='cuda')
        for key, value in vars(old).items():
            np.testing.assert_array_equal(value, getattr(result, key))
        assert pool.total_bytes() == 0

    check()
    original = _mesh._forest
    seen = []

    def reject(*args):
        seen.append(len(original(*args)[1]))
        raise gpu.cuda.memory.OutOfMemoryError(1, 1)

    monkeypatch.setattr(_mesh, '_forest', reject)
    check()
    assert seen == [len(x)]


def test_closest_pair_of_two_large_groups(gpu, monkeypatch):
    """The device only rules out rows that are farther from the other group than the closest one."""
    rng = np.random.default_rng(5)
    for x in (rng.normal(size=(4000, 6)), np.round(rng.normal(size=(4000, 3)), 1), rng.normal(size=(4000, 6)) * 2.0**-90):
        a, b = np.arange(0, 4000, 2), np.arange(1, 4000, 2)
        x[a, 0] -= x[a, 0].max() - x[b, 0].min() + 0.5 * np.ptp(x[b, 0])
        expected = graph._closest_pair(x, a, b)
        monkeypatch.setattr(graph, 'BLOCK_BYTES', 1 << 16)
        assert graph._closest_pair(x, a, b, device='cuda') == expected == graph._closest_pair(x, a, b)
        monkeypatch.undo()
        i, j = np.unravel_index(np.argmin(((x[a][:, None] - x[b])**2).sum(axis=2)), (2000, 2000))
        assert expected == (pytest.approx(((x[a[i]] - x[b[j]])**2).sum(), rel=1e-12), a[i], b[j])
