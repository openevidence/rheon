"""The device may count the cells in the slices of a pass, but never decides a dip or a merge."""
from unittest.mock import patch

import numpy as np
import pytest

from rheon import _passes, gaps, graph
from rheon.geometry import project


@pytest.fixture
def gpu():
    cp = pytest.importorskip('cupy')
    if not cp.is_available() or cp.cuda.runtime.is_hip or int(cp.cuda.Device().compute_capability) < 80:
        pytest.skip('integer matrix instructions required')
    return cp


def measured(p, table):
    """The groups, and what was counted at every pass and by whom."""
    calls = []
    original = gaps.Looks.counts

    def observe(self, r, c):
        few, most = original(self, r, c)
        calls.append((few.copy(), most.copy(), bool(self.batches) and self.batches[c].counts(r) is not None))
        return few, most

    with patch.object(gaps.Looks, 'counts', observe):
        tree = gaps.groups(p, near=table, device='cuda')
    return tree, calls


@pytest.mark.parametrize('kind', ['separate', 'mixed', 'tied'])
def test_counts_of_every_pass(gpu, kind):
    rng = np.random.default_rng(0)
    n = 2193
    x = rng.normal(size=(n, 10))
    if kind == 'separate':
        x[:, :2] += 12*rng.normal(size=(7, 2))[np.arange(n) % 7]
    if kind == 'tied':
        x = np.round(x, 1)
    p = project(x)
    table = graph.Contacts.shared(p.metric(), device='cuda')
    assert table.packed is not None
    with patch.object(_passes, 'BLOCK_BYTES', 1 << 30):
        expected, calls = measured(p, table)
    # Enough room for all ballots of one pass. Force several batches.
    with gpu.cuda.Stream(non_blocking=True), patch.object(_passes, 'BLOCK_BYTES', 2*n*8):
        actual, checks = measured(p, table)
    assert not any(row[2] for row in calls) and any(row[2] for row in checks)
    if kind == 'separate':
        assert actual.leaves > 1
    for a, b in zip(checks, calls, strict=True):
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
    for k, v in vars(expected).items():
        np.testing.assert_array_equal(getattr(actual, k), v)


def _one(cp, x):
    """One pass between the first third of the cells and the others, on the device and on the host. The second piece lies on both sides of a third one."""
    n = len(x)
    basin = np.where(np.arange(n) < n//3, 0, 1)
    basin[-n//10:] = 2
    pieces = gaps._Pieces(np.bincount(basin), np.array([0, n//3, n-1]), np.arange(n))
    cells = gaps._Cells(x, np.ones(x.shape[1]), basin)
    plan, k = gaps.Plan.of(pieces, [(2, n//2, 1, 0)]), (n-1).bit_length()
    with patch.object(_passes, 'BLOCK_BYTES', 2*n*8):
        return gaps.Looks(cells, plan, k, cp=cp), gaps.Looks(cells, plan, k)


@pytest.mark.parametrize('d', [5, 37, 128])
@pytest.mark.parametrize('exp', [0, 98, -98])
def test_counts_of_one_pass(gpu, d, exp):
    x = np.random.default_rng(853).normal(size=(911, d))*2.**exp
    fast, slow = _one(gpu, np.asfortranarray(x))
    with gpu.cuda.Stream(non_blocking=True):
        for c in (0, 1):
            assert fast.batches[c].counts(0) is not None
            for a, b in zip(fast.counts(0, c), slow.counts(0, c), strict=True):
                np.testing.assert_array_equal(a, b)
    assert fast.way(0) == slow.way(0)


@pytest.mark.parametrize('n', [3000, 40000])
def test_means_and_axes_are_the_same_in_every_order(gpu, n):
    """They are sums of whole numbers. So the counts of large balls are proven too."""
    rng = np.random.default_rng(12)
    x = rng.normal(size=(n, 6))*np.linspace(1, .4, 6)
    x[:n//3, 0] += 2
    by = rng.permutation(n//3, )
    z, squared = x - x[0], float(((x - x[0])**2).sum(axis=1).max())
    unit = gaps._unit(squared, gaps.mean_bits(n))
    every = np.r_[by, n//3:n]
    np.testing.assert_array_equal(gaps._mean(z, unit), gaps._mean(z[every], unit))
    np.testing.assert_array_equal(gaps._axis(z, squared), gaps._axis(z[every], squared))
    np.testing.assert_allclose(gaps._mean(z, unit), z.mean(axis=0), rtol=0, atol=1e-9)
    off = z - z.mean(axis=0)
    assert abs(gaps._axis(z, squared) @ np.linalg.eigh(off.T @ off)[1][:, -1]) > 1 - 1e-9
    fast, slow = _one(gpu, x)
    for c in (0, 1):
        assert fast.batches[c].counts(0) is not None
        np.testing.assert_array_equal(fast.counts(0, c), slow.counts(0, c))


@pytest.mark.parametrize('failure', ['allocation', 'eigen', 'boundary', 'range'])
def test_what_is_not_proven_is_counted_by_the_host(gpu, monkeypatch, failure):
    from rheon import _slices

    x = np.random.default_rng(853).normal(size=(911, 9))
    if failure == 'boundary':
        x[:] = 0.
    elif failure == 'range':
        x *= 2.**-399
    else:
        def unavailable(*args):
            if failure == 'allocation':
                raise gpu.cuda.memory.OutOfMemoryError(1, 1)
            raise np.linalg.LinAlgError
        monkeypatch.setattr(_slices, 'measure', unavailable)
    fast, slow = _one(gpu, x)
    for c in (0, 1):
        assert fast.batches[c].counts(0) is None
        for a, b in zip(fast.counts(0, c), slow.counts(0, c), strict=True):
            np.testing.assert_array_equal(a, b)
