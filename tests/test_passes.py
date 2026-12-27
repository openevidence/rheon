"""Balls that the device finds for many passes at once must be those of single queries, and lead to the same groups."""
from contextlib import nullcontext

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


def two(x, small, link):
    """Two pieces that meet at a link: the first `small` cells and all others."""
    n = len(x)
    basin = (np.arange(n) >= small).astype(np.int64)
    pieces = gaps._Pieces(np.bincount(basin), np.array([0, small]), np.arange(n))
    return gaps._Cells(x, np.ones(x.shape[1]), basin), gaps.Plan.of(pieces, [(*link, 1, 0)])


@pytest.mark.parametrize('shape', [(413, 7), (519, 26), (1030, 47)])
@pytest.mark.parametrize('scale', [1., 2.**90, 2.**-90, 2.**399, 2.**-399])
def test_pass_radius_and_peak(gpu, shape, scale):
    from rheon._passes import Passes

    x = np.random.default_rng(121).normal(size=shape) * scale
    # The smaller piece has the higher peak. Check both cells and the
    # midpoint of the link between two disjoint neighborhoods.
    cells, plan = two(x, 27, (125, 216))
    np.testing.assert_array_equal(plan.peak, [[27, 0]])
    np.testing.assert_array_equal(plan.size, [[len(x)-27, 27]])
    w = Passes(gpu, cells, plan, len(x).bit_length())
    with gpu.cuda.Stream(non_blocking=True):
        radius, ball = w.ball(0)
        low = w.summit(0, radius)
    q = (x[125]+x[216])/2
    assert cells.reach(q, 54, np.ones(2, bool)) == radius
    np.testing.assert_array_equal(ball, cells.within(q, radius))
    expected = cells.within(x[27], radius)
    np.testing.assert_array_equal(low, expected[cells.basin[expected] == 1])
    turned = Passes(gpu, cells, plan.turned(), len(x).bit_length(), most=1)
    expected = cells.within(x[0], radius)
    np.testing.assert_array_equal(turned.summit(0, radius), expected[cells.basin[expected] == 0])


def test_ambiguous_radius_is_left_to_the_index(gpu):
    from rheon._passes import Passes

    x = np.zeros((347, 3))
    x[0, 0], x[1, 0] = -1., 1.
    x[2:, 1] = 2.
    w = Passes(gpu, *two(x, 37, (0, 1)), 9)
    assert w.ball(0) is None and w.data is not None


def test_small_pieces_are_not_asked_for(gpu):
    from rheon._passes import Passes

    x = np.random.default_rng(5).normal(size=(500, 4))
    w = Passes(gpu, *two(x, 8, (3, 90)), 9)
    assert not gaps._can_dip(8, 500) and w.ball(0) is None and w.counts(0) is None and w.data is None


def test_same_groups_with_and_without_the_device(gpu, monkeypatch):
    from rheon._passes import Passes

    rng = np.random.default_rng(0)
    x = rng.normal(size=(2193, 10))
    x[:, :2] += 12*rng.normal(size=(7, 2))[np.arange(len(x)) % 7]
    p = project(x)
    ref = graph.Contacts.of(p.metric(), device='cuda')
    table = graph.Contacts.shared(p.metric(), device='cuda')
    old = gaps.groups(p, near=ref, device='cuda')
    assert old.leaves > 1 and table.packed is not None
    balls, query = [], Passes.ball

    def record(self, r):
        result = query(self, r)
        balls.append(result is not None)
        return result

    def check():
        balls.clear()
        new = gaps.groups(p, near=table, device='cuda')
        for k, array in vars(old).items():
            np.testing.assert_array_equal(array, getattr(new, k))

    monkeypatch.setattr(Passes, 'ball', record)
    check()
    assert any(balls)

    def reject(self, start, m):
        raise gpu.cuda.memory.OutOfMemoryError(1, 1)

    monkeypatch.setattr(Passes, '_batch', reject)
    monkeypatch.setattr('rheon._passes._workspace', lambda cp: nullcontext())
    check()
    assert balls and not any(balls)
