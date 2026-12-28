"""Walk moments with a shared device scratch panel and one graph at a time."""
from copy import copy

import numpy as np
import pytest
from scipy import sparse

from rheon import support, walk
from rheon.conditional import Condition
from rheon.device import ColumnPowers, DeviceCSR, upload
from rheon.geometry import EPS, project


@pytest.fixture
def cp():
    array = pytest.importorskip('cupy')
    if not array.is_available() or int(array.cuda.Device().compute_capability) < 80:
        pytest.skip('CUDA matrix instructions required')
    return array


def test_probe_stream():
    at = np.cumsum([0, 3, 16, 1, 20, 4])
    panels = [walk.probes(849, b - a, a) for a, b in zip(at[:-1], at[1:])]
    assert np.array_equal(np.column_stack(panels), walk.probes(849, 44))


def test_shared_power_scratch(cp):
    n, k = 571, 16
    a = sparse.diags([np.ones(n-1), np.ones(n-1)], [-1, 1], format='csr')/2
    station = np.ones(n)/np.sqrt(n)
    z = walk.probes(n, k)
    with cp.cuda.Stream(non_blocking=True):
        op = DeviceCSR(cp, a)
        scratch = cp.empty((n, k), dtype=cp.float64)
        ab = [ColumnPowers(op, station, upload(cp, z*t), scratch=scratch) for t in (1, 2)]
        direct = [ColumnPowers(op, station, z*t) for t in (1, 2)]
        for steps in (0, 1, 2, 7, 8, 20):
            for panel, ref in zip(ab, direct):
                np.testing.assert_array_equal(panel.go(steps), ref.go(steps))
        for item in (scratch, scratch[:, :-1], scratch.astype(cp.float32), np.asarray(z)):
            with pytest.raises(ValueError):
                ColumnPowers(op, station, scratch, scratch=item)


def _data(n, scale):
    rng = np.random.default_rng(193)
    t = rng.uniform(0., 1., n)
    path = np.column_stack([t, np.sin(4*t), np.cos(4*t)])
    x = rng.normal(size=(n, 15)) + scale * (path @ rng.normal(size=(3, 15)))
    return project(x)


@pytest.mark.parametrize('scale,conditioned,factored', [(0., True, False), (1., False, True), (2., True, True)])
def test_streamed_comparison(cp, scale, conditioned, factored, monkeypatch):
    from rheon import _resident

    n = 809
    if factored:
        monkeypatch.setattr(support, 'rows_per_block', lambda width: 1)
    p = _data(n, scale)
    with cp.cuda.Stream(non_blocking=True):
        compact = support._Comparison(p, 'cuda')
        assert compact.prepared is not None
        assert bool(compact.prepared[1].table) == factored
        compact.centers = None
        if conditioned:
            weights = np.random.default_rng(4).dirichlet([1, 2, 1], n)
            compact.centers = Condition(weights, .5)
        reference = copy(compact)
        reference.device = 'cpu'
        monkeypatch.setattr(support, 'rows_per_block', lambda width: 1)
        # Split a very small matrix as for a large one.
        monkeypatch.setattr(_resident, 'blocks', lambda width, _: (
            slice(i, min(i+4, width)) for i in range(0, width, 4)))
        for _ in range(2):
            baseline = reference.refine()
            current = compact.refine()
            assert compact.views is None and compact.carried is not None
            assert baseline.active == current.active and baseline.modes == current.modes
            tol = np.sqrt(n*EPS)
            for key in ('bits', 'common', 'lower', 'upper', 'nuisance_share', 'effective_rank'):
                np.testing.assert_allclose(getattr(current, key), getattr(baseline, key), rtol=tol, atol=tol)
            for actual, wanted in zip(compact.carried, reference.carried):
                assert actual[0] == wanted[0]
                for x, y in zip(actual[1:], wanted[1:]):
                    np.testing.assert_allclose(x, y, rtol=n*EPS, atol=n*EPS)


def test_rejected_second_view_keeps_cache_empty(cp, monkeypatch):
    from rheon import _resident

    current = support._Comparison(_data(889, 1.), 'cuda')
    before = copy(current)
    attempts = []
    old = _resident._solve
    def interrupt(h, count):
        attempts.append(h)
        if len(attempts) == 2:
            raise _resident._Unavailable
        return old(h, count)
    monkeypatch.setattr(_resident, '_solve', interrupt)
    assert _resident.paired(cp, current, current.count) is None
    assert current.carried is None and current.count == before.count
    assert len(attempts) == 2 and all(h.data is None for h in attempts)
    assert current.refine() == before.refine()


@pytest.mark.parametrize('n', [809, 810])
def test_first_walk_row_exchange(cp, n, monkeypatch):
    from rheon import _resident

    current = support._Comparison(_data(n, 2.), 'cuda')
    original = []
    copied = []
    seen = []
    own, fill, across = _resident._own, _resident._fill, _resident._across

    def remember(h, stride, columns, comparison, previous):
        result = own(h, stride, columns, comparison, previous)
        original.append(columns.vectors.get())
        return result

    def receive(module, target, source):
        copied.append(source.shape)
        return fill(module, target, source)

    def consume(h, comparison, m, other, product, x, steps):
        seen.append(x.get())
        return across(h, comparison, m, other, product, x, steps)

    monkeypatch.setattr(_resident, '_own', remember)
    monkeypatch.setattr(_resident, '_fill', receive)
    monkeypatch.setattr(_resident, '_across', consume)
    with cp.cuda.Stream(non_blocking=True):
        assert _resident.paired(cp, current, current.count) is not None
    assert len(original) == len(seen) == 2
    for received, expected in zip(seen, original):
        np.testing.assert_array_equal(received.view(np.uint64), expected.view(np.uint64))
    assert copied == [(n-n//2, original[0].shape[1])]


def test_expand_releases_retired_basis(cp):
    """A detached basis stays valid only as long as its last reader."""
    from rheon._cosine import _workspace
    from rheon._mesh import Nominations

    with cp.cuda.Stream(non_blocking=True):
        table = Nominations.of(cp, _data(809, 2.).scores)
        assert table is not None
        with _workspace(cp) as previous:
            basis = cp.ones(809, dtype=cp.float64)
        with table.expand(spatial=True):
            assert float(basis.sum()) == 809.
        del basis
        assert previous.used_bytes() == 0
        with table.expand(spatial=True):
            assert previous.total_bytes() == 0


def test_streamed_host_exchange(cp, monkeypatch):
    """The same modes, trace moments and cache through a narrow scratch slot."""
    from rheon import _resident

    n = 809
    current = support._Comparison(_data(n, 2.), 'cuda')
    weights = np.random.default_rng(17).dirichlet([2, 3], n)
    current.centers = Condition(weights, .5)
    original = _resident._solve

    def narrow(h, count):
        panel = original(h, count)
        panel.spare = panel.spare[:2*n]
        return panel

    with cp.cuda.Stream(non_blocking=True):
        baseline = _resident.paired(cp, current, current.count)
        assert baseline is not None
        monkeypatch.setattr(_resident, '_solve', narrow)
        result = _resident.paired(cp, current, current.count)
        assert result is not None
        current.carried = result[2]
        replay = _resident.paired(cp, current, current.count)
        assert replay is not None
    for test in (result, replay):
        np.testing.assert_allclose(baseline[1], test[1], rtol=n*EPS, atol=n*EPS)
        for aa, bb in zip(baseline[2], test[2]):
            assert aa[0] == bb[0]
            for x, y in zip(aa[1:], bb[1:]):
                np.testing.assert_allclose(x, y, rtol=n*EPS, atol=n*EPS)


def test_bounded_workspace_preserves_angular_order(monkeypatch):
    from rheon import _cuda_modes as modes
    from types import SimpleNamespace

    op = SimpleNamespace(shape=(1_000_000,)*2, csr_bytes=800_000_000)
    monkeypatch.setattr(modes, 'rows_per_block', lambda n: 1)
    cap = modes._capacity(op, 84, 4)
    assert 84+2*4 <= cap < modes._bandwidth(op, 84, 4)
    assert cap % 4 == 0
