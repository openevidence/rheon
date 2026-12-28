"""The compact mutual graph must agree with a full sparse construction."""
import numpy as np
import pytest

from rheon import graph, model


@pytest.fixture
def gpu():
    cp = pytest.importorskip('cupy')
    if not cp.is_available() or cp.cuda.runtime.is_hip or int(cp.cuda.Device().compute_capability) < 80:
        pytest.skip('integer matrix instructions required')
    return cp


def _coordinates():
    rng = np.random.default_rng(48136)
    x = rng.normal(size=(412, 7))
    y = x.copy()
    y[:57] = x[1]
    separate = x.copy()
    separate[:, 0] += 17 * (np.arange(len(x)) % 4)
    theta = 2*np.pi*np.arange(351)/351
    return [x, y, separate, np.c_[np.cos(theta), np.sin(theta)],
            np.round(x), np.zeros((137, 2)), rng.normal(size=(4228, 11))]


def _same(a, b):
    assert a.stride == b.stride and a.components == b.components
    np.testing.assert_array_equal(a.degree, b.degree)
    for u, v in [(a.weight, b.weight), (a.symmetric, b.symmetric), (a.p, b.p)]:
        np.testing.assert_array_equal(u.indptr, v.indptr)
        np.testing.assert_array_equal(u.indices, v.indices)
        np.testing.assert_array_equal(u.data, v.data)


@pytest.mark.parametrize('x', _coordinates(), ids=['ordinary', 'copies', 'apart', 'loop', 'shells', 'atom', 'wide'])
def test_trajectory_walk(gpu, x):
    from rheon._motion import Tracts

    dense = graph.neighborhood(x, device='cuda')
    original = graph.transport(x, dense)
    near = graph.Contacts.shared(x, device='cuda')
    assert near.packed is not None
    with gpu.cuda.Stream(non_blocking=True):
        local, actual, dup = model._motion(x, 'cuda', near)
    assert isinstance(local, Tracts)
    np.testing.assert_array_equal(dup, np.flatnonzero(dense.squared[:, 0] == 0.))
    _same(original, actual)
    rng = np.random.default_rng(2)
    z = rng.normal(size=(len(x), 34)) * 2.**rng.integers(-250, 250, size=(len(x), 34))
    for values in (z[:, 0], z[:, :1], z[:, 1:3], z[:, ::2]):
        before = values.copy()
        with gpu.cuda.Stream(non_blocking=True):
            result = local.average(values)
        # The host adds in another order: equal but for rounding.
        assert np.all(np.abs(result - dense.average(values)) <= 1e-13 * dense.average(np.abs(values)))
        np.testing.assert_array_equal(values, before)


@pytest.mark.parametrize('x', _coordinates(), ids=['ordinary', 'copies', 'apart', 'loop', 'shells', 'atom', 'wide'])
def test_which_cells_lie_side_by_side(gpu, x):
    from rheon._motion import sides

    local = graph.neighborhood(x)
    expected = graph.connected(x, local.directed.minimum(local.directed.T), local)[0]
    expected.sort_indices()
    actual = sides(gpu, x)
    assert actual is not None and actual.has_canonical_format
    np.testing.assert_array_equal(actual.indptr, expected.indptr)
    np.testing.assert_array_equal(actual.indices, expected.indices)


def test_complete_recovery(gpu, monkeypatch):
    from rheon._motion import Tracts, _Edges

    x = np.round(np.random.default_rng(48136).normal(size=(351, 7)))
    dense = graph.neighborhood(x, device='cuda')
    original = graph.transport(x, dense)
    near = graph.Contacts.shared(x, device='cuda')
    assert near.packed is not None
    local, actual, dup = model._motion(x, 'cuda', near)
    assert isinstance(local, Tracts) and len(near.packed.tied)
    seen = []

    def reject(self, *args):
        seen.append(type(self))
        raise gpu.cuda.memory.OutOfMemoryError(1, 1)

    monkeypatch.setattr(Tracts, '_average', reject)
    np.testing.assert_array_equal(local.average(x), dense.average(x))
    monkeypatch.setattr(_Edges, 'adjacency', reject)
    again, other, again_dup = model._motion(x, 'cuda', near)
    assert isinstance(again, graph.Neighborhood) and seen == [Tracts, _Edges]
    _same(other, original)
    np.testing.assert_array_equal(dup, again_dup)


def test_rings_are_closed_as_on_the_host(gpu):
    """Two arcs of a ring whose ends no two mutual neighbors join."""
    rng = np.random.default_rng(3)
    phase = np.r_[rng.uniform(0.1, np.pi - 0.1, 300), rng.uniform(np.pi + 0.1, 2 * np.pi - 0.1, 300)]
    x = 8 * np.c_[np.cos(phase), np.sin(phase), np.zeros(600)] + 0.02 * rng.normal(size=(600, 3))
    near = graph.Contacts.shared(x, device='cuda')
    _, actual, _ = model._motion(x, 'cuda', near, [phase])
    dense = graph.neighborhood(x, device='cuda')
    expected = graph.transport(x, dense, rings=[phase])
    _same(expected, actual)
    # The pieces are joined on one side anyway.
    assert expected.weight.nnz == graph.transport(x, dense).weight.nnz + 2
