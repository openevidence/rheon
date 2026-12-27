"""The compact representations must not change any fitted state."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from rheon import device, fate, graph, support
from rheon.geometry import EPS


@pytest.fixture
def cp():
    xp = pytest.importorskip('cupy')
    if not xp.is_available() or xp.cuda.runtime.is_hip:
        pytest.skip('CUDA required')
    return xp


def _weights(n, seed):
    rng = np.random.default_rng(seed)
    row = np.arange(n).repeat(11)
    col = (row + rng.integers(1, n, len(row))) % n
    a = sparse.csr_matrix((rng.uniform(.1, 1, len(row)), (row, col)), shape=(n, n))
    w = (a + a.T).tocsr()
    w.sort_indices()
    return w


def _same(left, right):
    assert left.dtype == right.dtype and left.shape == right.shape
    np.testing.assert_array_equal(np.ascontiguousarray(left).view(np.uint8),
                                  np.ascontiguousarray(right).view(np.uint8))


@pytest.mark.parametrize('n', [5, 107, 8903])
def test_every_csr_word(cp, n, monkeypatch):
    from rheon import geometry, _transit

    w = _weights(n, 3)
    degree = np.asarray(w.sum(axis=1)).ravel()
    p = graph._transition(w, degree)
    monkeypatch.setattr(geometry, 'rows_per_block', lambda _: 37)
    with cp.cuda.Stream(non_blocking=True):
        matrix = device.DeviceCSR(cp, p)
        compact = _transit._archive(matrix, degree)
    assert compact is not None
    size = p.data.nbytes + p.indptr.nbytes + p.indices.nbytes
    assert compact.nbytes < size
    copy = compact.tocsr()
    assert copy.has_canonical_format and compact.tocsr() is copy
    assert compact.nbytes == size
    for key in ('indptr', 'indices', 'data'):
        _same(getattr(copy, key), getattr(p, key))
    a = np.random.default_rng(87).normal(size=(n, 2))
    _same(compact @ a, p @ a)


@pytest.mark.parametrize('problem', ['missing', 'duplicate', 'unsorted', 'gap', 'negative', 'tiny', 'nan'])
def test_nonreversible_storage_rejected(cp, problem):
    from rheon import _transit

    w = _weights(913, 911)
    degree = np.asarray(w.sum(axis=1)).ravel()
    p = graph._transition(w, degree)
    if problem == 'missing':
        p.data[0] = 0.
        p.eliminate_zeros()
    elif problem == 'duplicate':
        p.indices[0] = p.indices[1]
    elif problem == 'unsorted':
        p.indices[:2] = p.indices[1::-1].copy()
    elif problem == 'gap':
        p.data[0] *= 1.25
    elif problem == 'negative':
        p.data[0] *= -1
    elif problem == 'tiny':
        p.data[0] = np.nextafter(0., 1.)
    else:
        p.data[0] = np.nan
    assert _transit._archive(device.DeviceCSR(cp, p), degree) is None


def test_restore_scores_on_failure(cp):
    from rheon import _transit

    w = _weights(183, 7781)
    g = graph.StagedTransfer(w, 1, 2.)
    graph_on_device = _transit.Resident(g, _transit._Tape(cp, g.weight, g.degree))
    assert graph_on_device.shift(.5) is not None
    original = np.random.default_rng(55).normal(size=(len(g.degree), 13))
    p = SimpleNamespace(scores=original.copy())
    with cp.cuda.Stream(non_blocking=True):
        with pytest.raises(ArithmeticError):
            with _transit.hold_scores(graph_on_device, p):
                assert isinstance(p.scores, cp.ndarray)
                raise ArithmeticError('interrupted')
        _same(original, p.scores)
        with _transit.hold_scores(g, p):
            assert isinstance(p.scores, np.ndarray)


@pytest.mark.parametrize('family', ['chain', 'arms', 'star', 'random'])
def test_ordered_arm_replay(cp, family):
    from rheon import _arms

    n = 583
    rng = np.random.default_rng(8281)
    q = rng.permutation(n)
    second = np.arange(1, n)
    first = {'chain': second-1, 'arms': np.where(second % 33 == 1, 0, second-1),
             'star': second*0, 'random': rng.integers(0, second)}[family]
    a, b = q[first], q[second]
    w = sparse.csr_matrix((np.ones(n-1), (np.minimum(a, b), np.maximum(a, b))), shape=(n, n))
    series = np.empty(n)
    series[q] = (np.arange(n) % 33) * (n//33)
    with cp.cuda.Stream(non_blocking=True):
        for v in (np.ones(n), rng.permutation(n), series, 100*rng.integers(5, size=n), q.argsort()):
            base = fate.arms(v, w)
            height = np.rint(2*v).astype(np.int64)
            tree = fate._arm_tree(height.max() - height, w, 'cpu')
            new = _arms.recover(height, *tree, graph.tract_size(n), 'cuda')
            assert new is not None and len(base) == len(new)
            for (x, a), (y, b) in zip(base, new):
                _same(x, y)
                assert a == b
            if family == 'arms' and v is series:
                assert len(new) > 1
    cuts = tuple(a[:-1] for a in tree)
    assert _arms.recover(height, *cuts, graph.tract_size(n), 'cuda') is None
    assert _arms.recover(height + 2**60, *tree, graph.tract_size(n), 'cuda') is None


@pytest.mark.parametrize('size', [127, 1021, 6209])
def test_order_and_exposure(cp, size):
    from rheon import _ordered
    from rheon.geometry import midrank

    rng = np.random.default_rng(497)
    x = rng.normal(size=(size, 12))
    x[:, 1] = np.rint(3*x[:, 1])
    x[:, 2] = 1 + EPS*np.arange(size)
    x[:, 3] = np.copysign(0., x[:, 3])
    with cp.cuda.Stream(non_blocking=True):
        for col in x.T:
            radius = size * EPS / (1 - size*EPS) * np.max(abs(col))
            _same(_ordered.midrank(col, radius, 'cuda'), midrank(col, radius))
        energy = rng.random(size)
        _same(support._responses(x, energy, EPS, device='cuda'), support._responses(x, energy, EPS))
