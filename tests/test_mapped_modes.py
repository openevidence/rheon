"""Leading modes of a compact symmetric operator, including ties and folds."""
import math

import numpy as np
import pytest
from scipy import sparse

from rheon.device import DeviceCSR
from rheon.geometry import EPS
from rheon.graph import normalized
from rheon.spectral import RESIDUAL


@pytest.fixture
def cp():
    cupy = pytest.importorskip("cupy")
    if not cupy.is_available():
        pytest.skip("CUDA required")
    return cupy


def _compare(op, stat, count, expected, result, residual=0.0):
    n = op.shape[0]
    tolerance = max(EPS * n, 2 * residual)
    m = np.sum(expected >= expected[count-1]-tolerance)
    e, x = result.values, result.vectors.get()
    assert np.all(np.diff(e) <= 0) and len(e) == m
    assert np.max(abs(e-expected[:m])) <= tolerance
    delta = op @ x - x*e
    if stat is not None:
        delta -= np.outer(stat, stat @ x)
    assert np.max(np.linalg.norm(delta, axis=0)) <= tolerance
    assert np.linalg.norm(x.T @ x - np.eye(m), 2) <= EPS * n


def _cycle(n):
    rows = np.arange(n)
    a = sparse.csr_matrix((np.ones(n), (rows, (rows+1) % n)), shape=(n, n))
    return a + a.T


@pytest.mark.parametrize('residual', [0.0, RESIDUAL])
@pytest.mark.parametrize('shape', [(23, 29), (39, 39), (20, 60)])
def test_leading_torus(cp, shape, residual):
    from rheon._cuda_modes import leading

    a, b = shape
    g, degree = normalized(sparse.kronsum(_cycle(a), _cycle(b), format='csr'))
    phi = np.sqrt(degree / degree.sum())
    first, second = (np.cos(np.arange(i)*(2*np.pi/i)) for i in shape)
    levels = np.sort(np.add.outer(first, second).ravel()/2)[::-1][1:]
    with cp.cuda.Stream(non_blocking=True):
        op = DeviceCSR(cp, g)
        for k in (3, 9):
            result = leading(op, phi, k, residual)
            assert result is not None
            _compare(g, phi, k, levels, result, residual)


def test_shift_rejects_folded_spectrum():
    from rheon._cuda_modes import _Map

    m = _Map(8, np.pi)
    t = np.linspace(-1, m.edge, 120)
    values = np.cos(8*np.arccos(np.clip(m.scale*t+m.shift, -1, 1))) / m.norm
    assert np.max(values) <= 1./m.norm
    with pytest.raises(ArithmeticError):
        m.inverse(values)


def test_angular_estimate():
    from rheon._cuda_modes import _angle

    # An atom at pi/2 has no odd moments. Its smoothed median stays there.
    assert _angle(np.cos(np.arange(48)*(np.pi/2)), .5) == pytest.approx(np.pi/2)
    uniform = np.zeros(12)
    uniform[0] = 1.
    for i in range(1, 17):
        assert _angle(uniform, i/17) == pytest.approx(math.pi*i/17)


@pytest.mark.parametrize('multiplicity', [1, 2, 4, 8, 16, 32])
def test_boundary_clusters(cp, multiplicity):
    from rheon._cuda_modes import leading

    n = 1108
    edge = 1 - np.repeat(np.arange(32//multiplicity), multiplicity) * np.sqrt(n*EPS)/3
    d = np.r_[edge, np.linspace(.9, -1, n-len(edge))]
    a = sparse.diags(d, format='csr')
    count = 1 + multiplicity//2
    result = leading(DeviceCSR(cp, a), None, count, 0.0)
    # A 32-fold eigenspace needs a wider guard than one warp.
    if multiplicity < 32:
        assert result is not None
    if result is not None:
        _compare(a, None, count, d, result)


def test_reject_nonpositive_prefix(cp):
    from rheon._cuda_modes import leading

    d = np.linspace(0., -1., 200)
    d[0] = 1.
    stat = np.zeros(len(d))
    stat[0] = 1.
    assert leading(DeviceCSR(cp, sparse.diags(d, format='csr')), stat, 8) is None
