"""Geometric extremes are resolved where they are measured."""
import numpy as np
from scipy import linalg, sparse

from rheon.kinetic import Harmonics, _subspace_errors


def _modes(a, leading, rotate):
    degree = a.sum(axis=1)
    h = a / np.sqrt(np.outer(degree, degree))
    _, vectors = linalg.eigh(h)
    v = vectors[:, ::-1]
    # Tilt a distant Ritz direction into the omitted space, leaving the
    # leading block entirely untouched and the trial basis orthonormal.
    w = v[:, :7].copy()
    w[:, 5] = np.cos(rotate) * v[:, 5] + np.sin(rotate) * v[:, 7]
    e = np.diag(w.T @ h @ w)
    errors = _subspace_errors(sparse.csr_matrix(h), e, w, degree, leading)
    return Harmonics(e[:leading], w[:, :leading], degree, 1., len(e), errors)


def test_extrema_on_a_line_with_a_light_satellite():
    # The first cosine on the path vanishes at its center. An extra
    # leaf there, with the same value, leaves this eigenpair unchanged.
    n = 127
    a = np.zeros((n + 1, n + 1))
    j = np.arange(n-1)
    a[j, j+1] = a[j+1, j] = 1.
    eps = np.finfo(float).eps
    a[n//2, n] = a[n, n//2] = eps
    result = _modes(a, 2, np.sqrt(eps))
    np.testing.assert_allclose(result.values[1], np.cos(np.pi / (n-1)), atol=n*eps, rtol=0)
    np.testing.assert_array_equal(result.poles, [0, n-1])


def test_constant_leverage_has_no_poles():
    n = 61
    i = np.arange(n)
    a = np.zeros((n, n))
    a[i, (i+1) % n] = a[(i+1) % n, i] = 1.
    result = _modes(a, 3, 0.)
    assert not result.poles.size


def test_cells_that_cannot_be_told_apart_are_one_end():
    """Every place of this path holds three cells with the same neighbors. Rounding could make any of them the largest. Its middle lies between two places."""
    n = 40
    a = np.kron(np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1), np.ones((3, 3)))
    result = _modes(a, 5, 0.)
    ends = [set(place) for place in result.places]
    assert {0, 1, 2} in ends and {3 * n - 3, 3 * n - 2, 3 * n - 1} in ends
    assert len(ends) <= 8 and all(len(end) % 3 == 0 and np.ptp([cell // 3 for cell in end]) <= 1 for end in ends)
