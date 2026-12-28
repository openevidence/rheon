"""The stable upper-triangle forest and interval ordering are part of the result."""
import numpy as np
import pytest
from scipy import sparse

from rheon import _mesh, fate


def cases():
    n = 3426
    rng = np.random.default_rng(1757)
    a = np.arange(n-1)
    b = a+1
    weights = sparse.csr_matrix((np.ones(n-1), (a, b)), shape=(n, n))
    yield np.arange(n), weights
    yield np.arange(n)[::-1].copy(), weights
    yield np.zeros(n, np.int64), weights + weights.T
    yield rng.integers(0, 3, n), sparse.csr_matrix((n, n))
    rows = rng.integers(0, n, 10*n)
    cols = rng.integers(0, n, 10*n)
    mixed = sparse.csr_matrix((rng.standard_normal(len(rows)), (rows, cols)), shape=(n, n))
    mixed.data[::4] = 0.
    yield rng.integers(0, 5, n), mixed
    yield np.zeros(n, np.int64), mixed
    yield rng.permutation(n), mixed + mixed.T
    yield np.arange(n) % 17, sparse.csr_matrix((np.ones(n-1), (np.zeros(n-1), b)), shape=(n, n))
    yield np.arange(n) % 19, sparse.block_diag((mixed[:n//2, :n//2], weights[n//2:, n//2:]), format='csr')


@pytest.mark.parametrize('depth,matrix', list(cases()))
def test_all_edges_and_arms(cp, depth, matrix):
    expected = fate._arm_tree(depth, matrix, 'cpu')
    with cp.cuda.Stream(non_blocking=True):
        actual = _mesh.terminal_forest(cp, depth, matrix)
    assert actual is not None
    for x, y in zip(actual, expected):
        np.testing.assert_array_equal(x, y)
    rank = (2*len(depth) - depth) * .5
    first = fate.arms(rank, matrix)
    second = fate.arms(rank, matrix, device='cuda')
    assert len(second) == len(first)
    for (a, x), (b, y) in zip(first, second):
        np.testing.assert_array_equal(a, b)
        assert x == y


def test_wide_keys_duplicates_and_recovery(cp, monkeypatch):
    matrix = sparse.csr_matrix(([1., 1., 1.], [1, 2, 2], [0, 3, 3, 3]), shape=(3, 3))
    x = np.arange(3)
    assert _mesh.terminal_forest(cp, x, matrix) is None
    assert _mesh.terminal_forest(cp, x, matrix.toarray()) is None
    assert _mesh.terminal_forest(cp, x[:, None], matrix) is None
    matrix.sum_duplicates()
    assert _mesh.terminal_forest(cp, x * 2**53, matrix) is None
    visits = []

    def no_space(*args):
        visits.append(1)
        raise cp.cuda.memory.OutOfMemoryError(10, 1)

    monkeypatch.setattr(_mesh, '_terminal_keys', no_space)
    reference = fate._arm_tree(x, matrix, 'cpu')
    answer = fate._arm_tree(x, matrix, 'cuda')
    assert visits == [1]
    for a, b in zip(answer, reference):
        np.testing.assert_array_equal(a, b)
