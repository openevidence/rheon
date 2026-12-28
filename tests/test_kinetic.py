import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse import csr_matrix

from rheon.graph import neighborhood, tract_size, transport
from rheon.device import action
from rheon.kinetic import harmonics
from rheon.walk import counted, heat


@pytest.mark.parametrize("n", [17, 60, 133, 415])
def test_kinetic_trace_and_poles(n):
    rng = np.random.default_rng(71)
    v = rng.random(n) * np.pi * 1.8
    y = np.column_stack([np.cos(v), np.sin(v)]) + rng.normal(size=(n, 2)) / 30
    graph = transport(y, neighborhood(y, tract_size(n)))
    b, h = graph.degree, graph.symmetric
    modes = harmonics(h, b)
    full = harmonics(h, b, exact=True)
    # As many as outlive a walker.
    assert full.rank == modes.rank == np.sum(modes.time * (1 - np.linalg.eigvalsh(h.toarray())) <= 1)
    assert np.array_equal(modes.poles, full.poles)
    error = graph.p @ modes.right - modes.right * modes.values
    assert np.max(abs(error)) < 1e-10
    assert np.allclose(modes.right[:, 0], 1)
    # The harmonics left out are counted by random vectors after half of the time.
    x = rng.normal(size=(n, 3))
    np.testing.assert_allclose(heat(action(h, "cpu"), x, modes.time / 2), expm(modes.time / 2 * (h.toarray() - np.eye(n))) @ x, atol=1e-13)


def test_heat_for_any_time():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(40, 40))
    e, u = np.linalg.eigh(a + a.T)
    e = np.r_[-1.0, 1.0, rng.uniform(-1, 1, 38)]
    p, x = (u * e) @ u.T, rng.normal(size=(40, 2))
    for time in (1e-3, 0.7, 6.0, 45.0, 400.0):
        np.testing.assert_allclose(heat(action(csr_matrix(p), "cpu"), x, time), (u * np.exp(time * (e - 1))) @ (u.T @ x), atol=1e-12)


def test_counted_weights():
    """Each bound fails with a probability of exp(-doubt) at most."""
    rng = np.random.default_rng(6)
    for weights in (np.array([0.5]), 0.5 * rng.random(3), 0.01 * rng.random(300)):
        z = rng.normal(size=(20000, 8, len(weights)))
        for doubt in (1.0, 3.0):
            least, most = counted((z**2 @ weights).mean(axis=1), weights.max() * doubt / 8)
            assert np.mean(least > weights.sum()) <= np.exp(-doubt) and np.mean(most < weights.sum()) <= np.exp(-doubt)
