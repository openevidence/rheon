import numpy as np
import pytest

from rheon.graph import neighborhood, tract_size, transport
from rheon.kinetic import harmonics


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
