"""Work shared among cores gives what one core gives."""
from functools import partial
from threading import get_ident
from time import sleep

import numpy as np
import pytest
from scipy import sparse

from rheon import Rheon, device
from rheon.conditional import _climb
from rheon.gaps import gap
from rheon.graph import normalized
from rheon.solve import ProfileSolve, BandSolve, positive_factor
from rheon.spectral import RESIDUAL, leading


def test_parts_can_share_their_own_work(monkeypatch):
    """More parts than cores on both levels: nobody may wait for work that has not begun."""
    monkeypatch.setattr(device, "cores", lambda: 3)
    threads = set()

    def inner(i, j):
        threads.add(get_ident())
        sleep(0.001)
        return 10 * i + j
    found = device.share(lambda i: device.share(partial(inner, i), range(7)), range(6))
    assert found == [[10 * i + j for j in range(7)] for i in range(6)]
    assert 1 < len(threads) <= 3
    threads.clear()
    device.share(partial(inner, 0), range(7), 1)
    assert threads == {get_ident()}


def test_shared_work_keeps_the_error_policy_and_reports_errors(monkeypatch):
    monkeypatch.setattr(device, "cores", lambda: 4)

    def log(x):
        sleep(0.001)
        return np.log(np.array([x]))
    with np.errstate(divide="raise"):
        with pytest.raises(FloatingPointError):
            device.share(log, [1.0, 1.0, 1.0, 1.0, 0.0])
    with np.errstate(divide="ignore"):
        assert device.share(log, [1.0, 0.0])[1] == -np.inf


@pytest.mark.parametrize("n, width", [(40, 3), (300, 60)])
def test_a_band_is_solved_as_a_dense_matrix(n, width):
    rng = np.random.default_rng(n)
    a = np.tril(np.triu(rng.random((n, n)), -width), width) * 0.1
    a = a + a.T + width * np.eye(n)
    b = rng.random((n, 5))
    found = positive_factor(sparse.csr_matrix(a))
    assert isinstance(found, ProfileSolve) and isinstance(found.lu, BandSolve)
    before = b.copy()
    np.testing.assert_allclose(found.solve(b), np.linalg.solve(a, b), rtol=1e-11)
    np.testing.assert_array_equal(found.solve(b[:, 2]), found.solve(b)[:, 2])
    np.testing.assert_array_equal(b, before)
    with pytest.raises(np.linalg.LinAlgError):
        BandSolve(sparse.csr_matrix(np.array([[1.0, 2.0], [2.0, 1.0]])), 2)


def test_eigenvectors_of_many_rows_do_not_depend_on_the_number_of_cores(monkeypatch):
    """The products of the basis are shared in pieces, and added up in the same order whoever computes them."""
    rng = np.random.default_rng(6)
    n = 40_000
    # Sixteen groups that a few links of different strength hold together.
    row, group = np.tile(np.arange(n), 8), n // 16
    inside, across = row // group * group + rng.integers(0, group, len(row)), rng.integers(0, n, n)
    weight = np.r_[np.ones(len(row)), 0.2 * (np.arange(n) // group + 1) / 16]
    w = sparse.csr_matrix((weight, (np.r_[row, np.arange(n)], np.r_[inside, across])), shape=(n, n))
    h, _ = normalized(w + w.T)
    found = []
    for cores in (1, 4):
        monkeypatch.setattr(device, "cores", lambda: cores)
        found.append(leading(h, 12))
    for a, b in zip(*found):
        np.testing.assert_array_equal(a, b)
    values, vectors = found[0]
    assert np.max(np.linalg.norm(h @ vectors - vectors * values, axis=0)) < 2 * RESIDUAL
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(len(values)), atol=1e-12)


def test_rings_are_judged_together_as_one_by_one():
    rng = np.random.default_rng(3)
    count, blur, inside = rng.poisson(4.0, (6, 64)), rng.uniform(0.5, 3.0, 6), np.arange(64) < 40
    count[2, 10:22] = 0
    count[4] = 0
    for stretch in (None, inside):
        together = gap(count, blur, stretch)
        # Newton's method ends for all of them when each has settled.
        np.testing.assert_allclose(together, [gap(c, b, stretch) for c, b in zip(count, blur)], atol=1e-3)
        assert together[4] == -np.inf and np.argmax(together) == 2


def test_the_climb_goes_no_lower_and_ends_where_a_step_gains_nothing():
    """Two populations that lie so close that the plain algorithm takes hundreds of steps."""
    rng = np.random.default_rng(4)
    x, steps = np.concatenate((rng.normal(-0.7, 1, 600), rng.normal(0.7, 1, 400))), []

    def step(mean, log_prior):
        a = -(x - mean)**2 / 2 + log_prior[:, None]
        total = np.logaddexp.reduce(a)
        p = np.exp(a - total)
        steps.append(total.sum())
        return total.sum(), (p @ x)[:, None] / p.sum(axis=1)[:, None], np.log(p.mean(axis=1))
    start = np.array([[-0.1], [0.2]]), np.log([0.5, 0.5])
    found, likelihood = _climb(step, *start, len(x))
    fast = len(steps)
    assert abs(step(*step(*found)[1:])[0] - likelihood) < 1e-4
    state, last = start, -np.inf
    steps.clear()
    while (value := step(*state)) and value[0] - last > np.sqrt(np.finfo(float).eps) * (len(x) + abs(value[0])):
        last, state = value[0], value[1:]
    assert likelihood >= last - 1e-4 and 2 * fast < len(steps)


@pytest.mark.parametrize("shape", ["tree", "ring"])
def test_a_fit_does_not_depend_on_the_number_of_cores(monkeypatch, shape):
    rng = np.random.default_rng(5)
    t = rng.random(700)
    z = np.c_[np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)] if shape == "ring" else np.c_[t, np.where(rng.random(700) < 0.5, 1, -1) * np.maximum(t - 0.4, 0)] * 3
    x = np.c_[z * 4, np.zeros((700, 10))] + rng.standard_normal((700, 12)) * 0.4
    fits = []
    for cores in (1, 4):
        monkeypatch.setattr(device, "cores", lambda: cores)
        fits.append(Rheon(device="cpu", random_state=0).fit(x, root=int(np.argmin(t))))
    one, four = fits
    assert one.n_cycles_ == four.n_cycles_ == (shape == "ring")
    for name in ("evidence_", "pseudotime_", "root_distance_", "fate_probs_", "cyclic_phase_"):
        np.testing.assert_array_equal(getattr(one, name), getattr(four, name))
