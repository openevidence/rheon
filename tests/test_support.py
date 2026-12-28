import numpy as np
import pytest

import rheon.support
from rheon.conditional import condition
from rheon.gaps import Groups
from rheon.geometry import project
from rheon.graph import lifetime
from rheon.support import _Comparison, _evidence_observations, certify
from rheon.walk import Rest, View, reached, rising


def _views(projection):
    """The walks of both views, the exposure, and the weight of what they share."""
    observations, instruments, weight, errors = _evidence_observations(projection)
    return [View.of(y, mapped_error=e) for y, e in zip(observations, errors)], instruments, weight


def _one_group(n):
    return Groups(np.zeros(n, dtype=int), *np.zeros((2, 0), dtype=int), np.zeros(0), np.array([float(n)]))


def _literal_bits(projection, *, within=True, pieces=None):
    """The evidence by dense matrices, from its definition. `pieces` are the groups of which these cells were joined."""
    views, instrument, weight = _views(projection)
    n = len(projection.order)
    eye = np.eye(n)
    centering = eye - 1.0 / n
    walks, slowest = [], []
    for view in views:
        e, u = np.linalg.eigh(view.operator.toarray() - np.outer(view.stationary, view.stationary))
        e = e.clip(0)
        longest = view.stride * lifetime(n)
        t = 2 * view.stride * 2.0**(np.arange(1000) / 32)
        t = t[t < 2 * longest / np.e]
        with np.errstate(divide="ignore"):
            positions = 1 + (e[:, None]**t).sum(axis=0)
            life = min(longest, np.min(t / 2 * positions / np.log(positions), initial=np.inf))
        walks.append(centering @ (u * e**(life / 2)) @ u.T @ centering)
        slowest.append(e.max()**(life / 2))

    def evidence(walks, slowest, room, left=None):
        parts = [w - room * np.vdot(w, room) / np.vdot(room, room) for w in walks]
        a, b = (p / np.linalg.norm(p) for p in parts)
        c = np.vdot(a, b)
        if left is None:
            q = (instrument.left * instrument.inverse) @ instrument.right.T
            bias, left = np.trace(q) / (n - 1), 1.0
            if c > 0:
                # Exposure taken out of both walks: tr((1 - Q) A (1 - Q) B), beyond what a Q that knows nothing would do.
                once, twice = np.vdot(q, a @ b + b @ a) / 2 / c, np.sum((q @ a @ q) * b.T) / c
                share = np.clip((once - bias) / (1 - bias), 0, 1)
                left = max(0.0, 1 - 2 * share + np.clip((twice - 2 * bias * once + bias**2) / (1 - bias)**2, 0, share))
            leading = np.linalg.svd(np.linalg.cholesky(walks[0] + 1e-13 * eye).T @ np.linalg.cholesky(walks[1] + 1e-13 * eye), compute_uv=False)**2
            left *= (1 - instrument.ambiguity * leading[0] / leading.sum())**2
        rank = np.prod([np.trace(w) / np.linalg.norm(w) for w in walks])
        return -0.5 * rank * np.log2(1 - weight * left * max(0., c) * np.prod(slowest)**2), left

    full, left = evidence(walks, slowest, centering)
    centers = condition(projection) if within and pieces is None else None
    if centers is None and pieces is None:
        return full
    p = np.eye(max(pieces) + 1)[pieces] if centers is None else centers.membership
    residual = eye - p @ np.diag(1 / p.sum(axis=0)) @ p.T
    e, u = np.linalg.eigh(residual)
    root = (u * np.sqrt(e.clip(0))) @ u.T
    walks = [root @ w @ root for w in walks]
    local, _ = evidence(walks, [np.linalg.eigvalsh(w)[-1] for w in walks], residual, left)
    if centers is None:
        share = p.mean(axis=0)
        return min(full, local - share @ np.log2(share))
    return (1 - centers.weight) * full + centers.weight * local


def _bits(projection, count=None, *, within=True, pieces=None):
    """Evidence from `count` modes of either view, all if none is given, with its bounds."""
    comparison = _Comparison(projection, "cpu", exact=count is None, pieces=pieces)
    if not within:
        comparison.centers = None
    comparison.count = count or comparison.count
    found = comparison.refine()
    return found.lower, found.bits, found.upper


def _ring(n, scale, seed=72):
    rng = np.random.default_rng(seed)
    t = rng.uniform(-np.pi, np.pi, n)
    return scale * np.column_stack([np.cos(t), np.sin(t)]) @ rng.normal(size=(2, 10)) + rng.normal(size=(n, 10))


@pytest.mark.parametrize("n", [60, 117, 275])
@pytest.mark.parametrize("scale", [0.0, 0.2, 2.0])
@pytest.mark.parametrize("neighbors", [None, 6])
def test_support_reference(n, scale, neighbors, monkeypatch):
    if neighbors:
        # Fewer neighbors than a tract holds: the walk takes more steps.
        monkeypatch.setattr(rheon.graph, "mesh", lambda n: neighbors)
    p = project(_ring(n, scale))
    one = _one_group(n)
    ans = certify(p, tree=one)
    full = certify(p, exact=True, tree=one)
    direct = _literal_bits(p)
    views, instrument, weight = _views(p)
    assert all((view.stride > 1) == (neighbors is not None) for view in views)
    # Without a look inside centers the same dense matrices apply.
    assert abs(_bits(p, within=False)[1] - _literal_bits(p, within=False)) < 1e-10
    assert abs(full.bits - direct) < 1e-10
    assert ans.lower - 1e-10 <= direct <= ans.upper + 1e-10
    assert ans.active == full.active


@pytest.mark.parametrize("scale", [0.2, 1.0, 4.0])
def test_a_few_modes_and_random_vectors_tell_the_bits(scale):
    p = project(_ring(600, scale))
    first, tell = _Comparison.begin(600)[1], 1 / np.sqrt(600)       # so much 600 cells can tell
    for within in (False, True):
        exact = _bits(p, within=within)[1]
        for count in (first, 2 * first, 4 * first):
            lower, _, upper = _bits(p, count, within=within)
            assert lower - tell / 4 <= exact <= upper + tell / 4 and upper - lower < 3 * tell * first / count


@pytest.mark.parametrize("groups, length", [(2, 0.0), (5, 0.0), (3, 5.0)])
def test_groups_tell_no_more_than_which_one_a_cell_is_in(groups, length):
    """However far apart they are. An order inside the groups is told on top."""
    rng = np.random.default_rng(31)
    label, t = np.arange(420) % groups, length * rng.uniform(-1, 1, 420)
    x = rng.standard_normal((420, 12)) + 40 * np.linalg.qr(rng.standard_normal((12, groups)))[0].T[label]
    p = project(x + np.column_stack((t, t**2 / 5)) @ rng.standard_normal((2, 12)))
    pieces = label[p.order]
    lower, bits, upper = _bits(p, pieces=pieces)
    assert abs(bits - _literal_bits(p, pieces=pieces)) < 1e-10 and lower <= bits <= upper
    # A single step between two groups is told by one motion, so it is as few bits without a look inside them.
    assert bits <= _bits(p, within=False)[1] + 1e-10
    assert np.log2(groups) + 1 < bits if length else bits < np.log2(groups) + 1
    for count in (26, 60):
        low, _, high = _bits(p, count, pieces=pieces)
        assert low - 0.01 <= bits <= high + 0.01


def test_cells_along_two_axes_show_no_exposure(monkeypatch):
    """There is no contrast to carry along, nor any center: neither for few cells nor for many."""
    x = np.random.default_rng(6).uniform(-1, 1, (2000, 2))
    few = _Comparison(project(x), "cpu")
    first = few.refine()
    monkeypatch.setattr(rheon.support, "LARGE", 1000)
    many = _Comparison(project(x), "cpu")
    assert not len(many.prepared[1].inverse) and many.centers is None
    second = many.refine()
    assert many.views is None and few.views is not None
    np.testing.assert_allclose(second.bits, first.bits, rtol=1e-3, atol=2e-3)


def test_cells_far_out_in_both_views_count_less_than_a_branch():
    """A few cells with more noise than all others are far out in either view, whatever the order of the rest. A branch is no such thing."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1500, 20)) * np.linspace(1.4, 1, 20)
    far, branch, t = x.copy(), x.copy(), 12 * rng.random((15, 1))
    far[:15] *= 1 + t
    branch[:15] += t * rng.standard_normal(20)
    even, loud, forked = (_views(project(y))[2] for y in (x, far, branch))
    assert loud < 0.05 and forked > 0.3 and even > 0.9


@pytest.mark.parametrize("last", [8, 13, 32, 60])
def test_positive_powers_by_chebyshev_polynomials(last):
    """For whole powers and all others, however few or many. What is said to be left out is an honest bound, and hardly more than what is."""
    powers = np.array([1.0, 1.3, 2.0, 2.6, 3.0, 4.0, 5.5, 9.0, 16.0, 31.7, 80.0, 300.0])
    x = np.cos(np.linspace(0, np.pi, 4001))
    share, left = rising(powers, last)
    error = abs(share @ np.cos(np.outer(np.arange(last + 1), np.arccos(x))) - np.maximum(x, 0)**powers[:, None]).max(axis=1)
    assert np.all(error <= left * (1 + 1e-9) + 1e-12) and np.all(left < 2 * error + 1e-12)
    for a, b in ((2.8, 5.6), (4.0, 8.0), (30.0, 60.0)):
        assert rising([a, b], reached([a, b], 1e-4))[1].max() <= 1e-4 < rising([a, b], reached([a, b], 1e-4) - 4)[1].max()


def test_the_standard_error_of_the_bits_is_what_it_says():
    """After every look the exact bits are near the best estimate, as near as it says."""
    rng = np.random.default_rng(5)
    n = 1500
    t, noise = np.sort(rng.random(n)), rng.normal(size=(n, 12))
    x = np.column_stack((4 * t, np.sin(4 * t), np.cos(3 * t))) @ np.linalg.qr(rng.normal(size=(12, 3)))[0].T
    for level in (0.35, 0.6, 1.0):
        p = project(x + level * noise)
        exact, comparison, error = _Comparison(p, "cpu", exact=True).refine(), _Comparison(p, "cpu"), []
        assert exact.lower == exact.bits == exact.upper
        for _ in range(3):
            found = comparison.refine()
            assert found.lower <= found.bits <= found.upper and abs(found.bits - exact.bits) <= 2 * (found.upper - found.bits) + 0.2 / np.sqrt(n)
            error.append(found.upper - found.bits)
        assert error[0] < 5 / np.sqrt(n) and error[2] < error[0] / 2


def test_what_the_modes_left_out_can_add():
    """Vectors that the walk carries along tell every sum of powers of the modes that are not kept."""
    view = _views(project(_ring(240, 1.0)))[0][0]
    dense = view.operator.toarray()
    every, vectors = np.linalg.eigh(dense - np.outer(view.stationary, view.stationary))
    every, vectors = every[::-1], vectors[:, ::-1]
    x = np.random.default_rng(3).normal(size=(240, 7))
    powers = np.array([1.0, 1.7, 2.0, 2.6, 3.0, 3.5, 4.0, 5.0, 8.0, 20.0])
    centered, waves = x - np.outer(view.stationary, view.stationary @ x), lambda e, last: np.cos(np.outer(np.arange(last + 1), np.arccos(e)))
    np.testing.assert_allclose(view.square, np.sum(every**2) + 1, rtol=1e-12)
    for last in (3, 8, 21, 40):
        series = view.carry(x, last)
        np.testing.assert_allclose(series, waves(every, last) @ (vectors.T @ centered)**2 , rtol=1e-9, atol=1e-9 * 240)
        for count in (1, 3, 10, 30):
            left = every[count:] > 0
            true = np.array([every[count:][left]**p @ (vectors[:, count:][:, left].T @ x)**2 for p in powers])
            rest = Rest(series - waves(every[:count], last) @ (vectors[:, :count].T @ x)**2, every[count - 1])
            assert np.all(abs(rest.at(powers) - true) <= rising(powers, last)[1][:, None] * rest.series[0] * (1 + 1e-9) + 1e-9)
            np.testing.assert_allclose(rest.at(powers)[3], rest.at(powers[3]), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(rest.at(powers)[:, 2:3], rest.column(2).at(powers), rtol=1e-12, atol=1e-12)


def test_random_vectors_count_the_modes_left_out():
    """The traces of the first polynomials make them do so much better, and what they say without one vector after another tells how well."""
    rng = np.random.default_rng(8)
    rest = np.r_[0.8 * rng.beta(1, 6, size=400), -0.5 * rng.beta(1, 6, size=300)]
    waves, powers = np.cos(np.outer(np.arange(33), np.arccos(rest))), np.array([2.0, 5.5, 9.0, 13.0, 30.0])
    true = np.sum(np.maximum(rest, 0)[:, None]**powers, axis=0)
    for count in (10, 160):
        far, said, plain = [], [], []
        for _ in range(400):
            series = waves @ rng.normal(size=(len(rest), count))**2
            found, fewer = Rest.sampled(series, waves[:3].sum(axis=1), rest.max())
            far.append(found.at(powers)[:, 0] - true)
            said.append((count - 1) * fewer.at(powers).var(axis=1))
            plain.append(rising(powers, 32)[0] @ series.mean(axis=1) - true)
        error, before = (np.sqrt(np.mean(np.square(x), axis=0)) for x in (far, plain))
        assert error[0] < 0.25 * before[0] and np.all(error < before + 1e-6) and np.all(abs(np.mean(far, axis=0)) < 0.3 * error + 1e-6)
        np.testing.assert_array_less(abs(np.log(np.sqrt(np.mean(said, axis=0))[1:4] / error[1:4])), 0.3)


def test_evidence_does_not_depend_on_the_number_of_cells():
    """More cells from the same noisy path do not hide it, and more cells of noise do not make one."""
    rng = np.random.default_rng(5)
    s = rng.uniform(0, 1, 6400)
    basis = np.linalg.qr(rng.normal(size=(15, 3)))[0]
    noise = rng.normal(size=(6400, 15))
    path = 14 * np.column_stack([s, 0.3 * np.sin(np.pi * s), 0.15 * np.sin(2 * np.pi * s)]) @ basis.T + noise
    few, more = (certify(project(path[:n])) for n in (800, 6400))
    assert few.active and more.active
    assert more.bits > 0.95 * few.bits
    assert certify(project(noise)).upper < 1


def test_support_equivariance():
    rng = np.random.default_rng(27)
    t = rng.uniform(-np.pi, np.pi, 311)
    x = np.column_stack([np.cos(t), np.sin(t)])
    x = x @ rng.normal(size=(2, 9)) + 0.05 * rng.normal(size=(len(t), 9))
    a = certify(project(x), exact=True)
    order = rng.permutation(len(t))
    q = np.linalg.qr(rng.normal(size=(9, 9)))[0]
    b = certify(project(x[order] @ q * 2.6 + 8), exact=True)
    assert a.active and b.active
    assert abs(a.bits - b.bits) < 1e-10
    assert not certify(project(np.ones_like(x))).active


@pytest.mark.parametrize("n, d", [(120, 50), (60, 200)])
def test_shared_radius(n, d):
    rng = np.random.default_rng(59209)
    rate = rng.lognormal(0, 2, size=(1, d))
    depth = rng.beta(.5, .5, n) * 2
    x = (rng.poisson(depth[:, None] * rate) > 0).astype(float)
    q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    p = project(3 * x @ q + 7)
    ans = certify(p)
    assert not ans.active
    assert abs(_literal_bits(p) - certify(p, exact=True).bits) < 1e-10


def test_shared_radius_does_not_preclude_order():
    rng = np.random.default_rng(12728)
    t = rng.uniform(0, 2 * np.pi, 370)
    x = np.column_stack((2 * np.cos(t), 2 * np.sin(t), np.sin(3 * t)))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    p = project(x)
    result = certify(p, tree=_one_group(len(x)))
    assert result.active
    assert result.lower - 1e-10 <= _literal_bits(p) <= result.upper + 1e-10


def test_spectrum_with_a_repeated_atom():
    rng = np.random.default_rng(789183)
    n, d = 100, 12
    rate = rng.lognormal(0, 1.75, size=(1, d))
    t = rng.uniform(size=n)
    depth = 2 * rng.beta(.5, .5, n)
    rng.permutation(n)
    rng.poisson(depth[:, None] * rate)
    rng.normal(size=(n, d))
    a = np.pi * t * 1.5
    y = np.column_stack((np.cos(a), np.sin(a), np.sin(3*a))) @ rng.normal(size=(3, d))
    p = project(rng.poisson(depth[:, None] * np.logaddexp(y, 0)))
    report = certify(p)
    dense = _literal_bits(p)
    assert report.lower - 1e-11 <= dense <= report.upper + 1e-11
    assert report.active == (dense >= 1.0)
