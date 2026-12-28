import numpy as np
import pytest

import rheon.support
from rheon.conditional import condition
from rheon.gaps import Groups
from rheon.geometry import project
from rheon.graph import lifetime
from rheon.support import _Comparison, _evidence_inputs, certify
from rheon.walk import Rest


def _one_group(n):
    return Groups(np.zeros(n, dtype=int), *np.zeros((2, 0), dtype=int), np.zeros(0), np.array([float(n)]))


def _literal_bits(projection, *, within=True, pieces=None):
    """The evidence by dense matrices, from its definition. `pieces` are the groups of which these cells were joined."""
    views, instrument, weight = _evidence_inputs(projection, "cpu")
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
    views, instrument, weight = _evidence_inputs(p, "cpu")
    assert all((view.stride > 1) == (neighbors is not None) for view in views)
    # Without a look inside centers the same dense matrices apply.
    assert abs(_bits(p, within=False)[1] - _literal_bits(p, within=False)) < 1e-10
    assert abs(full.bits - direct) < 1e-10
    assert ans.lower - 1e-10 <= direct <= ans.upper + 1e-10
    assert ans.active == full.active


@pytest.mark.parametrize("scale", [0.2, 1.0, 4.0])
def test_bounds_hold_for_any_number_of_modes(scale):
    p = project(_ring(600, scale))
    for within in (False, True):
        exact = _bits(p, within=within)[1]
        for count in (1, 2, 5, 13, 40, 74):
            lower, _, upper = _bits(p, count, within=within)
            assert lower - 1e-10 <= exact <= upper + 1e-10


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
    for count in (3, 13, 60):
        low, _, high = _bits(p, count, pieces=pieces)
        assert low - 1e-10 <= bits <= high + 1e-10


def test_cells_far_out_in_both_views_count_less_than_a_branch():
    """A few cells with more noise than all others are far out in either view, whatever the order of the rest. A branch is no such thing."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1500, 20)) * np.linspace(1.4, 1, 20)
    far, branch, t = x.copy(), x.copy(), 12 * rng.random((15, 1))
    far[:15] *= 1 + t
    branch[:15] += t * rng.standard_normal(20)
    even, loud, forked = (_evidence_inputs(project(y), "cpu")[2] for y in (x, far, branch))
    assert loud < 0.05 and forked > 0.3 and even > 0.9


def test_what_the_modes_left_out_can_add():
    """Vectors that the walk carries along bound every sum of powers of the modes that are not kept."""
    view = _evidence_inputs(project(_ring(240, 1.0)), "cpu")[0][0]
    every, vectors = np.linalg.eigh(view.operator.toarray() - np.outer(view.stationary, view.stationary))
    every, vectors = every[::-1], vectors[:, ::-1]
    x = np.random.default_rng(3).normal(size=(240, 7))
    powers = np.array([1.0, 1.7, 2.0, 2.6, 3.0, 3.5, 4.0, 5.0, 8.0, 20.0])
    for steps in (1, 2, 6):
        moments = view.carry(x, steps)
        centered = x - np.outer(view.stationary, view.stationary @ x)
        dense = view.operator.toarray()
        for p in range(2 * steps + 1):
            np.testing.assert_allclose(moments[p], np.sum(centered * (np.linalg.matrix_power(dense, p) @ centered), axis=0), rtol=1e-9, atol=1e-9)
        for count in (1, 3, 10, 30):
            left = every[count:] > 0
            shares = (vectors[:, count:][:, left].T @ x)**2
            true = np.array([every[count:][left]**p @ shares for p in powers])
            least, middle, most = Rest(moments - every[:count]**np.arange(2 * steps + 1)[:, None] @ (vectors[:, :count].T @ x)**2, every[count - 1]).bounds(powers)
            assert np.all(least <= true * (1 + 1e-9) + 1e-12) and np.all(true <= most * (1 + 1e-9) + 1e-12)
            assert np.all((least <= middle) & (middle <= most))
            if steps == 6 and count <= 3:
                assert np.all(most[8] < 1.05 * least[8])


def test_random_vectors_count_the_modes_left_out():
    """The bounds from random vectors fail with a probability of exp(-doubt) at most, and close with their number."""
    rng = np.random.default_rng(8)
    rest = 0.8 * np.sort(rng.beta(1, 6, size=400))[::-1]
    p, powers = np.arange(17), np.array([2.0, 5.5, 9.0, 13.0, 30.0])
    true = np.sum(rest[:, None]**powers, axis=0)
    width = []
    for count in (10, 160):
        missed, wide = 0, []
        for _ in range(400):
            moments = rest**p[:, None] @ (rng.normal(size=(400, count))**2).mean(axis=1)
            least, guess, most = (x[:, 0] for x in Rest.sampled(moments, 0.8, count, doubt=3.0).bounds(powers))
            missed += np.sum((true < least) | (true > most))
            wide.append((most - least)[1])
        assert missed <= 400 * len(powers) * np.exp(-3.0)
        width.append(np.mean(wide))
    assert width[1] < 0.35 * width[0]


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
