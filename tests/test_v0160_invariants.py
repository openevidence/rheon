"""Regression tests for v0.16.0 numerical, spectral, and memory invariants."""
from __future__ import annotations

import signal
import numpy as np
from scipy import sparse

from rheon.gaps import _Line, gap
from rheon.geometry import project
from rheon.kinetic import harmonics
from rheon.spectral import _Krylov
from rheon.support import certify_together


def test_gap_extreme_count_does_not_underflow_to_nan():
    # Extreme count concentration on a 128-bin ring can drive smoothed linear counts to
    # numerical zero; flooring at float tiny keeps the log-density finite.
    counts = np.zeros(128, dtype=np.float64)
    counts[0] = 1e8
    ev = gap(counts, blur=0.5)
    assert np.isfinite(ev) and ev > 0.0


def test_line_even_handles_exact_boundary_knot_ties():
    # Tied points sitting exactly on slice endpoints yield rest == 0 and count[t] > shared;
    # guarding rest > 0 prevents share == 1.0 -> _lower == +inf from rejecting the valid slice.
    y = np.column_stack([np.array([0.0, 0.0, 1.0, 2.0, 2.0]), np.zeros(5)])
    line = _Line(
        squared=1.0,
        unit=1e-12,
        y=y,
        own=np.ones(5),
        side=np.array([False, False, True, True, True]),
        others=lambda: np.empty((0, 2)),
        middle=np.array([[0.0, 0.0], [2.0, 0.0]]),
        axis=np.array([1.0, 0.0]),
        length=2.0,
        along=y[:, 0],
        order=np.arange(5),
        width=0.0,
    )
    cuts = [
        (y[2:3], 0.0, 2.0),   # count=1 on [0, 2]
        (y[1:4], 0.0, 2.0),   # count=3 on identical [0, 2] -> shared=1, count-shared=2, rest=0
    ]
    chosen = line.even(cuts, n=5)
    assert chosen == 1


def test_krylov_orthonormal_terminates_on_zero_residual_block():
    # Feeding a block already inside span(basis) produces a zero step after projection;
    # orthonormal() must exit cleanly rather than looping forever.
    def _alarm(signum, frame):
        raise TimeoutError("orthonormal() hung on zero-residual block")

    n = 32
    H = sparse.diags([np.ones(n - 1), np.full(n, 2.0), np.ones(n - 1)], [-1, 0, 1], format="csr")
    k = _Krylov(H, stationary=None, device="cpu", width=2)
    k.begin(2)
    k.grow()
    assert k.size == 2
    # Place canonical basis vectors e_0, e_1 in basis: QR of an exact zero residual
    # returns [e_0, e_1] with step=0, so re-projecting yields exact zero again on
    # every turn. Without the n * EPS floor, orthonormal() loops forever.
    k.basis[:, :2] = np.eye(n, 2, dtype=np.float64)
    dup = k.basis[:, :2].copy()
    prev = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(2)
    try:
        q, r, total = k.orthonormal(dup, first=0)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)
    assert q.shape == (n, 2) and np.all(np.isfinite(r)) and np.linalg.norm(r, -2) <= 1e-12


def test_krylov_pause_handles_adjacent_float_residuals():
    # Adjacent float64 values where left < before[1] yet before[1] / left rounds to 1.0
    # must not divide by log(1.0) == 0.0 and raise OverflowError inside _Krylov.modes().
    from rheon import spectral as sp_mod

    # Exercise _Krylov.leading() line 374 across equal plateau and 1-ULP drop:
    # must never divide by zero or raise OverflowError when computing pause.
    n = 120
    H = sparse.diags([np.ones(n - 1) * 0.2, np.linspace(0.1, 0.95, n), np.ones(n - 1) * 0.2], [-1, 0, 1], format="csr")
    k = _Krylov(H, stationary=None, device="cpu", width=2, residual=1e-6)
    b_hi = 0.5
    b_lo = float(np.nextafter(b_hi, 0.0))
    orig_sq = sp_mod.squared_norm
    calls = [0]

    def _sq_wrap(x):
        calls[0] += 1
        if calls[0] == 1:
            return np.full(x.shape[0], b_hi * b_hi, dtype=np.float64)
        if calls[0] == 2:
            return np.full(x.shape[0], b_hi * b_hi, dtype=np.float64)
        if calls[0] == 3:
            return np.full(x.shape[0], b_lo * b_lo, dtype=np.float64)
        return orig_sq(x)

    sp_mod.squared_norm = _sq_wrap
    try:
        res = k.leading(2)
    finally:
        sp_mod.squared_norm = orig_sq
    assert calls[0] >= 3
    if res is not None:
        vals, _ = res
        assert len(vals) >= 2 and np.all(np.isfinite(vals))


def test_harmonics_preserves_degenerate_multiplet_at_cutoff():
    # A repeated eigenspace straddling the lifetime cutoff within n * EPS must be
    # retained in full rather than split across the threshold, even under chained rounding.
    rng = np.random.default_rng(1604)
    n = 12
    u0 = np.full(n, 1.0 / np.sqrt(n))
    M = np.column_stack([u0, rng.standard_normal((n, n - 1))])
    U, _ = np.linalg.qr(M)
    if np.dot(U[:, 0], u0) < 0:
        U[:, 0] *= -1.0
    eps = np.finfo(float).eps
    vals = np.array([1.0, 0.9, 0.9, 0.9 - 0.7 * n * eps, 0.9 - 1.4 * n * eps, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01])
    H = 0.5 * ((U * vals) @ U.T + ((U * vals) @ U.T).T)
    time = 1.0 / (0.1 - 0.5 * n * eps)
    deg = np.ones(n, dtype=np.float64)
    modes = harmonics(sparse.csr_matrix(H), deg, time=time, exact=True, device="cpu")
    assert modes.rank == 5, f"Degenerate multiplet was split: rank={modes.rank} (expected 5)"


def test_certify_together_releases_completed_neighbors():
    # Completed _Comparison nodes must release both .views and .neighbors to avoid
    # retaining dense per-node kNN arrays across large merge trees.
    from rheon import gaps as gaps_mod
    from rheon import support as support_mod

    rng = np.random.default_rng(1605)
    t1 = np.linspace(0.0, 1.0, 120)
    t2 = np.linspace(0.0, 1.0, 120)
    X = np.vstack([
        np.column_stack([3.0 * t1, np.sin(3.0 * t1), rng.normal(0.0, 0.05, (120, 8))]),
        np.column_stack([3.0 * t2 + 25.0, np.cos(3.0 * t2), rng.normal(0.0, 0.05, (120, 8))]),
    ])
    p = project(X)
    tr = gaps_mod.groups(p)
    created = []
    orig_cls = support_mod._Comparison

    class _Spy(orig_cls):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            created.append(self)

        def refine(self):
            # Simulate resident CUDA path caching view neighbor arrays on self.neighbors
            self.neighbors = [object(), object()]
            return super().refine()

    support_mod._Comparison = _Spy
    try:
        certify_together([(p, None, tr)])
    finally:
        support_mod._Comparison = orig_cls
    assert created and all(c.neighbors == [None, None] for c in created), "Completed nodes leaked .neighbors"


def test_certify_together_reorders_subnode_visits_to_projection_order():
    # Sub-node projections reorder rows via projection.order; visits passed to each
    # sub-node _Comparison must be reordered identically so row multiplicities stay
    # aligned with the reordered sub-node coordinates.
    from rheon import gaps as gaps_mod
    from rheon import support as support_mod

    rng = np.random.default_rng(1606)
    t1 = np.linspace(0.0, 1.0, 140)
    t2 = np.linspace(0.0, 1.0, 140)
    X = np.vstack([
        np.column_stack([3.0 * t1, np.sin(3.0 * t1), rng.normal(0.0, 0.06, (140, 10))]),
        np.column_stack([3.0 * t2 + 25.0, np.cos(3.0 * t2), rng.normal(0.0, 0.06, (140, 10))]),
    ])
    visits = np.arange(1, len(X) + 1, dtype=np.int64)
    p = project(X, visits=visits)
    v_ord = visits[p.order]
    tr = gaps_mod.groups(p)
    sub_records = []
    orig_cls = support_mod._Comparison

    class _Spy(orig_cls):
        def __init__(self, proj, *a, visits=None, **kw):
            super().__init__(proj, *a, visits=visits, **kw)
            if len(proj.order) < len(p.order):
                sub_records.append((proj, visits))

    support_mod._Comparison = _Spy
    try:
        certify_together([(p, v_ord, tr)])
    finally:
        support_mod._Comparison = orig_cls
    assert sub_records, "Expected at least one sub-node _Comparison"
    for sub_p, sub_v in sub_records:
        assert not np.array_equal(sub_p.order, np.arange(len(sub_p.order)))
        matched = False
        for node in range(tr.leaves):
            cells = tr.cells(node)
            if len(cells) == len(sub_p.order):
                if np.array_equal(sub_v, v_ord[cells][sub_p.order]):
                    matched = True
                    break
        assert matched, "Sub-node visits were not reordered by sub-node projection.order"


def test_gap_and_parted_handle_single_bin_stretch():
    # Selecting a 0- or 1-bin stretch in gap() (reachable via topology._parted() when
    # two peaks fall in adjacent bins of a fine ring) must return -inf rather than
    # passing a 0-length off-diagonal to dptsv.
    from rheon.topology import _parted

    c = np.zeros(128, dtype=np.float64)
    c[10:15] = [50.0, 40.0, 30.0, 20.0, 10.0]
    ins1 = np.zeros(128, dtype=bool)
    ins1[10] = True
    ev1 = gap(c, 0.5, ins1)
    assert ev1 < 0.0

    # 2D multi-ring input, empty stretch (size == 0), and minimal 2-bin stretch (size == 2)
    batch = np.vstack([c, c])
    evs1 = gap(batch, np.array([0.5, 0.5]), ins1)
    assert evs1.shape == (2,) and np.all(evs1 < 0.0)
    ins0 = np.zeros(128, dtype=bool)
    assert gap(c, 0.5, ins0) == -np.inf
    ins2 = np.zeros(128, dtype=bool)
    ins2[10:12] = True
    ev2 = gap(c, 0.5, ins2)
    assert np.isfinite(ev2) or ev2 == -np.inf

    # Adjacent-bin peaks in topology._parted() on a sharp 512-step ring
    at = np.concatenate([
        np.full(50, 10.5 / 512.0),
        np.full(50, 11.5 / 512.0),
        np.linspace(0.1, 0.9, 200),
    ])
    place = np.array([10.5 / 512.0, 11.5 / 512.0, 0.5])
    label = np.array([0, 1, 2])
    assert isinstance(_parted(place, label, at, 0.001), (bool, np.bool_))


def test_certify_together_releases_evicted_neighbors():
    # When held cache exceeds the allowed n**1.5 budget, LRU eviction must release
    # both .views and .neighbors on the evicted _Comparison node.
    from rheon import gaps as gaps_mod
    from rheon import support as support_mod

    rng = np.random.default_rng(1607)
    t = np.linspace(0.0, 1.0, 90)
    X = np.vstack([
        np.column_stack([3.0 * t + shift, np.sin(3.0 * t), rng.normal(0.0, 0.05, (90, 8))])
        for shift in (0.0, 25.0, 50.0)
    ])
    p = project(X)
    tr = gaps_mod.groups(p)
    evicted = []
    orig_cls = support_mod._Comparison

    from dataclasses import replace as _dc_replace

    eviction_snapshots = []

    class _Spy(orig_cls):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            # Force n**1.5 > allowed so inserting a second node triggers LRU eviction
            # before the first node completes.
            self.n = 50000
            self._calls = 0
            evicted.append(self)

        def refine(self):
            # Snapshot earlier incomplete nodes before they can complete: any evicted node
            # must already have both .views is None and .neighbors == [None, None].
            for prev in evicted:
                if prev is not self and not prev.done and prev.views is None:
                    eviction_snapshots.append((prev.views, list(prev.neighbors)))
            self._calls += 1
            s = super().refine()
            if self._calls == 1:
                self.done = False
                self.neighbors = [object(), object()]
                return _dc_replace(s, lower=0.2, upper=1.8)
            return s

    support_mod._Comparison = _Spy
    try:
        certify_together([(p, None, tr)])
    finally:
        support_mod._Comparison = orig_cls
    assert eviction_snapshots, "Expected at least one incomplete node to be LRU-evicted"
    assert all(v is None and nb == [None, None] for v, nb in eviction_snapshots)
