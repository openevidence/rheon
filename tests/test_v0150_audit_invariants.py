"""Regression tests for v0.15.0 geometric, graph, support, CUDA, and arrival invariants."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

from rheon import Rheon
from rheon._walks import Here
from rheon.arrival import _scaled_green
from rheon.gaps import Plan, _Pieces
from rheon.geometry import project, unexplained
from rheon.graph import closed
from rheon.support import _told


def test_unexplained_no_striding_and_tied_radius_row_order_invariance():
    import rheon.geometry as geom

    assert not hasattr(geom, "ASKED")
    rng = np.random.default_rng(1501)
    base = np.array([
        [3.0, 4.0, 0.0, 0.0, 0.0],
        [4.0, 3.0, 0.0, 0.0, 0.0],
        [0.0, 3.0, 4.0, 0.0, 0.0],
        [0.0, 4.0, 3.0, 0.0, 0.0],
        [3.0, 0.0, 4.0, 0.0, 0.0],
        [4.0, 0.0, 3.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 4.0, 0.0],
        [0.0, 0.0, 4.0, 3.0, 0.0],
    ], dtype=np.float64)
    X = np.vstack([base * s for s in (1.0, 2.0, 3.0, 4.0, 5.0)])
    p0 = project(X)
    perm = rng.permutation(len(X))
    p1 = project(X[perm])
    # These cells are their own mirror image along some axes: rounding decides which side of such an axis is positive.
    side = np.sign(np.sum(p0.scores * p1.scores, axis=0))
    np.testing.assert_allclose(p0.scores, p1.scores * side, atol=1e-12)
    np.testing.assert_allclose(unexplained(p0.scores, p0.noise), unexplained(p1.scores, p1.noise), atol=1e-12)


def test_closed_loop_tied_angles_and_no_double_weight():
    # All points share the same phase angle with an open gap:
    # closed() must partition by cyclic index so neither arc is empty and never double existing edge weights.
    n = 16
    x = np.column_stack([np.cos(np.linspace(0, 2 * np.pi, n, endpoint=False)),
                         np.sin(np.linspace(0, 2 * np.pi, n, endpoint=False))])
    phase = np.zeros(n, dtype=np.float64)
    w = sparse.csr_matrix((n, n), dtype=np.float64)
    radius = np.full(n, 0.5, dtype=np.float64)
    out = closed(x, w, radius, [phase])
    assert out.shape == (n, n)
    assert out.nnz > 0
    assert np.all(np.isfinite(out.data))
    assert float(out.max()) <= 1.0 + 1e-12
    # Existing edge weight must not be doubled if closed() bridges a gap over an already-present link.
    phase2 = np.linspace(0, 2 * np.pi, n, endpoint=False)
    w2 = sparse.lil_matrix((n, n), dtype=np.float64)
    for i in range(n - 1):
        w2[i, i + 1] = w2[i + 1, i] = 0.8
    w2 = w2.tocsr()
    out2 = closed(x, w2, radius, [phase2])
    assert out2[n - 1, 0] > 0.0
    assert float(out2.max()) <= 1.0 + 1e-12


def test_told_permutation_invariant_on_tied_place():
    rng = np.random.default_rng(1503)
    place = np.repeat(np.array([0.0, 1.0, 2.0]), 40)
    z = rng.normal(size=len(place))
    e0 = z + rng.normal(scale=0.3, size=len(place))
    e1 = z + rng.normal(scale=0.3, size=len(place))
    base = _told(place, [e0, e1], 1e-12)
    drifts = []
    for _ in range(8):
        perm = rng.permutation(len(place))
        val = _told(place[perm], [e0[perm], e1[perm]], 1e-12)
        drifts.append(abs(val - base))
    assert max(drifts) <= 1e-12


def test_mirror_symmetric_curve_oriented_by_time_labels_and_scaled_green_gap_ge_1():
    u = np.linspace(-1.0, 1.0, 301)
    X = np.column_stack((u, u**2, np.sin(np.pi * u), np.cos(np.pi * u)))
    m_free = Rheon(device="cpu", random_state=0).fit(X)
    assert not m_free.abstained_
    assert not m_free.orientation_identifiable_
    m_lbl = Rheon(device="cpu", random_state=0).fit(X, time_labels=u)
    assert not m_lbl.abstained_
    assert m_lbl.orientation_identifiable_
    assert np.ptp(m_lbl.pseudotime_) > 0.99
    assert spearmanr(m_lbl.pseudotime_, u)[0] > 0.99

    col = _scaled_green(Here(sparse.eye(5, format="csr"), None), np.eye(5)[:, 2:3], 1.0)[:, 0]
    assert col[2] == 0.0
    assert np.all(np.isnan(np.delete(col, 2)))


def test_passes_measures_guard_above_128_dims():
    # High-dimensional (>128) data must disable compact CUDA _passes measures path cleanly even when big.
    from rheon._passes import Passes

    n, d = 60000, 140
    # Fake lightweight cells object with x.shape=(60000, 140) and itemsize=8 so byte product >> BLOCK_BYTES
    fake_x = SimpleNamespace(shape=(n, d), itemsize=8, __len__=lambda self=None: n)
    # Use a tiny strided view of shape (60000, 140) occupying 8 bytes of RAM!
    x_view = np.broadcast_to(np.zeros((1, 1), dtype=np.float64), (n, d))
    count = np.array([30000, 30000], dtype=np.int64)
    peak = np.array([0, 30000], dtype=np.int64)
    rank = np.arange(n, dtype=np.int64)
    plan = Plan.of(_Pieces(count, peak, rank), [(1.0, 0, 0, 1)])
    cells = SimpleNamespace(table=x_view)
    p_hi = Passes(None, cells, plan, k=14)
    assert p_hi.measures is False


def test_closed_loop_small_m_and_extreme_scale_ring_terminates():
    import signal

    def _alarm(signum, frame):
        raise TimeoutError("closed() or Rheon.fit() hung on degenerate ring")

    old_handler = signal.signal(signal.SIGALRM, _alarm)
    try:
        signal.alarm(8)
        # Direct closed() calls on degenerate rings with m=1 and m=2 vertices (tied and close phases)
        for m, phases in (
            (1, np.array([0.0, np.nan, np.nan])),
            (2, np.array([0.0, 0.0, np.nan])),
            (2, np.array([0.0, 0.2 * np.pi, np.nan])),
        ):
            x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
            w = sparse.csr_matrix((3, 3), dtype=np.float64)
            r = np.full(3, 0.5, dtype=np.float64)
            out = closed(x, w, r, [phases])
            assert out.shape == (3, 3)

        # End-to-end extreme-scale rings that collapse to <=2 global sites in root distance
        rng = np.random.default_rng(1509)
        ang = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
        ring = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(180)]) + rng.normal(0.0, 0.03, (180, 3))
        far = np.full((25, 3), 1e12) + rng.normal(0.0, 1.0, (25, 3))
        m_far = Rheon(device="cpu", random_state=0).fit(np.vstack([ring, far]), root=0)
        assert not m_far.abstained_
        assert m_far.n_cycles_ >= 1

        tiny = ring * 1e-12
        cl = np.full((25, 3), 10.0) + rng.normal(0.0, 0.05, (25, 3))
        m_tiny = Rheon(device="cpu", random_state=0).fit(np.vstack([tiny, cl]), root=0)
        assert not m_tiny.abstained_
        assert m_tiny.n_cycles_ >= 1
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
