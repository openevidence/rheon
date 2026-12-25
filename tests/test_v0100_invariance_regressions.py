"""Regression tests for v0.10.0 tie-shell component partitioning, transform static tie-breaking,
0-D superlevel tip-barrier tied-peak persistence, fate mean tolerance, and ring scatter bin wrap."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from rheon import Rheon
from rheon.fate import _cell_graph_tip_barrier, fates
from rheon.geometry import EPS, project
from rheon.graph import Transfer, neighborhood, normalized, tract_size
from rheon.kinetic import Harmonics
from rheon.model import _partition_components
from rheon.topology import GRID, _scatter


def _rand_orth(rng: np.random.Generator, d: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def test_partition_components_uses_closed_tie_shells_and_preserves_isolated_atoms():
    """_partition_components must retain neighborhood.directed tie-shells under rotations/perms
    while keeping multiplicity-isolated point masses disconnected."""
    # 1. Exact 10-site tie-shell bridge (k=4: x=4 ties x=0 and x=8 at distance 4)
    x10 = np.column_stack([np.array([0.0, 1.0, 2.0, 3.0, 4.0, 8.0, 9.0, 10.0, 11.0, 12.0]), np.zeros(10)])
    local0 = neighborhood(x10, tract_size(len(x10)))
    nc_dir, _ = connected_components(local0.directed, directed=False)
    assert nc_dir == 1

    for sd in range(20):
        rng = np.random.default_rng(100 + sd)
        q = _rand_orth(rng, 2)
        perm = rng.permutation(len(x10))
        xr = 7.3 * (x10[perm] @ q) + np.array([13.0, -5.0])
        comps = _partition_components(xr, project(xr))
        assert len(comps) == 1

    # 2. End-to-end 98-site tie-shell bridge (k=10: x=48 ties x=38 and x=58 at distance 10)
    x98 = np.column_stack([np.r_[np.arange(0, 49, dtype=float), np.arange(58, 107, dtype=float)], np.zeros(98)])
    for sd in range(10):
        rng = np.random.default_rng(300 + sd)
        q = _rand_orth(rng, 2)
        xr = x98 @ q
        m = Rheon("cpu").fit(xr)
        assert len(m.components_) == 1

    # 3. Control: collapsed point mass beside an arc stays a separate component
    t = np.linspace(0.0, 1.0, 120)
    arc = np.column_stack([4.0 * t, 0.8 * np.sin(np.pi * t)])
    atom = np.full((80, 2), 20.0)
    y_sep = np.vstack([arc, atom])
    comps_sep = _partition_components(y_sep, project(y_sep))
    assert sorted(len(c) for c in comps_sep) == [80, 120]


def test_transform_is_static_tied_nearest_shell_invariance():
    """Rheon.transform() is_static must be rotation/permutation-invariant at equidistant active/static
    ties (conservative abstention on 50/50 ties, majority vote on asymmetric ties) and unchanged elsewhere."""
    t = np.linspace(0.0, 1.0, 120)
    x_line = np.column_stack([-5.0 + 4.0 * t, 0.4 * np.sin(np.pi * t)])
    x_pt = np.tile(np.array([1.0, 0.0]), (40, 1))
    y = np.vstack([x_line, x_pt])

    # Queries: exact in-range midpoint (0, 0), far-OOD perpendicular midpoint (0, -100)
    # (y_line >= 0 so both (-1, 0) and (+1, 0) are strictly equidistant nearest neighbors),
    # clearly active (-0.9, 0), and clearly static (0.5, 0) (3x closer to static point mass).
    queries = np.array([[0.0, 0.0], [0.0, -100.0], [-0.9, 0.0], [0.5, 0.0]], dtype=np.float64)
    for sd in range(16):
        rng = np.random.default_rng(200 + sd)
        q = _rand_orth(rng, 2)
        perm = rng.permutation(len(y))
        scale = 3.7
        shift = np.array([-2.5, 9.1])
        yr = scale * (y[perm] @ q) + shift
        qr = scale * (queries @ q) + shift
        m = Rheon("cpu").fit(yr)
        res = m.transform(qr)
        assert res["is_static"].tolist() == [True, True, False, True]
        assert np.isnan(res["pseudotime"][0]) and np.isnan(res["pseudotime"][1])
        assert np.isfinite(res["pseudotime"][2]) and np.isnan(res["pseudotime"][3])

    # Asymmetric 3-way equidistant tie: 2 active endpoints at (-1, +-1) + 1 static point mass at (+1, +1)?
    # Better: equilateral triangle around (0, 0) with 2 active arcs ending at angle 0, 2pi/3 and 1 static atom at 4pi/3.
    angles = [0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0]
    u0 = np.array([np.cos(angles[0]), np.sin(angles[0])])
    u1 = np.array([np.cos(angles[1]), np.sin(angles[1])])
    u2 = np.array([np.cos(angles[2]), np.sin(angles[2])])
    p0 = np.array([-u0[1], u0[0]])
    p1 = np.array([-u1[1], u1[0]])
    s = np.linspace(0.0, 1.0, 100)
    arc0 = (1.0 + 4.0 * s)[:, None] * u0 + (0.3 * np.sin(np.pi * s))[:, None] * p0
    arc1 = (1.0 + 4.0 * s)[:, None] * u1 + (0.3 * np.sin(np.pi * s))[:, None] * p1
    sta2 = np.tile(u2, (40, 1))
    y3 = np.vstack([arc0, arc1, sta2])
    q_center = np.zeros((1, 2), dtype=np.float64)
    for sd in range(8):
        rng = np.random.default_rng(400 + sd)
        q = _rand_orth(rng, 2)
        m3 = Rheon("cpu").fit(y3 @ q)
        assert len(m3.components_) == 3
        assert not m3.is_static_[:200].any() and m3.is_static_[200:].all()
        r3 = m3.transform(q_center @ q)
        assert bool(r3["is_static"][0]) is False
        assert np.isfinite(r3["pseudotime"][0])


def test_tip_barrier_preserves_tied_peaks_under_union_find_merges():
    """Tied candidate peaks that merge before encountering a strictly higher peak must both receive
    their exact 0-D superlevel persistence barrier, invariant to vertex permutation."""
    edges = [(0, 4), (4, 1), (4, 2), (2, 3), (3, 5)]
    rows = [u for u, v in edges] + [v for u, v in edges]
    cols = [v for u, v in edges] + [u for u, v in edges]
    g = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(6, 6))
    cand = np.array([0, 1, 2], dtype=int)

    # 1. Nonzero saddle: true barrier for both k=0 and k=1 against higher peak k=2 is 0.5 - 0.4 = 0.1
    phi = np.array([0.5, 0.5, 0.4, 1.0, 0.45, 0.0], dtype=np.float64)
    for perm in ([0, 1, 2, 3, 4, 5], [1, 0, 2, 3, 4, 5], [5, 3, 2, 4, 1, 0]):
        p = np.asarray(perm, dtype=int)
        inv = np.argsort(p)
        gp = g[p][:, p].tocsr()
        tips_p = {0: int(inv[0]), 1: int(inv[1]), 2: int(inv[3])}
        bar = _cell_graph_tip_barrier(phi[p], gp, tips_p, cand)
        assert bar[0] == pytest.approx(0.1, abs=1e-12)
        assert bar[1] == pytest.approx(0.1, abs=1e-12)
        assert bar[2] == pytest.approx(1.0, abs=1e-12)

    # 2. Monotone zero-barrier ramp: both tied tips must collapse to <= tol (neither orphaned at 0.5)
    phi_z = np.array([0.5, 0.5, 0.5 - 1e-16, 1.0, 0.5, 0.0], dtype=np.float64)
    tol = EPS * len(phi_z) * max(float(np.max(np.abs(phi_z))), 1.0)
    for perm in ([0, 1, 2, 3, 4, 5], [1, 0, 2, 3, 4, 5]):
        p = np.asarray(perm, dtype=int)
        inv = np.argsort(p)
        gp = g[p][:, p].tocsr()
        tips_p = {0: int(inv[0]), 1: int(inv[1]), 2: int(inv[3])}
        bar_z = _cell_graph_tip_barrier(phi_z[p], gp, tips_p, cand)
        assert bar_z[0] <= tol and bar_z[1] <= tol
        assert bar_z[2] == pytest.approx(1.0, abs=1e-12)

    # 3. Adjacent equal-potential tips climbing to the same summit must both inherit the summit's barrier
    edges_s = [(0, 1), (1, 2), (2, 3), (3, 4)]
    rs = [u for u, v in edges_s] + [v for u, v in edges_s]
    cs = [v for u, v in edges_s] + [u for u, v in edges_s]
    gs = sparse.csr_matrix((np.ones(len(rs)), (rs, cs)), shape=(5, 5))
    phi_s = np.array([0.5, 0.5, 0.2, 1.0, 0.0], dtype=np.float64)
    for perm in ([0, 1, 2, 3, 4], [1, 0, 2, 3, 4]):
        p = np.asarray(perm, dtype=int)
        inv = np.argsort(p)
        gp = gs[p][:, p].tocsr()
        bar_s = _cell_graph_tip_barrier(
            phi_s[p], gp, {0: int(inv[0]), 1: int(inv[1]), 2: int(inv[3])}, cand
        )
        assert bar_s[0] == pytest.approx(0.3, abs=1e-12)
        assert bar_s[1] == pytest.approx(0.3, abs=1e-12)
        assert bar_s[2] == pytest.approx(1.0, abs=1e-12)

    # 4. Control: symmetric Y-fork with no higher peak keeps full barrier for both equal terminals
    edges_y = [(0, 2), (1, 2), (2, 3)]
    ry = [u for u, v in edges_y] + [v for u, v in edges_y]
    cy = [v for u, v in edges_y] + [u for u, v in edges_y]
    gy = sparse.csr_matrix((np.ones(len(ry)), (ry, cy)), shape=(4, 4))
    bar_y = _cell_graph_tip_barrier(
        np.array([0.5, 0.5, 0.2, 0.0]), gy, {0: 0, 1: 1}, np.array([0, 1], dtype=int)
    )
    assert bar_y[0] == pytest.approx(0.5, abs=1e-12)
    assert bar_y[1] == pytest.approx(0.5, abs=1e-12)


def test_fates_interior_filter_respects_mean_tolerance(monkeypatch):
    """Equal-mean basins touching on a graph edge must not be asymmetrically stripped of their
    boundary tip by 1-ULP mean-potential jitter (matching the tol_m guard in up_flux)."""
    import rheon.fate as fate_mod

    # 6-node graph:
    # Basin 0: {0 (interior, phi=0.1), 1 (boundary, phi=0.9)}
    # Basin 1: {2 (boundary, phi=0.9), 3 (interior, phi=0.1)}
    # Basin 2: {4 (higher terminal, phi=0.95), 5 (connector, phi=0.85)} connected to boundary nodes 1 and 2?
    # Better: connect 1--2 (equal-mean basins touching) and 0--4 (low saddle 0.1) & 3--5 (low saddle 0.1)
    # and connect 0--2? No: connect 1--2 (touching boundary, phi=0.9), 0--1 (internal), 2--3 (internal),
    # plus a separate peak 4 (phi=0.85) attached to 0 and 3 via 5 (phi=0.05)!
    # If Basin 0 loses node 1 from `interior`, its tip drops from 0.9 to 0.1, so at saddle 0.1 it gets
    # barrier == 0.0 and is DROPPED, whereas Basin 1 keeps tip 0.9 and barrier 0.85 (asymmetric!).
    edges = [
        (0, 1, 1.0), (1, 2, 0.05), (2, 3, 1.0),
        (0, 5, 0.05), (3, 5, 0.05), (5, 4, 1.0),
    ]
    n = 6
    rows, cols, data = [], [], []
    for u, v, wv in edges:
        rows.extend([u, v])
        cols.extend([v, u])
        data.extend([wv, wv])
    w = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    h, deg = normalized(w)
    p = sparse.diags(1.0 / deg) @ w
    graph = Transfer(w, p.tocsr(), h, deg, 1)

    # Mock basins() to return the exact 3 basins cleanly so the test isolates fate.py:387 directly
    labels = np.array([0, 0, 1, 1, 2, 2], dtype=int)
    leaders = np.array([1, 2, 4], dtype=int)
    monkeypatch.setattr(fate_mod, "basins", lambda modes, scalar: (labels, leaders))

    modes = Harmonics(
        values=np.array([1.0, 0.9]),
        vectors=np.ones((n, 2)),
        degree=deg,
        time=2.0,
        lower=2.0,
        upper=2.0,
        modes=2,
        edge_gap=0.1,
        relative_error=np.zeros(2),
    )

    # Nudge basin 1 vs basin 0 by +0.5 * EPS (well inside tol_m = EPS * 3 * 1.0):
    # Basin 0 and Basin 1 have equal mean (~0.50 > Basin 2's ~0.45), so both must survive symmetrically.
    phi_pos = np.array([0.1, 0.9, 0.9 + 0.5 * EPS, 0.1, 0.85, 0.05], dtype=np.float64)
    phi_neg = np.array([0.1, 0.9 + 0.5 * EPS, 0.9, 0.1, 0.85, 0.05], dtype=np.float64)

    res_pos = fates(graph, modes, phi_pos, oriented=True)
    res_neg = fates(graph, modes, phi_neg, oriented=True)
    assert res_pos.probabilities.shape[1] == 2
    assert res_neg.probabilities.shape[1] == 2
    np.testing.assert_allclose(res_pos.probabilities, res_neg.probabilities, rtol=0.0, atol=1e-12)

    # Control: when Basin 1's mean genuinely exceeds Basin 0's by >> tol_m, Basin 0's boundary
    # node 1 is stripped from `interior`, collapsing Basin 0 into Basin 1 (1 terminal fate).
    phi_asym = np.array([0.1, 0.9, 0.95, 0.3, 0.85, 0.05], dtype=np.float64)
    res_asym = fates(graph, modes, phi_asym, oriented=True)
    assert res_asym.probabilities.shape[1] == 1


def test_scatter_wraps_ieee754_unit_share_modulo_grid():
    """_scatter must wrap share == 1.0 (e.g., (-1e-17) % 1.0 in IEEE-754) modulo GRID into bin 0."""
    unit_wrap = (-1e-17) % 1.0
    assert unit_wrap == 1.0
    assert int(unit_wrap * GRID) == GRID

    share_edge = np.array([0.0, unit_wrap, 0.5, 0.75], dtype=np.float64)
    share_zero = np.array([0.0, 0.0, 0.5, 0.75], dtype=np.float64)
    sq = np.array([0.01, 0.02, 0.90, 0.95], dtype=np.float64)

    v_edge = _scatter(share_edge, sq, 2.0, 2)
    v_zero = _scatter(share_zero, sq, 2.0, 2)
    assert v_edge == v_zero
