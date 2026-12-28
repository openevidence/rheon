"""Optional directional evidence and a local continuity equation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import expit, xlogy
from scipy.stats import kendalltau
from scipy.stats import t as student_t

from .device import action
from .field import Velocity
from .geometry import EPS, Projection, blocks, dense
from .graph import Neighborhood, Transfer


@dataclass(frozen=True)
class Evidence:
    sign: float
    pvalue: float

    def weight(self, opportunities):
        """Fraction of one false discovery budget left after multiplicity."""
        return max(0.0, 1.0 - opportunities * self.pvalue)


NEUTRAL = Evidence(0.0, 1.0)


def _untied_pairs(x):
    n = len(x)
    _, counts = np.unique(x, return_counts=True)
    return (n * n - counts @ counts) // 2


def ordinal_evidence(u, label):
    """Two-sided permutation bound for Kendall's tau-a, including ties.

    Pair disjoint observations uniformly. The mean concordance over all
    such matchings is tau-a. Given unordered labels in each pair, their
    orderings are independent fair coins under the permutation null;
    ties have contribution zero. Jensen bounds the mgf of m*tau-a by
    cosh(t)^m for m=floor(n/2). Optimizing the Chernoff parameter gives
    m times a Bernoulli KL divergence. No permutation draws are needed.
    """
    valid = np.isfinite(label)
    u, y = u[valid], label[valid]
    n = len(y)
    if n < 2 or np.ptp(u) == 0 or np.ptp(y) == 0:
        return NEUTRAL
    tau_b = kendalltau(u, y).statistic
    count = np.sqrt(float(_untied_pairs(u)) * _untied_pairs(y))
    tau_a = min(1.0, abs(tau_b) * count / (n * (n - 1) / 2))
    divergence = (xlogy(1 + tau_a, 1 + tau_a)
                  + xlogy(1 - tau_a, 1 - tau_a)) / 2
    return Evidence(float(np.sign(tau_b)), min(1.0, 2 * np.exp(-(n // 2) * divergence)))


def tangent(graph: Transfer, u, scores, *, device: str = "cpu"):
    """Local sum of clock displacement times coordinate displacement."""
    from ._transit import Final

    p = action(graph.walk if device == 'cuda' and isinstance(graph, Final) else graph.p, device)
    drift = p @ u - u
    out = np.empty_like(scores)
    for sl in blocks(scores.shape[1], len(u)):
        x = scores[:, sl]
        out[:, sl] = (p @ (u[:, None] * x) - u[:, None] * (p @ x)
                      - drift[:, None] * x)
    return out, drift


def _haar_bound(singular, alignment, dimension):
    """Two-sided trace bound under one right-Haar rotation, given the SVD."""
    total = singular.sum()
    if not total or not alignment or dimension < 2:
        return 1.0
    s = singular / total
    z = abs(alignment) / total
    if z >= 1.0:
        return 0.0
    a = 0.5 * (dimension - 1 - np.arange(len(s)))
    continuous = a > 0
    u, v = s[continuous], a[continuous]
    atom = s[~continuous]
    gap = max(0.0, 1.0 - z)

    def slope(t):
        x = t * u
        b = np.hypot(v, x)
        tail = v * (1 + v / (b + x)) / (v + b)
        return gap - u @ tail - atom @ (2 * expit(-2 * t * atom))

    left = 0.0
    right = z / np.sum(s * s / (2 * a + 1))
    while slope(right) < 0:
        right *= 2
    while right - left > np.sqrt(EPS) * right:
        middle = (left + right) / 2
        if slope(middle) < 0:
            left = middle
        else:
            right = middle
    x = right * u
    b = np.hypot(v, x)
    cost = v * (2 * x / (v + b + x) + np.log1p((x / (v + b)) * (x / (2 * v))))
    discrete = np.logaddexp(0.0, -2 * right * atom) - np.log(2.0)
    logp = np.log(2.0) + gap * right - cost.sum() + discrete.sum()
    return float(np.exp(min(0.0, logp)))


def _weighted_unit_cosines(velocity, field, projection: Projection, weights: np.ndarray | None = None):
    """Per-site unit-direction cosines and effective active mask/weights."""
    n, d = velocity.shape
    r = field.shape[1]
    if n < 3 or r == 0:
        return None
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    pos = w > 0.0
    if int(np.count_nonzero(pos)) < 3:
        return None
    idx = np.flatnonzero(pos)
    ord_idx = projection.order[idx]
    f_sub = field[idx]
    m_sub = len(ord_idx)
    v_proj = np.zeros((m_sub, r), dtype=np.float64)
    for sl in blocks(d, m_sub):
        v_proj += dense(velocity[:, sl])[ord_idx] @ projection.axes[sl]
    f_nrm = np.linalg.norm(f_sub, axis=1)
    v_nrm = np.linalg.norm(v_proj, axis=1)
    f_scale = float(np.max(f_nrm)) if m_sub else 0.0
    v_scale = float(np.max(v_nrm)) if m_sub else 0.0
    if f_scale <= 0.0 or v_scale <= 0.0:
        return None
    live = (f_nrm > np.sqrt(EPS) * f_scale) & (v_nrm > np.sqrt(EPS) * v_scale)
    if int(np.count_nonzero(live)) < 3:
        return None
    keep = idx[live]
    c = np.einsum("ij,ij->i", f_sub[live], v_proj[live]) / (f_nrm[live] * v_nrm[live])
    w_keep = w[keep]
    return keep, c, w_keep


def _spatial_block_pvalue(
    graph: Transfer,
    velocity,
    field,
    projection: Projection,
    *,
    weights: np.ndarray | None = None,
    alignment_sign: float = 0.0,
) -> float:
    """O(d)-equivariant weighted unit-direction alignment test accounting for local smoothing.

    Evaluates per-cell unit-direction cosines ``c_i = <field_i, (V @ Q)_i> / (||field_i|| ||(V @ Q)_i||)``
    with continuous nonnegative site weights ``w_i`` (dimensionless and invariant to heterogeneous cell
    density or speed). Under spatially smoothed zero-mean noise up to the Markov walk neighborhood, the
    variance of the weighted mean ``mu = sum(q_i c_i)`` (with ``q_i = w_i / sum(w)``) is bounded by
    ``max(sum(q_i^2 e_i^2), b_eff * sum(q_i^2 (P_w @ e)_i^2))`` with exact Kish effective sample size
    ``m_w = 1 / sum(q_i^2)`` and continuous variance-inflation degrees of freedom.
    """
    n = velocity.shape[0]
    pack = _weighted_unit_cosines(velocity, field, projection, weights=weights)
    if pack is None:
        return 1.0
    keep, c, w_keep = pack
    w_sum = float(np.sum(w_keep))
    if w_sum <= 0.0:
        return 1.0
    q = w_keep / w_sum
    q2 = q * q
    q2_sum = float(np.sum(q2))
    m_w = 1.0 / max(q2_sum, EPS)
    if m_w < 3.0:
        return 1.0
    mu = float(np.dot(q, c))
    if mu == 0.0 or (alignment_sign != 0.0 and mu * alignment_sign < 0.0):
        return 1.0
    e = c - mu
    p_csr = graph.p.tocsr()
    if len(keep) < n or weights is not None:
        p_sub = p_csr[keep][:, keep].tocsr()
        if weights is not None:
            p_sub = (p_sub @ sparse.diags(w_keep)).tocsr()
        rs = np.asarray(p_sub.sum(axis=1)).ravel()
        inv_rs = np.where(rs > 0.0, 1.0 / np.where(rs > 0.0, rs, 1.0), 0.0)
        p_sub = (sparse.diags(inv_rs) @ p_sub).tocsr()
        if np.any(rs == 0.0):
            p_sub = (p_sub + sparse.diags(np.where(rs == 0.0, 1.0, 0.0))).tocsr()
    else:
        p_sub = p_csr
    row_sq = np.asarray(p_sub.multiply(p_sub).sum(axis=1)).ravel()
    b_eff = 1.0 / max(float(np.dot(q, row_sq)), 1.0 / max(m_w, 1.0))
    pe = p_sub @ e
    var_iid = float(np.dot(q2, e * e))
    var_sp = b_eff * float(np.dot(q2, pe * pe))
    var_mu = max(var_iid, var_sp)
    if var_mu <= 0.0:
        return 0.0
    z = abs(mu) / np.sqrt(var_mu)
    m_eff = m_w * (var_iid / var_mu)
    df = max(1.0, m_eff - 1.0)
    return float(min(1.0, 2.0 * student_t.sf(z, df=df)))


def velocity_evidence(
    velocity,
    field,
    projection: Projection,
    *,
    graph: Transfer | None = None,
    weights: np.ndarray | None = None,
):
    """Test the joint signed Frobenius alignment of tangent and velocity.

    Combines the exact right-Haar orthogonal trace bound with (when ``graph`` is given)
    the O(d)-equivariant weighted unit-direction graph-block spatial variance test. When
    ``weights`` is supplied, weights site contributions smoothly with zero binary cutoffs.
    """
    n, d = velocity.shape
    if d < 2 or not field.shape[1]:
        return NEUTRAL
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        pos = w > 0.0
        if int(np.count_nonzero(pos)) < 3:
            return NEUTRAL
        idx = np.flatnonzero(pos)
        w_pos = w[idx]
        w_sum = float(np.sum(w_pos))
        w_sq = float(np.dot(w_pos, w_pos))
        if w_sum <= 0.0 or (w_sum * w_sum) / max(w_sq, EPS) < 3.0:
            return NEUTRAL
        f_use = field[idx] * w_pos[:, None]
        ord_use = projection.order[idx]
        s_use = projection.scores[idx] * w_pos[:, None]
    else:
        f_use = field
        ord_use = projection.order
        s_use = projection.scores
    # Row-normalize tangent and velocity to unit vectors identically to _spatial_block_pvalue
    # so high-norm outlier velocity cells cannot flip alignment sign (exact orthogonal invariance).
    if weights is not None:
        w_row = w_pos
        f_raw = np.asarray(field[idx], dtype=np.float64)
        # Check non-zero weighted tangent field
        if float(np.linalg.norm(f_use)) <= np.sqrt(EPS) * max(1.0, float(np.linalg.norm(s_use))):
            return NEUTRAL
    else:
        w_row = None
        f_raw = f_use
        if float(np.linalg.norm(f_use)) <= np.sqrt(EPS) * max(1.0, float(np.linalg.norm(s_use))):
            return NEUTRAL
    f_norms = np.sqrt(np.einsum("ij,ij->i", f_raw, f_raw))
    v_sq = np.zeros(len(ord_use), dtype=np.float64)
    for sl in blocks(d, len(ord_use)):
        v_blk = dense(velocity[:, sl])[ord_use]
        v_sq += np.einsum("ij,ij->i", v_blk, v_blk)
    v_norms = np.sqrt(v_sq)
    f_max = float(np.max(f_norms)) if len(f_norms) else 0.0
    v_max = float(np.max(v_norms)) if len(v_norms) else 0.0
    if f_max <= 0.0 or v_max <= 0.0:
        return NEUTRAL
    keep = (f_norms > np.sqrt(EPS) * max(1.0, f_max)) & (v_norms > np.sqrt(EPS) * max(1.0, v_max))
    if w_row is not None:
        keep &= w_row > 0.0
    if not np.any(keep):
        return NEUTRAL
    f_unit = f_raw[keep] / f_norms[keep, None]
    if w_row is not None:
        f_unit = f_unit * w_row[keep, None]
    ord_keep = ord_use[keep]
    inv_v = 1.0 / v_norms[keep]
    cross = np.empty((f_unit.shape[1], d))
    for sl in blocks(d, len(ord_keep)):
        v_blk = dense(velocity[:, sl])[ord_keep]
        v_blk *= inv_v[:, None]
        cross[:, sl] = f_unit.T @ v_blk
    alignment = float(np.einsum("ij,ji->", cross, projection.axes))
    triangular = np.linalg.qr(projection.axes, mode="r")
    singular = np.linalg.svd(triangular @ cross, compute_uv=False)
    total = float(singular.sum())
    if total <= np.sqrt(EPS) * max(1.0, float(np.linalg.norm(f_unit)) * max(1.0, float(np.linalg.norm(cross)))):
        return NEUTRAL
    bound = _haar_bound(singular, alignment, d)
    sgn = float(np.sign(alignment))
    if graph is not None and bound < 1.0:
        p_spatial = _spatial_block_pvalue(
            graph, velocity, field, projection, weights=weights, alignment_sign=sgn
        )
        bound = max(bound, p_spatial)
    return Evidence(sgn, bound)


def circular_velocity_evidence(
    velocity,
    c_field,
    cyclic_phase: np.ndarray,
    projection: Projection,
    *,
    graph: Transfer,
    loop_weight: np.ndarray | None = None,
):
    """Phase-origin-invariant Stokes circulation test requiring agreement across antipodal stretches.

    Tests full loop alignment weighted by ``loop_weight`` and verifies that the smooth antipodal
    hemisphere opposite the majority-aligned flow dipole circulates in the same direction. This
    rejects unequal-route non-circulating flows while preserving uneven-density true circulation.
    """
    n = len(cyclic_phase)
    fin = np.isfinite(cyclic_phase)
    w = np.where(fin, 1.0, 0.0) if loop_weight is None else np.where(fin, np.asarray(loop_weight, dtype=np.float64), 0.0)
    t_full = velocity_evidence(velocity, c_field, projection, graph=graph, weights=w)
    if t_full.sign == 0.0 or t_full.pvalue >= 1.0:
        return NEUTRAL
    pack = _weighted_unit_cosines(velocity, c_field, projection, weights=w)
    if pack is None:
        return NEUTRAL
    keep, c, w_keep = pack
    sc = t_full.sign * c
    th_k = cyclic_phase[keep]
    sin_m = float(np.dot(w_keep * sc, np.sin(th_k)))
    cos_m = float(np.dot(w_keep * sc, np.cos(th_k)))
    w_sum = float(np.sum(w_keep))
    if np.hypot(sin_m, cos_m) <= np.sqrt(EPS) * max(w_sum, 1.0):
        # Perfectly balanced dipole (e.g. uniform/regular loop): accept only when every site
        # circulates in the same direction, keeping the test invariant to phase origin and relabeling.
        if float(np.min(sc)) > 0.0:
            return t_full
        return NEUTRAL
    else:
        theta_0 = float(np.arctan2(sin_m, cos_m))
    w_anti = np.zeros(n, dtype=np.float64)
    w_anti[fin] = w[fin] * np.maximum(0.0, -np.cos(cyclic_phase[fin] - theta_0))
    t_anti = velocity_evidence(velocity, c_field, projection, graph=graph, weights=w_anti)
    if t_anti.sign != t_full.sign:
        return NEUTRAL
    return Evidence(t_full.sign, max(t_full.pvalue, t_anti.pvalue))


def orientation(
    graph,
    clock,
    projection,
    labels,
    potency,
    velocity,
    *,
    cyclic_phase=None,
    loop_weight=None,
    return_circ: bool = False,
):
    """Combine signed evidence with one unified rule for all topologies.

    Always evaluates the linear clock gradient on all cells first so loop cells contribute
    to pseudotime orientation whenever the loop does not genuinely circulate. When a loop is
    present and ``velocity`` is supplied, evaluates antipodal-checked circular evidence and
    compares it directly against the gradient on the loop; only when circulation genuinely
    holds on the whole loop and on the opposite hemisphere and beats the loop gradient is the linear clock re-tested with
    smooth off-loop weight ``1 - loop_weight``.
    """
    tests = {}
    if labels is not None:
        tests["time"] = ordinal_evidence(clock, labels)
    if potency is not None:
        tests["potency"] = ordinal_evidence(clock, -potency)
    circ_wins = False
    if velocity is not None:
        has_cyc = cyclic_phase is not None and np.any(np.isfinite(cyclic_phase))
        grad_field, _ = tangent(graph, clock, projection.scores)
        t_grad_all = velocity_evidence(velocity, grad_field, projection, graph=graph)
        tests["velocity"] = t_grad_all
        if has_cyc:
            lw = (
                np.where(np.isfinite(cyclic_phase), 1.0, 0.0)
                if loop_weight is None
                else np.asarray(loop_weight, dtype=np.float64)
            )
            c_field, _ = circular_tangent(graph, cyclic_phase, projection.scores)
            t_circ = circular_velocity_evidence(
                velocity, c_field, cyclic_phase, projection, graph=graph, loop_weight=lw
            )
            t_grad_loop = velocity_evidence(velocity, grad_field, projection, graph=graph, weights=lw)
            tests["velocity_circular"] = t_circ
            opportunities = len(clock) * len(tests)
            if t_circ.weight(opportunities) > 0.0 and t_circ.pvalue < t_grad_loop.pvalue:
                circ_wins = True
                off_w = np.clip(1.0 - lw, 0.0, 1.0)
                tests["velocity"] = velocity_evidence(
                    velocity, grad_field, projection, graph=graph, weights=off_w
                )
    opportunities = len(clock) * len(tests)
    weight = {name: test.weight(opportunities) for name, test in tests.items()}
    signed = sum(
        weight[key] * test.sign
        for key, test in tests.items()
        if key in ("time", "potency", "velocity")
    )
    if return_circ:
        return float(np.sign(signed)), tests, weight, circ_wins
    return float(np.sign(signed)), tests, weight


def flow(
    graph: Transfer,
    u,
    beta,
    projection: Projection,
    *,
    local: Neighborhood | None = None,
    factored: bool = False,
    device: str = "cpu",
):
    """Displacement per jump and source required to sustain the current, or per as many jumps as `beta` is multiplied by.

    J_ij = pi_i P_ij beta (u_j-u_i) is antisymmetric. The source per unit
    stationary mass is its divergence. Each endpoint receives half the
    displacement on the corresponding undirected edge. These are geometric
    drift and source fields, not measured RNA velocity or proliferation.
    At a single cell they are mostly noise; `local` averages them over tracts.
    """
    from ._motion import Tracts
    from ._transit import Final

    if factored and device == 'cuda' and isinstance(graph, Final) and isinstance(local, Tracts):
        result = graph.displacement(u, projection.scores, projection.order, local)
        if result is not None:
            transport, drift = result
            transport *= beta * float(projection.scale) / 2
            return Velocity(transport, projection.axes), projection.inverse_rows(beta * drift)
    transport, drift = tangent(graph, u, projection.scores, device=device)
    if local is not None:
        transport, drift = local.average(transport), local.average(drift)
    transport *= beta * float(projection.scale) / 2
    growth = projection.inverse_rows(beta * drift)
    if factored:
        return Velocity(projection.inverse_rows(transport), projection.axes), growth
    velocity = np.empty((len(u), len(projection.center)))
    for sl in blocks(len(u), velocity.shape[1]):
        velocity[projection.order[sl]] = transport[sl] @ projection.axes.T
    return velocity, growth


def circular_step_stats(graph: Transfer, theta):
    """Per-cell local angular variance ``e2_i = sum_j P_ij dth_ij^2`` and loop RMS step."""
    p = graph.p.tocsr()
    n = p.shape[0]
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(p.indptr))
    cols = p.indices
    fin = np.isfinite(theta)
    valid = fin[rows] & fin[cols]
    dth = np.zeros_like(p.data, dtype=np.float64)
    if np.any(valid):
        diff = theta[cols[valid]] - theta[rows[valid]]
        dth[valid] = np.arctan2(np.sin(diff), np.cos(diff))
    e2 = np.bincount(rows, weights=p.data * dth * dth, minlength=n)
    e2_bar = float(np.mean(e2[fin])) if np.any(fin) else 0.0
    rms_dth = float(np.sqrt(e2_bar)) if e2_bar > 0.0 else 0.0
    w_loop = np.minimum(1.0, e2 / e2_bar) if e2_bar > 0.0 else np.zeros(n, dtype=np.float64)
    w_loop[~fin] = 0.0
    return dth, e2, rms_dth, w_loop


def circular_tangent(graph: Transfer, theta, scores):
    """Local sum of wrapped circular phase displacement times coordinate displacement.

    Uses the exact branch-cut-free antisymmetric angle step
    ``atan2(sin(theta_j - theta_i), cos(theta_j - theta_i))`` on every edge of ``graph.p``.
    Strictly invariant to constant phase shifts and flips sign identically under phase reversal.
    """
    p = graph.p.tocsr()
    n = p.shape[0]
    dth, _, _, _ = circular_step_stats(graph, theta)
    q_mat = sparse.csr_matrix((p.data * dth, p.indices, p.indptr), shape=p.shape)
    drift = np.asarray(q_mat.sum(axis=1)).ravel()
    out = np.empty_like(scores, dtype=np.float64)
    for sl in blocks(scores.shape[1], n):
        x = scores[:, sl]
        out[:, sl] = q_mat @ x - drift[:, None] * x
    return out, drift


def circular_flow(
    graph: Transfer,
    theta,
    beta,
    projection: Projection,
    *,
    clock=None,
    loop_weight=None,
    local: Neighborhood | None = None,
    factored: bool = False,
    device: str = "cpu",
):
    """Continuous Hodge displacement per jump on a component containing a certified loop.

    Scales the circulating displacement by the loop's own RMS angular step ``rms_dth``
    (computed over the loop cells so exact regular loops never vanish). When ``clock`` is
    provided, forms the continuous local convex blend
    ``w_loop * v_circ + (1 - w_loop) * v_grad`` using the loop-tube membership weight
    ``w_loop`` from ``detect_cycles``: cells inside the certified loop tube take
    ``w_loop = 1`` identically (preserving exact O(d) reflection equivariance on closed
    loops) while protruding non-cyclic exit branches decay smoothly to ``w_loop -> 0``,
    preserving both ring circulation and exit-branch flow simultaneously.
    """
    _, e2, rms_dth, w_step = circular_step_stats(graph, theta)
    w_loop = w_step if loop_weight is None else np.asarray(loop_weight, dtype=np.float64)
    w_sum = float(np.sum(w_loop))
    if w_sum > 0.0:
        rms_dth = float(np.sqrt(max(float(np.dot(w_loop, e2)) / w_sum, 0.0)))
    c_tan, c_drift = circular_tangent(graph, theta, projection.scores)
    if local is not None:
        c_tan, c_drift = local.average(c_tan), local.average(c_drift)
    if rms_dth > 0.0:
        c_scale = float(projection.scale) / rms_dth
        v_circ = c_tan * c_scale
        g_circ = c_drift / rms_dth
    else:
        v_circ = np.zeros_like(c_tan)
        g_circ = np.zeros_like(c_drift)

    if clock is not None and np.any(w_loop < 1.0):
        g_tan, g_drift = tangent(graph, clock, projection.scores, device=device)
        if local is not None:
            g_tan, g_drift = local.average(g_tan), local.average(g_drift)
        v_grad = g_tan * (beta * float(projection.scale) / 2.0)
        g_grad = beta * g_drift
        transport = w_loop[:, None] * v_circ + (1.0 - w_loop)[:, None] * v_grad
        growth = projection.inverse_rows(w_loop * g_circ + (1.0 - w_loop) * g_grad)
    else:
        transport = v_circ
        growth = projection.inverse_rows(g_circ)

    if factored:
        return Velocity(projection.inverse_rows(transport), projection.axes), growth
    velocity = np.empty((len(theta), len(projection.center)), dtype=np.float64)
    for sl in blocks(len(theta), velocity.shape[1]):
        velocity[projection.order[sl]] = transport[sl] @ projection.axes.T
    return velocity, growth
