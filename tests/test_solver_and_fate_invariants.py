"""Regression tests for large-N fates, balanced count/binary nulls, ChebyshevRest bounds, and solver guards."""
from __future__ import annotations

import types
import numpy as np
import pytest
from scipy import sparse

from rheon import Rheon
from rheon.counts_null import _BinaryResidualOp, _is_poisson_compositional_null
from rheon.device import DeviceCSR
from rheon.geometry import project
from rheon.spectral import _sparse_eigsh, spectrum as spectral_spectrum
from rheon.walk import ChebyshevRest, Modes, View, _ChebyshevTraceBasis
from rheon._positive import log_resolvent_polish


def _make_fork(n: int, seed: int = 0) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, 1.0, n)
    arm = rng.integers(0, 2, n)
    z = np.zeros((n, 2), dtype=np.float64)
    z[:, 0] = np.where(t < 0.3, t, 0.3 + (t - 0.3) * np.cos(0.7))
    z[:, 1] = np.where(t < 0.3, 0.0, np.where(arm == 0, 1.0, -1.0) * (t - 0.3) * np.sin(0.7))
    q, _ = np.linalg.qr(rng.standard_normal((12, 2)))
    X = z @ q.T + rng.normal(0.0, 0.04, (n, 12))
    return X, int(np.argmin(t))


def _make_star(n: int, arms: int = 3, seed: int = 0) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    arm = rng.integers(0, arms, n)
    s = rng.uniform(0.0, 1.0, n)
    ang = arm * (2.0 * np.pi / arms)
    z = np.column_stack([s * np.cos(ang), s * np.sin(ang)])
    q, _ = np.linalg.qr(rng.standard_normal((12, 2)))
    X = z @ q.T + rng.normal(0.0, 0.04, (n, 12))
    return X, int(np.argmin(s))


@pytest.mark.parametrize("n", [3000, 4000, 5000])
def test_large_n_clean_fork_recovers_two_fates_rooted(n):
    X, rc = _make_fork(n, seed=10 + n)
    m = Rheon("cpu", random_state=0).fit(X, root=rc)
    assert not m.abstained_
    assert m.n_fates_ == 2
    assert np.allclose(m.fate_probs_[~m.is_static_].sum(axis=1), 1.0, atol=1e-10)


def test_large_n_clean_fork_4000_unrooted():
    X, _ = _make_fork(4000, seed=4010)
    m = Rheon("cpu", random_state=0).fit(X)
    assert not m.abstained_
    assert m.n_fates_ >= 2
    assert np.allclose(m.fate_probs_[~m.is_static_].sum(axis=1), 1.0, atol=1e-10)


def test_large_n_three_branch_star_10000():
    X, rc = _make_star(10000, arms=3, seed=21)
    m = Rheon("cpu", random_state=0).fit(X, root=rc)
    assert not m.abstained_
    assert m.n_fates_ == 3


def test_symmetric_two_long_one_short_trident_permutation_invariant():
    # Active 20D full-rank mirror-symmetric trident (2 equal-length long arms + 1 short arm near start)
    # exercising ends()'s symmetric far tie-breaking non-vacuously under arbitrary row permutations.
    rng = np.random.default_rng(77)
    n_arm, n_short, n_hub = 200, 70, 30
    s_l = np.linspace(0.05, 4.0, n_arm)
    s_s = np.linspace(0.05, 1.0, n_short)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 20)))

    def _pair_noise(m):
        e = rng.normal(0.0, 0.25, (m, 20))
        e2 = e.copy()
        e2[:, 1] *= -1.0
        return np.vstack([e, e2])

    z_hub = _pair_noise(n_hub)
    z_s = _pair_noise(n_short)
    z_s[:, 0] -= np.concatenate([s_s, s_s])
    z_a = rng.normal(0.0, 0.25, (n_arm, 20))
    z_b = z_a.copy()
    z_b[:, 1] *= -1.0
    z_a[:, 0] += s_l
    z_a[:, 1] += s_l
    z_b[:, 0] += s_l
    z_b[:, 1] -= s_l
    X_sym = np.vstack([z_hub, z_a, z_b, z_s]) @ Q.T
    m0 = Rheon("cpu", random_state=0).fit(X_sym, root=0)
    assert not m0.abstained_
    assert m0.n_fates_ == 2
    perm = rng.permutation(len(X_sym))
    inv_p = np.argsort(perm)
    m1 = Rheon("cpu", random_state=0).fit(X_sym[perm], root=int(inv_p[0]))
    assert not m1.abstained_
    assert m0.n_fates_ == m1.n_fates_ == 2
    assert np.allclose(np.sort(m0.fate_probs_, axis=1), np.sort(m1.fate_probs_[inv_p], axis=1), atol=1e-10)


def test_balanced_count_matrices_do_not_crash_arpack():
    # 1. 1024x1024 balanced 2-module count matrix (L_i == g_j == const -> v0 in ker(R))
    C2 = np.zeros((1024, 1024), dtype=np.float64)
    C2[:512, :512] = 1.0
    C2[512:, 512:] = 1.0
    r2 = _is_poisson_compositional_null(C2[:, :10], C2)
    assert not r2["is_null"]
    assert np.isfinite(r2["poisson_mp_ratio"]) and r2["poisson_mp_ratio"] > 5.0

    # 2. 600x600 balanced 20-stage trajectory (L_i = 60, g_j = 60) + permutation invariance!
    C20 = np.zeros((600, 600), dtype=np.float64)
    for b in range(20):
        C20[30 * b : 30 * (b + 1), 30 * b : 30 * (b + 1)] = 2.0
    r20 = _is_poisson_compositional_null(C20[:, :10], C20)
    rng = np.random.default_rng(123)
    rp, cp = rng.permutation(600), rng.permutation(600)
    C20_p = C20[np.ix_(rp, cp)]
    r20_p = _is_poisson_compositional_null(C20_p[:, :10], C20_p)
    assert not r20["is_null"] and not r20_p["is_null"]
    assert abs(r20["poisson_mp_ratio"] - r20_p["poisson_mp_ratio"]) < 1e-6

    # 3. 600x600 exact binary chessboard (alpha = log(2), beta = 1 -> v0 in ker(R) and rank(P_c) == 0/low)
    B = np.zeros((600, 600), dtype=np.float64)
    B[:300, :300] = 1.0
    B[300:, 300:] = 1.0
    op_b = _BinaryResidualOp(B, np.full(600, np.log(2.0)), np.ones(600))
    sv = op_b.leading_sv()
    assert np.isfinite(sv) and sv > 100.0
    U_b = op_b.mean_basis()
    assert U_b.shape[0] == 600
    rb = _is_poisson_compositional_null(B[:, :10], B)
    assert not rb["is_null"]

    # 4. Zero-residual matrix returns sv == 0 cleanly
    Z = np.ones((600, 600), dtype=np.float64)
    op_z = _BinaryResidualOp(Z, np.full(600, 20.0), np.ones(600))
    assert op_z.leading_sv() >= 0.0 and np.isfinite(op_z.leading_sv())


def test_chebyshev_rest_bounds_never_violate_dense_eigh():
    # Prove 0/25 violations across p in [2, 40] on 1D+noise, 5D cube, and 3D sheet (n = 1100)
    rng = np.random.default_rng(11)
    t1 = rng.uniform(0.0, 1.0, 1100)
    cases = [
        ("1D+noise", np.column_stack([3.0 * t1, np.sin(3.0 * t1), rng.normal(0.0, 0.15, (1100, 10))])),
        ("5D_cube", rng.uniform(0.0, 1.0, (1100, 5))),
        ("3D_sheet", np.column_stack([rng.uniform(0.0, 1.0, (1100, 3)), rng.normal(0.0, 0.05, (1100, 7))])),
    ]
    ps = np.geomspace(2.0, 40.0, 25)
    for name, X in cases:
        p = project(X)
        v = View.of(p.metric()[:, ::2], "cpu", 0.0)
        e_all = np.linalg.eigvalsh(v.operator.toarray() - np.outer(v.stationary, v.stationary))
        m = Modes(v, *v.spectrum(20))
        # Complete Rest via support._Comparison._complete-equivalent (sampled Rest)
        from rheon.support import _Comparison
        cmp = _Comparison(p, "cpu")
        cmp.views = [v, v]
        cmp._complete([m, m], False)
        bas = _ChebyshevTraceBasis(v, cmp.probes)
        cr = ChebyshevRest(bas, m, 120)
        lo, est, hi = cr.bounds(ps)
        e_rem = np.sort(e_all)[::-1][len(m.values):]
        e_rem = e_rem[e_rem > 0.0]
        true_tr = np.sum(e_rem[:, None] ** ps[None, :], axis=0)
        viol = int(np.sum((true_tr < lo[:, 0] - 1e-10) | (true_tr > hi[:, 0] + 1e-10)))
        assert viol == 0, f"{name}: {viol}/25 bounds violated dense eigh"
        assert np.all(lo <= est + 1e-12) and np.all(est <= hi + 1e-12)


def test_spectral_sparse_eigsh_unwraps_device_csr_cleanly(monkeypatch):
    # Build a DeviceCSR stub over a 600x600 symmetric sparse matrix and force the _sparse_eigsh fallback path.
    import rheon.spectral as spec_mod

    n = 600
    diags = [np.full(n, 0.5), np.full(n - 1, 0.25), np.full(n - 1, 0.25)]
    h_csr = sparse.diags(diags, [0, -1, 1], format="csr", dtype=np.float64)

    class _StubDeviceCSR(DeviceCSR):
        def __init__(self, mat):
            self.shape = mat.shape
            self.data = mat.data
            self.indices = mat.indices
            self.indptr = mat.indptr
            self.dtype = mat.dtype
            self._mat = mat

        def host(self):
            return self._mat

        def __matmul__(self, v):
            return self._mat @ v

    stub = _StubDeviceCSR(h_csr)
    monkeypatch.setattr(spec_mod._Krylov, "leading", lambda self, count: None)
    req = spectral_spectrum(stub, None, device="cpu", connected=True)
    e2, x2 = req(4)
    assert len(e2) >= 4 and np.all(np.isfinite(e2))


def test_log_resolvent_polish_guards_large_borrowed_nonfp64():
    class FakeCP:
        float64 = np.float64
        class cuda:
            class memory:
                class OutOfMemoryError(RuntimeError):
                    pass

    for kwargs in (
        {"large": True, "borrowed": False, "dtype": np.float64},
        {"large": False, "borrowed": True, "dtype": np.float64},
        {"large": False, "borrowed": False, "dtype": np.float32},
    ):
        p_stub = types.SimpleNamespace(
            cp=FakeCP,
            shape=(10, 10),
            large=kwargs["large"],
            borrowed=kwargs["borrowed"],
            data=types.SimpleNamespace(dtype=kwargs["dtype"]),
        )
        assert log_resolvent_polish(p_stub, np.array([0]), 0.1) is None


def test_graph_stable_topk_breaks_ties_by_original_col_ids():
    torch = pytest.importorskip("torch")
    from rheon.graph import _stable_topk_indices

    # Row with 4 tied candidates at distance 1.0 whose sorted-axis order reverses original IDs!
    costs = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]], dtype=torch.float64)
    col_ids = torch.tensor([99, 50, 10, 40, 20], dtype=torch.int64)
    top = _stable_topk_indices(costs, 3, col_ids=col_ids)
    chosen_orig = sorted(col_ids[top[0]].tolist())
    # Must pick col 0 (dist 0.0 -> orig 99) plus the TWO SMALLEST original IDs among ties (10 and 20)!
    assert chosen_orig == [10, 20, 99]


def test_finite_sample_haar_stiefel_ambiguity():
    # 1. Zero-dof sphericity (d == n - 1): n centered points in R^{n-1} always lie on a sphere,
    #    so _ambiguity must return ~1.0 (curing false calls on 45-cell 44-PC binary depth ramps).
    # 2. Finite-sample d < n - 1 (n=25, d=20): exact Haar-Stiefel trace floor eliminates the
    #    upward Gaussian ambiguity bias present under the asymptotic Gaussian denominator.
    from rheon import Rheon
    from rheon.geometry import project
    from rheon.support import _ambiguity

    rng = np.random.default_rng(19)
    p_eq = project(rng.standard_normal((25, 30)))
    assert p_eq.scores.shape == (25, 24)
    assert _ambiguity(p_eq.scores, p_eq.values, p_eq.noise) > 0.95

    for sd in range(5):
        r45 = np.random.default_rng(700 + sd)
        L45 = np.geomspace(200.0, 4000.0, 45)
        B45 = (r45.poisson(L45[:, None] * r45.dirichlet(np.ones(300))[None, :]) > 0).astype(np.float64)
        Bc = B45 - B45.mean(axis=0, keepdims=True)
        U, S, _ = np.linalg.svd(Bc, full_matrices=False)
        X45 = U[:, :44] * S[:44]
        assert Rheon("cpu", random_state=0).fit(X45).abstained_

    ambs = []
    for sd in range(20):
        rs = np.random.default_rng(900 + sd)
        pg = project(rs.standard_normal((25, 20)))
        ambs.append(_ambiguity(pg.scores, pg.values, float(pg.values.max())))
    assert float(np.mean(ambs)) < 0.15

    Z_s = rng.standard_normal((200, 15))
    Z_s /= np.linalg.norm(Z_s, axis=1, keepdims=True)
    p_s = project(Z_s)
    assert _ambiguity(p_s.scores, p_s.values, p_s.noise) > 0.95


def test_joint_copy_invariance_and_antipodal_component_order():
    # Joint 2x replication of (X, counts) must give identical poisson_mp_ratio
    # via _primitive_rows, and antipodal equal-size components must be order-invariant.
    from scipy import sparse as sp_mod
    from rheon import Rheon
    from rheon.counts_null import _is_poisson_compositional_null
    from rheon.geometry import project
    from rheon.locations import locations

    rng = np.random.default_rng(31)
    n, g = 300, 150
    p_g = rng.dirichlet(np.ones(g))
    L = np.geomspace(200.0, 4000.0, n)
    C = rng.poisson(L[:, None] * p_g[None, :]).astype(np.float64)
    Cn = np.log1p(C / np.maximum(C.sum(axis=1, keepdims=True), 1.0) * 1e4)
    Cn -= Cn.mean(axis=0, keepdims=True)
    _, ev = np.linalg.eigh(Cn.T @ Cn)
    X = Cn @ ev[:, ::-1][:, :15]

    r1 = _is_poisson_compositional_null(X, sp_mod.csr_matrix(C), device="cpu")
    X2 = np.vstack([X, X])
    C2 = sp_mod.csr_matrix(np.vstack([C, C]))
    pop2 = project(X2)
    _, sim2, _ = locations(X2, pop2)
    r2 = _is_poisson_compositional_null(
        pop2.scores, C2, counts_idx=pop2.order, device="cpu", sites=sim2[pop2.order],
    )
    assert r1["is_null"] is True and r2["is_null"] is True
    assert abs(r1["poisson_mp_ratio"] - r2["poisson_mp_ratio"]) < 1e-12

    # Equal-size tied-gain averaged() symmetry (gaps.py): reversing two equal-size
    # connected groups (way > 0) with tied initial gain must refine both symmetrically
    # so best estimates match to 1e-12 (fails if gaps.py alone is reverted to v0.13.0!).
    from rheon.gaps import Groups, averaged

    g_ab = Groups(
        label=np.array([0, 1] * 8, dtype=np.int64),
        left=np.array([0], dtype=np.int64),
        right=np.array([1], dtype=np.int64),
        way=np.array([0.0]),
        size=np.array([8, 8, 16], dtype=np.int64),
    )
    vals_ab = {0: (0.0, 0.0, 0.0), 1: (1.8, 1.8, 1.8), 2: (0.0, 0.0, 0.0)}
    vals_ba = {0: (1.8, 1.8, 1.8), 1: (0.0, 0.0, 0.0), 2: (0.0, 0.0, 0.0)}
    _, _, bits_ab = averaged(g_ab, np.array([0.5, 0.5]), lambda v: vals_ab[v], decide=2.2)
    _, _, bits_ba = averaged(g_ab, np.array([0.5, 0.5]), lambda v: vals_ba[v], decide=2.2)
    np.testing.assert_allclose(bits_ab, bits_ba[::-1], atol=1e-12)

    # Rotation-invariant equal-size 2-component ordering (model.py _partition_components):
    # two equal-size components with exact antipodal centroids (identical ||centroid||^2)
    # but distinct radial spread must keep identical component order across 15 orthogonal
    # rotations (fails if model.py:296 alone is reverted to v0.13.0 centroid-norm tie-break!).
    from rheon.geometry import project
    from rheon.model import _partition_components

    n_c = 60
    r_c = np.random.default_rng(31)
    c_tight = r_c.normal(0.0, 0.15, (n_c, 6))
    c_tight -= c_tight.mean(axis=0, keepdims=True)
    c_tight[:, 0] += 15.0
    c_wide = r_c.normal(0.0, 1.2, (n_c, 6))
    c_wide -= c_wide.mean(axis=0, keepdims=True)
    c_wide[:, 0] -= 15.0
    X_comp = np.vstack([c_tight, c_wide])
    first_sets = []
    for sd in range(15):
        rq = np.random.default_rng(500 + sd)
        Q, _ = np.linalg.qr(rq.standard_normal((6, 6)))
        Xr = X_comp @ Q
        comps = _partition_components(Xr, project(Xr), device="cpu")
        assert len(comps) == 2
        first_sets.append(frozenset(int(i) for i in comps[0]))
    assert len(set(first_sets)) == 1
