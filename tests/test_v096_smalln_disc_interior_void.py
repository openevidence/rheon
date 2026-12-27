import numpy as np
import pytest
from rheon import Rheon


def test_smalln_uniform_2d_discs_and_squares_no_false_cycles():
    """Small-N uniform 2-D discs (published N=120 fixture + N=150,200) and squares abstain with 0 cycles."""
    for sd in range(20):
        rr = np.random.default_rng(12000 + sd)
        _ = rr.standard_normal((120, 50)).astype(np.float32)
        rad = np.sqrt(rr.uniform(0.0, 1.0, 120))
        th = rr.uniform(0.0, 2.0 * np.pi, 120)
        Xd = np.column_stack([rad * np.cos(th), rad * np.sin(th)]).astype(np.float32)
        m_u = Rheon(device="cpu", random_state=0).fit(Xd)
        m_r = Rheon(device="cpu", random_state=0).fit(Xd, root=0)
        assert m_u.abstained_ and m_u.n_cycles_ == 0, f"pub120 unrooted FP on sd={sd}"
        assert m_r.abstained_ and m_r.n_cycles_ == 0, f"pub120 rooted FP on sd={sd}"

    for N in (150, 200):
        for sd in range(10):
            rr = np.random.default_rng(500000 + N * 1000 + sd)
            rad = np.sqrt(rr.uniform(0.0, 1.0, N))
            th = rr.uniform(0.0, 2.0 * np.pi, N)
            Xd = np.column_stack([rad * np.cos(th), rad * np.sin(th)]).astype(np.float32)
            m = Rheon(device="cpu", random_state=0).fit(Xd)
            assert m.abstained_ and m.n_cycles_ == 0, f"disc N={N} sd={sd} FP"

    for sd in range(10):
        rr = np.random.default_rng(620000 + 150 * 100 + sd)
        Xsq = rr.uniform(-1.0, 1.0, (150, 2)).astype(np.float32)
        m = Rheon(device="cpu", random_state=0).fit(Xsq)
        assert m.abstained_ and m.n_cycles_ == 0, f"square N=150 sd={sd} FP"


@pytest.mark.parametrize("dim", [5, 20])
def test_smalln_noisy_rings_and_4sym_invariance_preserved(dim: int):
    """Small-N noisy rings (5-D and 20-D) remain 1-cycle and strictly 4-symmetry invariant."""
    rr = np.random.default_rng(770000 + 100000 + dim * 1000 + 2000 + 150)
    t = rr.uniform(0.0, 2.0 * np.pi, 150)
    Q, _ = np.linalg.qr(rr.standard_normal((dim, 2)))
    X = (np.column_stack([np.cos(t), np.sin(t)]) @ Q.T + rr.normal(0.0, 0.20, (150, dim))).astype(np.float64)
    m0 = Rheon(device="cpu", random_state=0).fit(X)
    assert m0.n_cycles_ == 1 and not m0.abstained_

    rng = np.random.default_rng(99 + dim)
    p = rng.permutation(len(X))
    ip = np.argsort(p)
    R_orth, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    R_orth[:, 0] *= -1.0
    X_tr = (X[p] @ R_orth) * 2.9 + rng.normal(0.0, 3.0, (1, dim))
    m1 = Rheon(device="cpu", random_state=0).fit(X_tr)
    assert m1.n_cycles_ == 1 and not m1.abstained_
    d_ang = np.abs(np.angle(np.exp(1j * (m0.cyclic_phase_ - m1.cyclic_phase_[ip]))))
    assert float(np.nanmax(d_ang)) <= 1e-12
