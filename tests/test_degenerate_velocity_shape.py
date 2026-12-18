"""Regression tests for degenerate constant inputs (rms_scale == 0) with velocity_prior and transform()."""
from __future__ import annotations

import numpy as np

from rheon import Rheon


def test_constant_inputs_with_velocity_prior_abstain_without_shape_crash():
    """Constant X (including float-imprecise 0.1 and 3.14) with velocity_prior must abstain instead of broadcasting (M,1) vs (M,D)."""
    rng = np.random.default_rng(104)
    V = rng.standard_normal((200, 15))

    for fill_val in (0.0, 0.1, 3.14, 1e7):
        X_const = np.full((200, 15), fill_val, dtype=np.float64)
        m = Rheon(device="cpu", random_state=0).fit(X_const, velocity_prior=V)
        assert m.sub_["gd"]["r_gd"] == 0 and m.sub_["gd"]["rms_scale"] == 0.0
        assert m.abstained_ is True
        assert m.n_terminals_ == 0
        assert m.n_cycles_ == 0
        assert np.all(m.is_static_)
        assert m.velocity_.shape == (200, 15)
        assert np.allclose(m.velocity_, 0.0)

        tr = m.transform(X_const[:12])
        assert np.all(tr["is_static"])
        assert tr["velocity"].shape == (12, 15)
        assert np.allclose(tr["velocity"], 0.0)


def test_isotropic_bulk_r_mp_zero_retains_velocity_prior_and_transform_parity():
    """Symmetric control: isotropic-bulk inputs (r_mp == 0, r_gd == D > 0) still project velocity_prior and preserve transform()."""
    rng = np.random.default_rng(105)
    X_t = rng.standard_t(df=3, size=(400, 8))
    V_t = np.zeros_like(X_t)
    V_t[:, 0] = 1.0
    m = Rheon(device="cpu", random_state=0).fit(X_t, velocity_prior=V_t)
    assert m.sub_["gd"]["r_mp"] == 0 and m.sub_["gd"]["r_gd"] == 8
    assert m.sub_["vel_den"] is not None and m.sub_["vel_den"].shape == (400, 8)
    tr = m.transform(X_t[:25])
    assert float(np.nanmax(np.abs(tr["pseudotime"] - m.pseudotime_[:25]))) < 1e-12
