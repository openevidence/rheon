"""Regression tests for scale-invariant and zero-safe velocity_prior calibration."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from rheon import Rheon
from rheon.transport import calibrate_velocity_prior


def test_zero_and_tiny_noise_velocity_prior_do_not_bypass_gaussian_abstention():
    """All-zero and small-amplitude i.i.d. white-noise velocity priors must yield w=0 and abstain on Gaussian nulls."""
    rng = np.random.default_rng(101)
    X_gauss = rng.standard_normal((1000, 10))

    # 1. Exact zero velocity_prior must yield w = 0 and abstain
    m_zero = Rheon(device="cpu", random_state=0).fit(X_gauss, velocity_prior=np.zeros_like(X_gauss))
    assert m_zero.vel_prior_weight_ == 0.0
    assert m_zero.abstained_ is True
    assert m_zero.n_terminals_ == 0
    assert np.allclose(m_zero.velocity_, 0.0)

    # 2. Small-amplitude i.i.d. white noise must stay scale-invariantly rejected (w == 0, abstained)
    for amp in (1.0, 1e-6, 1e-8):
        V_noise = rng.standard_normal(X_gauss.shape) * amp
        m_noise = Rheon(device="cpu", random_state=0).fit(X_gauss, velocity_prior=V_noise)
        assert m_noise.vel_prior_weight_ == 0.0, f"amp={amp}: got w={m_noise.vel_prior_weight_}"
        assert m_noise.abstained_ is True, f"amp={amp}: failed to abstain on Gaussian null"
        assert m_noise.n_terminals_ == 0

    # 3. Large-scale X (1e6) with O(1) white-noise velocity_prior must also abstain (no rms_scale collapse)
    V_unit_noise = rng.standard_normal(X_gauss.shape)
    m_bigx = Rheon(device="cpu", random_state=0).fit(X_gauss * 1e6, velocity_prior=V_unit_noise)
    assert m_bigx.vel_prior_weight_ == 0.0
    assert m_bigx.abstained_ is True


def test_static_cluster_with_zero_or_noisy_velocity_beside_active_trajectory_abstains():
    """In a two-component dataset, zero or tiny white-noise velocity on the static cluster must not disable abstention."""
    rng = np.random.default_rng(102)
    s = rng.uniform(0.0, 1.0, 800)
    Z_tr = np.column_stack([3.0 * s, 0.5 * np.sin(np.pi * s)])
    Q, _ = np.linalg.qr(rng.standard_normal((30, 2)))
    X_tr = Z_tr @ Q.T + rng.normal(0.0, 0.04, (800, 30))
    V_tr = np.column_stack([np.full(800, 3.0), 0.5 * np.pi * np.cos(np.pi * s)]) @ Q.T
    X_st = rng.standard_normal((400, 30)) * 0.4 + 12.0

    for noise_amp in (0.0, 1e-6, 1e-30):
        V_st = rng.standard_normal((400, 30)) * noise_amp if noise_amp > 0.0 else np.zeros((400, 30))
        m = Rheon(device="cpu", random_state=0).fit(np.vstack([X_tr, X_st]), velocity_prior=np.vstack([V_tr, V_st]))
        assert m.is_static_[800:].mean() > 0.95, f"noise_amp={noise_amp}: static cluster failed to abstain"
        assert m.is_static_[:800].mean() < 0.05
        assert float(spearmanr(s, m.pseudotime_[:800])[0]) > 0.95
        assert m.vel_prior_weight_ > 0.8


def test_coherent_small_scale_and_extreme_exponent_velocity_calibration():
    """Symmetric opposite control: coherent priors stay calibrated across scales, including extreme float exponents."""
    rng = np.random.default_rng(103)
    s = rng.uniform(0.0, 1.0, 800)
    Z = np.column_stack([3.0 * s, 0.6 * np.sin(np.pi * s)]) + rng.normal(0.0, 0.04, (800, 2))
    Q, _ = np.linalg.qr(rng.standard_normal((15, 2)))
    X = Z @ Q.T + rng.normal(0.0, 0.03, (800, 15))
    V_true = np.column_stack([np.full(800, 3.0), 0.6 * np.pi * np.cos(np.pi * s)]) @ Q.T

    # Without time_labels: scale-invariant calibration weight on coherent small-amplitude velocity
    m_std = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=V_true)
    m_small = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=V_true * 1e-8)
    assert m_std.vel_prior_weight_ > 0.9
    assert abs(m_std.vel_prior_weight_ - m_small.vel_prior_weight_) < 1e-9
    assert float(spearmanr(s, m_std.pseudotime_)[0]) > 0.98

    # With time_labels: cosine alignment stays scale-invariant at 1e-8 velocity scale
    tl = np.floor(s * 3.0).clip(0, 2)
    mt_std = Rheon(device="cpu", random_state=0).fit(X, time_labels=tl, velocity_prior=V_true)
    mt_small = Rheon(device="cpu", random_state=0).fit(X, time_labels=tl, velocity_prior=V_true * 1e-8)
    assert mt_std.vel_prior_weight_ > 0.0
    assert abs(mt_std.vel_prior_weight_ - mt_small.vel_prior_weight_) < 1e-9

    # Direct unit tests for both branches: zero, extreme exponent (1e-160), antiparallel, parallel, empty mask, NaN
    Zc = np.column_stack([np.linspace(0.0, 1.0, 10), np.zeros(10)])
    vel_pos = np.column_stack([np.ones(10), np.zeros(10)])
    Kc = np.ones((10, 10))
    eps_c = np.full(10, 0.1)
    idx = np.arange(10)

    _, w_zero = calibrate_velocity_prior(Zc, np.zeros_like(Zc), np.zeros_like(Zc), idx, idx, Kc, eps_c)
    assert w_zero == 0.0

    _, w_tiny = calibrate_velocity_prior(Zc, vel_pos * 1e-160, vel_pos * 1e-160, idx, idx, Kc, eps_c)
    assert abs(w_tiny - 1.0) < 1e-12

    omega_t = Zc[None, :, 0] - Zc[:, None, 0]
    _, w_par = calibrate_velocity_prior(Zc, vel_pos * 1e-160, vel_pos * 1e-160, idx, idx, Kc, eps_c, omega_time=omega_t * 1e-160)
    assert abs(w_par - 1.0) < 1e-12

    _, w_anti = calibrate_velocity_prior(Zc, -vel_pos, -vel_pos, idx, idx, Kc, eps_c, omega_time=omega_t)
    assert w_anti == 0.0

    _, w_empty = calibrate_velocity_prior(Zc, vel_pos, vel_pos, idx, idx, np.zeros((10, 10)), eps_c, omega_time=omega_t)
    assert w_empty == 0.0

    omega_nan = omega_t.copy()
    omega_nan[0, 1] = np.nan
    _, w_nan = calibrate_velocity_prior(Zc, vel_pos, vel_pos, idx, idx, Kc, eps_c, omega_time=omega_nan)
    assert w_nan == 0.0
