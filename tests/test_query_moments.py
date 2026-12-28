"""Tests for online conformal calibration on host and CUDA devices: parity, permutation invariance, and orthogonal-residual sensitivity."""
from __future__ import annotations

import numpy as np
import pytest

from rheon import online
from rheon.geometry import project
from rheon.online import Calibration, projected_queries


def _cuda_available() -> bool:
    try:
        import cupy as cp
        return bool(cp.is_available())
    except Exception:
        return False


def test_orthogonal_residual_on_host():
    """Positive out-of-span orthogonal residual strictly lowers or preserves conformal p_id relative to zero residual."""
    rng = np.random.default_rng(421)
    x = rng.normal(size=(400, 6))
    cal = Calibration.fit(x, device="cpu")
    q = rng.normal(size=(64, 6))
    p_zero = cal.pvalues(q, np.zeros(len(q)), device="cpu")
    p_far = cal.pvalues(q, np.full(len(q), 25.0), device="cpu")
    assert np.all(np.isfinite(p_zero)) and np.all(np.isfinite(p_far))
    assert float(p_far.mean()) < 0.05 and float(p_zero.mean()) > 0.30
    assert np.all(p_far <= p_zero + 1e-12)
    # Row permutation invariance of queries
    perm = rng.permutation(len(q))
    np.testing.assert_array_equal(cal.pvalues(q[perm], np.full(len(q), 4.0), device="cpu"),
                                  cal.pvalues(q, np.full(len(q), 4.0), device="cpu")[perm])


def test_orthogonal_residual_on_device():
    if not _cuda_available():
        pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(421)
    x = rng.normal(size=(400, 6))
    q = rng.normal(size=(64, 6))
    res = np.full(len(q), 4.0)
    cal_cpu = Calibration.fit(x, device="cpu")
    cal_gpu = Calibration.fit(x, device="cuda")
    np.testing.assert_allclose(cal_gpu.pvalues(q, res, device="cuda"),
                               cal_cpu.pvalues(q, res, device="cpu"), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(cal_gpu.pvalues(q[::-1], res[::-1], device="cuda")[::-1],
                                  cal_gpu.pvalues(q, res, device="cuda"))


def test_calibration_visits_multiplicity_and_constant_host():
    """Collapsed unique sites with integer visits match expanded rows identically."""
    rng = np.random.default_rng(912)
    x = rng.normal(size=(180, 5))
    x[:30] = 0.0
    p = project(x)
    y = np.vstack([np.zeros((5, 5)), rng.normal(size=(15, 5)), np.full((5, 5), 10.0)])
    q, r2 = projected_queries(p, y)
    uniq, cnts = np.unique(p.scores, axis=0, return_counts=True)
    p_exp = Calibration.fit(p.scores).pvalues(q, r2)
    p_vis = Calibration.fit(uniq, visits=cnts).pvalues(q, r2)
    np.testing.assert_allclose(p_vis, p_exp, rtol=0, atol=1e-12)
