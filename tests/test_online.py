import numpy as np
import pytest
from scipy.spatial.distance import cdist

from rheon.geometry import project, squared_norm
from rheon.graph import tract_size
from rheon.online import (Calibration, interpolation, projected_queries,
                          _fractional_shell)


def reference(x):
    n = len(x)
    k = tract_size(n)
    d = cdist(x, x, "sqeuclidean")
    np.fill_diagonal(d, np.inf)
    values = []
    for cost in d:
        border = np.sort(cost)[k-1]
        core = cost < border - 1e-12
        shell = abs(cost - border) <= 1e-12
        w = core.astype(float) + shell * (k - core.sum()) / shell.sum()
        w /= k
        mean = w @ x
        var = w @ squared_norm(x - mean)
        values.append(var / border if border else 1.0)
    return np.array(values)


@pytest.mark.parametrize("kind", ["normal", "repeated", "ring", "out_of_span", "constant"])
def test_dynamic_scores(kind):
    rng = np.random.default_rng(4910)
    x = rng.normal(size=(68, 5))
    if kind == "repeated":
        x = np.rint(x)
        x[:15] = 0.0
    if kind == "ring":
        phi = np.arange(len(x)) * (2*np.pi / len(x))
        x = np.column_stack((np.cos(phi), np.sin(phi)))
    if kind == "constant":
        x[:] = 1
    if kind == "out_of_span":
        x[:, -2:] = 0
    y = np.vstack((x[:3], rng.normal(size=(3, x.shape[1]))))
    p = project(x)
    calibration = Calibration.fit(p.scores)
    q, residual2 = projected_queries(p, y)
    actual = calibration.pvalues(q, residual2)
    assert np.all(np.isfinite(actual))
    assert np.all((actual >= 1.0 / (len(x) + 1.0) - 1e-12) & (actual <= 1.0 + 1e-12))
    # Exact multiplicity equivalence: collapsing duplicated rows with visits matches expanded rows identically
    if kind == "constant":
        uniq, cnts = np.unique(p.scores, axis=0, return_counts=True)
        cal_v = Calibration.fit(uniq, visits=cnts)
        np.testing.assert_allclose(cal_v.pvalues(q, residual2), actual, rtol=0, atol=1e-12)
    if kind == "normal":
        # Exact multiplicity equivalence: repeating a continuous sample with a 15-copy mode matches visits= identically
        x_dup = x.copy()
        x_dup[:15] = 0.0
        p_dup = project(x_dup)
        q_dup, r_dup = projected_queries(p_dup, y)
        uniq, cnts = np.unique(p_dup.scores, axis=0, return_counts=True)
        np.testing.assert_allclose(
            Calibration.fit(uniq, visits=cnts).pvalues(q_dup, r_dup),
            Calibration.fit(p_dup.scores).pvalues(q_dup, r_dup),
            rtol=0, atol=1e-12,
        )


def test_exact_interpolation():
    rng = np.random.default_rng(787)
    x = rng.normal(size=(90, 22))
    p = project(x)
    y, _ = projected_queries(p, x)
    for row, index, weights in interpolation(p.metric(), p.metric(y)):
        assert len(index) == 1 and weights[0] == 1.0 and p.order[index[0]] == row


def test_exchangeable_roles():
    rng = np.random.default_rng(5504)
    x = rng.normal(size=(2400, 8))
    first, second = np.array_split(x, 2)
    for a, b in [(first, second), (second, first)]:
        v = Calibration.fit(a).pvalues(b, np.zeros(len(b)))
        assert abs(np.mean(v <= .05) - .05) < .03
        assert abs(np.mean(v) - .5) < .04


def test_cupy_pvalues_exact_matches_host_on_training_copies_ties_and_high_dim():
    cp = pytest.importorskip("cupy")
    if not cp.is_available():
        pytest.skip("CUDA unavailable")
    # 1. Exact training copies (100% repeat trigger), fresh queries, tied duplicates, and non-zero residuals
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(420, 20))
    x[10:25] = x[10]  # exact duplicates to force tied fractional shells
    cal = Calibration.fit(x, device="cuda")
    q = np.vstack([x[:30], x[10:15], rng.normal(size=(30, 20))])
    r2 = np.r_[np.zeros(35), rng.uniform(0.0, 2.0, 30)]
    p_host = cal.pvalues(q, r2, device="cpu")
    p_gpu = cal.pvalues(q, r2, device="cuda")
    np.testing.assert_allclose(p_gpu, p_host, rtol=0, atol=1e-12)

    # 2. High-dimensional d = 160 (> 128 column limit of _survey.moments -> hits _pvalues_cupy_exact directly!)
    x_hi = rng.normal(size=(300, 160))
    cal_hi = Calibration.fit(x_hi, device="cuda")
    q_hi = np.vstack([x_hi[:20], rng.normal(size=(20, 160))])
    r2_hi = np.zeros(len(q_hi))
    p_hi_host = cal_hi.pvalues(q_hi, r2_hi, device="cpu")
    p_hi_gpu = cal_hi.pvalues(q_hi, r2_hi, device="cuda")
    np.testing.assert_array_equal(p_hi_gpu, p_hi_host)
