"""CUDA does not need to load two independent runtimes to fit a walk."""
import sys

import numpy as np
import pytest
from scipy import sparse

from rheon import arrival, conditional, device, graph, model, spectral


@pytest.fixture
def standalone(monkeypatch):
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.is_hip or not cp.is_available():
        pytest.skip("requires a CUDA device")
    monkeypatch.setitem(sys.modules, "torch", None)
    return cp


def test_selects_installed_cuda(standalone):
    assert model._backend("auto", 5000) == "cuda"
    assert model._backend("cpu", 5000) == "cpu"
    assert model._backend("auto", 10) == "cpu"


def test_center_step_without_second_runtime(standalone):
    rng = np.random.default_rng(628)
    x = rng.standard_normal((109, 7))
    x[:50, 0] += 4
    centers = np.stack([x[:50].mean(0), x[50:].mean(0)])
    args = x, 0.4, centers, np.array([0.3, 0.7])
    reference, score = conditional._fit(*args)
    actual, ours = conditional._fit(*args, device="cuda")
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-12)
    assert abs(ours - score) < 1e-12


def test_sparse_products_without_second_runtime(standalone):
    n = 1001
    idx = np.arange(n)
    x = (1.0 + np.abs(idx[:, None] - idx))**-2
    h = sparse.csr_matrix(x)
    apply = device.action(h, "cuda")
    source = np.random.default_rng(44).standard_normal((n, 41))
    for v in (source[:, 0], source[:, :1], source[:, ::3], source[:, 2:]):
        np.testing.assert_allclose(apply @ v, h @ v, atol=1e-13, rtol=1e-13)


def test_positive_systems_without_second_runtime(standalone):
    n = 900
    links = np.full(n - 1, -0.15)
    h = sparse.diags((links, np.ones(n), links), (-1, 0, 1), format="csr")
    y = np.random.default_rng(78).normal(size=(n, 3))
    y[:, 0] = 0
    x, ok = arrival._gpu_batched_cg(h, y)
    assert ok.all()
    np.testing.assert_allclose(h @ x, y, atol=1e-13, rtol=1e-13)
    sources = np.array([0, 201, n - 1])
    expected = arrival._scaled_green(h, sources, 0.7)
    on_device = arrival._scaled_green(device.to_cuda_csr(h), sources, 0.7)
    assert np.isfinite(on_device).all() and on_device.min() < -750
    np.testing.assert_allclose(on_device, expected, atol=1e-10, rtol=0)


def test_bracketed_pairs_on_a_circle(standalone):
    # The circle is large enough for the device sparse action. The seven
    # requested modes end halfway through a repeated pair.
    n, band = 1280, 280
    j = np.arange(n)
    distance = np.abs(j[:, None] - j)
    distance = np.minimum(distance, n - distance)
    matrix = ((distance > 0) & (distance <= band)) / (2 * band)
    h = sparse.csr_matrix(matrix)
    stationary = np.full(n, 1 / np.sqrt(n))
    expected = np.sort(np.fft.rfft(matrix[0]).real[1:-1])[::-1]
    values, vectors = spectral.spectrum(h, stationary, device="cuda")(7)
    np.testing.assert_allclose(values, np.repeat(expected[:4], 2), atol=2e-13, rtol=0)
    residual = h @ vectors - vectors * values
    np.testing.assert_allclose(residual, 0, atol=n * np.finfo(float).eps, rtol=0)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(8), atol=1e-12, rtol=0)


def test_query_calibration_without_second_runtime(standalone):
    from rheon.online import Calibration

    rng = np.random.default_rng(723)
    x = rng.normal(size=(4107, 3))
    y = rng.normal(size=(20, 3))
    residual = np.zeros(len(y))
    table = Calibration.fit(x, device="cuda")
    p = table.pvalues(y, residual, device="cuda")
    expected = Calibration.fit(x).pvalues(y, residual)
    np.testing.assert_array_equal(p, expected)


def test_unencoded_search_shapes(standalone):
    from scipy.spatial.distance import cdist

    for n, d in ((101, 3), (201, 129)):
        x = np.random.default_rng(n).normal(size=(n, d))
        y = x[::-5].copy()
        j, distance = graph.nearest(x, 10, query=y, device="cuda")
        ref = cdist(y, x, "sqeuclidean")
        np.testing.assert_array_equal(j, np.argsort(ref, axis=1)[:, :10])
        np.testing.assert_allclose(distance, np.take_along_axis(ref, j, axis=1), rtol=1e-14, atol=0)


def test_scaled_right_sides(standalone):
    n = 511
    links = np.full(n - 1, -0.15)
    h = sparse.diags((links, np.ones(n), links), (-1, 0, 1), format="csr")
    y = np.random.default_rng(3248).normal(size=(n, 43))
    y[:, 2] = 0
    scale = np.ldexp(1., np.resize([-650, 0, 650], y.shape[1]))
    x, ok = arrival._gpu_batched_cg(h, y * scale)
    assert ok.all()
    assert np.isfinite(x).all()
    np.testing.assert_allclose(h @ (x / scale), y, atol=1e-13, rtol=1e-13)
    _, first = arrival._gpu_batched_cg(h, y, max_iter=1)
    assert first.sum() == 1 and first[2]
