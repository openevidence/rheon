"""Regression tests proving spectral.py never falls back to O(n^3) dense eigh for large n."""
from __future__ import annotations

import numpy as np
from scipy import sparse

import rheon.spectral as SP
from rheon.spectral import _dense, spectrum


def _random_walk_sym(n: int, k: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows, cols, vals = [], [], []
    # Ring + random short chords -> symmetric connected graph with negative eigenvalues too!
    for i in range(n):
        for off in range(1, k // 2 + 1):
            j = (i + off) % n
            w = float(rng.uniform(0.5, 1.5))
            rows += [i, j]
            cols += [j, i]
            vals += [w, w]
    A = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    A = 0.5 * (A + A.T)
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_sqrt = sparse.diags(1.0 / np.sqrt(deg))
    H = (inv_sqrt @ A @ inv_sqrt).tocsr()
    s = np.sqrt(deg / deg.sum())
    return H, s


def test_stationary_zero_insertion_matches_dense_when_krylov_crosses_zero():
    # Small bipartite-like graph whose eigenvalues cross 0 quickly so Krylov hits e[-1] <= 0.
    n = 96
    H, s = _random_walk_sym(n, k=4, seed=7)
    # Ask for 40 modes (< n/2 = 48) -> Krylov runs and crosses eigenvalue 0 on stationary^perp!
    e_ref, u_ref = _dense(H, s)
    solve = spectrum(H, s, connected=True)
    e_k, u_k = solve(40)
    assert e_k[-1] <= 0.0
    assert np.any(np.abs(e_k) < 1e-12)
    np.testing.assert_allclose(e_k[:40], e_ref[:40], atol=1e-11, rtol=1e-11)


def test_large_n_never_calls_dense_when_krylov_returns_none(monkeypatch):
    n = 600
    H, s = _random_walk_sym(n, k=6, seed=11)
    # Force _Krylov.leading to return None and verify that _dense is not called for a graph that counts as large (routes to _sparse_eigsh)!
    monkeypatch.setattr(SP, "LARGE", 512)
    monkeypatch.setattr(SP._Krylov, "leading", lambda self, count: None)

    def _forbid_dense(*args, **kwargs):
        raise AssertionError("_dense must never be called for n > 512 when sparse ARPACK succeeds")

    monkeypatch.setattr(SP, "_dense", _forbid_dense)
    solve = spectrum(H, s, connected=True)
    e_sp, u_sp = solve(8)
    assert len(e_sp) >= 8
    # Verify exact eigenpair residuals directly
    res = H @ u_sp - u_sp * e_sp - np.outer(s, s @ u_sp)
    assert float(np.max(np.sum(res * res, axis=0))) <= (n * SP.EPS) ** 2

    # Verify row-permutation invariance of _sparse_eigsh eigenvalues!
    rng = np.random.default_rng(19)
    perm = rng.permutation(n)
    Hp = H[perm][:, perm].tocsr()
    sp_p = s[perm]
    e_p, _ = spectrum(Hp, sp_p, connected=True)(8)
    np.testing.assert_allclose(e_sp[:8], e_p[:8], atol=1e-11, rtol=1e-11)
