"""Regression tests for exact count provenance resolution, algebraic log1p/CPM inversion, and non-raw warnings."""
from __future__ import annotations

import warnings
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import spearmanr

from rheon import Rheon, embed_anndata, fit_anndata
from rheon.drivers import resolve_counts_matrix, shannon_transcriptional_entropy
import rheon.geometry as geom


def _sc_norm_log1p(C, target_sum=1e4, dtype=np.float32):
    anndata = pytest.importorskip("anndata")
    scanpy = pytest.importorskip("scanpy")
    a = anndata.AnnData(X=(C.astype(dtype).copy() if sp.issparse(C) else np.asarray(C, dtype=dtype).copy()))
    scanpy.pp.normalize_total(a, target_sum=target_sum)
    scanpy.pp.log1p(a)
    X = a.X.astype(dtype)
    if sp.issparse(X):
        X = X.tocsr()
        X.eliminate_zeros()
    return X


def _sc_norm(C, target_sum=1e4, dtype=np.float32):
    anndata = pytest.importorskip("anndata")
    scanpy = pytest.importorskip("scanpy")
    a = anndata.AnnData(X=(C.astype(dtype).copy() if sp.issparse(C) else np.asarray(C, dtype=dtype).copy()))
    scanpy.pp.normalize_total(a, target_sum=target_sum)
    X = a.X.astype(dtype)
    if sp.issparse(X):
        X = X.tocsr()
        X.eliminate_zeros()
    return X


def test_exact_algebraic_inversion_parity_all_transforms_and_formats(tmp_path):
    """Exact normalize_total, log1p(normalize_total), log1p(C), upcast f32->f64, and backed h5ad match raw ints identically."""
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(202601)
    N, G = 400, 300
    w = 1.0 / (np.arange(1, G + 1, dtype=np.float64) ** 1.15)
    p = w / w.sum()
    L = np.geomspace(150.0, 25000.0, N)
    C_raw = sp.csr_matrix(rng.poisson(np.outer(L, p)).astype(np.int64))
    C_raw[0, :] = 0  # leading empty row
    C_raw[17, :] = 0  # interior empty row
    C_raw[-1, :] = 0  # trailing empty row
    C_raw.eliminate_zeros()
    C_dense = C_raw.toarray().astype(np.float64)
    h_ref = shannon_transcriptional_entropy(C_raw)

    variants = [
        ("norm_log1p_f32_csr", _sc_norm_log1p(C_raw, 1e4, np.float32), "inverted_norm_log1p"),
        ("norm_log1p_f32_dense", _sc_norm_log1p(C_raw, 1e4, np.float32).toarray(), "inverted_norm_log1p"),
        ("norm_log1p_f32_csc", _sc_norm_log1p(C_raw, 1e4, np.float32).tocsc(), "inverted_norm_log1p"),
        ("norm_log1p_f32_csra", sp.csr_array(_sc_norm_log1p(C_raw, 1e4, np.float32)), "inverted_norm_log1p"),
        ("norm_log1p_f32_up_f64", _sc_norm_log1p(C_raw, 1e4, np.float32).astype(np.float64), "inverted_norm_log1p"),
        ("norm_log1p_f64_csr", _sc_norm_log1p(C_raw, 1e4, np.float64), "inverted_norm_log1p"),
        ("norm_log1p_median_f32", _sc_norm_log1p(C_raw, None, np.float32), "inverted_norm_log1p"),
        ("norm_f32_csr", _sc_norm(C_raw, 1e4, np.float32), "inverted_norm"),
        ("norm_f64_1e100", sp.csr_matrix(_sc_norm(C_raw, 1e4, np.float64).toarray() * 1e100), "inverted_norm"),
        ("norm_f64_1e-100", sp.csr_matrix(_sc_norm(C_raw, 1e4, np.float64).toarray() * 1e-100), "inverted_norm"),
        ("log1p_raw_f32", sp.csr_matrix(np.log1p(C_dense).astype(np.float32)), "inverted_log1p"),
        ("log1p_raw_f64", sp.csr_matrix(np.log1p(C_dense)), "inverted_log1p"),
    ]
    for name, mat, exp_mode in variants:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = resolve_counts_matrix(mat, chunk_size=37, warn=True)
            assert res.mode == exp_mode, f"{name}: got {res.mode}"
            assert res.is_usable is True
            h = shannon_transcriptional_entropy(mat, chunk_size=37)
        assert not [w for w in caught if issubclass(w.category, UserWarning)], f"{name} unexpectedly warned"
        assert float(np.max(np.abs(h - h_ref))) <= 1e-14, f"{name} max diff {np.max(np.abs(h - h_ref))}"
        rec = res.counts.read_rows(slice(None))
        rec_arr = rec.toarray() if sp.issparse(rec) else rec
        assert np.array_equal(rec_arr, C_dense), f"{name} recovered counts mismatch"

    # Explicit stored zeros in CSR
    X_nl = _sc_norm_log1p(C_raw, 1e4, np.float32).copy()
    X_nl.data[0] = 0.0
    C_z = C_dense.copy()
    r0 = int(np.searchsorted(X_nl.indptr[1:], 0, side="right"))
    C_z[r0, int(X_nl.indices[0])] = 0.0
    assert resolve_counts_matrix(C_raw.astype(np.float32), warn=False).mode == "raw_int"
    # Backed AnnData parity on norm_log1p_f32
    h5 = tmp_path / "nl_backed.h5ad"
    anndata.AnnData(X=_sc_norm_log1p(C_raw, 1e4, np.float32)).write_h5ad(h5)
    ab = anndata.read_h5ad(h5, backed="r")
    try:
        h_bk = shannon_transcriptional_entropy(ab.X, chunk_size=53)
        assert float(np.max(np.abs(h_bk - h_ref))) <= 1e-14
        assert float(np.max(np.abs(shannon_transcriptional_entropy(ab.X) - h_ref))) == 0.0
        res_bk = resolve_counts_matrix(ab.X, warn=True)
        assert res_bk.mode == "inverted_norm_log1p"
        idx = np.array([15, 0, 15, 100, 399, 2], dtype=np.int64)
        sub = res_bk.counts.read_rows(idx).toarray()
        assert np.array_equal(sub, C_dense[idx])
    finally:
        ab.file.close()


def test_cmin_gt_1_and_duplicate_csr_and_permutation_invariance():
    """Rows with c_min > 1 (gcd=1), single-UMI rows, duplicate CSR, and row/col shuffles invert identically."""
    rows = np.array(
        [
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [2, 3, 0, 0, 0],
            [2, 3, 5, 0, 0],
            [3, 4, 5, 0, 0],
            [6, 9, 10, 0, 0],
            [10, 11, 13, 0, 0],
            [111, 113, 116, 0, 0],
            [500, 501, 502, 505, 0],
            [1, 1000, 50000, 0, 0],
        ],
        dtype=np.float64,
    )
    X_f32 = _sc_norm_log1p(sp.csr_matrix(rows), 1e4, np.float32)
    res = resolve_counts_matrix(X_f32, chunk_size=3, warn=True)
    assert res.mode == "inverted_norm_log1p"
    assert np.array_equal(res.counts.read_rows(slice(None)).toarray(), rows)

    # Row + column permutation invariance
    rng = np.random.default_rng(11)
    for _ in range(5):
        rp = rng.permutation(rows.shape[0])
        cp = rng.permutation(rows.shape[1])
        Xp = X_f32[rp][:, cp]
        resp = resolve_counts_matrix(Xp, chunk_size=2, warn=True)
        assert resp.mode == "inverted_norm_log1p"
        assert np.array_equal(resp.counts.read_rows(slice(None)).toarray(), rows[rp][:, cp])

    # Un-canonicalized duplicate-entry CSR (all 1s summing to raw integers > 1) is NOT misclassified as binary
    rr, cc = np.nonzero(rows[:7])
    vv = rows[:7][rr, cc].astype(np.int64)
    C_dup = sp.csr_matrix((np.ones(vv.sum(), dtype=np.float32), (np.repeat(rr, vv), np.repeat(cc, vv))), shape=rows[:7].shape)
    C_dup.has_canonical_format = False
    res_dup = resolve_counts_matrix(C_dup, chunk_size=2, warn=True)
    assert res_dup.mode == "raw_int"
    assert np.allclose(shannon_transcriptional_entropy(C_dup, chunk_size=2), shannon_transcriptional_entropy(rows[:7]), atol=1e-13)


def test_binary_and_unrecoverable_inputs_warn_and_skip_without_silent_sniffing():
    """Binary, negative, non-finite, continuous, TPM, perturbed, 99%-int, and subsetted matrices warn explicitly."""
    rng = np.random.default_rng(202602)
    N, G = 120, 80
    C = rng.poisson(np.outer(np.geomspace(200, 2000, N), rng.dirichlet(np.ones(G) * 0.5))).astype(np.float64)
    C_bin = (C > 0).astype(np.float32)
    X_nl_f32 = _sc_norm_log1p(sp.csr_matrix(C), 1e4, np.float32)
    X_nl_f64 = _sc_norm_log1p(sp.csr_matrix(C), 1e4, np.float64)

    # Binary variants -> binary_01 + warning
    for mat in (
        C_bin,
        C_bin.astype(np.int32),
        C_bin.astype(bool),
        sp.csr_matrix(C_bin),
        np.log1p(C_bin),
        _sc_norm_log1p(sp.csr_matrix(C_bin), 1e4, np.float32),
        _sc_norm(sp.csr_matrix(C_bin), 1e4, np.float32),
    ):
        with pytest.warns(UserWarning, match="binary"):
            res = resolve_counts_matrix(mat, warn=True)
        assert res.mode == "binary_01" and res.is_usable is False
        with pytest.warns(UserWarning, match="binary"):
            h = shannon_transcriptional_entropy(mat)
        assert bool(np.all(np.isnan(h)))

    # 99% exact integer + 1% fractional (0.5 or 1e-5) -> previously silently accepted by >0.95 / <1e-4!
    C_99_half = C.copy()
    C_99_half[0, np.nonzero(C[0])[0][0]] += 0.5
    C_99_tiny = C.copy()
    C_99_tiny[0, np.nonzero(C[0])[0][0]] += 1e-5

    # Perturbed norm_log1p
    P_f32 = X_nl_f32.copy()
    P_f32.data[0] = np.float32(P_f32.data[0] + 1e-5)
    P_f64 = X_nl_f64.copy()
    P_f64.data[0] += 1e-9

    # Gene-length-normalized TPM
    lengths = rng.uniform(500.0, 5000.0, size=G)
    rate = C / lengths[None, :]
    tpm = rate / np.maximum(rate.sum(axis=1, keepdims=True), 1.0) * 1e6

    # Negative / z-scored / NaN / Inf / complex / high-magnitude saturation tail / gene-subsetted
    C_nan = C.copy(); C_nan[-1, 0] = np.nan
    C_inf = C.copy(); C_inf[-1, 0] = np.inf
    C_neg_int = C.astype(np.int32); C_neg_int[0, 0] = -1
    C_z = (X_nl_f32.toarray() - X_nl_f32.toarray().mean(0)) / (X_nl_f32.toarray().std(0) + 1e-6)
    C_sub = X_nl_f32[:, : G // 2].copy()

    for label, mat, pat in [
        ("99pct_half", C_99_half, "unrecoverable"),
        ("99pct_1e-5", C_99_tiny, "unrecoverable"),
        ("perturbed_f32", P_f32, "unrecoverable"),
        ("perturbed_f64", P_f64, "unrecoverable"),
        ("tpm", tpm, "unrecoverable"),
        ("log1p_tpm", np.log1p(tpm), "unrecoverable"),
        ("uniform_0_5", rng.uniform(0.01, 5.0, (N, G)).astype(np.float32), "unrecoverable"),
        ("uniform_15_25_f32", rng.uniform(15.0, 25.0, (N, G)).astype(np.float32), "unrecoverable"),
        ("uniform_50_100_f64", rng.uniform(50.0, 100.0, (N, G)), "unrecoverable"),
        ("uniform_1e20_f64", rng.uniform(1e20, 2e20, (N, G)), "unrecoverable"),
        ("uniform_1e10_f32", rng.uniform(1e10, 2e10, (N, G)).astype(np.float32), "unrecoverable"),
        ("nan", C_nan, "non-finite"),
        ("inf", C_inf, "non-finite"),
        ("neg_int", C_neg_int, "negative"),
        ("zscore", C_z, "negative"),
        ("subsetted_norm_log1p", C_sub, "unrecoverable"),
        ("complex", C.astype(np.complex64), "complex"),
    ]:
        with pytest.warns(UserWarning, match=pat):
            res = resolve_counts_matrix(mat, chunk_size=25, warn=True)
        assert res.mode == "unrecoverable" and res.is_usable is False, f"{label}: got {res.mode}"

    # All-zero matrix -> empty (no warning in shannon_transcriptional_entropy, returns zeros; warns in Rheon.fit)
    Z = np.zeros((N, G), dtype=np.float32)
    assert np.all(shannon_transcriptional_entropy(Z) == 0.0)
    X_emb = rng.standard_normal((N, 10))
    with pytest.warns(UserWarning, match="no positive entries"):
        mz = Rheon(device="cpu", random_state=0).fit(X_emb, counts=Z)
    assert mz.count_mode_ == "empty"


def test_rising_depth_null_and_active_arc_end_to_end():
    """norm_log1p_f32 matches raw_int on 20x rising-depth null & active-arc spike; binary_01 warns once with 0 false orient."""
    rng = np.random.default_rng(202603)
    N, G = 800, 400
    u = np.linspace(0.0, 1.0, N)
    L = 500.0 * (20.0 ** u)
    p_g = rng.dirichlet(np.full(G, 0.5))
    C = rng.poisson(np.outer(L, p_g)).astype(np.float64)
    X_nl = _sc_norm_log1p(C, 1e4, np.float32)
    C_bin = (C > 0).astype(np.float32)
    Xc = np.log1p(1e4 * C / C.sum(axis=1, keepdims=True))
    Xc -= Xc.mean(0, keepdims=True)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    X_pca = U[:, :20] * s[:20]

    m_raw = Rheon(device="cpu", random_state=0).fit(X_pca, counts=C)
    with warnings.catch_warnings(record=True) as w_nl:
        warnings.simplefilter("always", UserWarning)
        m_nl = Rheon(device="cpu", random_state=0).fit(X_pca, counts=X_nl)
    assert not w_nl
    assert m_raw.abstained_ is True and m_nl.abstained_ is True
    assert m_raw.count_mode_ == "raw_int" and m_nl.count_mode_ == "inverted_norm_log1p"

    with pytest.warns(UserWarning, match="binary") as rec_bin:
        m_bin = Rheon(device="cpu", random_state=0).fit(X_pca, counts=C_bin)
    assert len(rec_bin) == 1
    assert m_bin.count_mode_ == "binary_01"
    assert not any(c.get("orientation_identifiable", False) for c in m_bin.components_)

    # Active arc + true breadth gradient + 55% spike: norm_log1p_f32 orients identically to raw_int
    t = rng.uniform(0.0, 1.0, N)
    Q, _ = np.linalg.qr(rng.standard_normal((15, 2)))
    X_arc = np.column_stack([3.0 * t, 0.8 * np.sin(np.pi * t)]) @ Q.T + rng.normal(0.0, 0.04, (N, 15))
    p_b = np.zeros((N, G), dtype=np.float64)
    for i in range(N):
        k_act = int(round(250 - 200 * t[i]))
        p_b[i, 1 : 1 + k_act] = 1.0 / k_act
    al = 0.55 * (1.0 - t) + 0.05 * t
    p_b *= (1.0 - al[:, None])
    p_b[:, 0] = al
    C_arc = sp.csr_matrix(rng.poisson(np.exp(rng.normal(np.log(2500.0), 0.5, N))[:, None] * p_b).astype(np.float32))
    C_arc_nl = _sc_norm_log1p(C_arc, 1e4, np.float32)
    ma_raw = Rheon(device="cpu", random_state=0).fit(X_arc, counts=C_arc, potency_prior=shannon_transcriptional_entropy(C_arc))
    ma_nl = Rheon(device="cpu", random_state=0).fit(X_arc, counts=C_arc_nl, potency_prior=shannon_transcriptional_entropy(C_arc_nl))
    assert ma_nl.components_[0]["orientation_identifiable"] is True
    assert float(spearmanr(t, ma_nl.pseudotime_)[0]) > 0.90
    assert float(np.max(np.abs(ma_raw.pseudotime_ - ma_nl.pseudotime_))) < 1e-12


def test_anndata_declared_count_provenance_precedence():
    """embed_anndata / fit_anndata follows counts_layer -> layers['counts'] -> raw.X -> X+obs total -> None."""
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(202604)
    N, G = 600, 300
    u = np.linspace(0.0, 1.0, N)
    L = 500.0 * (20.0 ** u)
    p_g = rng.dirichlet(np.full(G, 0.5))
    C = sp.csr_matrix(rng.poisson(np.outer(L, p_g)).astype(np.float32))
    X_nl = _sc_norm_log1p(C, 1e4, np.float32)
    X_z = (X_nl.toarray() - X_nl.toarray().mean(0)) / (X_nl.toarray().std(0) + 1e-6)
    Xc = X_nl.toarray() - X_nl.toarray().mean(0, keepdims=True)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    X_pca = U[:, :20] * s[:20]

    # 1. Explicit counts_layer wins
    ad1 = anndata.AnnData(X=X_z.copy())
    ad1.obsm["X_pca"] = X_pca
    ad1.layers["my_raw"] = C
    ad1.layers["counts"] = X_z.copy()
    _, m1 = embed_anndata(ad1, counts_layer="my_raw", embedding_key=None, device="cpu", random_state=0)
    assert m1.abstained_ is True and m1.count_mode_ == "raw_int"
    assert ad1.uns["rheon"]["counts_source"] == "layers['my_raw']"

    # 2. layers['counts'] preferred over raw.X and obs['total_counts']
    ad2 = anndata.AnnData(X=X_z.copy())
    ad2.obsm["X_pca"] = X_pca
    ad2.raw = anndata.AnnData(X=X_z.copy())
    ad2.layers["counts"] = C
    ad2.obs["total_counts"] = np.asarray(C.sum(axis=1)).ravel()
    _, m2 = fit_anndata(ad2, embedding_key=None, device="cpu", random_state=0)
    assert m2.abstained_ is True and ad2.uns["rheon"]["counts_source"] == "layers['counts']"

    # 3. raw.X (holding full-gene norm_log1p_f32 after HVG subsetting of X) is inverted and abstains
    ad3_full = anndata.AnnData(X=X_nl.copy())
    ad3 = anndata.AnnData(X=X_z[:, :50].copy())
    ad3.raw = ad3_full
    ad3.obsm["X_pca"] = X_pca
    _, m3 = embed_anndata(ad3, embedding_key=None, device="cpu", random_state=0)
    assert m3.abstained_ is True and m3.count_mode_ == "inverted_norm_log1p"
    assert ad3.uns["rheon"]["counts_source"] == "raw.X"

    # 4. obs['total_counts'] paired with norm_log1p_f32 in X recovers exact counts (even gcd > 1 constant rows!)
    ad4 = anndata.AnnData(X=X_nl.copy())
    ad4.obsm["X_pca"] = X_pca
    ad4.obs["total_counts"] = np.asarray(C.sum(axis=1)).ravel()
    _, m4 = embed_anndata(ad4, embedding_key=None, device="cpu", random_state=0)
    assert m4.abstained_ is True and m4.count_mode_ == "inverted_obs_total"
    assert ad4.uns["rheon"]["counts_source"] == "X+obs['total_counts']"

    # gcd > 1 constant-value rows recovered cleanly via declared obs total counts
    from rheon.drivers import _DeclaredTotalCounts
    C_gcd = np.array([[2, 2, 2, 0], [3, 3, 3, 0], [0, 0, 0, 0], [2, 4, 6, 0]], dtype=np.float64)
    X_gcd = _sc_norm_log1p(C_gcd, 1e4, np.float32)
    res_gcd = resolve_counts_matrix(_DeclaredTotalCounts(X_gcd, C_gcd.sum(axis=1)), warn=True)
    assert res_gcd.mode == "inverted_obs_total"
    assert np.array_equal(res_gcd.counts.read_rows(slice(None)), C_gcd)

    # 5. Stale obs['total_counts'] with valid norm_log1p_f32 still recovers via inverted_norm_log1p
    ad5 = anndata.AnnData(X=X_nl.copy())
    ad5.obsm["X_pca"] = X_pca
    ad5.obs["nCount_RNA"] = np.asarray(C.sum(axis=1)).ravel() + 17.0
    _, m5 = embed_anndata(ad5, embedding_key=None, device="cpu", random_state=0)
    assert m5.abstained_ is True and m5.count_mode_ == "inverted_norm_log1p"

    # 6. obs['total_counts'] with z-scored X warns explicitly naming the obs key
    ad6 = anndata.AnnData(X=X_z.copy())
    ad6.obsm["X_pca"] = X_pca
    ad6.obs["total_counts"] = np.asarray(C.sum(axis=1)).ravel()
    with pytest.warns(UserWarning, match="total_counts"):
        _, m6 = embed_anndata(ad6, embedding_key=None, device="cpu", random_state=0)
    assert m6.count_mode_ == "unrecoverable"

    # 7a. Raw integer UMI counts directly in adata.X trigger depth-null certification
    ad7 = anndata.AnnData(X=C.copy())
    ad7.obsm["X_pca"] = X_pca
    _, m7 = embed_anndata(ad7, embedding_key=None, device="cpu", random_state=0)
    assert m7.abstained_ is True and m7.count_mode_ == "raw_int" and ad7.uns["rheon"]["counts_source"] == "X"

    # 7b. Undeclared non-raw (z-scored / logged) adata.X is never falsely treated as raw counts
    ad8 = anndata.AnnData(X=X_z.copy())
    ad8.obsm["X_pca"] = X_pca
    _, m8 = embed_anndata(ad8, embedding_key=None, device="cpu", random_state=0)
    assert m8.count_mode_ == "none" and ad8.uns["rheon"]["counts_source"] == "none"
