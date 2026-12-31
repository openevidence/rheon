"""Regression tests for Rheon v0.20.2 public hardening fixes."""
from __future__ import annotations

import os
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.stats import spearmanr

import rheon
from rheon import PbxError, Rheon, embed_anndata, transform_anndata
from rheon._pbx import CODEC_DEFLATE, _decompress, _fit_pbx_pca


def _embed(Z: np.ndarray, dim: int, rng: np.random.Generator, noise: float = 0.04) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((dim, Z.shape[1])))
    return (Z @ Q.T + rng.normal(0.0, noise, (Z.shape[0], dim))).astype(np.float64)


def test_p0_2_raw_integer_umi_in_adata_x_triggers_depth_null_certification():
    """Raw integer UMI counts stored directly in adata.X must certify Poisson depth nulls."""
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(101)
    n, g = 800, 400
    probs = rng.dirichlet(np.ones(g))
    depth = np.exp(rng.uniform(np.log(300.0), np.log(6000.0), n))
    counts = sparse.csr_matrix(rng.poisson(depth[:, None] * probs[None, :]).astype(np.int32))
    r0 = int(np.argmin(depth))

    ad_raw = anndata.AnnData(X=counts)
    ad_out, m = embed_anndata(ad_raw, root=r0, device="cpu", random_state=0, n_threads=2)
    rho = abs(float(spearmanr(depth, m.root_distance_)[0]))
    assert m.count_mode_ == "raw_int"
    assert ad_out.uns["rheon"]["counts_source"] == "X"
    assert m.abstained_
    assert rho < 0.15


def test_p0_1_h5ad_auto_pca_roundtrip_schema_parity_and_unaligned_basis_refusal(tmp_path):
    """Raw-count .h5ad fit -> save -> transform projects cleanly with full schema parity; unaligned X_pca is refused."""
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(202)
    n, g = 840, 140
    t = rng.uniform(0.0, 1.0, n)
    centers = np.linspace(0.0, 1.0, g)
    log_rate = 3.2 * np.exp(-((t[:, None] - centers[None, :]) / 0.22) ** 2) + 0.2
    C = sparse.csr_matrix(rng.poisson(np.exp(log_rate)).astype(np.int32))

    p_tr = tmp_path / "train.h5ad"
    p_q = tmp_path / "query.h5ad"
    p_mod = tmp_path / "model.npz"
    p_fit = tmp_path / "fit.h5ad"
    p_qout = tmp_path / "query_out.h5ad"
    anndata.AnnData(X=C[:680]).write_h5ad(p_tr)
    anndata.AnnData(X=C[680:]).write_h5ad(p_q)

    env = {**os.environ, "PYTHONPATH": str(Path(rheon.__file__).resolve().parent.parent)}
    p1 = subprocess.run(
        [sys.executable, "-m", "rheon", "fit", str(p_tr), "--root", str(int(np.argmin(t[:680]))),
         "--threads", "2", "--device", "cpu", "--save-model", str(p_mod), "--out", str(p_fit)],
        capture_output=True, text=True, env=env,
    )
    assert p1.returncode == 0, p1.stderr
    p2 = subprocess.run(
        [sys.executable, "-m", "rheon", "transform", str(p_mod), str(p_q), "--threads", "2", "--out", str(p_qout)],
        capture_output=True, text=True, env=env,
    )
    assert p2.returncode == 0, p2.stderr
    aq = anndata.read_h5ad(p_qout)
    assert float(spearmanr(t[680:], aq.obs["rheon_pseudotime"])[0]) > 0.95
    assert {"rheon_branch", "rheon_fate_entropy", "rheon_p_id", "rheon_is_static"}.issubset(aq.obs.columns)
    assert "rheon" in aq.uns and isinstance(aq.obsm["rheon_fate_probs"], pd.DataFrame)
    assert ("rheon_velocity" in aq.obsm) or ("rheon_velocity_left" in aq.obsm)

    # Extra query genes keep exact training-panel library-size normalization; truncated or logged query refused
    m_loaded = Rheon.load(p_mod)
    ad_q_extra = anndata.AnnData(X=sparse.hstack([C[680:], sparse.csr_matrix(np.full((160, 20), 50, dtype=np.int32))]).tocsr())
    ad_q_extra.var_names = [str(i) for i in range(g)] + [f"extra_{j}" for j in range(20)]
    _, res_extra = transform_anndata(m_loaded, ad_q_extra, copy=True)
    assert float(np.max(np.abs(res_extra["pseudotime"] - aq.obs["rheon_pseudotime"].to_numpy()))) <= 1e-12

    ad_q_logged = anndata.AnnData(X=np.log1p(C[680:].toarray()).astype(np.float32))
    ad_q_logged.uns["log1p"] = {"base": None}
    with pytest.raises(ValueError, match="already log-transformed"):
        transform_anndata(m_loaded, ad_q_logged, copy=True)

    ad_q_trunc = anndata.AnnData(X=C[680:, :40].copy())
    ad_q_trunc.var_names = [str(i) for i in range(40)]
    with pytest.raises(ValueError, match="truncated gene panel"):
        transform_anndata(m_loaded, ad_q_trunc, copy=True)

    # Unaligned query obsm['X_pca'] refused cleanly (rc=2, no traceback)
    Q1, _ = np.linalg.qr(rng.standard_normal((12, 2)))
    Q2, _ = np.linalg.qr(rng.standard_normal((12, 2)))
    Z = np.column_stack([3.0 * t[:400], 0.5 * np.sin(3.0 * t[:400])])
    ad_tr_p = anndata.AnnData(X=C[:320])
    ad_q_p = anndata.AnnData(X=C[320:400])
    ad_tr_p.obsm["X_pca"] = Z[:320] @ Q1.T + rng.normal(0.0, 0.04, (320, 12))
    ad_q_p.obsm["X_pca"] = Z[320:] @ Q2.T + rng.normal(0.0, 0.04, (80, 12))
    ad_tr_p.write_h5ad(tmp_path / "tr_p.h5ad")
    ad_q_p.write_h5ad(tmp_path / "q_p.h5ad")
    subprocess.run(
        [sys.executable, "-m", "rheon", "fit", str(tmp_path / "tr_p.h5ad"),
         "--root", str(int(np.argmin(t[:320]))), "--device", "cpu", "--save-model", str(tmp_path / "mp.npz")],
        capture_output=True, text=True, env=env, check=True,
    )
    p_bad = subprocess.run(
        [sys.executable, "-m", "rheon", "transform", str(tmp_path / "mp.npz"), str(tmp_path / "q_p.h5ad")],
        capture_output=True, text=True, env=env,
    )
    assert p_bad.returncode == 2 and "Traceback" not in p_bad.stderr

    # Matching varm['PCs'] succeeds cleanly; non-h5ad -> h5ad transform writes fate_entropy + velocity
    pcs = rng.standard_normal((g, 12))
    ad_tr_p.varm["PCs"] = pcs
    ad_q_p.varm["PCs"] = pcs
    ad_q_p.obsm["X_pca"] = Z[320:] @ Q1.T + rng.normal(0.0, 0.04, (80, 12))
    _, m_pcs = embed_anndata(ad_tr_p, root=int(np.argmin(t[:320])), device="cpu", random_state=0)
    aq_ok, res_ok = transform_anndata(m_pcs, ad_q_p, copy=True)
    assert float(spearmanr(t[320:400], res_ok["pseudotime"])[0]) > 0.90
    assert {"rheon_branch", "rheon_fate_entropy"}.issubset(aq_ok.obs.columns) and "rheon" in aq_ok.uns

    np.save(tmp_path / "q_raw.npy", ad_q_p.obsm["X_pca"])
    m_pcs.save(tmp_path / "m_pcs.npz")
    p_npy_h5 = subprocess.run(
        [sys.executable, "-m", "rheon", "transform", str(tmp_path / "m_pcs.npz"), str(tmp_path / "q_raw.npy"), "--out", str(tmp_path / "q_npy.h5ad")],
        capture_output=True, text=True, env=env, check=True,
    )
    aq_npy = anndata.read_h5ad(tmp_path / "q_npy.h5ad")
    assert "rheon_fate_entropy" in aq_npy.obs and ("rheon_velocity" in aq_npy.obsm or "rheon_velocity_left" in aq_npy.obsm)


def test_p0_3_pure_loops_zero_terminals_and_unoriented_cycle_to_y_balanced_fates():
    """Pure closed loops & figure-8 emit 0 terminals; unoriented cycle-to-Y keeps balanced non-loop branch assignments."""
    # 1. Pure closed eccentric ellipse -> n_cycles=1, n_terminals=0, n_fates=0
    rng = np.random.default_rng(42)
    th = rng.uniform(0.0, 2.0 * np.pi, 1400)
    X_el = _embed(np.column_stack([4.0 * np.cos(th), np.sin(th), 0.25 * np.sin(2.0 * th)]), 30, rng, noise=0.07)
    m_el = Rheon(device="cpu", random_state=0, n_threads=2).fit(X_el)
    assert m_el.n_cycles_ == 1 and m_el.n_terminals_ == 0 and m_el.n_fates_ == 0 and m_el.fate_probs_.shape == (len(X_el), 0)

    # 2. Pure noisy 3:1 ellipses (noise=0.25) -> 0/3 leaked terminals
    for sd in range(3):
        rg = np.random.default_rng(8000 + sd)
        th_n = rg.uniform(0.0, 2.0 * np.pi, 1000)
        Qe, _ = np.linalg.qr(rg.standard_normal((20, 3)))
        Xe = np.column_stack([3.0 * np.cos(th_n), np.sin(th_n), 0.2 * np.sin(2.0 * th_n)]) @ Qe.T + rg.normal(0.0, 0.25, (1000, 20))
        me = Rheon(device="cpu", random_state=0, n_threads=2).fit(Xe)
        assert me.n_cycles_ == 1 and me.n_terminals_ == 0 and me.n_fates_ == 0

    # 3. Pure 2-loop figure-8 -> n_cycles=2, n_terminals=0, n_fates=0
    rg8 = np.random.default_rng(9001)
    th1, th2 = rg8.uniform(0.0, 2.0 * np.pi, 900), rg8.uniform(0.0, 2.0 * np.pi, 900)
    Z8 = np.vstack([
        np.column_stack([np.cos(th1) - 1.0, np.sin(th1), 0.1 * np.sin(2.0 * th1)]),
        np.column_stack([np.cos(th2) + 1.0, np.sin(th2), 0.1 * np.sin(2.0 * th2)]),
    ])
    Q8, _ = np.linalg.qr(rg8.standard_normal((25, 3)))
    m8 = Rheon(device="cpu", random_state=0, n_threads=2).fit(Z8 @ Q8.T + rg8.normal(0.0, 0.06, (1800, 25)))
    assert m8.n_cycles_ == 2 and m8.n_terminals_ == 0 and m8.n_fates_ == 0

    # 4. Unoriented cycle-to-Y branch across 5 seeds -> n_cycles=1, n_terminals=2 AND both branches win their own fate (0/5 collapse!)
    for sd in (42, 43, 44, 45, 47):
        rc = np.random.default_rng(sd)
        n_c, n_t, n_a, n_b = 1200, 600, 700, 700
        th_c = rc.uniform(0.0, 2.0 * np.pi, n_c)
        s_t, s_a, s_b = rc.uniform(0.0, 1.5, n_t), rc.uniform(0.0, 1.8, n_a), rc.uniform(0.0, 1.8, n_b)
        Z_cb = np.vstack([
            np.column_stack([1.5 * np.cos(th_c) - 1.5, 1.5 * np.sin(th_c), 0.3 * np.sin(2.0 * th_c)]),
            np.column_stack([s_t, rc.normal(0.0, 0.07, n_t), 0.2 * np.sin(2.0 * s_t)]),
            np.column_stack([1.5 + s_a * 0.85, s_a * 0.75 + rc.normal(0.0, 0.07, n_a), 0.2 * np.sin(3.0 + s_a)]),
            np.column_stack([1.5 + s_b * 0.85, -s_b * 0.75 + rc.normal(0.0, 0.07, n_b), 0.2 * np.sin(3.0 + s_b)]),
        ])
        m_cb = Rheon(device="cpu", random_state=0, n_threads=2).fit(_embed(Z_cb, 50, rc, noise=0.05))
        assert m_cb.n_cycles_ == 1 and m_cb.n_terminals_ == 2
        a_slice = slice(n_c + n_t, n_c + n_t + n_a)
        b_slice = slice(n_c + n_t + n_a, n_c + n_t + n_a + n_b)
        a_dom = int(np.argmax(m_cb.fate_probs_[a_slice].mean(axis=0)))
        b_dom = int(np.argmax(m_cb.fate_probs_[b_slice].mean(axis=0)))
        assert a_dom != b_dom
        assert int(np.sum(m_cb.branch_labels_[a_slice] == a_dom)) > n_a // 2
        assert int(np.sum(m_cb.branch_labels_[b_slice] == b_dom)) > n_b // 2


def test_p1_cli_validation_lazy_imports_and_dir_dedup(tmp_path):
    """CLI --version, --out/--save-model validation, degenerate AnnData, driver_genes, root=all-True, lazy imports, and __dir__."""
    anndata = pytest.importorskip("anndata")
    env = {**os.environ, "PYTHONPATH": str(Path(rheon.__file__).resolve().parent.parent)}

    p_imp = subprocess.run(
        [sys.executable, "-c", "import sys, rheon; assert 'ripser' not in sys.modules and 'sklearn' not in sys.modules; assert len(dir(rheon)) == len(set(dir(rheon))); _ = rheon.Rheon; assert len(dir(rheon)) == len(set(dir(rheon))); print(rheon.__version__)"],
        capture_output=True, text=True, env=env, check=True,
    )
    assert p_imp.stdout.strip() == rheon.__version__

    p_ver = subprocess.run([sys.executable, "-m", "rheon", "--version"], capture_output=True, text=True, env=env, check=True)
    assert rheon.__version__ in p_ver.stdout

    rng = np.random.default_rng(3)
    X = rng.standard_normal((120, 10))
    np.save(tmp_path / "x.npy", X)
    np.savez(tmp_path / "empty.npz")
    for argv in (
        ["fit", str(tmp_path / "x.npy"), "--out", str(tmp_path / "out.npz.gz")],
        ["fit", str(tmp_path / "x.npy"), "--out", "-"],
        ["fit", str(tmp_path / "x.npy"), "--save-model", "-"],
        ["fit", str(tmp_path / "x.npy"), "--time-col", "day"],
        ["fit", str(tmp_path / "empty.npz")],
        ["fit", str(tmp_path / "fake.pbx"), "--counts-layer", "counts"],
    ):
        pr = subprocess.run([sys.executable, "-m", "rheon"] + argv, capture_output=True, text=True, env=env, cwd=str(tmp_path))
        assert pr.returncode == 2 and "Traceback" not in pr.stderr
    assert not (tmp_path / "out.npz.gz.npz").exists() and not (tmp_path / "-.npz").exists() and not (tmp_path / "-").exists()

    for mat in (np.ones((1, 10)), np.ones((30, 1)), np.zeros((80, 30))):
        _, m_deg = embed_anndata(anndata.AnnData(X=mat.astype(np.float32)), device="cpu", random_state=0)
        assert m_deg.abstained_

    m_ok = Rheon(device="cpu", random_state=0).fit(X, root=0)
    with pytest.raises(ValueError, match="gene_names length"):
        m_ok.driver_genes(np.ones((120, 10)), gene_names=["G0", "G1"])
    with pytest.raises(ValueError, match="selects all"):
        Rheon(device="cpu", random_state=0).fit(X, root=np.ones(120, dtype=bool))
    with pytest.raises(ValueError, match="selects all"):
        Rheon(device="cpu", random_state=0).fit(X, root=np.arange(120))


def test_p2_1_pbx_deflate_bomb_and_trailing_bytes_rejected():
    """Deflate bombs expanding past raw_size and streams with trailing garbage raise PbxError."""
    co = zlib.compressobj(level=9, wbits=-15)
    bomb = co.compress(b"A" * 100_000) + co.flush()
    with pytest.raises(PbxError, match="exceeded declared directory size"):
        _decompress(bomb, CODEC_DEFLATE, 128)
    co2 = zlib.compressobj(level=6, wbits=-15)
    good = co2.compress(b"hello world") + co2.flush()
    with pytest.raises(PbxError):
        _decompress(good + b"GARBAGE", CODEC_DEFLATE, len(b"hello world"))


def test_r2_r3_anndata_edge_cases_rank_deficient_svd_pbx_guard_and_multicomp_cycles(tmp_path):
    """Verify X=None, dup var_names, backed='r', >500x500 zero-var & rank-deficient SVD, NaN, rep/pbx guards, and multi-component cycles."""
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")

    # 1. AnnData(X=None, obsm['X_pca']) & all-NaN adata.X with obsm['X_pca'] (zero RuntimeWarnings)
    ad_none = anndata.AnnData(
        obs=pd.DataFrame(index=[f"c{i}" for i in range(160)]),
        obsm={"X_pca": np.random.default_rng(0).standard_normal((160, 10))},
    )
    _, m_none = embed_anndata(ad_none, device="cpu", random_state=0)
    assert m_none.abstained_ and m_none.count_mode_ == "none"

    ad_allnan = anndata.AnnData(X=np.full((160, 10), np.nan, dtype=np.float32))
    ad_allnan.obsm["X_pca"] = np.random.default_rng(0).standard_normal((160, 10))
    _, m_an = embed_anndata(ad_allnan, device="cpu", random_state=0)
    assert m_an.abstained_

    # 2. Duplicate var_names: same-schema succeeds across save/load; permuted raises ValueError
    rgd = np.random.default_rng(42)
    n, g = 500, 80
    t = rgd.uniform(0.0, 1.0, n)
    Cd = sparse.csr_matrix(rgd.poisson(np.exp(3.0 * np.exp(-((t[:, None] - np.linspace(0, 1, g)[None, :]) / 0.25) ** 2))).astype(np.float32))
    vnames = [f"G{i % 40}" for i in range(g)]
    ad_tr = anndata.AnnData(X=Cd[:400]); ad_tr.var_names = vnames
    ad_q = anndata.AnnData(X=Cd[400:]); ad_q.var_names = vnames
    _, md = embed_anndata(ad_tr, root=int(np.argmin(t[:400])), device="cpu", random_state=0)
    ckpt = tmp_path / "md_dup.npz"
    md.save(ckpt)
    md2 = Rheon.load(ckpt)
    _, resd = transform_anndata(md2, ad_q, copy=True)
    assert float(spearmanr(t[400:], resd["pseudotime"])[0]) > 0.98
    with pytest.raises(ValueError, match="duplicate var_names"):
        transform_anndata(md2, ad_q[:, ::-1].copy(), copy=True)

    # 3. backed='r' query AnnData with copy=False
    ad_tr_u = anndata.AnnData(X=Cd[:400]); ad_q_u = anndata.AnnData(X=Cd[400:])
    _, mu = embed_anndata(ad_tr_u, root=int(np.argmin(t[:400])), device="cpu", random_state=0)
    ad_q_u.write_h5ad(tmp_path / "qb.h5ad")
    ad_qb = anndata.read_h5ad(tmp_path / "qb.h5ad", backed="r")
    try:
        with pytest.warns(UserWarning, match="backed='r'"):
            _, res_b = transform_anndata(mu, ad_qb, copy=False)
        assert float(spearmanr(t[400:], res_b["pseudotime"])[0]) > 0.98
    finally:
        ad_qb.file.close()

    # 4. >500x500 zero-variance AND numerical-rank-10 (< 50) matrices never hit ArpackError in AnnData or PBX
    X_id = np.tile(np.linspace(1.0, 10.0, 520, dtype=np.float32), (520, 1))
    _, m_id = embed_anndata(anndata.AnnData(X=X_id), device="cpu", random_state=0)
    assert m_id.abstained_
    sc_pbx, _ = _fit_pbx_pca(sparse.csr_matrix(X_id), [f"g{i}" for i in range(520)], is_counts=False)
    assert sc_pbx.shape[0] == 520 and np.all(sc_pbx == 0.0)

    U_lr = rgd.standard_normal((560, 8))
    V_lr = rgd.standard_normal((8, 560))
    X_lr = (U_lr @ V_lr).astype(np.float32)
    ad_lr = anndata.AnnData(X=X_lr)
    ad_lr.uns["log1p"] = {"base": None}
    embed_anndata(ad_lr, device="cpu", random_state=0)
    assert ad_lr.obsm["X_pca"].shape == (560, 50) and np.all(np.isfinite(ad_lr.obsm["X_pca"]))
    sc_lr, _ = _fit_pbx_pca(sparse.csr_matrix(X_lr), [f"g{i}" for i in range(560)], is_counts=False)
    assert sc_lr.shape == (560, 50) and np.all(np.isfinite(sc_lr))

    # 5. Non-finite adata.X raises explicit ValueError
    X_nan = X_id[:30, :30].copy(); X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        embed_anndata(anndata.AnnData(X=X_nan), device="cpu", random_state=0)

    # 6. mode='rep' refuses query lacking obsm['X_pca'] & PBX-fitted model refuses unaligned AnnData query
    rg = np.random.default_rng(19)
    X_tr = rg.standard_normal((160, 20))
    ad_rep = anndata.AnnData(X=np.abs(X_tr).astype(np.float32))
    ad_rep.obsm["X_pca"] = X_tr
    _, m_rep = embed_anndata(ad_rep, device="cpu", random_state=0)
    ad_q_no_pca = anndata.AnnData(X=np.abs(rg.standard_normal((50, 20))).astype(np.float32))
    with pytest.raises(ValueError, match="missing from query AnnData.obsm"):
        transform_anndata(m_rep, ad_q_no_pca, copy=True)

    m_pbx_sim = Rheon(device="cpu", random_state=0).fit(X_tr)
    m_pbx_sim._pbx_embed_ = {"mode": "latent", "dim": 20, "latent_fingerprint": "abc"}
    with pytest.raises(ValueError, match="fitted from a .pbx file"):
        transform_anndata(m_pbx_sim, ad_q_no_pca, copy=True)

    # 7. Multi-component pure cycle + Y-branch: pure-cycle cells stay at branch_labels_ == -1
    th = rg.uniform(0.0, 2.0 * np.pi, 900)
    X_cyc = np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th), np.zeros(900)])
    ny = 1000
    sy = rg.uniform(0.0, 1.0, ny)
    by = np.where(sy < 0.4, 0, rg.choice([1, 2], size=ny))
    yy = np.where(by == 0, rg.normal(0.0, 0.05, ny), np.where(by == 1, 1.8 * (sy - 0.4), -1.8 * (sy - 0.4)) + rg.normal(0.0, 0.05, ny))
    X_y = np.column_stack([3.0 * sy + 30.0, yy, np.zeros(ny)])
    Q, _ = np.linalg.qr(rg.standard_normal((15, 3)))
    X_both = np.vstack([X_cyc, X_y]) @ Q.T + rg.normal(0.0, 0.04, (1900, 15))
    mb = Rheon(device="cpu", random_state=0, n_threads=2).fit(X_both)
    assert mb.n_cycles_ >= 1 and mb.n_fates_ >= 2
    assert np.all(mb.fate_probs_[:900].sum(axis=1) == 0.0)
    assert np.all(mb.branch_labels_[:900] == -1)


def test_r4_fate_entropy_exact_parity_stripped_log1p_refusal_and_nonhvg_dup_guard(tmp_path):
    """Exact fate_entropy parity (fit == transform == CLI), stripped-uns log1p refusal, and full-panel duplicate var_name guard."""
    anndata = pytest.importorskip("anndata")
    rg = np.random.default_rng(77)

    # 1. Exact fate_entropy parity on 2-fate Y-branch AND abstained Gaussian null AND CLI npy->h5ad
    ny = 700
    s = rg.uniform(0.0, 1.0, ny)
    br = np.where(s < 0.4, 0, rg.choice([1, 2], size=ny))
    y = np.where(br == 0, rg.normal(0.0, 0.05, ny), np.where(br == 1, 1.8 * (s - 0.4), -1.8 * (s - 0.4)) + rg.normal(0.0, 0.05, ny))
    Q, _ = np.linalg.qr(rg.standard_normal((15, 3)))
    Xy = np.column_stack([3.0 * s, y, 0.3 * np.sin(3.0 * s)]) @ Q.T + rg.normal(0.0, 0.04, (ny, 15))
    ad_y = anndata.AnnData(X=np.abs(Xy).astype(np.float32))
    ad_y.obsm["X_pca"] = Xy
    ad_fit, m_y = embed_anndata(ad_y, root=int(np.argmin(s)), device="cpu", random_state=0, copy=True)
    ad_tr, _ = transform_anndata(m_y, ad_y, copy=True)
    fe_fit = ad_fit.obs["rheon_fate_entropy"].to_numpy()
    fe_tr = ad_tr.obs["rheon_fate_entropy"].to_numpy()
    assert m_y.n_fates_ == 2
    assert np.array_equal(np.isnan(fe_fit), np.isnan(fe_tr))
    fin = ~np.isnan(fe_fit)
    assert float(np.max(np.abs(fe_fit[fin] - fe_tr[fin]))) <= 1e-12

    # CLI npy -> h5ad matches identically
    env = {**os.environ, "PYTHONPATH": str(Path(rheon.__file__).resolve().parent.parent)}
    m_y.save(tmp_path / "my.npz")
    np.save(tmp_path / "xy.npy", Xy)
    subprocess.run(
        [sys.executable, "-m", "rheon", "transform", str(tmp_path / "my.npz"), str(tmp_path / "xy.npy"), "--out", str(tmp_path / "xy_out.h5ad")],
        capture_output=True, text=True, env=env, check=True,
    )
    ad_cli = anndata.read_h5ad(tmp_path / "xy_out.h5ad")
    fe_cli = ad_cli.obs["rheon_fate_entropy"].to_numpy()
    assert np.array_equal(np.isnan(fe_fit), np.isnan(fe_cli))
    assert float(np.max(np.abs(fe_fit[fin] - fe_cli[fin]))) <= 1e-12

    # Abstained null -> all NaN fate_entropy in BOTH embed_anndata and transform_anndata
    Xg = rg.standard_normal((160, 10))
    ad_g = anndata.AnnData(X=np.abs(Xg).astype(np.float32))
    ad_g.obsm["X_pca"] = Xg
    ad_gf, m_g = embed_anndata(ad_g, device="cpu", random_state=0, copy=True)
    ad_gt, _ = transform_anndata(m_g, ad_g, copy=True)
    assert np.all(np.isnan(ad_gf.obs["rheon_fate_entropy"])) and np.all(np.isnan(ad_gt.obs["rheon_fate_entropy"]))

    # 2. Already-logged query WITHOUT uns['log1p'] is detected and refused (both norm+log1p and plain log1p)
    n_c, g_c = 600, 160
    tc = rg.uniform(0.0, 1.0, n_c)
    rates = np.exp(3.0 * np.exp(-((tc[:, None] - np.linspace(0, 1, g_c)[None, :]) / 0.25) ** 2))
    depth = np.exp(rg.uniform(np.log(2.0), np.log(20.0), n_c))
    Cc = sparse.csr_matrix(rg.poisson(rates * depth[:, None]).astype(np.int32))
    _, m_c = embed_anndata(anndata.AnnData(X=Cc[:480]), root=int(np.argmin(tc[:480])), device="cpu", random_state=0)
    Cq = Cc[480:].toarray().astype(np.float32)
    rs = Cq.sum(axis=1, keepdims=True)
    Xq_nl = np.log1p(Cq * (1e4 / np.maximum(rs, 1.0))).astype(np.float32)
    with pytest.raises(ValueError, match="already log-transformed"):
        transform_anndata(m_c, anndata.AnnData(X=sparse.csr_matrix(Xq_nl)), copy=True)
    with pytest.raises(ValueError, match="already log-transformed"):
        transform_anndata(m_c, anndata.AnnData(X=sparse.csr_matrix(np.log1p(Cq).astype(np.float32))), copy=True)

    # 3. Duplicate non-HVG query gene names cannot inflate library-size panel or bypass truncated-panel check
    ad_q_dup_nonhvg = anndata.AnnData(X=sparse.hstack([Cc[480:, :10], sparse.csr_matrix(np.repeat(Cq[:, [15]], 100, axis=1))]).tocsr())
    ad_q_dup_nonhvg.var_names = [str(i) for i in range(10)] + ["15"] * 100
    with pytest.raises(ValueError, match="duplicate var_names"):
        transform_anndata(m_c, ad_q_dup_nonhvg, copy=True)
