"""Regression tests for the 4 verified P0 workflow blockers (CLI .h5ad, driver_genes scaling, embed_anndata contracts, n_threads scaling)."""
from __future__ import annotations

import gc
import os
import subprocess
import sys
import threading
import time
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import spearmanr

import rheon
from rheon import Rheon, embed_anndata


def _make_fork_pca(n: int = 450, d: int = 12, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_tr = n // 3
    n_a = n // 3
    n_b = n - n_tr - n_a
    s_tr = rng.uniform(0.0, 1.0, n_tr)
    s_a = rng.uniform(0.0, 1.5, n_a)
    s_b = rng.uniform(0.0, 1.5, n_b)
    z = np.vstack([
        np.column_stack([s_tr, rng.normal(0, 0.05, n_tr)]),
        np.column_stack([1.0 + s_a * 0.85, s_a * 0.75 + rng.normal(0, 0.05, n_a)]),
        np.column_stack([1.0 + s_b * 0.85, -s_b * 0.75 + rng.normal(0, 0.05, n_b)]),
    ])
    t = np.concatenate([s_tr, 1.0 + s_a, 1.0 + s_b])
    br = np.concatenate([np.zeros(n_tr, dtype=np.int64), np.ones(n_a, dtype=np.int64), np.full(n_b, 2, dtype=np.int64)])
    q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    x = z @ q.T + rng.normal(0.0, 0.04, (n, d))
    root_idx = int(np.argmin(t))
    return x, t, br, root_idx


def _rss_mb() -> float:
    if os.path.exists("/proc/self/status"):
        with open("/proc/self/status", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith("VmRSS:"):
                    return float(ln.split()[1]) / 1024.0
    return 0.0


# ---------------------------------------------------------------------------
# P0 #1: .h5ad CLI parity (counts, --time-col, --potency-col, barcode --root, --out out.h5ad)
# ---------------------------------------------------------------------------
def test_p0_1_cli_h5ad_fit_and_transform_roundtrip(tmp_path):
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")

    rng = np.random.default_rng(2026)
    x_pca, t_true, br, root_idx = _make_fork_pca(n=360, d=10, seed=11)
    n, g = len(x_pca), 80
    barcodes = [f"AAAC_{i:04d}-1" for i in range(n)]
    raw_counts = sp.csr_matrix(rng.poisson(4.0, size=(n, g)).astype(np.int32))
    ad_in = anndata.AnnData(
        X=raw_counts.astype(np.float32),
        obs=pd.DataFrame(
            {
                "day": np.floor(t_true * 3.0).astype(np.float64),
                "potency": (1.0 - t_true / t_true.max()).astype(np.float64),
                "cell_type": np.where(br == 0, "Stem", np.where(br == 1, "LineageA", "LineageB")),
            },
            index=barcodes,
        ),
    )
    ad_in.layers["counts"] = raw_counts
    ad_in.obsm["X_pca"] = x_pca

    p_in = tmp_path / "traj.h5ad"
    p_out = tmp_path / "res.h5ad"
    p_mod = tmp_path / "model.npz"
    p_qout = tmp_path / "query_res.h5ad"
    ad_in.write_h5ad(p_in)

    env = {**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(rheon.__file__))}
    proc = subprocess.run(
        [
            sys.executable, "-m", "rheon", "fit", str(p_in),
            "--root", barcodes[root_idx],
            "--time-col", "day",
            "--potency-col", "potency",
            "--threads", "2",
            "--device", "cpu",
            "--save-model", str(p_mod),
            "--out", str(p_out),
        ],
        capture_output=True, text=True, env=env,
    )
    assert proc.returncode == 0, f"CLI fit failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    ad_res = anndata.read_h5ad(p_out)
    assert "rheon_pseudotime" in ad_res.obs
    assert "rheon_root_distance" in ad_res.obs
    assert "rheon_transition" in ad_res.obsp
    assert ad_res.uns["rheon"]["count_mode"] == "raw_int"
    assert ad_res.uns["rheon"]["counts_source"] == "layers['counts']"
    assert not bool(ad_res.uns["rheon"]["summary"]["abstained"])

    # Depth-null .h5ad must preserve raw counts and abstain via CLI
    u = np.linspace(0.0, 1.0, 500)
    L = 500.0 * (20.0 ** u)
    p_g = rng.dirichlet(np.full(200, 0.5))
    c_null = sp.csr_matrix(rng.poisson(np.outer(L, p_g)).astype(np.int32))
    rs = np.asarray(c_null.sum(axis=1)).ravel().astype(np.float64)
    x_nl = np.log1p((sp.diags(1e4 / np.maximum(rs, 1.0)) @ c_null.astype(np.float64)).toarray())
    xc = x_nl - x_nl.mean(axis=0, keepdims=True)
    U, sv, _ = np.linalg.svd(xc, full_matrices=False)
    ad_null = anndata.AnnData(X=x_nl.astype(np.float32))
    ad_null.layers["counts"] = c_null
    ad_null.obsm["X_pca"] = U[:, :15] * sv[:15]
    p_null_in = tmp_path / "null.h5ad"
    p_null_out = tmp_path / "null_res.h5ad"
    ad_null.write_h5ad(p_null_in)
    proc_null = subprocess.run(
        [sys.executable, "-m", "rheon", "fit", str(p_null_in), "--device", "cpu", "--out", str(p_null_out)],
        capture_output=True, text=True, env=env,
    )
    assert proc_null.returncode == 0, proc_null.stderr
    ad_null_res = anndata.read_h5ad(p_null_out)
    assert ad_null_res.uns["rheon"]["count_mode"] == "raw_int"
    assert bool(ad_null_res.uns["rheon"]["summary"]["abstained"]) is True

    # CLI transform writing .h5ad
    proc_tr = subprocess.run(
        [sys.executable, "-m", "rheon", "transform", str(p_mod), str(p_in), "--out", str(p_qout)],
        capture_output=True, text=True, env=env,
    )
    assert proc_tr.returncode == 0, proc_tr.stderr
    ad_q = anndata.read_h5ad(p_qout)
    assert "rheon_pseudotime" in ad_q.obs
    assert "rheon_p_id" in ad_q.obs


# ---------------------------------------------------------------------------
# P0 #2: driver_genes landmark-aggregated O(nnz) memory & speed without O(N*G) densification
# ---------------------------------------------------------------------------
def test_p0_2_driver_genes_scales_without_dense_nx_g_oom_and_keeps_invariants(tmp_path):
    """model.driver_genes(X_sparse) uses trajectory landmarks so 20k x 4k sparse runs fast with bounded RSS."""
    rng = np.random.default_rng(77)
    n, g = 20_000, 4_000
    # Construct synthetic fitted model state directly on a branching trajectory (fast setup)
    x_small, t_small, br_small, r_small = _make_fork_pca(n=450, d=10, seed=7)
    m_small = Rheon(device="cpu", random_state=0).fit(x_small, root=r_small)
    assert m_small.n_fates_ == 2

    # Build a 20k-cell model-like fitted Rheon by tiling active states smoothly for driver_genes stress
    phi = np.linspace(0.0, 1.0, n)
    branch = rng.choice([-1.0, 1.0], size=n)
    q0 = 1.0 / (1.0 + np.exp(-4.0 * branch * np.maximum(phi - 0.3, 0.0)))
    F = np.column_stack([q0, 1.0 - q0])

    # Create a lightweight fitted Rheon wrapper with 20k cells (tests model.driver_genes path directly)
    m_big = Rheon(device="cpu", random_state=0)
    m_big._projection = m_small._projection
    m_big.is_fitted_ = True
    m_big.pseudotime_ = phi
    m_big._driver_clock_ = phi
    m_big.fate_probs_ = F
    m_big.n_fates_ = 2

    # Build 20k x 4k sparse matrix (~2% density) with 5 true switch genes + 5 pan-lineage genes + 3990 null genes
    # Dense 20k x 4k x 8 bytes = 640 MB per array (2 arrays = 1.28 GB); O(N^2 * G) would hang!
    nnz_per_row = 80
    rows = np.repeat(np.arange(n, dtype=np.int32), nnz_per_row)
    cols = rng.integers(10, g, size=n * nnz_per_row, dtype=np.int32)
    vals = rng.exponential(1.0, size=n * nnz_per_row).astype(np.float32)
    X_sp = sp.csr_matrix((vals, (rows, cols)), shape=(n, g))
    # Inject 5 true bifurcation switch genes (cols 0..4) and 5 pan-lineage maturation genes (cols 5..9)
    sig_cols = np.zeros((n, 10), dtype=np.float32)
    dz = (q0 * (1.0 - q0)).astype(np.float32)
    for j in range(5):
        sig_cols[:, j] = np.maximum(0.0, 2.0 + 4.0 * branch * dz + rng.normal(0.0, 0.4, n)).astype(np.float32)
    for j in range(5, 10):
        sig_cols[:, j] = np.maximum(0.0, 3.0 * np.tanh(4.0 * (phi - 0.5)) + 3.0 + rng.normal(0.0, 0.4, n)).astype(np.float32)
    X_sp = sp.hstack([sp.csr_matrix(sig_cols), X_sp[:, 10:]], format="csr")

    gc.collect()
    rss0 = _rss_mb()
    t0 = time.perf_counter()
    res = m_big.driver_genes(X_sp, top_n=10)
    wall = time.perf_counter() - t0
    rss1 = _rss_mb()

    # Must NOT allocate 2 * 640 MB = 1.28 GB dense arrays, and must NOT run O(N^2 * G) matmul!
    assert wall < 5.0, f"driver_genes on 20k x 4k took {wall:.2f}s (expected < 5s)"
    assert (rss1 - rss0) < 400.0, f"driver_genes extra RSS {rss1 - rss0:.1f} MB exceeded 400 MB"
    # True switch genes 0..4 must be strongly significant while null + pan-lineage genes maintain BH FDR <= 0.05
    assert np.all(res["q_values"][:5, 0] < 1e-3), f"Missed true switch genes: {res['q_values'][:5, 0]}"
    assert float(np.mean(res["q_values"][5:, 0] < 0.05)) <= 0.05

    # Exact row-permutation invariance when landmark aggregation is active
    perm = rng.permutation(n)
    m_perm = Rheon(device="cpu", random_state=0)
    m_perm._projection = m_small._projection
    m_perm.is_fitted_ = True
    m_perm.pseudotime_ = phi[perm]
    m_perm._driver_clock_ = phi[perm]
    m_perm.fate_probs_ = F[perm]
    m_perm.n_fates_ = 2
    res_perm = m_perm.driver_genes(X_sp[perm], top_n=10)
    np.testing.assert_allclose(res_perm["scores"], res["scores"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_perm["p_values"], res["p_values"], rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# P0 #3: embed_anndata (no double-log, negative X, backed="r" warn, obsp transition, named fates, uns["iroot"])
# ---------------------------------------------------------------------------
def test_p0_3_embed_anndata_no_double_log_and_scaled_x():
    anndata = pytest.importorskip("anndata")
    sc = pytest.importorskip("scanpy")

    rng = np.random.default_rng(99)
    n, g = 240, 120
    t = np.linspace(0.0, 1.0, n)
    # Build raw counts along a 1D trajectory
    rates = np.exp(np.outer(t, rng.normal(0.0, 1.2, g)) + rng.normal(0.5, 0.3, g)[None, :])
    raw = sp.csr_matrix(rng.poisson(rates * 2.0).astype(np.float32))

    # Pre-normalized log1p AnnData (WITHOUT X_pca), both with and without uns["log1p"]
    ad_pre = anndata.AnnData(X=raw.copy())
    sc.pp.normalize_total(ad_pre, target_sum=1e4)
    sc.pp.log1p(ad_pre)

    # Reference PCA directly on already-log1p X (NO double log1p!)
    ad_ref = ad_pre.copy()
    sc.tl.pca(ad_ref, n_comps=50, random_state=0)
    pca_expected = np.asarray(ad_ref.obsm["X_pca"])

    # Case A: uns["log1p"] present
    ad_a = ad_pre.copy()
    embed_anndata(ad_a, root=0, embedding_key=None, device="cpu", random_state=0)
    np.testing.assert_allclose(ad_a.obsm["X_pca"], pca_expected, rtol=1e-5, atol=1e-5)

    # Case B: uns["log1p"] stripped (must still detect log1p and NOT double-log!)
    ad_b = ad_pre.copy()
    ad_b.uns.pop("log1p", None)
    embed_anndata(ad_b, root=0, embedding_key=None, device="cpu", random_state=0)
    np.testing.assert_allclose(ad_b.obsm["X_pca"], pca_expected, rtol=1e-5, atol=1e-5)

    # Case C: negative z-scored expression matrix without X_pca (must not inject NaNs!)
    x_dense = ad_pre.X.toarray()
    x_z = (x_dense - x_dense.mean(axis=0)) / (x_dense.std(axis=0) + 1e-6)
    ad_z = anndata.AnnData(X=x_z.astype(np.float32))
    embed_anndata(ad_z, root=0, embedding_key=None, device="cpu", random_state=0)
    assert np.all(np.isfinite(ad_z.obsm["X_pca"]))


def test_p0_3_embed_anndata_backed_warn_transition_named_fates_and_iroot(tmp_path):
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")

    x_pca, t_true, br, root_idx = _make_fork_pca(n=360, d=10, seed=19)
    n = len(x_pca)
    barcodes = [f"BC_{i:04d}" for i in range(n)]
    ctypes = np.where(br == 0, "Prog", np.where(br == 1, "Erythroid", "Myeloid"))

    ad = anndata.AnnData(
        X=np.zeros((n, 4), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ctypes}, index=barcodes),
    )
    ad.obsm["X_pca"] = x_pca
    ad.uns["iroot"] = root_idx

    # 1. uns["iroot"] honored automatically when root=None
    ad_out, m_iroot = embed_anndata(ad, copy=True, embedding_key=None, device="cpu", random_state=0)
    _, m_expl = embed_anndata(ad, root=root_idx, copy=True, embedding_key=None, device="cpu", random_state=0)
    assert "rheon_root_distance" in ad_out.obs
    assert m_iroot.root_ == root_idx
    np.testing.assert_allclose(m_iroot.pseudotime_, m_expl.pseudotime_, rtol=0.0, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(m_iroot.root_distance_, m_expl.root_distance_, rtol=0.0, atol=0.0, equal_nan=True)

    # 2. obsp["rheon_transition"] exported, CSR, non-negative, strictly row-stochastic, and forward-directed
    assert "rheon_transition" in ad_out.obsp
    P = ad_out.obsp["rheon_transition"]
    assert sp.issparse(P) and P.shape == (n, n)
    assert np.all(np.isfinite(P.data)) and np.all(P.data >= 0.0)
    row_sums = np.asarray(P.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums, np.ones(n), rtol=0.0, atol=1e-12)
    pt = m_iroot.pseudotime_
    assert float(np.mean((P @ pt) - pt)) > 0.0, "rheon_transition should bias forward along pseudotime"

    # 3. Named fate probabilities DataFrame + uns["rheon"]["fate_names"]
    fp = ad_out.obsm["rheon_fate_probs"]
    assert isinstance(fp, pd.DataFrame), f"Expected DataFrame for rheon_fate_probs, got {type(fp)}"
    assert "fate_names" in ad_out.uns["rheon"]
    assert list(fp.columns) == list(ad_out.uns["rheon"]["fate_names"])
    assert len(fp.columns) == m_iroot.n_fates_
    # With root_cluster_key / cluster_key, terminal names reflect cluster annotations
    ad_cl, _ = embed_anndata(
        ad, root="Prog", root_cluster_key="cell_type", copy=True, embedding_key=None, device="cpu", random_state=0,
    )
    cl_names = list(ad_cl.obsm["rheon_fate_probs"].columns)
    assert any("Erythroid" in nm for nm in cl_names) and any("Myeloid" in nm for nm in cl_names)

    # 4. HDF5 round-trip preserves obsp["rheon_transition"] and named fate DataFrame
    fp_h5 = tmp_path / "rt.h5ad"
    ad_out.write_h5ad(fp_h5)
    ad_rt = anndata.read_h5ad(fp_h5)
    assert "rheon_transition" in ad_rt.obsp
    assert list(ad_rt.obsm["rheon_fate_probs"].columns) == list(fp.columns)

    # 5. backed="r" must emit an explicit UserWarning instead of silently returning unmodified AnnData
    ad_backed = anndata.read_h5ad(fp_h5, backed="r")
    try:
        with pytest.warns(UserWarning, match="backed"):
            embed_anndata(ad_backed, embedding_key=None, device="cpu", random_state=0)
    finally:
        ad_backed.file.close()


# ---------------------------------------------------------------------------
# P0 #4: n_threads control, bounded active threads, bit-exact invariance
# ---------------------------------------------------------------------------
def test_p0_4_n_threads_control_bounded_threads_and_bit_exact():
    x_pca, _, _, root_idx = _make_fork_pca(n=600, d=12, seed=31)

    with pytest.raises((ValueError, TypeError)):
        Rheon(n_threads=0)
    with pytest.raises((ValueError, TypeError)):
        Rheon(n_threads=-2)
    with pytest.raises((ValueError, TypeError)):
        Rheon(n_threads=True)

    m1 = Rheon(device="cpu", random_state=0, n_threads=1).fit(x_pca, root=root_idx)
    m4 = Rheon(device="cpu", random_state=0, n_threads=4).fit(x_pca, root=root_idx)
    for attr in ("evidence_", "pseudotime_", "root_distance_", "fate_probs_", "cyclic_phase_"):
        np.testing.assert_array_equal(getattr(m1, attr), getattr(m4, attr))

    # Active Rheon helper threads must stay strictly <= n_threads - 1
    rheon_threads = [t for t in threading.enumerate() if "rheon" in t.name]
    assert len(rheon_threads) <= 3, f"Expected <= 3 helper threads for n_threads=4, got {len(rheon_threads)}"


def test_p0_regressions_errstate_pool_cap_backed_copy_and_tables_parity(tmp_path):
    """Regression tests for threading errstate, default-mode nested pool_cap,
    backed='r' with copy=True, and exact nt=1 vs nt>1 parity in tables.products/norms/beside."""
    anndata = pytest.importorskip("anndata")
    src_root = os.path.dirname(os.path.dirname(rheon.__file__))

    # 1. Pre-import np.seterr(divide="raise") must propagate into workers in both share() and share_tasks()
    proc_err = subprocess.run(
        [
            sys.executable,
            "-c",
            "import time, numpy as np\n"
            "np.seterr(divide='raise')\n"
            "from rheon.device import share, share_tasks, thread_scope\n"
            "with thread_scope(4):\n"
            "    r1 = share(lambda i: (time.sleep(0.02), np.geterr()['divide'])[1], range(4))\n"
            "    r2 = []\n"
            "    share_tasks(lambda i: (time.sleep(0.02), r2.append(np.geterr()['divide'])), list(range(4)))\n"
            "assert all(x == 'raise' for x in r1), f'share missed pre-import errstate: {r1}'\n"
            "assert all(x == 'raise' for x in r2), f'share_tasks missed pre-import errstate: {r2}'\n",
        ],
        env={**os.environ, "PYTHONPATH": src_root},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_err.returncode == 0, f"Pre-import np.seterr failed:\n{proc_err.stderr}"

    # 2. Under default n_threads=None (OMP_NUM_THREADS=4), share(..., sub_threads=2) preserves full pool_cap=4
    proc_cap = subprocess.run(
        [
            sys.executable,
            "-c",
            "import threading, time\n"
            "from rheon.device import share\n"
            "def outer(_):\n"
            "    tids = set(share(lambda j: (time.sleep(0.03), threading.get_ident())[1], range(4)))\n"
            "    return len(tids)\n"
            "counts = share(outer, (0, 1), None, sub_threads=2)\n"
            "assert max(counts) >= 2, f'nested sub_threads starved under n_threads=None: {counts}'\n",
        ],
        env={**os.environ, "OMP_NUM_THREADS": "4", "PYTHONPATH": src_root},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_cap.returncode == 0, f"Default n_threads=None nested pool_cap failed:\n{proc_cap.stderr}"

    # 3. embed_anndata(ad_backed, copy=True) must load into memory instead of raising ValueError
    x_pca, _, _, root_idx = _make_fork_pca(n=180, d=8, seed=31)
    ad = anndata.AnnData(X=x_pca.astype(np.float32))
    ad.obsm["X_pca"] = x_pca
    p_backed = tmp_path / "backed_copy.h5ad"
    ad.write_h5ad(p_backed)
    ad_b = anndata.read_h5ad(p_backed, backed="r")
    try:
        ad_mem, _ = embed_anndata(ad_b, root=root_idx, copy=True, device="cpu", n_threads=2)
        assert not getattr(ad_mem, "isbacked", False)
        assert "rheon_pseudotime" in ad_mem.obs
        assert "rheon_transition" in ad_mem.obsp
    finally:
        ad_b.file.close()

    # 4. tables.products / norms / beside above CACHE_BYTES are 0-ULP identical between nt=1 and nt=4
    from rheon import tables
    from rheon.device import thread_scope
    rng = np.random.default_rng(123)
    X_big = rng.standard_normal((12_000, 50))
    A_big = rng.standard_normal((50, 4))
    axis = rng.standard_normal(50)
    axis /= np.linalg.norm(axis)
    center = X_big.mean(axis=0)
    with thread_scope(1):
        p1 = tables.products(X_big, A_big)
        n1 = tables.norms(X_big, center=center)
        b1 = tables.beside(X_big, axis, center)
    with thread_scope(4):
        p4 = tables.products(X_big, A_big)
        n4 = tables.norms(X_big, center=center)
        b4 = tables.beside(X_big, axis, center)
    np.testing.assert_array_equal(p1, p4)
    np.testing.assert_array_equal(n1, n4)
    np.testing.assert_array_equal(b1, b4)


def test_p0_worker_pool_clean_atexit_shutdown():
    """Persistent worker threads (both idle and in-flight busy) exit cleanly via natural atexit shutdown."""
    src_root = os.path.dirname(os.path.dirname(rheon.__file__))
    # 1. Natural LIFO atexit probe registered BEFORE `import rheon` verifies atexit.register(_shutdown_pool) runs automatically
    proc_atexit = subprocess.run(
        [
            sys.executable,
            "-c",
            "import atexit, threading, numpy as np\n"
            "def _check_zero_workers():\n"
            "    rem = [t for t in threading.enumerate() if t.name.startswith('rheon.device')]\n"
            "    assert len(rem) == 0, f'atexit left workers alive: {rem}'\n"
            "    print('NATURAL_ATEXIT_OK')\n"
            "atexit.register(_check_zero_workers)\n"
            "from rheon import Rheon\n"
            "Rheon(device='cpu', random_state=0, n_threads=4).fit(np.random.default_rng(0).standard_normal((120, 6)))\n"
            "assert len([t for t in threading.enumerate() if t.name.startswith('rheon.device')]) >= 1\n",
        ],
        env={**os.environ, "OMP_NUM_THREADS": "4", "PYTHONPATH": src_root},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_atexit.returncode == 0, f"Natural atexit failed ({proc_atexit.returncode}):\n{proc_atexit.stderr}"
    assert "NATURAL_ATEXIT_OK" in proc_atexit.stdout
    assert "Exception ignored" not in proc_atexit.stderr
    assert "TypeError" not in proc_atexit.stderr

    # 2. Busy-worker shutdown: in-flight workers finishing after _shutdown_pool() must exit rather than deadlock
    proc_busy = subprocess.run(
        [
            sys.executable,
            "-c",
            "import threading, time\n"
            "from rheon import device\n"
            "started = threading.Barrier(4)\n"
            "release = threading.Event()\n"
            "def work(_):\n"
            "    started.wait(timeout=5.0)\n"
            "    release.wait(timeout=5.0)\n"
            "    return 1\n"
            "holder = threading.Thread(target=lambda: device.share(work, range(4)))\n"
            "holder.start()\n"
            "time.sleep(0.05)\n"
            "device._shutdown_pool()\n"
            "release.set()\n"
            "holder.join(timeout=5.0)\n"
            "assert not holder.is_alive()\n"
            "for _ in range(50):\n"
            "    rem = [t for t in threading.enumerate() if t.name.startswith('rheon.device')]\n"
            "    if not rem:\n"
            "        break\n"
            "    time.sleep(0.02)\n"
            "assert len(rem) == 0, f'Busy workers leaked after shutdown: {rem}'\n"
            "print('BUSY_SHUTDOWN_OK')\n",
        ],
        env={**os.environ, "OMP_NUM_THREADS": "4", "PYTHONPATH": src_root},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_busy.returncode == 0, f"Busy-worker shutdown failed ({proc_busy.returncode}):\n{proc_busy.stderr}"
    assert "BUSY_SHUTDOWN_OK" in proc_busy.stdout
