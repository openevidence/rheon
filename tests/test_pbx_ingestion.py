"""Self-contained CI test suite for frozen-contract PBX v1 (.pbx) ingestion, CLI, and shift-anchor shift invariance."""
from __future__ import annotations

import base64
import json
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import rheon
from rheon._pbx import (
    CODEC_DEFLATE,
    CODEC_NONE,
    ESCAPE,
    HEADER,
    HEADER_LENGTH,
    HELD_BACK_BLOCKS,
    MAGIC,
    PbxError,
    PbxReader,
    is_pbx_source,
    read_pbx,
    read_pbx_manifest,
)


def _shuffle(arr: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(arr).view(np.uint8)
    w = arr.dtype.itemsize
    if w == 1:
        return raw.tobytes()
    return np.ascontiguousarray(raw.reshape(-1, w).T).tobytes()


def _encode_shard(indptr: np.ndarray, indices: np.ndarray, values: np.ndarray, width: int, lut: np.ndarray) -> bytes:
    rows = len(indptr) - 1
    sizes = np.diff(indptr).astype("<u4")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    idx_u = indices.astype(dt)
    gaps = np.empty_like(idx_u)
    if idx_u.size:
        gaps[0] = idx_u[0]
        gaps[1:] = idx_u[1:] - idx_u[:-1]
    val_map = {float(v): i for i, v in enumerate(lut) if i < ESCAPE}
    codes = np.empty(values.size, dtype=np.uint8)
    escapes = []
    for i, v in enumerate(values.astype(np.float32)):
        c = val_map.get(float(v))
        if c is None:
            codes[i] = ESCAPE
            escapes.append(float(v))
        else:
            codes[i] = c
    parts = [_shuffle(sizes), _shuffle(gaps), codes.tobytes()]
    if escapes:
        parts.append(_shuffle(np.asarray(escapes, dtype="<f4")))
    return b"".join(parts)


def _write_synthetic_pbx(
    path: Path,
    counts: sparse.csr_matrix,
    *,
    latent: np.ndarray | None = None,
    barcodes: list[str] | None = None,
    gene_names: list[str] | None = None,
    gene_ids: list[str] | None = None,
    clusters: np.ndarray | None = None,
    n_umis: np.ndarray | None = None,
    meta: dict | None = None,
    extra_blocks: list[tuple[str, list[tuple[str, str, Any, str | None]], dict]] | None = None,
) -> Path:
    n_cells, n_genes = counts.shape
    csr = counts.tocsr().astype(np.float32)
    csr.sort_indices()
    csc = csr.tocsc()
    csc.sort_indices()

    lut = np.arange(0, 64, dtype="<f4")
    data_chunks: list[bytes] = []
    data_pos = 0

    def _add_blob(raw: bytes, codec: int = CODEC_DEFLATE) -> tuple[int, int, int, int]:
        nonlocal data_pos
        if codec == CODEC_DEFLATE:
            comp = zlib.compressobj(level=6, wbits=-15)
            packed = comp.compress(raw) + comp.flush()
        else:
            packed = raw
        off = data_pos
        data_chunks.append(packed)
        data_pos += len(packed)
        return off, len(packed), len(raw), zlib.crc32(packed) & 0xFFFFFFFF

    blocks = []

    def _add_block(name: str, arrays_spec: list[tuple[str, str, Any, str | None]], extra: dict | None = None):
        buf = bytearray()
        arr_meta = []
        for aname, dtype_s, val, flt in arrays_spec:
            at = len(buf)
            if dtype_s == "utf8":
                raw_a = "\n".join(val).encode("utf-8") if len(val) else b""
                shape = [len(val)]
            else:
                arr = np.asarray(val, dtype=np.dtype({"f32": "<f4", "f64": "<f8", "u8": "|u1", "i32": "<i4"}[dtype_s]))
                raw_a = _shuffle(arr) if flt == "shuffle" else arr.tobytes()
                shape = list(arr.shape)
            buf.extend(raw_a)
            entry = {"name": aname, "dtype": dtype_s, "shape": shape, "at": at, "bytes": len(raw_a)}
            if flt:
                entry["filter"] = flt
            arr_meta.append(entry)
        off, sz, raw_len, crc = _add_blob(bytes(buf), CODEC_DEFLATE)
        b_doc = {"name": name, "offset": off, "size": sz, "raw": raw_len, "codec": CODEC_DEFLATE, "crc": crc, "arrays": arr_meta}
        if extra:
            b_doc.update(extra)
        blocks.append(b_doc)

    bc = barcodes if barcodes is not None else [f"cell_{i}" for i in range(n_cells)]
    gn = gene_names if gene_names is not None else [f"gene_{j}" for j in range(n_genes)]
    gi = gene_ids if gene_ids is not None else [f"ENSG{j:06d}" for j in range(n_genes)]
    _add_block("cell/barcode", [("barcode", "utf8", bc, None)])
    _add_block("gene/name", [("name", "utf8", gn, None)])
    _add_block("gene/id", [("id", "utf8", gi, None)])
    if clusters is not None:
        _add_block("cell/cluster", [("cluster", "u8", clusters.astype(np.uint8), None)], {"categories": [f"c{k}" for k in range(int(clusters.max()) + 1)]})
    if n_umis is not None:
        _add_block("cell/n_umis", [("n_umis", "f32", n_umis.astype(np.float32), "shuffle")])
    if latent is not None:
        _add_block("latent", [("latent", "f32", latent.astype(np.float32), "shuffle")])
    for eb_name, eb_arrays, eb_extra in (extra_blocks or []):
        _add_block(eb_name, eb_arrays, eb_extra)

    c_width = 2 if n_genes < 65535 else 4
    c_raw = _encode_shard(csr.indptr, csr.indices, csr.data, c_width, lut)
    c_off, c_sz, c_raw_len, c_crc = _add_blob(c_raw, CODEC_DEFLATE)

    g_width = 2 if n_cells < 65535 else 4
    g_raw = _encode_shard(csc.indptr, csc.indices, csc.data, g_width, lut)
    g_off, g_sz, g_raw_len, g_crc = _add_blob(g_raw, CODEC_DEFLATE)

    directory = {
        "meta": meta or {"modality": "rna", "matrix": "raw counts"},
        "blocks": blocks,
        "counts": {
            "dictionary": base64.b64encode(lut.tobytes()).decode("ascii"),
            "cells": {"start": [0, n_cells], "offset": [c_off], "size": [c_sz], "raw": [c_raw_len], "crc": [c_crc], "values": [int(csr.nnz)], "index_width": c_width, "codec": CODEC_DEFLATE},
            "genes": {"start": [0, n_genes], "offset": [g_off], "size": [g_sz], "raw": [g_raw_len], "crc": [g_crc], "values": [int(csc.nnz)], "index_width": g_width, "codec": CODEC_DEFLATE},
        },
    }
    dir_raw = json.dumps(directory).encode("utf-8")
    comp = zlib.compressobj(level=6, wbits=-15)
    dir_packed = comp.compress(dir_raw) + comp.flush()
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    dir_offset = HEADER_LENGTH
    data_offset = dir_offset + len(dir_packed)
    body = b"".join(data_chunks)
    file_length = data_offset + len(body)
    front_length = min(file_length, data_offset)
    flags = 4 if latent is not None else 0
    hdr_wo_crc = HEADER.pack(
        MAGIC, 1, 0, flags, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_length, front_length, 0,
    )[: HEADER_LENGTH - 4]
    hdr_crc = zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF
    header = hdr_wo_crc + struct.pack("<I", hdr_crc)
    path.write_bytes(header + dir_packed + body)
    return path


def test_pbx_latent_fit_transform_save_load_and_gene_fallback(tmp_path):
    rng = np.random.default_rng(7)
    n, g = 240, 80
    t = rng.uniform(0.0, 1.0, n)
    lat = np.column_stack([3.0 * t, np.sin(2.0 * np.pi * t), rng.normal(0.0, 0.1, (n, 4))]).astype(np.float32)
    centers = np.linspace(0.0, 1.0, g)
    rates = 1.0 + 10.0 * np.exp(-((t[:, None] - centers[None, :]) / 0.25) ** 2)
    C = sparse.csr_matrix(rng.poisson(rates).astype(np.float32))
    p_train = _write_synthetic_pbx(tmp_path / "train.pbx", C, latent=lat, clusters=(t > 0.5).astype(np.uint8), n_umis=np.asarray(C.sum(axis=1)).ravel())

    assert is_pbx_source(p_train)
    with PbxReader(p_train) as r:
        c_cells = r.read_counts_csr(force_gene_fallback=False)
        c_genes = r.read_counts_csr(force_gene_fallback=True)
        assert float(np.max(np.abs((c_cells - c_genes).toarray()))) == 0.0

    m_pbx = rheon.Rheon(device="cpu", random_state=0).fit(p_train, root="cell_0")
    m_arr = rheon.Rheon(device="cpu", random_state=0).fit(lat.astype(np.float64), counts=C, root=0)
    assert not m_pbx.abstained_
    assert float(np.max(np.abs(m_pbx.pseudotime_ - m_arr.pseudotime_))) == 0.0
    assert float(np.max(np.abs(m_pbx.root_distance_ - m_arr.root_distance_))) == 0.0

    mp = tmp_path / "model.npz"
    m_pbx.save(mp)
    m_ld = rheon.Rheon.load(mp)
    tr_pbx = m_ld.transform(p_train)
    tr_arr = m_arr.transform(lat.astype(np.float64))
    assert float(np.max(np.abs(tr_pbx["pseudotime"] - tr_arr["pseudotime"]))) == 0.0


def test_pbx_counts_only_reordered_genes_and_em_fractional_rounding_contract(tmp_path):
    rng = np.random.default_rng(11)
    n, g = 220, 60
    t = rng.uniform(0.0, 1.0, n)
    centers = np.linspace(0.0, 1.0, g)
    rates = 1.0 + 12.0 * np.exp(-((t[:, None] - centers[None, :]) / 0.22) ** 2)
    C_int = rng.poisson(rates).astype(np.float32)
    # 1. Mild EM fractional noise (<= 1% mass in <= 0.5): must round via np.rint -> count_mode_ == "raw_int"
    C_mild = C_int.copy()
    C_mild[C_mild > 0] -= 0.02  # tests that floor/astype(int) is NEVER used!
    p_train = _write_synthetic_pbx(tmp_path / "mild.pbx", sparse.csr_matrix(C_mild), gene_ids=[f"G{j}" for j in range(g)])
    # Reversed gene order query: matching strictly by gene ID must match original order!
    rev = np.arange(g)[::-1]
    p_query = _write_synthetic_pbx(tmp_path / "query_rev.pbx", sparse.csr_matrix(C_mild[:40, rev]), gene_ids=[f"G{j}" for j in rev])

    m = rheon.Rheon(device="cpu", random_state=0).fit(p_train, root=int(np.argmin(t)))
    assert not m.abstained_
    assert m.count_mode_ == "raw_int"
    mp = tmp_path / "m_pca.npz"
    m.save(mp)
    m_ld = rheon.Rheon.load(mp)
    tr_orig = m_ld.transform(p_train)
    tr_rev = m_ld.transform(p_query)
    assert float(np.max(np.abs(tr_rev["pseudotime"] - tr_orig["pseudotime"][:40]))) < 1e-11

    # 2. Heavy fractional mass (> 1% mass in <= 0.5): per PBX_METHOD_CONTRACT.md, must skip integer count mode!
    C_heavy = sparse.csr_matrix(np.full((n, g), 0.25, dtype=np.float32))
    p_heavy = _write_synthetic_pbx(tmp_path / "heavy_frac.pbx", C_heavy)
    m_h = rheon.Rheon(device="cpu", random_state=0).fit(p_heavy)
    assert m_h.count_mode_ == "none"


def test_pbx_contract_strips_held_back_blocks_maps_svg_preserves_proteomics_nan_and_manifest_mask(tmp_path):
    rng = np.random.default_rng(19)
    n, g = 40, 20
    C = sparse.csr_matrix(rng.uniform(0.5, 5.0, (n, g)).astype(np.float32) * (rng.random((n, g)) < 0.6))
    barcodes = [f"BC_{i:03d}" for i in range(n)]
    n_umis = np.arange(100, 100 + n, dtype=np.float32)

    # Include BOTH cell/-prefixed and unprefixed held-back blocks + gene/svg + meta.flow + meta.tools.rheon!
    held_extras = []
    for hb in sorted(HELD_BACK_BLOCKS):
        held_extras.append((hb, [("v", "f32", np.zeros(n, dtype=np.float32), None)], {}))
    held_extras.append((
        "gene/svg",
        [("qval", "f32", np.linspace(0.0, 1.0, g, dtype=np.float32), None), ("category", "u8", np.arange(g, dtype=np.uint8) % 3, None)],
        {"categories": ["strong", "moderate", "none"]},
    ))
    p_prot = _write_synthetic_pbx(
        tmp_path / "prot_svg.pbx",
        C,
        barcodes=barcodes,
        n_umis=n_umis,
        meta={"modality": "proteomics", "matrix": "protein intensity", "flow": {"bad": 1}, "tools": {"vernier": "0.9", "rheon": "0.0.1"}},
        extra_blocks=held_extras,
    )

    with PbxReader(p_prot) as r:
        # 1. ALL 14 held-back block names + meta.flow + meta.tools.rheon strictly hidden!
        assert not (set(r.blocks) & HELD_BACK_BLOCKS)
        assert "flow" not in r.meta
        assert "rheon" not in r.meta.get("tools", {})
        # 2. gene/svg uint8 codes mapped through categories!
        d_full = r.to_dict()
        assert list(d_full["var"]["svg_category"][:3]) == ["strong", "moderate", "none"]
        # 3. Proteomics missing == NaN preserved (unstored entries are NaN, stored entries finite)!
        assert isinstance(d_full["X"], np.ndarray)
        assert int(np.isnan(d_full["X"]).sum()) == n * g - C.nnz

    # 4. pbx-manifest/v1 bit-packed cell_mask + exact sliced barcodes & n_umis alignment!
    keep_mask = np.zeros(n, dtype=bool)
    keep_mask[[1, 5, 12, 27, 39]] = True
    mask_bin = tmp_path / "passed.bin"
    mask_bin.write_bytes(b"\x00\x00" + np.packbits(keep_mask, bitorder="big").tobytes())
    man_path = tmp_path / "runs.json"
    man_path.write_text(json.dumps({
        "schema": "pbx-manifest/v1",
        "runs": [{
            "acc": "SYN001",
            "uri": "prot_svg.pbx",
            "n_cells": n,
            "n_genes": g,
            "cell_mask": {"uri": "passed.bin", "offset": 2, "kept": 5},
        }],
    }))
    runs = read_pbx_manifest(man_path)
    assert len(runs) == 1
    d_sl = read_pbx(runs[0]["resolved_uri"], cell_mask=runs[0]["resolved_cell_mask"])
    assert d_sl["shape"] == (5, g)
    assert d_sl["barcodes"] == ["BC_001", "BC_005", "BC_012", "BC_027", "BC_039"]
    assert np.array_equal(d_sl["obs"]["n_umis"], np.array([101.0, 105.0, 112.0, 127.0, 139.0], dtype=np.float32))


def test_pbx_hostile_headers_0x80000005_overflow_short_eof_and_crc(tmp_path):
    C = sparse.csr_matrix(np.eye(8, dtype=np.float32))
    good = _write_synthetic_pbx(tmp_path / "good.pbx", C)
    raw = bytearray(good.read_bytes())

    # 1. Corrupt magic
    p_bad_magic = tmp_path / "bad_magic.pbx"
    p_bad_magic.write_bytes(b"NOPE" + bytes(raw[4:]))
    with pytest.raises(PbxError):
        PbxReader(p_bad_magic)

    # 2. Truncated short EOF
    p_trunc = tmp_path / "trunc.pbx"
    p_trunc.write_bytes(bytes(raw[:32]))
    with pytest.raises(PbxError):
        PbxReader(p_trunc)

    # 3. Hostile header with 0x80000005 n_cells & valid header CRC-32 (header uint32/int32 overflow guard!)
    hdr = list(HEADER.unpack(bytes(raw[:HEADER_LENGTH])))
    hdr[4] = 0x80000005  # n_cells > 2^31 - 1
    h_wo = HEADER.pack(*hdr)[: HEADER_LENGTH - 4]
    h_bad = h_wo + struct.pack("<I", zlib.crc32(h_wo) & 0xFFFFFFFF)
    p_ovf = tmp_path / "hostile_0x80000005.pbx"
    p_ovf.write_bytes(h_bad + bytes(raw[HEADER_LENGTH:]))
    with pytest.raises(PbxError):
        PbxReader(p_ovf)

    # 4. Hostile uint32 array shape 0x80000005 * 2 in _decode_array (must use math.prod -> PbxError, never int32 wrap!)
    from rheon._pbx import _decode_array

    with pytest.raises(PbxError):
        _decode_array(b"\x00" * 40, {"name": "evil", "dtype": "f32", "shape": [0x80000005, 2], "at": 0, "bytes": 40})

    # 5. Corrupt gene-shard CRC-32 (last byte) & cell-chunk CRC-32
    corrupt_g = bytearray(raw)
    corrupt_g[-1] ^= 0xFF
    p_crc_g = tmp_path / "bad_crc_g.pbx"
    p_crc_g.write_bytes(bytes(corrupt_g))
    with pytest.raises(PbxError):
        with PbxReader(p_crc_g) as r:
            r.read_counts_csr(force_gene_fallback=True)

    with PbxReader(good) as r:
        c_pos = r.data_offset + int(r.directory["counts"]["cells"]["offset"][0])
    corrupt_c = bytearray(raw)
    corrupt_c[c_pos] ^= 0xFF
    p_crc_c = tmp_path / "bad_crc_c.pbx"
    p_crc_c.write_bytes(bytes(corrupt_c))
    with pytest.raises(PbxError):
        with PbxReader(p_crc_c) as r:
            r.read_counts_csr(force_gene_fallback=False)


def test_pbx_cli_inspect_fit_transform(tmp_path):
    rng = np.random.default_rng(29)
    n, g = 180, 40
    t = rng.uniform(0.0, 1.0, n)
    lat = np.column_stack([3.0 * t, np.sin(2.0 * np.pi * t), rng.normal(0.0, 0.1, (n, 3))]).astype(np.float32)
    C = sparse.csr_matrix(rng.poisson(2.0, (n, g)).astype(np.float32))
    p_in = _write_synthetic_pbx(tmp_path / "cli.pbx", C, latent=lat)
    p_mod = tmp_path / "cli_model.npz"
    p_out = tmp_path / "cli_fit.npz"
    p_tr = tmp_path / "cli_tr.npz"
    env = dict(os.environ, PYTHONPATH=str(Path(rheon.__file__).resolve().parent.parent))

    r_ins = subprocess.run([sys.executable, "-m", "rheon", "inspect", str(p_in)], capture_output=True, text=True, check=True, env=env)
    assert json.loads(r_ins.stdout)["n_cells"] == n

    r_fit = subprocess.run(
        [sys.executable, "-m", "rheon", "fit", str(p_in), "--device", "cpu", "--root", "0", "--save-model", str(p_mod), "--out", str(p_out)],
        capture_output=True, text=True, check=True, env=env,
    )
    assert json.loads(r_fit.stdout)["abstained"] is False

    r_tr = subprocess.run(
        [sys.executable, "-m", "rheon", "transform", str(p_mod), str(p_in), "--out", str(p_tr)],
        capture_output=True, text=True, check=True, env=env,
    )
    assert json.loads(r_tr.stdout)["n_query"] == n


def test_float64_shift_anchor_1e12_exact_invariance(tmp_path):
    """Mutant-proof shift-anchor test: double-double center_lo holds X + 1e12 shift drift <= 1e-10 (0 fate flips, save/load exact)."""
    rng = np.random.default_rng(7)
    n = 300
    ts = rng.uniform(0.0, 1.0, n)
    Xs = np.column_stack([
        np.where(ts < 0.5, 4.0 * ts, 2.0 + 4.0 * (ts - 0.5)),
        np.where(ts < 0.5, 0.0, np.where(np.arange(n) % 2 == 0, 3.0 * (ts - 0.5), -3.0 * (ts - 0.5))),
        rng.normal(0.0, 0.15, (n, 6)),
    ])
    Xg = np.round(Xs * 1024.0) / 1024.0
    Xg12 = Xg + 1e12
    m0 = rheon.Rheon(device="cpu", random_state=0).fit(Xg, root=0)
    m12 = rheon.Rheon(device="cpu", random_state=0).fit(Xg12, root=0)
    assert m0.n_fates_ == m12.n_fates_
    assert float(np.max(np.abs(m12.pseudotime_ - m0.pseudotime_))) < 1e-10
    assert float(np.max(np.abs(m12.root_distance_ - m0.root_distance_))) < 1e-12

    mp = tmp_path / "m12.npz"
    m12.save(mp)
    m12_ld = rheon.Rheon.load(mp)
    tr0 = m0.transform(Xg[:40])
    tr12 = m12_ld.transform(Xg12[:40])
    assert float(np.max(np.abs(tr12["pseudotime"] - tr0["pseudotime"]))) < 1e-10
    assert float(np.max(np.abs(tr12["root_distance"] - tr0["root_distance"]))) < 1e-12


def test_pbx_whitener_and_center_lo_joint_save_load_zero_pickle(tmp_path):
    """Joint zero-pickle save()/load() test combining .pbx counts-only PCA + double-double center_lo + _whitener."""
    rng = np.random.default_rng(31)
    n, g = 300, 120
    p_base = rng.gamma(0.5, 1.0, g); p_base /= p_base.sum()
    L = rng.lognormal(np.log(1500.0), 0.25, n)
    C0 = rng.poisson(L[:, None] * p_base[None, :])
    C0[n // 2 :] = rng.binomial(C0[n // 2 :], 1.0 / 3.0)
    p_tr = _write_synthetic_pbx(tmp_path / "thin_tr.pbx", sparse.csr_matrix(C0[:200].astype(np.float32)))
    p_te = _write_synthetic_pbx(tmp_path / "thin_te.pbx", sparse.csr_matrix(C0[200:].astype(np.float32)))

    m = rheon.Rheon(device="cpu", random_state=0).fit(p_tr, root=0)
    assert m.abstained_
    assert m._whitener is not None
    assert m._pbx_embed_ is not None
    assert m._projection.center_lo is not None
    mp = tmp_path / "joint_model.npz"
    m.save(mp)
    m_ld = rheon.Rheon.load(mp)
    assert m_ld._whitener is not None and m_ld._pbx_embed_ is not None and m_ld._projection.center_lo is not None
    tr1 = m.transform(p_te)
    tr2 = m_ld.transform(p_te)
    assert float(np.max(np.abs(tr1["root_distance"] - tr2["root_distance"]))) == 0.0


def test_pbx_anndata_contract_and_query_gene_name_fallback_and_cli_unrooted(tmp_path):
    """Mutant-proof regressions for embed_anndata .pbx contract, gene_name fallback, OOB category PbxError, stray load attrs, and unrooted CLI transform."""
    rng = np.random.default_rng(1902)
    n, g = 90, 48
    t = np.linspace(0.0, 1.0, n)
    centers = np.linspace(0.0, 1.0, g)

    import importlib.util
    has_anndata = importlib.util.find_spec("anndata") is not None and importlib.util.find_spec("pandas") is not None
    if has_anndata:
        # (a) Proteomics .pbx with ~40% missing (NaN) intensities must work cleanly in embed_anndata (no NaN crash!)
        P = 5.0 + 3.0 * np.exp(-((t[:, None] - centers[None, :]) / 0.25) ** 2) + rng.normal(0.0, 0.2, (n, g))
        P[rng.random((n, g)) < 0.40] = 0.0
        p_prot = tmp_path / "prot_nan.pbx"
        _write_synthetic_pbx(
            p_prot,
            sparse.csr_matrix(P.astype(np.float32)),
            meta={"modality": "proteomics", "matrix": "protein intensity"},
        )
        ad_p, m_p = rheon.embed_anndata(str(p_prot), device="cpu", random_state=0)
        assert m_p.count_mode_ == "none"
        assert ad_p.n_obs == n
        with PbxReader(str(p_prot)) as r_open:
            ad_p2, m_p2 = rheon.embed_anndata(r_open, device="cpu", random_state=0)
            assert m_p2.count_mode_ == "none"
            assert ad_p2.n_obs == n
            assert r_open.n_cells == n  # caller's open PbxReader stays open

        # (b) 3x-thinned EM-fractional RNA .pbx (small_frac <= 0.01) & spatial n_umis .pbx must both get raw_int in embed_anndata!
        p_gene = rng.dirichlet(np.ones(g))
        L_full = np.r_[np.full(n // 2, 1800.0), np.full(n - n // 2, 600.0)]
        C_int = rng.poisson(L_full[:, None] * p_gene[None, :]).astype(np.float32)
        C_em = C_int.copy()
        nz = C_em >= 2.0
        C_em[nz] += rng.uniform(-0.15, 0.15, int(nz.sum())).astype(np.float32)
        p_em = tmp_path / "rna_em.pbx"
        _write_synthetic_pbx(p_em, sparse.csr_matrix(C_em), meta={"modality": "rna", "matrix": "estimated molecules"})
        ad_em, m_em = rheon.embed_anndata(str(p_em), device="cpu", random_state=0)
        assert m_em.count_mode_ == "raw_int"
        assert ad_em.uns["rheon"]["counts_source"] == "pbx_counts"

        p_sp = tmp_path / "spatial_numis.pbx"
        _write_synthetic_pbx(
            p_sp,
            sparse.csr_matrix(C_int),
            n_umis=C_int.sum(axis=1).astype(np.float32),
            meta={"modality": "spatial", "matrix": "transcript counts"},
        )
        ad_sp, m_sp = rheon.embed_anndata(str(p_sp), device="cpu", random_state=0)
        assert m_sp.count_mode_ == "raw_int"
        assert ad_sp.uns["rheon"]["counts_source"] == "pbx_counts"

    # (c) Query .pbx omitting gene/id matches train gene_names cleanly; disjoint genes raise ValueError!
    rates = 1.0 + 12.0 * np.exp(-((t[:, None] - centers[None, :]) / 0.22) ** 2)
    C_tr = sparse.csr_matrix(rng.poisson(rates * 25.0).astype(np.float32))
    g_ids = [f"ENSG{j:05d}" for j in range(g)]
    g_names = [f"SYM_{j:03d}" for j in range(g)]
    p_tr = tmp_path / "train_with_ids.pbx"
    p_q_noid = tmp_path / "query_no_ids.pbx"
    p_q_disj = tmp_path / "query_disjoint.pbx"
    _write_synthetic_pbx(p_tr, C_tr, gene_ids=g_ids, gene_names=g_names)
    _write_synthetic_pbx(p_q_noid, C_tr, gene_ids=[""] * g, gene_names=g_names)
    _write_synthetic_pbx(p_q_disj, C_tr, gene_ids=[f"OTHER_{j}" for j in range(g)], gene_names=[f"OTHER_{j}" for j in range(g)])
    m_tr = rheon.Rheon(device="cpu", random_state=0).fit(str(p_tr), root=0)
    tr_noid = m_tr.transform(str(p_q_noid))
    assert float(np.max(np.abs(tr_noid["pseudotime"] - m_tr.pseudotime_))) < 1e-11
    with pytest.raises(ValueError, match="0 genes"):
        m_tr.transform(str(p_q_disj))

    # (d) Rheon.load() must NOT leave stray _pbx_embed_* attributes on the restored object!
    mp_unr = tmp_path / "unrooted_model.npz"
    m_unr = rheon.Rheon(device="cpu", random_state=0).fit(str(p_tr))
    m_unr.save(str(mp_unr))
    m_ld = rheon.Rheon.load(str(mp_unr))
    stray = [k for k in m_ld.__dict__ if k.startswith("_pbx_embed_") and k != "_pbx_embed_"]
    assert stray == [], f"Stray _pbx_embed_* attrs on loaded model: {stray}"

    # (e) Unrooted CLI `python -m rheon transform --out t.npz` must load cleanly with allow_pickle=False!
    t_out = tmp_path / "unrooted_tr.npz"
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(rheon.__file__))))
    r_cli = subprocess.run(
        [sys.executable, "-m", "rheon", "transform", str(mp_unr), str(p_q_noid), "--out", str(t_out)],
        env=env, capture_output=True, text=True, check=True,
    )
    assert '"n_query"' in r_cli.stdout
    z = np.load(str(t_out), allow_pickle=False)
    assert "pseudotime" in z.files and "root_distance" not in z.files

    # (f) Non-dict meta.flow stripped unconditionally & OOB category code raises PbxError in to_dict/to_anndata!
    p_bad_cat = tmp_path / "oob_cat.pbx"
    _write_synthetic_pbx(
        p_bad_cat,
        C_tr,
        meta={"flow": "leaked_string_flow"},
        extra_blocks=[("cell/cluster", [("v", "u8", np.full(n, 5, dtype=np.uint8), None)], {"categories": ["A", "B"]})],
    )
    with PbxReader(str(p_bad_cat)) as r_bc:
        assert "flow" not in r_bc.meta
        with pytest.raises(PbxError):
            r_bc.to_dict(load_counts=False)
        if has_anndata:
            with pytest.raises(PbxError):
                r_bc.to_anndata(load_counts=False)


def test_pbx_refuses_unaligned_cross_file_latent_transform_and_persists_fingerprint(tmp_path):
    """Mutant-killing test: transform(other.pbx) raises ValueError when fitted and query .pbx files carry independent cell/latent bases (including after save/load), while same-file transform stays bit-exact."""
    import rheon

    rng = np.random.default_rng(2020)
    n, g = 80, 40
    t = np.linspace(0.0, 1.0, n)
    lat_a = np.column_stack([np.cos(np.pi * t), np.sin(np.pi * t), rng.normal(0.0, 0.05, (n, 3))]).astype(np.float32)
    q_rot, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    lat_b = (lat_a @ q_rot).astype(np.float32)
    C_a = sparse.csr_matrix(rng.poisson(2.0, (n, g)).astype(np.float32))
    C_b = sparse.csr_matrix(rng.poisson(2.0, (n, g)).astype(np.float32))

    pa = tmp_path / "run_a.pbx"
    pb = tmp_path / "run_b.pbx"
    _write_synthetic_pbx(pa, C_a, latent=lat_a, meta={"modality": "rna", "dataset_id": "DS_A"})
    _write_synthetic_pbx(pb, C_b, latent=lat_b, meta={"modality": "rna", "dataset_id": "DS_B"})

    m = rheon.Rheon(device="cpu", random_state=0).fit(str(pa), root=0)
    tr_same = m.transform(str(pa))
    assert np.all(np.isfinite(tr_same["root_distance"]))
    with pytest.raises(ValueError, match="coordinate basis is not aligned"):
        m.transform(str(pb))

    mp = tmp_path / "m_lat.npz"
    m.save(str(mp))
    m_ld = rheon.Rheon.load(str(mp))
    tr_ld = m_ld.transform(str(pa))
    np.testing.assert_allclose(tr_ld["root_distance"], tr_same["root_distance"], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="coordinate basis is not aligned"):
        m_ld.transform(str(pb))


def test_pbx_proteomics_explicit_zero_preserved_in_embed_anndata(tmp_path):
    """Explicit measured 0.0 proteomics entries must stay 0.0 (never merged with NaN) in embed_anndata()."""
    pytest.importorskip("anndata")
    import rheon

    rng = np.random.default_rng(20260)
    n, g = 80, 30
    vals = rng.normal(0.0, 1.5, (n, g)).astype(np.float32)
    mask_nan = rng.random((n, g)) < 0.35
    mask_zero = (~mask_nan) & (rng.random((n, g)) < 0.15)
    vals[mask_zero] = 0.0
    ri, ci = np.nonzero(~mask_nan)
    C = sparse.csr_matrix((vals[ri, ci], (ri, ci)), shape=(n, g))
    assert np.count_nonzero(C.data == 0.0) >= 50
    p = tmp_path / "prot_zero.pbx"
    _write_synthetic_pbx(
        p,
        C,
        meta={"modality": "proteomics", "matrix": "protein intensity"},
        gene_ids=[f"P{j:04d}" for j in range(g)],
    )
    m_fit = rheon.Rheon(device="cpu", random_state=0).fit(str(p), root=0)
    _, m_ad = rheon.embed_anndata(str(p), device="cpu", random_state=0, root=0)
    assert np.allclose(m_fit.evidence_, m_ad.evidence_, atol=0.0, rtol=0.0)
    assert np.allclose(m_fit.root_distance_, m_ad.root_distance_, atol=0.0, rtol=0.0)


def test_pbx_shared_block_basis_id_accepted(tmp_path):
    """Two distinct .pbx files sharing an explicit block-level basis_id on `latent` must be accepted."""
    import rheon

    rng = np.random.default_rng(20261)
    n, g = 80, 20
    t = np.linspace(0.0, 1.0, n)
    L1 = np.column_stack([t, np.sin(np.pi * t), rng.normal(0, 0.05, (n, 3))]).astype(np.float32)
    L2 = np.column_stack([t[::-1], np.sin(np.pi * t[::-1]), rng.normal(0, 0.05, (n, 3))]).astype(np.float32)
    C = sparse.csr_matrix(rng.poisson(2.0, (n, g)).astype(np.float32))
    p1 = tmp_path / "shared_a.pbx"
    p2 = tmp_path / "shared_b.pbx"
    _write_synthetic_pbx(
        p1,
        C,
        latent=None,
        meta={"dataset_id": "DS_A"},
        extra_blocks=[("latent", [("v", "f32", L1, None)], {"basis_id": "shared_universal_basis_v1"})],
    )
    _write_synthetic_pbx(
        p2,
        C,
        latent=None,
        meta={"dataset_id": "DS_B"},
        extra_blocks=[("latent", [("v", "f32", L2, None)], {"basis_id": "shared_universal_basis_v1"})],
    )

    m = rheon.Rheon(device="cpu", random_state=0).fit(str(p1), root=0)
    q = m.transform(str(p2))
    assert q["pseudotime"].shape == (n,)
    assert np.all(np.isfinite(q["pseudotime"]))


def test_pbx_embed_anndata_and_numpy_fit_fail_closed_on_unaligned_latent_and_transform_counts_only(tmp_path):
    """embed_anndata(pa) & Rheon().fit(X_np) must refuse unaligned pb.pbx latent; embed_anndata(counts_pbx) must transform itself."""
    pytest.importorskip("anndata")
    import rheon

    rng = np.random.default_rng(20262)
    n, g = 80, 24
    t = np.linspace(0.0, 1.0, n)
    L1 = np.column_stack([t, np.sin(np.pi * t), rng.normal(0, 0.05, (n, 3))]).astype(np.float32)
    L2 = np.column_stack([np.cos(np.pi * t), t, rng.normal(0, 0.05, (n, 3))]).astype(np.float32)
    C = sparse.csr_matrix(rng.poisson(3.0, (n, g)).astype(np.float32))
    pa = tmp_path / "lat_a.pbx"
    pb = tmp_path / "lat_b.pbx"
    pc = tmp_path / "counts_only.pbx"
    _write_synthetic_pbx(pa, C, latent=L1, meta={"dataset_id": "A"})
    _write_synthetic_pbx(pb, C, latent=L2, meta={"dataset_id": "B"})
    _write_synthetic_pbx(pc, C, latent=None, gene_ids=[f"G{j:03d}" for j in range(g)])

    _, m_ad = rheon.embed_anndata(str(pa), device="cpu", random_state=0, root=0)
    assert m_ad.transform(str(pa))["pseudotime"].shape == (n,)
    with pytest.raises(ValueError, match="not aligned|basis"):
        m_ad.transform(str(pb))

    m_np = rheon.Rheon(device="cpu", random_state=0).fit(L1.astype(np.float64), root=0)
    with pytest.raises(ValueError, match="verified|fingerprint|basis"):
        m_np.transform(str(pb))

    _, m_cnt = rheon.embed_anndata(str(pc), device="cpu", random_state=0, root=0)
    q_self = m_cnt.transform(str(pc))
    m_fit = rheon.Rheon(device="cpu", random_state=0).fit(str(pc), root=0)
    q_ref = m_fit.transform(str(pc))
    assert np.allclose(q_self["root_distance"], q_ref["root_distance"], atol=1e-12)
