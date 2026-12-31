"""Zero-dependency reader and RHEON ingestion adapter for PBX v1 (.pbx) cell files.

Implements the frozen PBX1 v1 binary specification and method reader contract
using only Python's standard library (`zlib`, `struct`, `json`, `base64`,
`math`, `gzip`, `urllib.request`) plus `numpy` and `scipy.sparse` (delegating
to `panbiota_pbx.open_pbx` or `panbiota_atlas.PbxFile` when installed, with
optional `compression.zstd` / `zstandard` and pure-stdlib deflate-raw gene
shard fallback).
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import math
import os
import struct
import urllib.request
import zlib
from typing import Any, Iterator

import numpy as np
from scipy import sparse

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024
_MAX_CSR_INDEX = (1 << 31) - 1

DTYPES = {
    "f32": "<f4", "f64": "<f8", "u8": "|u1", "i8": "|i1",
    "u16": "<u2", "u32": "<u4", "i32": "<i4",
}
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")
# Strip BOTH cell/-prefixed and unprefixed legacy trajectory blocks per PBX_METHOD_CONTRACT.md.
HELD_BACK_BLOCKS = frozenset({
    "cell/pseudotime", "pseudotime",
    "cell/flow", "flow",
    "cell/branch", "branch",
    "cell/fates", "fates",
    "cell/fate_entropy", "fate_entropy",
    "cell/cyclic_phase", "cyclic_phase",
    "cell/growth_rate", "growth_rate",
})


class PbxError(ValueError):
    """Raised when a .pbx file or manifest is invalid, truncated, overflows bounds, or fails CRC-32."""


def is_pbx_source(obj: Any) -> bool:
    """Return True when `obj` is a `PbxReader`, `.pbx` file path, `.pbx` HTTP(S) URL, or has PBX1 magic."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not low.startswith(("http://", "https://")) and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if raw_size < 0:
        raise PbxError(f"Negative unpacked size {raw_size}")
    if codec == CODEC_NONE:
        out = bytes(data)
    elif codec == CODEC_DEFLATE:
        try:
            decomp = zlib.decompressobj(-15)
            out = decomp.decompress(data, raw_size + 1)
            if len(out) <= raw_size:
                out += decomp.flush(max(1, raw_size + 1 - len(out)))
            if decomp.unconsumed_tail or decomp.unused_data or not decomp.eof or len(out) > raw_size:
                raise PbxError(
                    f"Deflate unpacked payload exceeded declared directory size {raw_size}"
                )
        except zlib.error as exc:
            raise PbxError(f"Deflate decompression failed: {exc}") from exc
    elif codec == CODEC_ZSTD:
        out = None
        try:
            from compression import zstd as _py_zstd
            _zd = _py_zstd.ZstdDecompressor()
            try:
                out = _zd.decompress(data, max_length=raw_size + 1)
            except TypeError:
                out = _py_zstd.decompress(data)
            if len(out) > raw_size:
                raise PbxError(
                    f"Zstandard unpacked payload exceeded declared directory size {raw_size}"
                )
        except PbxError:
            raise
        except Exception:
            pass
        if out is None:
            try:
                import zstandard
            except ImportError as exc:
                raise PbxError(
                    "Reading Zstandard-compressed .pbx cell chunks directly requires `zstandard` "
                    "(or Python 3.14 `compression.zstd`); install `zstandard` or use `read_counts_csr()` "
                    "which falls back automatically to deflate-raw gene shards."
                ) from exc
            try:
                out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
            except Exception as exc:
                raise PbxError(f"Zstandard decompression failed: {exc}") from exc
    else:
        raise PbxError(f"Unsupported .pbx codec {codec}")
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    if buf.size % w != 0:
        raise PbxError(f"Unshuffle buffer size {buf.size} not divisible by width {w}")
    n = buf.size // w
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    at, size = int(spec["at"]), int(spec["bytes"])
    if at < 0 or size < 0 or at + size > len(raw):
        raise PbxError(f"{spec.get('name', '?')}: slice [{at}:{at + size}] out of bounds for {len(raw)} bytes")
    shape_raw = spec.get("shape")
    if not isinstance(shape_raw, (list, tuple)) or any(int(dim) < 0 for dim in shape_raw):
        raise PbxError(f"{spec.get('name', '?')}: invalid array shape {shape_raw!r}")
    shape = tuple(int(dim) for dim in shape_raw)
    if spec["dtype"] == "utf8":
        if len(shape) != 1:
            raise PbxError(f"{spec.get('name', '?')}: utf8 array must be 1-D, got {shape}")
        n = shape[0]
        try:
            out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        except UnicodeDecodeError as exc:
            raise PbxError(f"{spec.get('name', '?')}: invalid UTF-8 string block") from exc
        if len(out) != n:
            raise PbxError(f"{spec.get('name', '?')}: decoded {len(out)} strings, expected {n}")
        return out
    dt_str = DTYPES.get(spec["dtype"])
    if dt_str is None:
        raise PbxError(f"{spec.get('name', '?')}: unsupported dtype {spec['dtype']!r}")
    dt = np.dtype(dt_str)
    # Use Python arbitrary-precision math.prod so hostile 0x80000005 dimensions never wrap int32!
    expected_bytes = math.prod(shape) * dt.itemsize
    if expected_bytes != size:
        raise PbxError(
            f"{spec.get('name', '?')}: shape {shape} * {dt.itemsize}B = {expected_bytes}B != declared {size}B"
        )
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(shape).copy()


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray, *, max_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows < 0 or nnz < 0 or width not in (2, 4):
        raise PbxError(f"Invalid shard geometry: rows={rows}, nnz={nnz}, width={width}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    q = p + width * nnz
    if p > b.size or q > b.size or q + nnz > b.size:
        raise PbxError(f"Truncated shard buffer ({b.size}B) for rows={rows}, nnz={nnz}, width={width}")
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    total_sizes = int(sizes.sum(dtype=np.int64))
    if total_sizes != nnz:
        raise PbxError(f"Shard row-size sum {total_sizes} != declared nnz {nnz}")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    if nnz:
        index = np.cumsum(gaps, dtype=dt)
        if int(index.max()) >= max_index or int(index.max()) > _MAX_CSR_INDEX:
            raise PbxError(f"Out-of-bounds shard index {int(index.max())} >= {max_index}")
    else:
        index = np.empty(0, dtype=dt)
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    esc_mask = codes == ESCAPE
    n_esc = int(np.count_nonzero(esc_mask))
    rem = b.size - (q + nnz)
    if rem != 4 * n_esc:
        raise PbxError(f"Shard escape payload {rem}B != 4 * {n_esc} escapes")
    if n_esc:
        values[esc_mask] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    return sizes, index, values


def _sanitize_meta(raw_meta: dict[str, Any]) -> dict[str, Any]:
    meta = dict(raw_meta)
    meta.pop("flow", None)
    if isinstance(meta.get("tools"), dict) and "rheon" in meta["tools"]:
        tools = dict(meta["tools"])
        tools.pop("rheon", None)
        meta["tools"] = tools
    return meta


def _normalize_cell_mask(cell_mask: Any, n_cells: int) -> np.ndarray:
    """Validate and return a 1-D int64 array of selected row indices."""
    arr = np.asarray(cell_mask)
    if arr.dtype == np.bool_:
        if arr.ndim != 1 or len(arr) != n_cells:
            raise PbxError(f"Boolean cell_mask length {len(arr)} != n_cells {n_cells}")
        return np.flatnonzero(arr).astype(np.int64)
    idx = np.asarray(arr, dtype=np.int64).ravel()
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n_cells):
        raise PbxError(f"Integer cell_mask out of bounds for n_cells={n_cells}")
    return idx


def _slice_any(obj: Any, row_idx: np.ndarray) -> Any:
    if isinstance(obj, list):
        return [obj[int(i)] for i in row_idx]
    return obj[row_idx]


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise PbxError(f"Negative read offset={offset}, length={length}")
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _HttpRangeSource:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise PbxError(f"Negative range offset={offset}, length={length}")
        if length == 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def close(self) -> None:
        pass


class PbxReader:
    """Zero-dependency reader for PBX v1 (.pbx) files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        s = os.fspath(source)
        self.path = s
        self._is_url = s.lower().startswith(("http://", "https://"))
        self._source = _HttpRangeSource(s) if self._is_url else _FileSource(s)
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, self.flags, self.n_cells, self.n_genes = int(h[1]), int(h[3]), int(h[4]), int(h[5])
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            if self.n_cells < 0 or self.n_genes < 0 or self.n_cells > _MAX_CSR_INDEX or self.n_genes > _MAX_CSR_INDEX:
                raise PbxError(f"Invalid PBX matrix shape ({self.n_cells}, {self.n_genes})")
            self._header_crc32 = int(h[13])
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self._dir_crc32 = dir_crc
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            if self.file_length < HEADER_LENGTH or self.data_offset > self.file_length:
                raise PbxError(f"Invalid PBX header offsets: data_offset={self.data_offset}, file_length={self.file_length}")
            if dir_offset < HEADER_LENGTH or dir_offset + dir_length > self.file_length:
                raise PbxError(f"PBX directory [{dir_offset}:{dir_offset + dir_length}] exceeds file_length={self.file_length}")
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            try:
                self.directory: dict[str, Any] = json.loads(_decompress(packed, CODEC_DEFLATE, dir_raw))
            except json.JSONDecodeError as exc:
                raise PbxError(f"Corrupt PBX directory JSON: {exc}") from exc
            self.meta: dict[str, Any] = _sanitize_meta(self.directory.get("meta", {}))
            self.blocks: dict[str, dict[str, Any]] = {
                b["name"]: b
                for b in self.directory.get("blocks", [])
                if b.get("name") not in HELD_BACK_BLOCKS
                and not str(b.get("source", "")).startswith(_HELD_BACK_PREFIXES)
            }
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c:
                d = np.frombuffer(base64.b64decode(c["dictionary"]), "<f4")
                if d.size > 256:
                    raise PbxError(f"PBX counts dictionary has {d.size} > 256 entries")
                self._lut[: d.size] = d
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or offset + size > self.file_length:
            raise PbxError(
                f"Out-of-bounds PBX read [{offset}:{offset + size}] for file_length={self.file_length}"
            )
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        if name in HELD_BACK_BLOCKS:
            raise KeyError(f"Block {name!r} is held back by the PBX v1 reader contract")
        b = self.blocks[name]
        packed = self._fetch(self.data_offset + int(b["offset"]), int(b["size"]))
        if (zlib.crc32(packed) & 0xFFFFFFFF) != int(b["crc"]):
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, int(b["codec"]), int(b["raw"]))
        return {a["name"]: _decode_array(raw, a) for a in b["arrays"]}

    @property
    def modality(self) -> str:
        return str(self.meta.get("modality") or "rna").lower()

    @property
    def has_counts_matrix(self) -> bool:
        """True when the PBX matrix stores molecule/UMI counts (not proteomics intensities or ATAC scores)."""
        if not self.directory.get("counts"):
            return False
        if self.modality in ("proteomics", "atac"):
            return False
        mat_desc = str(self.meta.get("matrix") or "").lower()
        if any(tok in mat_desc for tok in ("intensity", "activity", "score", "as published", "log")):
            return False
        return True

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    def gene_names(self) -> list[str]:
        if "gene/name" in self.blocks:
            return list(next(iter(self._read_block("gene/name").values())))
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            return list(next(iter(self._read_block("gene/id").values())))
        return self.gene_names()

    def barcodes(self) -> list[str]:
        if "cell/barcode" in self.blocks:
            return list(next(iter(self._read_block("cell/barcode").values())))
        return [str(i) for i in range(self.n_cells)]

    def xy(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/xy").values())) if "cell/xy" in self.blocks else None

    def spatial(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/spatial").values())) if "cell/spatial" in self.blocks else None

    def latent(self) -> np.ndarray | None:
        return next(iter(self._read_block("latent").values())) if "latent" in self.blocks else None

    def cell_column(self, name: str) -> Any:
        key = f"cell/{name}"
        if key in HELD_BACK_BLOCKS or name in HELD_BACK_BLOCKS:
            raise KeyError(f"Column {name!r} is held back by the PBX v1 reader contract")
        b = self.blocks[key]
        arr = next(iter(self._read_block(b["name"]).values()))
        if "categories" in b:
            cats = np.asarray(b["categories"], dtype=object)
            if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= len(cats)):
                raise PbxError(f"Category index out of bounds in {key!r}")
            return cats[arr]
        return arr

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield `(row_start, row_end, indptr, indices, data)` CSR chunks over cells."""
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        starts = t["start"]
        width = int(t["index_width"])
        codec = int(t["codec"])
        n_chunks = len(starts) - 1
        if n_chunks < 0 or int(starts[0]) != 0 or int(starts[-1]) != self.n_cells:
            raise PbxError("Malformed cell-chunk starts table")
        for req_key in ("offset", "size", "raw", "crc", "values"):
            if len(t.get(req_key, ())) != n_chunks:
                raise PbxError(f"Cell-chunk table {req_key!r} length mismatch")
        for i in range(n_chunks):
            a, b = int(starts[i]), int(starts[i + 1])
            if b < a:
                raise PbxError(f"Non-monotonic cell chunk {i}: {a}..{b}")
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(
                raw, b - a, int(t["values"][i]), width, self._lut, max_index=self.n_genes
            )
            indptr = np.empty(b - a + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx.astype(np.int32, copy=False), vals

    def read_counts_csr(self, *, force_gene_fallback: bool = False) -> sparse.csr_matrix:
        """Return full `(n_cells, n_genes)` float32 `scipy.sparse.csr_matrix`.

        Delegates to `panbiota_pbx.open_pbx` or `panbiota_atlas.PbxFile` when installed
        (unless `force_gene_fallback=True`), otherwise decodes Zstd cell chunks or falls
        back transparently to pure-stdlib deflate-raw gene shards.
        """
        c = self.directory.get("counts")
        if not c:
            return sparse.csr_matrix((self.n_cells, self.n_genes), dtype=np.float32)

        if not force_gene_fallback:
            try:
                from panbiota_pbx import open_pbx as _open_pbx

                with _open_pbx(self.path) as pf:
                    return pf.to_csr()
            except Exception:
                pass
            if not self._is_url:
                try:
                    from panbiota_atlas import PbxFile as _PbxFile

                    with _PbxFile(self.path) as pf:
                        return pf.read_counts_csr()
                except Exception:
                    pass

        t_cells = c.get("cells")
        can_use_cells = (
            not force_gene_fallback
            and t_cells is not None
            and (int(t_cells["codec"]) != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            total_nnz = int(sum(int(v) for v in t_cells["values"]))
            if total_nnz < 0:
                raise PbxError(f"Invalid total nnz {total_nnz}")
            indptr = np.empty(self.n_cells + 1, dtype=np.int64)
            indptr[0] = 0
            indices = np.empty(total_nnz, dtype=np.int32)
            data = np.empty(total_nnz, dtype=np.float32)
            pos = 0
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                nnz = sub_val.size
                if pos + nnz > total_nnz:
                    raise PbxError("Cell chunk nnz overflow")
                indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
                indices[pos : pos + nnz] = sub_idx
                data[pos : pos + nnz] = sub_val
                pos += nnz
            return sparse.csr_matrix((data, indices, indptr), shape=(self.n_cells, self.n_genes))

        # Pure-stdlib fallback via deflate-raw gene shards (zero external dependencies)
        t_genes = c.get("genes")
        if not t_genes:
            raise PbxError("PBX file lacks gene shards and Zstandard is unavailable for cell chunks")
        starts = t_genes["start"]
        width = int(t_genes["index_width"])
        codec = int(t_genes["codec"])
        n_shards = len(starts) - 1
        if n_shards < 0 or int(starts[0]) != 0 or int(starts[-1]) != self.n_genes:
            raise PbxError("Malformed gene-shard starts table")
        for req_key in ("offset", "size", "raw", "crc", "values"):
            if len(t_genes.get(req_key, ())) != n_shards:
                raise PbxError(f"Gene-shard table {req_key!r} length mismatch")
        total_nnz = int(sum(int(v) for v in t_genes["values"]))
        if total_nnz < 0:
            raise PbxError(f"Invalid total nnz {total_nnz}")
        g_indptr = np.empty(self.n_genes + 1, dtype=np.int64)
        g_indptr[0] = 0
        g_indices = np.empty(total_nnz, dtype=np.int32)
        g_data = np.empty(total_nnz, dtype=np.float32)
        pos = 0
        for i in range(n_shards):
            a, b = int(starts[i]), int(starts[i + 1])
            if b < a:
                raise PbxError(f"Non-monotonic gene shard {i}: {a}..{b}")
            packed = self._fetch(self.data_offset + int(t_genes["offset"][i]), int(t_genes["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t_genes["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on gene shard {i}")
            raw = _decompress(packed, codec, int(t_genes["raw"][i]))
            sizes, idx, vals = _decode_shard(
                raw, b - a, int(t_genes["values"][i]), width, self._lut, max_index=self.n_cells
            )
            nnz = vals.size
            if pos + nnz > total_nnz:
                raise PbxError("Gene shard nnz overflow")
            np.cumsum(sizes, dtype=np.int64, out=g_indptr[a + 1 : b + 1])
            g_indptr[a + 1 : b + 1] += pos
            g_indices[pos : pos + nnz] = idx.astype(np.int32, copy=False)
            g_data[pos : pos + nnz] = vals
            pos += nnz
        return sparse.csc_matrix((g_data, g_indices, g_indptr), shape=(self.n_cells, self.n_genes)).tocsr()

    def read_dense_proteomics(self, *, cell_mask: Any = None) -> np.ndarray:
        """Return `(n_cells, n_genes)` float32 array with `NaN` for unmeasured (unstored) entries."""
        csr = self.read_counts_csr()
        if cell_mask is not None:
            csr = csr[_normalize_cell_mask(cell_mask, self.n_cells)].tocsr()
        out = np.full(csr.shape, np.nan, dtype=np.float32)
        coo = csr.tocoo()
        out[coo.row, coo.col] = coo.data
        return out

    def to_dict(self, *, load_counts: bool = True, cell_mask: Any = None) -> dict[str, Any]:
        """Return a plain dict `{X, barcodes, obs, var, obsm, uns, shape}` without `anndata` or `pandas`."""
        row_idx = None if cell_mask is None else _normalize_cell_mask(cell_mask, self.n_cells)
        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                cats = b["categories"]
                codes = np.asarray(arr, dtype=np.int64)
                if codes.size and (int(codes.min()) < 0 or int(codes.max()) >= len(cats)):
                    raise PbxError(f"Category code out of range in block {b['name']!r}")
                arr = np.asarray(cats, dtype=object)[codes]
            if row_idx is not None:
                arr = _slice_any(arr, row_idx)
            if isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat if row_idx is None else lat[row_idx]
        var: dict[str, Any] = {"gene_name": self.gene_names(), "gene_id": self.gene_ids()}
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            var["svg_qval"] = svg["qval"]
            cats = b_svg.get("categories")
            if cats:
                codes = np.asarray(svg["category"], dtype=np.int64)
                if codes.size and (int(codes.min()) < 0 or int(codes.max()) >= len(cats)):
                    raise PbxError("Category code out of range in block 'gene/svg'")
                var["svg_category"] = np.asarray(cats, dtype=object)[codes]
            else:
                var["svg_category"] = svg["category"]
        X_out = None
        if load_counts:
            if self.modality == "proteomics":
                X_out = self.read_dense_proteomics(cell_mask=row_idx)
            else:
                X_out = self.read_counts_csr()
                if row_idx is not None:
                    X_out = X_out[row_idx].tocsr()
        barcodes = self.barcodes()
        if row_idx is not None:
            barcodes = _slice_any(barcodes, row_idx)
        n_out = self.n_cells if row_idx is None else int(len(row_idx))
        return {
            "X": X_out,
            "barcodes": barcodes,
            "obs": obs,
            "var": var,
            "obsm": obsm,
            "uns": {"pbx": dict(self.meta)},
            "shape": (n_out, self.n_genes),
        }

    def to_anndata(self, *, load_counts: bool = True, cell_mask: Any = None):
        """Materialize as an `anndata.AnnData` honoring the PBX v1 reader contract."""
        import anndata as ad
        import pandas as pd

        row_idx = None if cell_mask is None else _normalize_cell_mask(cell_mask, self.n_cells)
        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if row_idx is not None:
                arr = _slice_any(arr, row_idx)
            if "categories" in b:
                cats = b["categories"]
                codes = np.asarray(arr, dtype=np.int64)
                if codes.size and (int(codes.min()) < 0 or int(codes.max()) >= len(cats)):
                    raise PbxError(f"Category code out of range in block {b['name']!r}")
                obs[col] = pd.Categorical.from_codes(codes, cats)
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat if row_idx is None else lat[row_idx]
        X = None
        if load_counts:
            if self.modality == "proteomics":
                X = self.read_dense_proteomics(cell_mask=row_idx)
            else:
                X = self.read_counts_csr()
                if row_idx is not None:
                    X = X[row_idx].tocsr()
        barcodes = self.barcodes()
        if row_idx is not None:
            barcodes = _slice_any(barcodes, row_idx)
        a = ad.AnnData(
            X=X,
            obs=pd.DataFrame(obs, index=pd.Index(barcodes, name="barcode")),
            var=pd.DataFrame({"gene_name": self.gene_names()}, index=pd.Index(self.gene_ids(), name="gene_id")),
            obsm=obsm,
        )
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            a.var["svg_qval"] = svg["qval"]
            cats = b_svg.get("categories")
            if cats:
                codes = np.asarray(svg["category"], dtype=np.int64)
                if codes.size and (int(codes.min()) < 0 or int(codes.max()) >= len(cats)):
                    raise PbxError("Category code out of range in block 'gene/svg'")
                a.var["svg_category"] = pd.Categorical.from_codes(codes, cats)
            else:
                a.var["svg_category"] = pd.Categorical(svg["category"])
        a.uns["pbx"] = {k: v for k, v in self.meta.items() if isinstance(v, (str, int, float))}
        return a


def read_pbx(
    source: str | os.PathLike[str],
    *,
    as_anndata: bool = False,
    load_counts: bool = True,
    cell_mask: Any = None,
) -> Any:
    """Open a `.pbx` file or URL and return an `AnnData` (if `as_anndata=True`) or plain dict."""
    with PbxReader(source) as r:
        return (
            r.to_anndata(load_counts=load_counts, cell_mask=cell_mask)
            if as_anndata
            else r.to_dict(load_counts=load_counts, cell_mask=cell_mask)
        )


def load_pbx_manifest_mask(manifest_path: str | os.PathLike[str], run_entry: dict[str, Any]) -> np.ndarray | None:
    """Read a `pbx-manifest/v1` bit-packed `cell_mask` (`np.packbits` MSB-first) for one run."""
    cm = run_entry.get("cell_mask")
    if not cm:
        return None
    n_cells = int(run_entry["n_cells"])
    n_bytes = (n_cells + 7) // 8
    uri = str(cm["uri"])
    if not uri.lower().startswith(("http://", "https://", "gs://")) and not os.path.isabs(uri):
        uri = os.path.join(os.path.dirname(os.fspath(manifest_path)), uri)
    offset = int(cm.get("offset", 0))
    if offset < 0:
        raise PbxError(f"Negative cell_mask offset {offset}")
    if uri.lower().startswith(("http://", "https://")):
        raw = _HttpRangeSource(uri).read(offset, n_bytes)
    else:
        with open(uri, "rb") as fh:
            fh.seek(offset)
            raw = fh.read(n_bytes)
    if len(raw) != n_bytes:
        raise PbxError(f"Truncated cell_mask read: wanted {n_bytes}B, got {len(raw)}B")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big")[:n_cells].astype(bool)
    if "kept" in cm and int(bits.sum()) != int(cm["kept"]):
        raise PbxError(f"cell_mask kept count {int(bits.sum())} != declared {int(cm['kept'])}")
    return bits


def read_pbx_manifest(manifest_path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Parse a `pbx-manifest/v1` JSON (or `.json.gz`) manifest and resolve relative URIs + cell masks."""
    p = os.fspath(manifest_path)
    if p.lower().endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            doc = json.load(fh)
    else:
        with open(p, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    if doc.get("schema") != "pbx-manifest/v1":
        raise PbxError(f"Unsupported manifest schema {doc.get('schema')!r}")
    base_dir = os.path.dirname(p)
    out = []
    for run in doc.get("runs", []):
        uri = str(run["uri"])
        if not uri.lower().startswith(("http://", "https://", "gs://")) and not os.path.isabs(uri):
            uri = os.path.join(base_dir, uri)
        mask = load_pbx_manifest_mask(p, run)
        entry = dict(run)
        entry["resolved_uri"] = uri
        entry["resolved_cell_mask"] = mask
        out.append(entry)
    return out


# ==================== RHEON-SPECIFIC INGESTION & ZERO-PICKLE PCA EMBEDDING ====================

def _gene_keys(reader: PbxReader) -> list[str]:
    """Stable gene identifiers matched strictly by ID/name (never by column index)."""
    ids = reader.gene_ids()
    names = reader.gene_names()
    return [gid if gid else gnm for gid, gnm in zip(ids, names)]


def _prepare_counts_for_null(counts_csr: sparse.csr_matrix, *, has_counts: bool) -> sparse.csr_matrix | None:
    """Apply the PBX v1 rounding contract (`small_frac <= 0.01` -> `np.rint`, else skip integer null)."""
    if not has_counts or counts_csr is None:
        return None
    d = counts_csr.data
    if d.size == 0:
        return counts_csr
    if not np.any(np.abs(d - np.rint(d)) > 1e-4):
        return counts_csr
    total = float(d.sum())
    if total <= 0.0:
        return None
    small_frac = float(d[d <= 0.5].sum() / total)
    if small_frac > 0.01:
        # Per PBX_METHOD_CONTRACT.md: above 1% mass lost to rounding, do not force integer counts.
        return None
    c_int = counts_csr.copy()
    c_int.data = np.rint(c_int.data)
    c_int.eliminate_zeros()
    return c_int


def _normalize_matrix(
    C: sparse.csr_matrix,
    *,
    is_counts: bool,
    is_proteomics: bool,
    target_sum: float = 1e4,
) -> tuple[sparse.csr_matrix | np.ndarray, np.ndarray | None]:
    """Normalize counts (CP10k+log1p) or preserve proteomics missing==NaN intensities."""
    if is_proteomics:
        # Missing entries in proteomics CSR mean unmeasured (NaN), NOT zero!
        dense = np.full(C.shape, np.nan, dtype=np.float64)
        coo = C.tocoo()
        dense[coo.row, coo.col] = coo.data.astype(np.float64, copy=False)
        return dense, None
    Cf = C.astype(np.float64, copy=True)
    if is_counts:
        rs = np.asarray(Cf.sum(axis=1)).ravel()
        inv = np.where(rs > 0.0, target_sum / np.maximum(rs, 1.0), 0.0)
        Cf = sparse.diags(inv) @ Cf
        Cf.data = np.log1p(np.maximum(Cf.data, 0.0))
    return Cf.tocsr(), None


def _fit_pbx_pca(
    C: sparse.csr_matrix,
    gene_keys: list[str],
    *,
    is_counts: bool,
    is_proteomics: bool = False,
    n_hvgs: int = 2000,
    n_pcs: int = 50,
    random_state: int = 0,
    gene_names: list[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic sparse HVG + centered PCA fallback for `.pbx` files without a `latent` block."""
    n, g = C.shape
    if n == 0 or g == 0:
        return np.empty((n, 0), dtype=np.float64), {
            "mode": "pca",
            "is_counts": bool(is_counts),
            "is_proteomics": bool(is_proteomics),
            "gene_keys": [],
            "mean": np.empty(0, dtype=np.float64),
            "components": np.empty((0, 0), dtype=np.float64),
        }

    norm_mat, _ = _normalize_matrix(C, is_counts=is_counts, is_proteomics=is_proteomics)
    if is_proteomics:
        obs_cnt = np.sum(np.isfinite(norm_mat), axis=0)
        keep_obs = obs_cnt >= 2
        if not np.any(keep_obs):
            keep_obs = obs_cnt >= 1
        col_idx_all = np.flatnonzero(keep_obs)
        sub_all = norm_mat[:, col_idx_all]
        mean_all = np.nanmean(sub_all, axis=0)
        var_all = np.nanvar(sub_all, axis=0)
        k_hvg = min(int(n_hvgs), len(col_idx_all))
        ord_v = np.argsort(-var_all, kind="mergesort")[:k_hvg]
        sel_cols = np.sort(col_idx_all[ord_v])
        X_sub = norm_mat[:, sel_cols]
        mu = np.nanmean(X_sub, axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        Xc = np.where(np.isfinite(X_sub), X_sub - mu[None, :], 0.0)
    else:
        mu_all = np.asarray(norm_mat.mean(axis=0)).ravel()
        sq = norm_mat.copy()
        sq.data **= 2
        var_all = np.maximum(np.asarray(sq.mean(axis=0)).ravel() - mu_all * mu_all, 0.0)
        k_hvg = min(int(n_hvgs), g)
        sel_cols = np.sort(np.argsort(-var_all, kind="mergesort")[:k_hvg])
        X_sub = norm_mat[:, sel_cols].toarray()
        mu = X_sub.mean(axis=0)
        Xc = X_sub - mu[None, :]

    k_pc = max(1, min(int(n_pcs), n - 1, Xc.shape[1])) if n > 1 and Xc.shape[1] > 0 else 0
    if k_pc == 0:
        return np.empty((n, 0), dtype=np.float64), {
            "mode": "pca",
            "is_counts": bool(is_counts),
            "is_proteomics": bool(is_proteomics),
            "gene_keys": [gene_keys[int(j)] for j in sel_cols],
            "mean": mu.astype(np.float64),
            "components": np.empty((len(sel_cols), 0), dtype=np.float64),
        }
    _n_pos = int(np.sum(np.any(Xc != 0.0, axis=0)))
    if _n_pos == 0:
        comps = np.zeros((Xc.shape[1], k_pc), dtype=np.float64)
        scores = np.zeros((n, k_pc), dtype=np.float64)
    elif min(Xc.shape) <= 500 or k_pc >= min(Xc.shape) - 1 or k_pc >= _n_pos:
        u, s, vt = np.linalg.svd(Xc, full_matrices=False)
        comps = vt[:k_pc].T.copy()
        scores = u[:, :k_pc] * s[:k_pc]
    else:
        from scipy.sparse.linalg import svds
        rng_svd = np.random.default_rng(int(random_state))
        v0 = rng_svd.standard_normal(min(Xc.shape))
        try:
            u, s, vt = svds(Xc, k=k_pc, v0=v0)
            ord_s = np.argsort(-s)
            u = u[:, ord_s]
            s = s[ord_s]
            vt = vt[ord_s, :]
            comps = vt.T.copy()
            scores = u * s[None, :]
        except Exception:
            q_dim = min(Xc.shape[1], k_pc + 10)
            omega = rng_svd.standard_normal((Xc.shape[1], q_dim))
            Q, _ = np.linalg.qr(Xc @ omega, mode="reduced")
            for _ in range(2):
                Q, _ = np.linalg.qr(Xc @ (Xc.T @ Q), mode="reduced")
            B = Q.T @ Xc
            ub, sb, vtb = np.linalg.svd(B, full_matrices=False)
            k_eff = min(k_pc, len(sb))
            comps = np.zeros((Xc.shape[1], k_pc), dtype=np.float64)
            scores = np.zeros((n, k_pc), dtype=np.float64)
            comps[:, :k_eff] = vtb[:k_eff].T
            scores[:, :k_eff] = (Q @ ub[:, :k_eff]) * sb[:k_eff][None, :]
    # Deterministic sign convention on principal components
    for j in range(comps.shape[1]):
        idx_max = int(np.argmax(np.abs(comps[:, j])))
        if comps[idx_max, j] < 0.0:
            comps[:, j] *= -1.0
            scores[:, j] *= -1.0
    embed_state = {
        "mode": "pca",
        "is_counts": bool(is_counts),
        "is_proteomics": bool(is_proteomics),
        "gene_keys": [gene_keys[int(j)] for j in sel_cols],
        "gene_names": [gene_names[int(j)] for j in sel_cols] if gene_names is not None else [gene_keys[int(j)] for j in sel_cols],
        "mean": mu.astype(np.float64),
        "components": comps.astype(np.float64),
    }
    return np.asarray(scores, dtype=np.float64), embed_state


def _transform_pbx_pca(
    C: sparse.csr_matrix,
    gene_keys: list[str],
    embed_state: dict[str, Any],
    *,
    gene_names: list[str] | None = None,
) -> np.ndarray:
    """Project a query `.pbx` matrix onto saved HVG+PCA basis matching strictly by gene ID/name."""
    n = C.shape[0]
    target_keys: list[str] = list(embed_state["gene_keys"])
    target_names: list[str] = list(embed_state.get("gene_names", target_keys))
    mu = np.asarray(embed_state["mean"], dtype=np.float64)
    comps = np.asarray(embed_state["components"], dtype=np.float64)
    if comps.shape[1] == 0:
        return np.empty((n, 0), dtype=np.float64)
    is_counts = bool(embed_state.get("is_counts", False))
    is_proteomics = bool(embed_state.get("is_proteomics", False))

    key_map = {gk: i for i, gk in enumerate(gene_keys) if gk}
    name_map = {gn: i for i, gn in enumerate(gene_names) if gn} if gene_names is not None else {}
    dst_cols: list[int] = []
    src_cols: list[int] = []
    for dst_j, (tk, tn) in enumerate(zip(target_keys, target_names)):
        src_j = key_map.get(tk)
        if src_j is None and tn:
            src_j = key_map.get(tn)
        if src_j is None and tn:
            src_j = name_map.get(tn)
        if src_j is None and tk:
            src_j = name_map.get(tk)
        if src_j is not None:
            dst_cols.append(dst_j)
            src_cols.append(src_j)
    if len(dst_cols) == 0 and len(target_keys) > 0:
        raise ValueError(
            "Query .pbx file shares 0 genes with the fitted Rheon model's HVG basis "
            "(matched by gene_id and gene_name)."
        )

    norm_mat, _ = _normalize_matrix(C, is_counts=is_counts, is_proteomics=is_proteomics)
    if is_proteomics:
        Xc = np.zeros((n, len(target_keys)), dtype=np.float64)
        sub = np.asarray(norm_mat[:, src_cols], dtype=np.float64)
        Xc[:, dst_cols] = np.where(np.isfinite(sub), sub - mu[dst_cols][None, :], 0.0)
    else:
        Xc = np.broadcast_to(-mu[None, :], (n, len(target_keys))).astype(np.float64, copy=True)
        sub = norm_mat.tocsc()[:, src_cols].toarray().astype(np.float64, copy=False)
        Xc[:, dst_cols] = sub - mu[dst_cols][None, :]
    return Xc @ comps


def _resolve_pbx_root(reader: PbxReader, root: Any, row_idx: np.ndarray | None) -> Any:
    if root is None or not isinstance(root, str):
        return root
    barcodes = reader.barcodes()
    if row_idx is not None:
        barcodes = _slice_any(barcodes, row_idx)
    if root in barcodes:
        return barcodes.index(root)
    if ":" in root:
        col, val = root.split(":", 1)
        if col in reader.cell_columns:
            arr = reader.cell_column(col)
            if row_idx is not None:
                arr = _slice_any(arr, row_idx)
            hits = np.flatnonzero(np.asarray(arr, dtype=object).astype(str) == val)
            if len(hits):
                return hits
    for cand in ("cell_type", "cluster", "domain"):
        if cand in reader.cell_columns:
            arr = reader.cell_column(cand)
            if row_idx is not None:
                arr = _slice_any(arr, row_idx)
            hits = np.flatnonzero(np.asarray(arr, dtype=object).astype(str) == root)
            if len(hits):
                return hits
    raise ValueError(f"Could not resolve root {root!r} from .pbx barcodes or cell annotations")


def _resolve_pbx_vector(reader: PbxReader, spec: Any, row_idx: np.ndarray | None) -> Any:
    if spec is None or not isinstance(spec, str):
        return spec
    if spec in reader.cell_columns:
        arr = reader.cell_column(spec)
        if row_idx is not None:
            arr = _slice_any(arr, row_idx)
        return np.asarray(arr, dtype=np.float64)
    raise ValueError(f"Column {spec!r} not found in .pbx cell blocks (available: {reader.cell_columns})")


def _latent_basis_fingerprint(reader: PbxReader) -> str:
    """Deterministic fingerprint of a `.pbx` file's `cell/latent` coordinate basis."""
    blk = reader.blocks.get("latent") or reader.blocks.get("cell/latent") or {}
    for key in ("basis_id", "latent_basis_id"):
        val = blk.get(key) or reader.meta.get(key)
        if val:
            return f"basis:{val}"
    payload = {
        "header_crc32": getattr(reader, "_header_crc32", None),
        "dir_crc32": getattr(reader, "_dir_crc32", None),
        "n_cells": reader.n_cells,
        "n_genes": reader.n_genes,
        "block": blk,
        "dataset_id": reader.meta.get("dataset_id") or reader.meta.get("accession"),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def extract_pbx_inputs(
    source: Any,
    *,
    counts: Any = None,
    root: Any = None,
    time_labels: Any = None,
    potency_prior: Any = None,
    cell_mask: Any = None,
    random_state: int = 0,
) -> tuple[np.ndarray, Any, Any, Any, Any, dict[str, Any]]:
    """Extract `(X, counts, root, time_labels, potency_prior, embed_state)` from a `.pbx` source."""
    own = not isinstance(source, PbxReader)
    reader = PbxReader(source) if own else source
    try:
        row_idx = None if cell_mask is None else _normalize_cell_mask(cell_mask, reader.n_cells)
        lat = reader.latent()
        has_counts = reader.has_counts_matrix
        is_prot = reader.modality == "proteomics"
        need_csr = (lat is None) or (counts is None and has_counts)
        counts_csr = reader.read_counts_csr() if need_csr else None
        if counts_csr is not None and row_idx is not None:
            counts_csr = counts_csr[row_idx].tocsr()

        if lat is not None:
            X = np.asarray(lat if row_idx is None else lat[row_idx], dtype=np.float64)
            embed_state = {
                "mode": "latent",
                "dim": int(X.shape[1]),
                "latent_fingerprint": _latent_basis_fingerprint(reader),
            }
        else:
            assert counts_csr is not None
            X, embed_state = _fit_pbx_pca(
                counts_csr,
                _gene_keys(reader),
                is_counts=has_counts,
                is_proteomics=is_prot,
                random_state=random_state,
                gene_names=reader.gene_names(),
            )

        out_counts = counts if counts is not None else _prepare_counts_for_null(counts_csr, has_counts=has_counts)
        out_root = _resolve_pbx_root(reader, root, row_idx)
        out_time = _resolve_pbx_vector(reader, time_labels, row_idx)
        out_pot = _resolve_pbx_vector(reader, potency_prior, row_idx)
        return X, out_counts, out_root, out_time, out_pot, embed_state
    finally:
        if own:
            reader.close()


def extract_pbx_query(
    source: Any,
    embed_state: dict[str, Any] | None,
    *,
    cell_mask: Any = None,
) -> np.ndarray:
    """Extract query feature matrix `X_new` from a `.pbx` source matching the fitted model's representation."""
    own = not isinstance(source, PbxReader)
    reader = PbxReader(source) if own else source
    try:
        row_idx = None if cell_mask is None else _normalize_cell_mask(cell_mask, reader.n_cells)
        mode = None if embed_state is None else embed_state.get("mode")
        if mode == "pca":
            C = reader.read_counts_csr()
            if row_idx is not None:
                C = C[row_idx].tocsr()
            return _transform_pbx_pca(C, _gene_keys(reader), embed_state, gene_names=reader.gene_names())
        lat = reader.latent()
        if lat is None:
            raise ValueError(
                "Query .pbx file has no `latent` block, while the fitted Rheon model expects latent coordinates."
            )
        if embed_state is None or mode != "latent" or not embed_state.get("latent_fingerprint"):
            raise ValueError(
                "Cannot map a `.pbx` file's `latent` embedding onto a model that was not fitted with a "
                "verified `.pbx` latent basis fingerprint. Fit directly on a `.pbx` source (or gene-aligned counts) "
                "so the query basis can be verified."
            )
        fit_fp = embed_state["latent_fingerprint"]
        if _latent_basis_fingerprint(reader) != fit_fp:
            raise ValueError(
                "Query .pbx file carries an independent `latent` embedding from a different file "
                "whose coordinate basis is not aligned with the fitted .pbx file's `latent` space. "
                "Fit and transform from gene-aligned counts (or align both latent embeddings into a shared basis first)."
            )
        return np.asarray(lat if row_idx is None else lat[row_idx], dtype=np.float64)
    finally:
        if own:
            reader.close()
