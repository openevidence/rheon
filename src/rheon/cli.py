"""Command-line interface for Rheon supporting `.pbx`, `.npy`, `.npz`, and `.h5ad` inputs."""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from ._pbx import PbxReader, is_pbx_source
from .model import Rheon


def _load_matrix_input(path: str, *, key: str | None = None) -> tuple[Any, Any]:
    if is_pbx_source(path):
        return path, None
    low = path.lower()
    if low.endswith(".npy"):
        return np.load(path, allow_pickle=False), None
    if low.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            k = key or ("X_pca" if "X_pca" in z.files else ("X" if "X" in z.files else z.files[0]))
            return np.asarray(z[k], dtype=np.float64), None
    if low.endswith(".h5ad"):
        import anndata as ad

        adata = ad.read_h5ad(path)
        if key and key in adata.obsm:
            X = np.asarray(adata.obsm[key], dtype=np.float64)
        elif "X_pca" in adata.obsm:
            X = np.asarray(adata.obsm["X_pca"], dtype=np.float64)
        elif "X_latent" in adata.obsm:
            X = np.asarray(adata.obsm["X_latent"], dtype=np.float64)
        else:
            X = adata.X
        return X, None
    raise ValueError(f"Unsupported input format: {path}")


def _cmd_inspect(args: argparse.Namespace) -> int:
    with PbxReader(args.input) as r:
        lat = r.latent()
        info = {
            "path": r.path,
            "n_cells": r.n_cells,
            "n_genes": r.n_genes,
            "modality": r.modality,
            "has_counts_matrix": r.has_counts_matrix,
            "latent_shape": None if lat is None else list(lat.shape),
            "cell_columns": r.cell_columns,
            "blocks": sorted(r.blocks.keys()),
        }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    X, counts = _load_matrix_input(args.input, key=args.key)
    root: Any = args.root
    if root is not None:
        try:
            root = int(root)
        except ValueError:
            pass
    m = Rheon(device=args.device, random_state=args.seed).fit(
        X,
        counts=counts,
        root=root,
        time_labels=args.time_col,
        potency_prior=args.potency_col,
    )
    if args.save_model:
        m.save(args.save_model)
    if args.out:
        np.savez(
            args.out,
            pseudotime=np.asarray(m.pseudotime_, dtype=np.float64),
            root_distance=np.asarray(m.root_distance_, dtype=np.float64),
            fate_probs=np.asarray(m.fate_probs_, dtype=np.float64),
            branch_labels=np.asarray(m.branch_labels_, dtype=np.int64),
            is_static=np.asarray(m.is_static_, dtype=bool),
        )
    summary = {
        "abstained": bool(m.abstained_),
        "n_fates": int(m.n_fates_),
        "n_cycles": int(m.n_cycles_),
        "count_mode": str(m.count_mode_),
        "bits": float(m.support_.get("bits", 0.0)),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_transform(args: argparse.Namespace) -> int:
    m = Rheon.load(args.model)
    X_new, _ = _load_matrix_input(args.input, key=args.key)
    res = m.transform(X_new)
    if args.out:
        np.savez(args.out, **{k: np.asarray(v) for k, v in res.items() if v is not None})
    summary = {
        "n_query": int(len(res["pseudotime"])),
        "median_p_id": float(np.nanmedian(res["p_id"])) if len(res["p_id"]) else float("nan"),
    }
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rheon", description="Rheon trajectory inference CLI (.pbx, .h5ad, .npy, .npz)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect a .pbx file header and blocks")
    p_ins.add_argument("input", help="Path or HTTP(S) URL to .pbx file")
    p_ins.set_defaults(func=_cmd_inspect)

    p_fit = sub.add_parser("fit", help="Fit Rheon to a .pbx, .h5ad, .npy, or .npz dataset")
    p_fit.add_argument("input", help="Input path or .pbx URL")
    p_fit.add_argument("--key", default=None, help="Array or obsm key for .npz/.h5ad")
    p_fit.add_argument("--root", default=None, help="Root cell index, barcode, or cell annotation")
    p_fit.add_argument("--time-col", default=None, help="Cell annotation column for time_labels (.pbx)")
    p_fit.add_argument("--potency-col", default=None, help="Cell annotation column for potency_prior (.pbx)")
    p_fit.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p_fit.add_argument("--seed", type=int, default=0)
    p_fit.add_argument("--save-model", default=None, help="Save fitted model .npz")
    p_fit.add_argument("--out", default=None, help="Write output arrays .npz")
    p_fit.set_defaults(func=_cmd_fit)

    p_tr = sub.add_parser("transform", help="Project a query dataset onto a saved Rheon model")
    p_tr.add_argument("model", help="Saved Rheon model .npz")
    p_tr.add_argument("input", help="Query .pbx, .h5ad, .npy, or .npz path")
    p_tr.add_argument("--key", default=None, help="Array or obsm key for .npz/.h5ad")
    p_tr.add_argument("--out", default=None, help="Write transform output .npz")
    p_tr.set_defaults(func=_cmd_transform)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
