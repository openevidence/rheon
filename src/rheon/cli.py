"""Command-line interface for Rheon supporting `.pbx`, `.h5ad`, `.npy`, and `.npz` inputs."""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from ._pbx import PbxReader, is_pbx_source
from .anndata_io import embed_anndata
from .device import normalize_n_threads
from .field import Velocity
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
        if key is not None:
            if key not in adata.obsm:
                raise ValueError(
                    f"Key {key!r} not found in {path} obsm (available: {sorted(adata.obsm.keys())})"
                )
            X = np.asarray(adata.obsm[key], dtype=np.float64)
        elif "X_pca" in adata.obsm:
            X = np.asarray(adata.obsm["X_pca"], dtype=np.float64)
        elif "X_latent" in adata.obsm:
            X = np.asarray(adata.obsm["X_latent"], dtype=np.float64)
        else:
            X = adata.X
        return X, None
    raise ValueError(f"Unsupported input format: {path}")


def _save_fit_npz(out_path: str, m: Rheon) -> None:
    np.savez(
        out_path,
        pseudotime=np.asarray(m.pseudotime_, dtype=np.float64),
        root_distance=np.asarray(m.root_distance_, dtype=np.float64) if m.root_distance_ is not None else np.empty(0, dtype=np.float64),
        fate_probs=np.asarray(m.fate_probs_, dtype=np.float64),
        branch_labels=np.asarray(m.branch_labels_, dtype=np.int64),
        is_static=np.asarray(m.is_static_, dtype=bool),
    )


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
    in_low = args.input.lower()
    out_is_h5ad = bool(args.out and args.out.lower().endswith(".h5ad"))

    if in_low.endswith(".h5ad") or (is_pbx_source(args.input) and out_is_h5ad):
        if in_low.endswith(".h5ad"):
            import anndata as ad

            adata = ad.read_h5ad(args.input)
            if args.key is not None:
                if args.key not in adata.obsm:
                    raise ValueError(
                        f"Key {args.key!r} not found in {args.input} obsm (available: {sorted(adata.obsm.keys())})"
                    )
                use_rep = args.key
            elif "X_pca" in adata.obsm:
                use_rep = "X_pca"
            elif "X_latent" in adata.obsm:
                use_rep = "X_latent"
            else:
                use_rep = "X_pca"

            root: Any = args.root
            if root is not None:
                if args.root_cluster_key is not None or root in adata.obs_names:
                    root = str(root)
                else:
                    try:
                        root = int(root)
                    except ValueError:
                        pass
            ad_in: Any = adata
        else:
            ad_in = args.input
            use_rep = args.key or "X_pca"
            root = args.root
            if root is not None and args.root_cluster_key is None:
                try:
                    root = int(root)
                except ValueError:
                    pass

        ad_out, m = embed_anndata(
            ad_in,
            use_rep=use_rep,
            time_key=args.time_col,
            potency_key=args.potency_col,
            root=root,
            root_cluster_key=args.root_cluster_key,
            counts_layer=args.counts_layer,
            device=args.device,
            random_state=args.seed,
            n_threads=args.threads,
        )
        if args.save_model:
            m.save(args.save_model)
        if args.out:
            if out_is_h5ad:
                ad_out.write_h5ad(args.out)
            else:
                _save_fit_npz(args.out, m)
    else:
        X, counts = _load_matrix_input(args.input, key=args.key)
        root = args.root
        if root is not None:
            try:
                root = int(root)
            except ValueError:
                pass
        if out_is_h5ad:
            import anndata as ad

            ad_in = ad.AnnData(X=np.asarray(X, dtype=np.float64))
            ad_in.obsm["X_pca"] = np.asarray(X, dtype=np.float64)
            ad_out, m = embed_anndata(
                ad_in,
                use_rep="X_pca",
                root=root,
                embedding_key=None,
                device=args.device,
                random_state=args.seed,
                n_threads=args.threads,
            )
            if args.save_model:
                m.save(args.save_model)
            ad_out.write_h5ad(args.out)
        else:
            m = Rheon(device=args.device, random_state=args.seed, n_threads=args.threads).fit(
                X,
                counts=counts,
                root=root,
                time_labels=args.time_col,
                potency_prior=args.potency_col,
            )
            if args.save_model:
                m.save(args.save_model)
            if args.out:
                _save_fit_npz(args.out, m)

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
    if args.threads is not None:
        m.n_threads = normalize_n_threads(args.threads)
    out_is_h5ad = bool(args.out and args.out.lower().endswith(".h5ad"))

    if args.input.lower().endswith(".h5ad") and out_is_h5ad:
        import anndata as ad

        adata = ad.read_h5ad(args.input)
        if args.key is not None:
            if args.key not in adata.obsm:
                raise ValueError(
                    f"Key {args.key!r} not found in {args.input} obsm (available: {sorted(adata.obsm.keys())})"
                )
            X_new = np.asarray(adata.obsm[args.key], dtype=np.float64)
        elif "X_pca" in adata.obsm:
            X_new = np.asarray(adata.obsm["X_pca"], dtype=np.float64)
        elif "X_latent" in adata.obsm:
            X_new = np.asarray(adata.obsm["X_latent"], dtype=np.float64)
        else:
            X_new = adata.X
        res = m.transform(X_new)
        adata.obs["rheon_pseudotime"] = np.asarray(res["pseudotime"], dtype=np.float64)
        if res.get("root_distance") is not None:
            adata.obs["rheon_root_distance"] = np.asarray(res["root_distance"], dtype=np.float64)
        adata.obs["rheon_cyclic_phase"] = np.asarray(res["cyclic_phase"], dtype=np.float64)
        adata.obs["rheon_growth_rate"] = np.asarray(res["growth_rate"], dtype=np.float64)
        adata.obs["rheon_is_static"] = np.asarray(res["is_static"], dtype=bool)
        adata.obs["rheon_p_id"] = np.asarray(res["p_id"], dtype=np.float64)
        adata.obsm["rheon_fate_probs"] = np.asarray(res["fate_probs"], dtype=np.float64)
        vel = res.get("velocity")
        if isinstance(vel, Velocity):
            v_left = vel.left if vel.rows is None else vel.left[vel.rows]
            adata.obsm["rheon_velocity_left"] = np.asarray(v_left, dtype=np.float64)
            adata.uns["rheon_velocity_right"] = np.asarray(vel.right, dtype=np.float64)
        elif vel is not None:
            adata.obsm["rheon_velocity"] = np.asarray(vel, dtype=np.float64)
        adata.write_h5ad(args.out)
    else:
        X_new, _ = _load_matrix_input(args.input, key=args.key)
        res = m.transform(X_new)
        if args.out:
            if out_is_h5ad:
                import anndata as ad

                n_q = int(len(res["pseudotime"]))
                adata = ad.AnnData(X=np.zeros((n_q, 0), dtype=np.float32))
                adata.obs["rheon_pseudotime"] = np.asarray(res["pseudotime"], dtype=np.float64)
                if res.get("root_distance") is not None:
                    adata.obs["rheon_root_distance"] = np.asarray(res["root_distance"], dtype=np.float64)
                adata.obs["rheon_cyclic_phase"] = np.asarray(res["cyclic_phase"], dtype=np.float64)
                adata.obs["rheon_growth_rate"] = np.asarray(res["growth_rate"], dtype=np.float64)
                adata.obs["rheon_is_static"] = np.asarray(res["is_static"], dtype=bool)
                adata.obs["rheon_p_id"] = np.asarray(res["p_id"], dtype=np.float64)
                adata.obsm["rheon_fate_probs"] = np.asarray(res["fate_probs"], dtype=np.float64)
                adata.write_h5ad(args.out)
            else:
                np.savez(
                    args.out,
                    **{k: np.asarray(v) for k, v in res.items() if v is not None and not isinstance(v, Velocity)},
                )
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
    p_fit.add_argument("--root-cluster-key", default=None, help="AnnData obs column when --root names a cluster")
    p_fit.add_argument("--counts-layer", default=None, help="AnnData layer holding raw counts")
    p_fit.add_argument("--time-col", default=None, help="Cell annotation column for time_labels (.pbx/.h5ad)")
    p_fit.add_argument("--potency-col", default=None, help="Cell annotation column for potency_prior (.pbx/.h5ad)")
    p_fit.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p_fit.add_argument("--threads", type=int, default=None, help="Maximum CPU worker threads")
    p_fit.add_argument("--seed", type=int, default=0)
    p_fit.add_argument("--save-model", default=None, help="Save fitted model .npz")
    p_fit.add_argument("--out", default=None, help="Write output (.h5ad or .npz)")
    p_fit.set_defaults(func=_cmd_fit)

    p_tr = sub.add_parser("transform", help="Project a query dataset onto a saved Rheon model")
    p_tr.add_argument("model", help="Saved Rheon model .npz")
    p_tr.add_argument("input", help="Query .pbx, .h5ad, .npy, or .npz path")
    p_tr.add_argument("--key", default=None, help="Array or obsm key for .npz/.h5ad")
    p_tr.add_argument("--threads", type=int, default=None, help="Maximum CPU worker threads")
    p_tr.add_argument("--out", default=None, help="Write transform output (.h5ad or .npz)")
    p_tr.set_defaults(func=_cmd_transform)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
