"""
Rheon: Self-Calibrating Manifold Flow, Closed-Loop Homology, and Cell-Fate Inference.
"""
from __future__ import annotations

__version__ = "0.20.2"
__all__ = [
    "Rheon",
    "PbxError",
    "PbxReader",
    "read_pbx",
    "read_pbx_manifest",
    "embed_anndata",
    "fit_anndata",
    "transform_anndata",
    "project_velocity_to_embedding",
    "score_switch_genes",
    "rank_driver_genes",
    "shannon_transcriptional_entropy",
    "driver_table",
    "interaction_space",
]

_EXPORTS = {
    "Rheon": (".model", "Rheon"),
    "PbxError": ("._pbx", "PbxError"),
    "PbxReader": ("._pbx", "PbxReader"),
    "read_pbx": ("._pbx", "read_pbx"),
    "read_pbx_manifest": ("._pbx", "read_pbx_manifest"),
    "embed_anndata": (".anndata_io", "embed_anndata"),
    "fit_anndata": (".anndata_io", "fit_anndata"),
    "transform_anndata": (".anndata_io", "transform_anndata"),
    "project_velocity_to_embedding": (".anndata_io", "project_velocity_to_embedding"),
    "score_switch_genes": (".drivers", "score_switch_genes"),
    "rank_driver_genes": (".drivers", "rank_driver_genes"),
    "shannon_transcriptional_entropy": (".drivers", "shannon_transcriptional_entropy"),
    "driver_table": (".drivers", "driver_table"),
    "interaction_space": (".drivers", "interaction_space"),
}


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    mod = import_module(target[0], __name__)
    val = getattr(mod, target[1])
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
