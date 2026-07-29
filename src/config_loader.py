"""
config_loader.py — normalise YAML configs for NLVideoSearcher / Route A.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Literal

from .ingest_p3 import apply_ingest_mode

Stage2Reranker = Literal["itm", "filip", "none"]


def resolve_stage2_reranker(search: dict) -> Stage2Reranker:
    """
    Single switch for stage-2 reranker.

    Prefer ``search.stage2_reranker`` (``itm`` | ``filip`` | ``none``).
    Legacy booleans ``use_itm_reranker`` / ``use_filip_reranker`` still work.
    """
    raw = search.get("stage2_reranker")
    if raw is not None:
        mode = str(raw).strip().lower()
        if mode in ("off", "false", "0", ""):
            return "none"
        if mode in ("itm", "filip", "none"):
            return mode  # type: ignore[return-value]
        raise ValueError(
            f"search.stage2_reranker must be itm, filip, or none (got {raw!r})"
        )

    if search.get("use_filip_reranker"):
        return "filip"
    if search.get("use_itm_reranker"):
        return "itm"
    return "none"


def _sync_stage2_reranker_flags(search: dict) -> None:
    """Normalize legacy booleans from ``stage2_reranker``."""
    mode = resolve_stage2_reranker(search)
    search["stage2_reranker"] = mode
    search["use_itm_reranker"] = mode == "itm"
    search["use_filip_reranker"] = mode == "filip"


def normalize_config(cfg: dict) -> dict:
    """
    Merge Route A ``kria_clip_blip1_safe.yaml`` fields into the schema
    expected by ``NLVideoSearcher`` (index / pipeline / engine / search).
    """
    out: Dict[str, Any] = deepcopy(cfg)

    # P3 ingest presets (nlvs-vcu-hls): auto | p3 | opencv_hls | baseline | vcu_hls
    if out.get("pipeline", {}).get("ingest_mode"):
        out = apply_ingest_mode(out)

    eng = out.setdefault("engine", {})

    if out.get("backend") is None:
        out["backend"] = "kria" if eng.get("type") == "kria" else out.get("backend", "pc")

    # RN50 hybrid: infer visual_mode from clip_backend or attnpool_path
    if not eng.get("visual_mode"):
        if eng.get("clip_backend") == "rn50" or eng.get("attnpool_path"):
            eng["visual_mode"] = "rn50_hybrid"
        elif eng.get("awq_bert_path") and not eng.get("xmodel_path"):
            eng["visual_mode"] = "blip1"

    # open_clip text aliases
    eng.setdefault("text_model_name", eng.get("model_name", "RN50"))
    eng.setdefault("text_pretrained", eng.get("pretrained", "openai"))
    eng.setdefault("awq_text_path", eng.get("clip_text_awq_path"))

    # qdrant block (safe yaml) → index block (searcher)
    if "index" not in out:
        q = out.get("qdrant", {})
        out["index"] = {
            "embed_dim": q.get("vector_dim", eng.get("embed_dim", 1024)),
            "backend": "qdrant",
            "qdrant_path": q.get("path", "./local_qdrant_db"),
            "qdrant_collection": q.get(
                "collection", "nlvs_segments_kria_rn50"
            ),
        }

    # indexer block → pipeline + frames_per_window
    if "pipeline" not in out:
        idx = out.get("indexer", {})
        out["pipeline"] = {
            "video_backend": "opencv",
            "window_sec": float(idx.get("segment_seconds", 10.0)),
            "overlap_ratio": float(idx.get("overlap_ratio", 0.30)),
        }
        eng.setdefault("frames_per_window", int(idx.get("frames_per_segment", 8)))

    # search: top_k = retrieval breadth, final_k = output after rerank
    search = out.setdefault("search", {})
    if "retrieval_top_k" not in search and search.get("top_k") is not None:
        search["retrieval_top_k"] = int(search["top_k"])
    if search.get("final_k") is not None:
        search["top_k"] = int(search["final_k"])

    _sync_stage2_reranker_flags(search)

    return out
