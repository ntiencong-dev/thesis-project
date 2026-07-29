"""
ingest_p3.py — P3 peak ingest presets and auto-resolution for NLVS index path.

Skill: nlvs-vcu-hls (+ nlvs-vcu-allegro for SmartCam / OMX probe).

Modes
-----
  auto       — VCU hw_ready → p3 (gstreamer_vvas sparse + hls); else opencv_hls
  p3         — full P3: VCU/VVAS sparse + NV12 + batched HLS preprocess
  opencv_hls — OpenCV decode + HLS preprocess (recommended short clips on SmartCam)
  baseline   — OpenCV + CPU preprocess (legacy)
  vcu_hls    — P1+P2 only (gstreamer_vcu sparse + hls)

Set in YAML::

    pipeline:
      ingest_mode: auto

Or CLI: ``index_video.py --ingest auto``
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict

INGEST_MODES = ("auto", "p3", "opencv_hls", "baseline", "vcu_hls")

INGEST_PRESETS: Dict[str, Dict[str, Any]] = {
    "baseline": {
        "pipeline": {"video_backend": "opencv"},
        "engine": {"preprocess_backend": "cpu"},
    },
    "opencv_hls": {
        "pipeline": {"video_backend": "opencv"},
        "engine": {"preprocess_backend": "hls"},
    },
    "p3": {
        "pipeline": {
            "video_backend": "gstreamer_vvas",
            "gst_decoder": "auto",
            "gst_sample_mode": "sparse",
            "gst_pixel_format": "auto",
        },
        "engine": {"preprocess_backend": "hls"},
    },
    "vcu_hls": {
        "pipeline": {
            "video_backend": "gstreamer_vcu",
            "gst_decoder": "auto",
            "gst_sample_mode": "sparse",
            "gst_pixel_format": "auto",
        },
        "engine": {"preprocess_backend": "hls"},
    },
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def probe_vcu_hw_ready() -> dict:
    from .gst_pipeline import probe_vcu_runtime

    return probe_vcu_runtime()


def resolve_ingest_mode(mode: str) -> str:
    """Resolve ``auto`` to a concrete ingest preset name."""
    m = (mode or "auto").strip().lower()
    if m not in INGEST_MODES:
        raise ValueError(
            f"ingest_mode must be one of {INGEST_MODES}, got {mode!r}"
        )
    if m != "auto":
        return m
    vcu = probe_vcu_hw_ready()
    if vcu.get("hw_ready"):
        return "p3"
    return "opencv_hls"


def apply_ingest_mode(cfg: dict, mode: str | None = None) -> dict:
    """
    Merge ingest preset into *cfg* (mutates pipeline/engine blocks only).

    Records resolution under ``pipeline._ingest_resolved`` and optional
    ``pipeline._vcu_probe`` when mode was auto.
    """
    out = deepcopy(cfg)
    pipe = out.setdefault("pipeline", {})
    requested = mode or pipe.get("ingest_mode")
    if not requested:
        return out

    resolved = resolve_ingest_mode(str(requested))
    if str(requested).lower() == "auto":
        pipe["_vcu_probe"] = probe_vcu_hw_ready()
    pipe["ingest_mode"] = requested
    pipe["_ingest_resolved"] = resolved

    preset = INGEST_PRESETS.get(resolved, {})
    out = _deep_merge(out, preset)
    out.setdefault("pipeline", {})["ingest_mode"] = requested
    out["pipeline"]["_ingest_resolved"] = resolved
    if pipe.get("_vcu_probe"):
        out["pipeline"]["_vcu_probe"] = pipe["_vcu_probe"]
    return out


def describe_ingest(cfg: dict) -> str:
    """One-line summary for logs / CLI."""
    pipe = cfg.get("pipeline", {})
    resolved = pipe.get("_ingest_resolved", pipe.get("ingest_mode", "yaml"))
    vb = pipe.get("video_backend", "?")
    pre = cfg.get("engine", {}).get("preprocess_backend", "?")
    vcu = pipe.get("_vcu_probe", {})
    hw = vcu.get("hw_ready")
    extra = f" vcu_hw_ready={hw}" if hw is not None else ""
    return (
        f"ingest={resolved} video_backend={vb} preprocess={pre}{extra}"
    )
