"""
preprocess_accel.py — P2/P3 frame preprocess for KV260.

Backends
--------
  cpu  — per-frame OpenCV resize + CLIP norm (legacy baseline)
  hls  — batched NumPy/OpenBLAS CLIP→INT8 (P2 integrated)
  vvas — SoftCam .so discovery; runs same peak math as hls (PL ABI not wired)

Frame formats
-------------
  BGR  — (H, W, 3) uint8
  NV12 — (H*3//2, W) uint8  (P3 peak path from VCU appsink)

Config (engine)::

    preprocess_backend: hls
    preprocess_vvas_lib: /opt/xilinx/kv260-smartcam/lib/libvvas_xpp.so  # optional
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Sequence, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

_DEFAULT_VVAS_LIBS = (
    "/opt/xilinx/kv260-smartcam/lib/libvvas_xpp.so",
    "/usr/lib/libvvas_xpp.so",
    "/opt/xilinx/kv260-aibox-reid/lib/libvvas_pedpp.so",
)

_vvas_warned = False


def probe_preprocess_accel() -> dict:
    found = [p for p in _DEFAULT_VVAS_LIBS if os.path.isfile(p)]
    return {
        "vvas_libs": found,
        "vvas_available": bool(found),
        "backends": ["cpu", "hls", "vvas"],
        "formats": ["bgr", "nv12"],
        "note": (
            "hls/vvas = batched CLIP preprocess (P2/P3). "
            "NV12 path skips BGR round-trip when frames are packed NV12. "
            "PL SoftCam lib is discovered only; no SmartCam overlay load."
        ),
    }


def is_nv12_frame(frame: np.ndarray, size: Optional[int] = None) -> bool:
    if frame.ndim != 2 or frame.dtype != np.uint8:
        return False
    h_uv, w = frame.shape
    if w <= 0 or (h_uv * 2) % 3 != 0:
        return False
    h = h_uv * 2 // 3
    if h * 3 // 2 != h_uv:
        return False
    if size is not None and (h != size or w != size):
        return False
    return True


def preprocess_frames_to_int8(
    frames: Sequence[np.ndarray],
    size: int = 224,
    backend: str = "hls",
    vvas_lib: Optional[str] = None,
) -> np.ndarray:
    """
    Auto-detect BGR vs NV12 frames → INT8 NHWC for DPU (CLIP normalize ×128).
    """
    if not frames:
        return np.zeros((0, size, size, 3), dtype=np.int8)

    if is_nv12_frame(frames[0]):
        return preprocess_frames_nv12_to_int8(
            list(frames), size=size, backend=backend, vvas_lib=vvas_lib
        )
    return preprocess_frames_bgr_to_int8(
        list(frames), size=size, backend=backend, vvas_lib=vvas_lib
    )


def preprocess_frames_bgr_to_int8(
    frames_bgr: List[np.ndarray],
    size: int = 224,
    backend: str = "hls",
    vvas_lib: Optional[str] = None,
) -> np.ndarray:
    """BGR uint8 frames → INT8 NHWC for DPU (CLIP normalize ×128)."""
    if not frames_bgr:
        return np.zeros((0, size, size, 3), dtype=np.int8)

    be = (backend or "hls").lower()
    if be in ("vvas", "hls_vvas"):
        return _preprocess_vvas_or_hls(frames_bgr, size=size, vvas_lib=vvas_lib)
    if be in ("hls", "fast", "batched"):
        return _preprocess_hls_bgr(frames_bgr, size=size)
    return _preprocess_cpu_bgr(frames_bgr, size=size)


def preprocess_frames_nv12_to_int8(
    frames_nv12: List[np.ndarray],
    size: int = 224,
    backend: str = "hls",
    vvas_lib: Optional[str] = None,
) -> np.ndarray:
    """
    Packed NV12 (H*3//2, W) → INT8 NHWC for DPU.

    Converts NV12→RGB via OpenCV (vectorized), then same CLIP norm as BGR path.
    Avoids an intermediate BGR list when the decoder already outputs NV12.
    """
    if not frames_nv12:
        return np.zeros((0, size, size, 3), dtype=np.int8)

    be = (backend or "hls").lower()
    if be in ("vvas", "hls_vvas"):
        _note_vvas(vvas_lib)

    if be in ("cpu",):
        # Legacy-style: NV12→BGR then per-frame CPU path
        bgrs = [_nv12_to_bgr(f, size) for f in frames_nv12]
        return _preprocess_cpu_bgr(bgrs, size=size)

    return _preprocess_hls_nv12(frames_nv12, size=size)


def _note_vvas(vvas_lib: Optional[str]) -> None:
    global _vvas_warned
    if _vvas_warned:
        return
    lib = vvas_lib
    if not lib:
        probe = probe_preprocess_accel()
        lib = probe["vvas_libs"][0] if probe["vvas_libs"] else None
    if lib and os.path.isfile(lib):
        logger.info(
            "[preprocess] VVAS/HLS lib present (%s) — using integrated "
            "batched path (PL SoftCam ABI not wired; keep DPU B4096 firmware)",
            lib,
        )
    else:
        logger.info(
            "[preprocess] no VVAS lib — using integrated batched preprocess"
        )
    _vvas_warned = True


def _preprocess_vvas_or_hls(
    frames_bgr: List[np.ndarray],
    size: int,
    vvas_lib: Optional[str],
) -> np.ndarray:
    _note_vvas(vvas_lib)
    return _preprocess_hls_bgr(frames_bgr, size=size)


def _nv12_to_bgr(nv12: np.ndarray, size: int) -> np.ndarray:
    h = nv12.shape[0] * 2 // 3
    w = nv12.shape[1]
    bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
    if h != size or w != size:
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    return bgr


def _preprocess_hls_nv12(frames_nv12: List[np.ndarray], size: int = 224) -> np.ndarray:
    n = len(frames_nv12)
    # Convert each NV12 → RGB uint8 into contiguous batch
    u8 = np.empty((n, size, size, 3), dtype=np.uint8)
    for i, nv12 in enumerate(frames_nv12):
        h = nv12.shape[0] * 2 // 3
        w = nv12.shape[1]
        if h != size or w != size:
            bgr = _nv12_to_bgr(nv12, size)
            u8[i] = bgr[:, :, ::-1]  # BGR→RGB
        else:
            rgb = cv2.cvtColor(nv12, cv2.COLOR_YUV2RGB_NV12)
            u8[i] = rgb

    batch = u8.astype(np.float32) * (1.0 / 255.0)
    batch -= CLIP_MEAN
    batch /= CLIP_STD
    return np.clip(batch * 128.0, -128, 127).astype(np.int8)


def _preprocess_hls_bgr(frames_bgr: List[np.ndarray], size: int = 224) -> np.ndarray:
    """
    Batched preprocess (P2/P3 integrated).

    Resize into contiguous uint8 batch, then vectorized BGR→RGB / mean-std / INT8.
    """
    n = len(frames_bgr)
    u8 = np.empty((n, size, size, 3), dtype=np.uint8)
    for i, frame in enumerate(frames_bgr):
        if frame.shape[0] != size or frame.shape[1] != size:
            cv2.resize(frame, (size, size), dst=u8[i], interpolation=cv2.INTER_LINEAR)
        else:
            u8[i] = frame

    batch = u8.astype(np.float32)
    batch = batch[:, :, :, ::-1] * (1.0 / 255.0)
    batch -= CLIP_MEAN
    batch /= CLIP_STD
    return np.clip(batch * 128.0, -128, 127).astype(np.int8)


def _preprocess_cpu_bgr(frames_bgr: List[np.ndarray], size: int = 224) -> np.ndarray:
    """Legacy per-frame loop (baseline for A/B)."""
    batch = []
    for frame in frames_bgr:
        if frame.shape[0] != size or frame.shape[1] != size:
            resized = cv2.resize(frame, (size, size), interpolation=cv2.INTER_LINEAR)
        else:
            resized = frame
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
        norm = (rgb - CLIP_MEAN) / CLIP_STD
        batch.append(norm)
    arr = np.stack(batch)
    return np.clip(arr * 128, -128, 127).astype(np.int8)


# Back-compat aliases used by older call sites / skill docs
_preprocess_hls = _preprocess_hls_bgr
_preprocess_cpu = _preprocess_cpu_bgr


def timed_preprocess(
    frames: Union[List[np.ndarray], Sequence[np.ndarray]],
    size: int = 224,
    backend: str = "hls",
    **kwargs,
) -> tuple:
    """Return (int8_batch, elapsed_ms). Auto-detects BGR vs NV12."""
    import time

    t0 = time.perf_counter()
    out = preprocess_frames_to_int8(frames, size=size, backend=backend, **kwargs)
    return out, (time.perf_counter() - t0) * 1000.0
