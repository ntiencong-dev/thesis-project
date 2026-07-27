"""
gst_pipeline.py
---------------
GStreamer-based video ingestion with OpenCV fallback.

Backends
--------
  opencv           — always available (default Route A)
  gstreamer        — software decodebin (PC / board without VCU plugins)
  gstreamer_vcu    — P1: omxh264dec / omxh265dec (KV260 VCU via gst-omx)
  gstreamer_vvas   — VVAS plugins when installed (optional SmartCam stack)

Config::

    pipeline:
      video_backend: gstreamer_vcu
      frame_size: 224
      gst_decoder: auto   # auto | omxh264dec | omxh265dec | decodebin
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_GST_AVAILABLE = False
try:
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    _GST_AVAILABLE = True
except Exception:
    Gst = None  # type: ignore

DEFAULT_FRAME_SIZE = 224
_VALID_BACKENDS = ("opencv", "gstreamer", "gstreamer_vcu", "gstreamer_vvas")


def gst_available() -> bool:
    return _GST_AVAILABLE


def probe_gstreamer_elements() -> Dict[str, Any]:
    """Return which decode-related GStreamer elements exist (board probe)."""
    out: Dict[str, Any] = {"gst_python": _GST_AVAILABLE, "elements": {}}
    if not _GST_AVAILABLE:
        return out
    for name in (
        "filesrc",
        "qtdemux",
        "h264parse",
        "h265parse",
        "decodebin",
        "omxh264dec",
        "omxh265dec",
        "vvas_xvcudec",
        "vvas_xdec",
        "vvas_xmultisrc",
        "vvas_xfilter",
        "videoconvert",
        "videoscale",
        "appsink",
    ):
        factory = Gst.ElementFactory.find(name)
        out["elements"][name] = factory is not None
    out["vcu_omx"] = bool(
        out["elements"].get("omxh264dec") or out["elements"].get("omxh265dec")
    )
    out["vvas"] = bool(
        out["elements"].get("vvas_xvcudec") or out["elements"].get("vvas_xdec")
    )
    return out


class VideoPipeline:
    """
    Unified video-ingestion wrapper for NLVS sliding windows.

    Yields (start_time, end_time, frames) with BGR uint8 frames of frame_size².
    """

    def __init__(
        self,
        video_path: str,
        window_sec: float = 10.0,
        stride_sec: float = 7.0,
        frames_per_window: int = 5,
        backend: str = "opencv",
        gst_overrides: Optional[dict] = None,
        frame_size: int = DEFAULT_FRAME_SIZE,
        gst_decoder: str = "auto",
    ) -> None:
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        if backend not in _VALID_BACKENDS:
            raise ValueError(f"Unknown video_backend: '{backend}'")

        self.video_path = video_path
        self.window_sec = window_sec
        self.stride_sec = stride_sec
        self.frames_per_window = frames_per_window
        self.backend = backend
        self.gst_overrides = gst_overrides or {}
        self.frame_size = int(frame_size)
        self.gst_decoder = str(gst_decoder).lower()

    @classmethod
    def create(cls, video_path: str, config: dict) -> "VideoPipeline":
        pipe_cfg = config.get("pipeline", {})
        eng_cfg = config.get("engine", {})

        window_sec = pipe_cfg.get("window_sec", 10.0)
        overlap = pipe_cfg.get("overlap_ratio", 0.30)
        stride_sec = window_sec * (1.0 - overlap)
        fpw = eng_cfg.get("frames_per_window", 5)
        backend = pipe_cfg.get("video_backend", "opencv")
        frame_size = int(
            pipe_cfg.get("frame_size", eng_cfg.get("image_size", DEFAULT_FRAME_SIZE))
        )
        gst_decoder = pipe_cfg.get("gst_decoder", "auto")

        gst_overrides = {
            k: v
            for k, v in pipe_cfg.items()
            if k.startswith("gst_") and k not in ("gst_overrides", "gst_decoder")
        }

        return cls(
            video_path=video_path,
            window_sec=window_sec,
            stride_sec=stride_sec,
            frames_per_window=fpw,
            backend=backend,
            gst_overrides=gst_overrides,
            frame_size=frame_size,
            gst_decoder=gst_decoder,
        )

    def iter_segments(
        self,
    ) -> Generator[Tuple[float, float, List[np.ndarray]], None, None]:
        if self.backend == "opencv":
            yield from self._opencv_segments()
            return

        if self.backend in ("gstreamer", "gstreamer_vcu", "gstreamer_vvas"):
            if not _GST_AVAILABLE:
                logger.warning(
                    "[VideoPipeline] GStreamer Python bindings missing — OpenCV fallback"
                )
                yield from self._opencv_segments()
                return
            try:
                yield from self._gstreamer_segments()
            except Exception as exc:
                logger.warning(
                    "[VideoPipeline] %s failed (%s) — OpenCV fallback",
                    self.backend,
                    exc,
                )
                yield from self._opencv_segments()
            return

        raise ValueError(f"Unknown video_backend: '{self.backend}'")

    # ------------------------------------------------------------------
    # OpenCV
    # ------------------------------------------------------------------

    def _opencv_segments(
        self,
    ) -> Generator[Tuple[float, float, List[np.ndarray]], None, None]:
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV cannot open: {self.video_path}")

        try:
            native_fps: float = cap.get(cv2.CAP_PROP_FPS) or 25.0
            n_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration: float = n_frames / native_fps

            t_start = 0.0
            while t_start < duration:
                t_end = min(t_start + self.window_sec, duration)
                frames = self._read_n_frames_opencv(cap, t_start, t_end, native_fps)
                if frames:
                    yield t_start, t_end, frames
                if t_end >= duration:
                    break
                t_start += self.stride_sec
        finally:
            cap.release()

    def _read_n_frames_opencv(
        self,
        cap: cv2.VideoCapture,
        t_start: float,
        t_end: float,
        fps: float,
    ) -> List[np.ndarray]:
        n = self.frames_per_window
        if n == 1:
            timestamps = [(t_start + t_end) / 2.0]
        else:
            step = (t_end - t_start) / (n - 1)
            timestamps = [t_start + i * step for i in range(n)]

        size = (self.frame_size, self.frame_size)
        frames: List[np.ndarray] = []
        for t in timestamps:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
            ret, frame = cap.read()
            if ret and frame is not None:
                frames.append(
                    cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
                )
        return frames

    # ------------------------------------------------------------------
    # GStreamer
    # ------------------------------------------------------------------

    def _gstreamer_segments(
        self,
    ) -> Generator[Tuple[float, float, List[np.ndarray]], None, None]:
        all_frames, native_fps = self._gst_decode_all_frames()
        if not all_frames:
            return

        duration = len(all_frames) / native_fps
        t_start = 0.0
        while t_start < duration:
            t_end = min(t_start + self.window_sec, duration)
            frames = self._slice_frames(all_frames, t_start, t_end, native_fps)
            if frames:
                yield t_start, t_end, frames
            if t_end >= duration:
                break
            t_start += self.stride_sec

    def _resolve_vcu_decoder(self) -> str:
        """Pick omxh264dec / omxh265dec / decodebin from probe + config."""
        if self.gst_decoder not in ("auto", ""):
            return self.gst_decoder
        probe = probe_gstreamer_elements()
        elems = probe.get("elements", {})
        path = self.video_path.lower()
        # Prefer codec-specific OMX when available
        if path.endswith((".mp4", ".mov", ".m4v", ".h264", ".264")) and elems.get(
            "omxh264dec"
        ):
            return "omxh264dec"
        if path.endswith((".hevc", ".h265", ".265", ".mkv")) and elems.get(
            "omxh265dec"
        ):
            return "omxh265dec"
        if elems.get("omxh264dec"):
            return "omxh264dec"
        if elems.get("omxh265dec"):
            return "omxh265dec"
        return "decodebin"

    def _build_gst_pipeline_string(self) -> str:
        w = self.frame_size
        h = self.frame_size
        loc = self.video_path.replace('"', '\\"')
        sink = (
            f"video/x-raw,format=BGRx,width={w},height={h} ! "
            f"appsink name=sink emit-signals=false sync=false "
            f"max-buffers=0 drop=false"
        )

        if self.backend == "gstreamer_vvas":
            # Prefer real VVAS decoder if present; else OMX VCU-style pipeline
            probe = probe_gstreamer_elements()
            elems = probe.get("elements", {})
            if elems.get("vvas_xvcudec"):
                return (
                    f'filesrc location="{loc}" ! qtdemux ! h264parse ! '
                    f"vvas_xvcudec ! videoconvert ! videoscale ! {sink}"
                )
            if elems.get("vvas_xdec"):
                dec = self.gst_overrides.get("gst_decoder_element", "vvas_xdec")
                return (
                    f'filesrc location="{loc}" ! {dec} ! '
                    f"videoconvert ! videoscale ! {sink}"
                )
            # No VVAS — use same string as gstreamer_vcu
            dec = self._resolve_vcu_decoder()
            if dec == "decodebin":
                return (
                    f'filesrc location="{loc}" ! decodebin ! '
                    f"videoconvert ! videoscale ! {sink}"
                )
            if dec == "omxh265dec":
                return (
                    f'filesrc location="{loc}" ! qtdemux ! h265parse ! '
                    f"omxh265dec ! videoconvert ! videoscale ! {sink}"
                )
            return (
                f'filesrc location="{loc}" ! qtdemux ! h264parse ! '
                f"omxh264dec ! videoconvert ! videoscale ! {sink}"
            )

        if self.backend == "gstreamer_vcu":
            dec = self._resolve_vcu_decoder()
            if dec == "decodebin":
                return (
                    f'filesrc location="{loc}" ! decodebin ! '
                    f"videoconvert ! videoscale ! {sink}"
                )
            if dec == "omxh265dec":
                return (
                    f'filesrc location="{loc}" ! qtdemux ! h265parse ! '
                    f"omxh265dec ! videoconvert ! videoscale ! {sink}"
                )
            return (
                f'filesrc location="{loc}" ! qtdemux ! h264parse ! '
                f"omxh264dec ! videoconvert ! videoscale ! {sink}"
            )

        # Standard software path
        return (
            f'filesrc location="{loc}" ! decodebin ! '
            f"videoconvert ! videoscale ! {sink}"
        )

    def _gst_decode_all_frames(self) -> Tuple[List[np.ndarray], float]:
        assert Gst is not None
        collected: List[np.ndarray] = []
        pipe_str = self._build_gst_pipeline_string()
        logger.info("[VideoPipeline] GST launch: %s", pipe_str)

        pipeline = Gst.parse_launch(pipe_str)
        sink = pipeline.get_by_name("sink")
        if sink is None:
            raise RuntimeError("GStreamer appsink 'sink' not found in pipeline")

        pipeline.set_state(Gst.State.PLAYING)
        bus = pipeline.get_bus()
        err_msg = None

        while True:
            sample = sink.emit("pull-sample")
            if sample is None:
                msg = bus.timed_pop_filtered(
                    100 * Gst.MSECOND,
                    Gst.MessageType.EOS | Gst.MessageType.ERROR,
                )
                if msg is not None:
                    if msg.type == Gst.MessageType.ERROR:
                        err, debug = msg.parse_error()
                        err_msg = f"{err.message} ({debug})"
                    break
                continue

            buf = sample.get_buffer()
            data = buf.extract_dup(0, buf.get_size())
            arr = np.frombuffer(data, dtype=np.uint8).reshape(
                self.frame_size, self.frame_size, 4
            )
            collected.append(arr[:, :, :3].copy())

        pipeline.set_state(Gst.State.NULL)

        if err_msg and not collected:
            raise RuntimeError(f"GStreamer error: {err_msg}")

        native_fps = 25.0
        try:
            pad = sink.get_static_pad("sink")
            caps = pad.get_current_caps() if pad else None
            if caps:
                s = caps.get_structure(0)
                ok, num, den = s.get_fraction("framerate")
                if ok and den:
                    native_fps = float(num) / float(den)
        except Exception:
            pass

        return collected, native_fps

    def _slice_frames(
        self,
        all_frames: List[np.ndarray],
        t_start: float,
        t_end: float,
        fps: float,
    ) -> List[np.ndarray]:
        idx_start = int(t_start * fps)
        idx_end = min(int(t_end * fps), len(all_frames) - 1)
        n = self.frames_per_window

        if idx_end <= idx_start:
            return [all_frames[idx_start]] if idx_start < len(all_frames) else []

        if n == 1:
            indices = [(idx_start + idx_end) // 2]
        else:
            step = (idx_end - idx_start) / (n - 1)
            indices = [int(idx_start + i * step) for i in range(n)]

        return [all_frames[min(i, len(all_frames) - 1)] for i in indices]
