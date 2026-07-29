"""
gst_pipeline.py
---------------
GStreamer-based video ingestion with OpenCV fallback.

Backends
--------
  opencv           — always available (default Route A / baseline)
  gstreamer        — software decodebin (PC / board without VCU plugins)
  gstreamer_vcu    — P1: omxh264dec / omxh265dec (KV260 VCU via gst-omx)
  gstreamer_vvas   — P3: VVAS plugins when installed; else OMX VCU

Config::

    pipeline:
      video_backend: gstreamer_vvas
      frame_size: 224
      gst_decoder: auto          # auto | omxh264dec | omxh265dec | decodebin
      gst_sample_mode: sparse    # sparse (P3 default) | full
      gst_pixel_format: auto     # auto | nv12 | bgrx
      gst_vvas_filter_config: "" # optional path to vvas_xfilter JSON (no SmartCam load)
"""

from __future__ import annotations

import logging
import os
import time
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
_VALID_SAMPLE_MODES = ("sparse", "full")
_VALID_PIXEL_FORMATS = ("auto", "nv12", "bgrx")


def gst_available() -> bool:
    return _GST_AVAILABLE


def is_nv12_frame(frame: np.ndarray, size: Optional[int] = None) -> bool:
    """True if array matches packed NV12 layout (H*3//2, W)."""
    if frame.ndim != 2 or frame.dtype != np.uint8:
        return False
    h_uv, w = frame.shape
    if w <= 0 or h_uv % 3 != 0:
        return False
    h = h_uv * 2 // 3
    if h * 3 // 2 != h_uv:
        return False
    if size is not None and (h != size or w != size):
        return False
    return True


def probe_gstreamer_elements() -> Dict[str, Any]:
    """Return which decode-related GStreamer elements exist (board probe)."""
    out: Dict[str, Any] = {
        "gst_python": _GST_AVAILABLE,
        "elements": {},
        "sample_modes": list(_VALID_SAMPLE_MODES),
        "buffer_map": _GST_AVAILABLE,
        "note": (
            "P3 uses sparse sample_mode + Gst.Buffer.map (not extract_dup). "
            "Do not xmutil-load SmartCam overlay over kv260-benchmark-b4096."
        ),
    }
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


def probe_vcu_runtime() -> Dict[str, Any]:
    """
    Runtime Allegro VCU health (not gst-inspect alone).

    On kv260-benchmark-b4096, omxh264dec often exists while /dev/allegroDecodeIP
    is missing → OMX fails and NLVS falls back to OpenCV.
    """
    allegro_nodes = []
    for pattern in ("/dev/allegroDecodeIP", "/dev/allegroEncodeIP", "/dev/allegro*"):
        if "*" in pattern:
            import glob

            allegro_nodes.extend(sorted(glob.glob(pattern)))
        elif os.path.exists(pattern):
            allegro_nodes.append(pattern)
    allegro_nodes = sorted(set(allegro_nodes))

    modules_hint = []
    try:
        with open("/proc/modules", encoding="utf-8") as f:
            for line in f:
                name = line.split()[0].lower()
                if any(k in name for k in ("allegro", "al5", "vcu", "omx")):
                    modules_hint.append(name)
    except OSError:
        pass

    cma_total_kb = None
    cma_free_kb = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("CmaTotal:"):
                    cma_total_kb = int(line.split()[1])
                elif line.startswith("CmaFree:"):
                    cma_free_kb = int(line.split()[1])
    except OSError:
        pass

    gst = probe_gstreamer_elements()
    has_omx_plugin = bool(gst.get("vcu_omx"))
    has_allegro_dev = any("DecodeIP" in n or n.endswith("allegroDecodeIP") for n in allegro_nodes) or bool(
        allegro_nodes
    )
    # Prefer explicit DecodeIP
    has_decode_ip = os.path.exists("/dev/allegroDecodeIP")

    hw_ready = bool(has_decode_ip and has_omx_plugin)
    if hw_ready:
        interpretation = (
            "Allegro decode device + OMX plugin present — VCU HW path may work; "
            "confirm with gst-launch omxh264dec smoke."
        )
        effective_decode = "omx_vcu_possible"
    elif has_omx_plugin and not has_decode_ip:
        interpretation = (
            "omxh264dec plugin present but /dev/allegroDecodeIP missing — "
            "typical on kv260-benchmark-b4096 (DPU-only overlay). "
            "P3/GStreamer will fall back to OpenCV; only hls preprocess gains count."
        )
        effective_decode = "opencv_fallback_expected"
    elif not has_omx_plugin:
        interpretation = "No OMX VCU GStreamer plugin — use OpenCV decode."
        effective_decode = "opencv_only"
    else:
        interpretation = "VCU state incomplete — treat as OpenCV fallback."
        effective_decode = "opencv_fallback_expected"

    return {
        "hw_ready": hw_ready,
        "allegro_nodes": allegro_nodes,
        "allegro_decode_ip": has_decode_ip,
        "modules_loaded": modules_hint,
        "omx_plugin": has_omx_plugin,
        "cma_total_mb": round(cma_total_kb / 1024.0, 1) if cma_total_kb is not None else None,
        "cma_free_mb": round(cma_free_kb / 1024.0, 1) if cma_free_kb is not None else None,
        "effective_decode": effective_decode,
        "interpretation": interpretation,
        "firmware_warning": (
            "Do not load SmartCam overlay over kv260-benchmark-b4096 without "
            "accepting DPU bitstream replacement."
        ),
    }


class VideoPipeline:
    """
    Unified video-ingestion wrapper for NLVS sliding windows.

    Yields (start_time, end_time, frames). Frames are either:
      - BGR uint8 (H, W, 3) — OpenCV / BGRx path
      - NV12 uint8 (H*3//2, W) — P3 peak path when caps negotiate NV12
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
        gst_sample_mode: str = "sparse",
        gst_pixel_format: str = "auto",
    ) -> None:
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        if backend not in _VALID_BACKENDS:
            raise ValueError(f"Unknown video_backend: '{backend}'")

        mode = str(gst_sample_mode or "sparse").lower()
        if mode not in _VALID_SAMPLE_MODES:
            raise ValueError(f"Unknown gst_sample_mode: '{gst_sample_mode}'")
        pix = str(gst_pixel_format or "auto").lower()
        if pix not in _VALID_PIXEL_FORMATS:
            raise ValueError(f"Unknown gst_pixel_format: '{gst_pixel_format}'")

        self.video_path = video_path
        self.window_sec = window_sec
        self.stride_sec = stride_sec
        self.frames_per_window = frames_per_window
        self.backend = backend
        self.gst_overrides = gst_overrides or {}
        self.frame_size = int(frame_size)
        self.gst_decoder = str(gst_decoder).lower()
        self.gst_sample_mode = mode
        self.gst_pixel_format = pix
        # Resolved at decode time: "bgr" | "nv12"
        self.output_pixel_format = "bgr"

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
        # P3 default: sparse for VCU/VVAS; full only if explicitly requested
        default_mode = (
            "sparse"
            if backend in ("gstreamer_vcu", "gstreamer_vvas", "gstreamer")
            else "sparse"
        )
        gst_sample_mode = pipe_cfg.get("gst_sample_mode", default_mode)
        gst_pixel_format = pipe_cfg.get("gst_pixel_format", "auto")

        skip_keys = {
            "gst_overrides",
            "gst_decoder",
            "gst_sample_mode",
            "gst_pixel_format",
        }
        gst_overrides = {
            k: v
            for k, v in pipe_cfg.items()
            if k.startswith("gst_") and k not in skip_keys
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
            gst_sample_mode=gst_sample_mode,
            gst_pixel_format=gst_pixel_format,
        )

    def iter_segments(
        self,
    ) -> Generator[Tuple[float, float, List[np.ndarray]], None, None]:
        if self.backend == "opencv":
            self.output_pixel_format = "bgr"
            yield from self._opencv_segments()
            return

        if self.backend in ("gstreamer", "gstreamer_vcu", "gstreamer_vvas"):
            if not _GST_AVAILABLE:
                logger.warning(
                    "[VideoPipeline] GStreamer Python bindings missing — OpenCV fallback"
                )
                self.output_pixel_format = "bgr"
                yield from self._opencv_segments()
                return
            try:
                if self.gst_sample_mode == "full":
                    yield from self._gstreamer_full_segments()
                else:
                    yield from self._gstreamer_sparse_segments()
            except Exception as exc:
                logger.warning(
                    "[VideoPipeline] %s/%s failed (%s) — OpenCV fallback",
                    self.backend,
                    self.gst_sample_mode,
                    exc,
                )
                self.output_pixel_format = "bgr"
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
            duration: float = n_frames / native_fps if native_fps > 0 else 0.0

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

    def _probe_meta_opencv(self) -> Tuple[float, float]:
        """Return (fps, duration_sec) via OpenCV metadata (cheap)."""
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV cannot open: {self.video_path}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration = (n / fps) if fps > 0 and n > 0 else 0.0
            return fps, duration
        finally:
            cap.release()

    # ------------------------------------------------------------------
    # GStreamer — shared helpers
    # ------------------------------------------------------------------

    def _resolve_vcu_decoder(self) -> str:
        """Pick omxh264dec / omxh265dec / decodebin from probe + config."""
        if self.gst_decoder not in ("auto", ""):
            return self.gst_decoder
        probe = probe_gstreamer_elements()
        elems = probe.get("elements", {})
        path = self.video_path.lower()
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

    def _resolve_pixel_format(self) -> str:
        """Return negotiated appsink format name: NV12 or BGRx."""
        if self.gst_pixel_format == "nv12":
            return "NV12"
        if self.gst_pixel_format == "bgrx":
            return "BGRx"
        # auto: prefer NV12 for VCU/VVAS (P3); BGRx for plain software
        if self.backend in ("gstreamer_vcu", "gstreamer_vvas"):
            return "NV12"
        return "BGRx"

    def _appsink_caps(self, fmt: str) -> str:
        w = self.frame_size
        h = self.frame_size
        return f"video/x-raw,format={fmt},width={w},height={h}"

    def _optional_vvas_filter(self) -> str:
        """Insert vvas_xfilter only when element + JSON config exist (no xclbin load)."""
        cfg = self.gst_overrides.get("gst_vvas_filter_config") or ""
        if not cfg or not os.path.isfile(str(cfg)):
            return ""
        probe = probe_gstreamer_elements()
        if not probe.get("elements", {}).get("vvas_xfilter"):
            return ""
        cfg_esc = str(cfg).replace('"', '\\"')
        return f'vvas_xfilter kernels-config="{cfg_esc}" ! '

    def _build_decode_chain(self) -> str:
        """Decoder chain up to (but not including) convert/scale/sink."""
        loc = self.video_path.replace('"', '\\"')
        if self.backend == "gstreamer_vvas":
            probe = probe_gstreamer_elements()
            elems = probe.get("elements", {})
            if elems.get("vvas_xvcudec"):
                return (
                    f'filesrc location="{loc}" ! qtdemux ! h264parse ! vvas_xvcudec'
                )
            if elems.get("vvas_xdec"):
                dec = self.gst_overrides.get("gst_decoder_element", "vvas_xdec")
                return f'filesrc location="{loc}" ! qtdemux ! h264parse ! {dec}'
            # Fall through to OMX VCU
        if self.backend in ("gstreamer_vcu", "gstreamer_vvas"):
            dec = self._resolve_vcu_decoder()
            if dec == "decodebin":
                return f'filesrc location="{loc}" ! decodebin'
            if dec == "omxh265dec":
                return (
                    f'filesrc location="{loc}" ! qtdemux ! h265parse ! omxh265dec'
                )
            return f'filesrc location="{loc}" ! qtdemux ! h264parse ! omxh264dec'
        return f'filesrc location="{loc}" ! decodebin'

    def _build_gst_pipeline_string(self, pixel_fmt: str) -> str:
        sink_caps = self._appsink_caps(pixel_fmt)
        vfilter = self._optional_vvas_filter()
        # NV12: avoid videoconvert when possible (scale only). BGRx needs convert.
        if pixel_fmt == "NV12":
            mid = f"videoscale ! {vfilter}{sink_caps}"
        else:
            mid = f"videoconvert ! videoscale ! {vfilter}{sink_caps}"
        sink = (
            f"{mid} ! "
            f"appsink name=sink emit-signals=false sync=false "
            f"max-buffers=2 drop=false"
        )
        return f"{self._build_decode_chain()} ! {sink}"

    @staticmethod
    def _buffer_to_numpy(
        buf: Any,
        height: int,
        width: int,
        fmt: str,
    ) -> np.ndarray:
        """Map Gst.Buffer → owned contiguous NumPy (one copy after map)."""
        assert Gst is not None
        success, mapinfo = buf.map(Gst.MapFlags.READ)
        if not success:
            # Fallback: extract_dup
            data = buf.extract_dup(0, buf.get_size())
            raw = np.frombuffer(data, dtype=np.uint8)
            return VideoPipeline._reshape_raw(raw, height, width, fmt)

        try:
            raw = np.frombuffer(mapinfo.data, dtype=np.uint8)
            return VideoPipeline._reshape_raw(raw, height, width, fmt)
        finally:
            buf.unmap(mapinfo)

    @staticmethod
    def _reshape_raw(
        raw: np.ndarray, height: int, width: int, fmt: str
    ) -> np.ndarray:
        if fmt == "NV12":
            need = height * width * 3 // 2
            if raw.size < need:
                raise RuntimeError(
                    f"NV12 buffer too small: {raw.size} < {need}"
                )
            arr = raw[:need].reshape(height * 3 // 2, width)
            return np.ascontiguousarray(arr)
        if fmt in ("BGRx", "RGBx", "RGBA", "BGRA"):
            need = height * width * 4
            if raw.size < need:
                raise RuntimeError(
                    f"BGRx buffer too small: {raw.size} < {need}"
                )
            arr = raw[:need].reshape(height, width, 4)
            return np.ascontiguousarray(arr[:, :, :3])
        if fmt == "BGR":
            need = height * width * 3
            if raw.size < need:
                raise RuntimeError(f"BGR buffer too small: {raw.size} < {need}")
            arr = raw[:need].reshape(height, width, 3)
            return np.ascontiguousarray(arr)
        raise RuntimeError(f"Unsupported pixel format: {fmt}")

    @staticmethod
    def _caps_fraction(structure: Any, key: str) -> tuple:
        """Return (ok, num, den) from Gst.Structure.get_fraction."""
        result = structure.get_fraction(key)
        if isinstance(result, tuple):
            if len(result) >= 3:
                return bool(result[0]), result[1], result[2]
            if len(result) == 2:
                return bool(result[0]), result[1], 1
        return False, None, None

    @staticmethod
    def _caps_field(structure: Any, method: str, key: str) -> tuple:
        """Normalize Gst.Structure getters across PyGObject versions."""
        fn = getattr(structure, method, None)
        if fn is None:
            return (False, None)
        result = fn(key)
        if isinstance(result, tuple):
            if len(result) >= 2:
                return bool(result[0]), result[1]
            if len(result) == 1:
                return True, result[0]
            return (False, None)
        return True, result

    def _sample_to_frame(self, sample: Any, fmt: str) -> np.ndarray:
        buf = sample.get_buffer()
        caps = sample.get_caps()
        h = self.frame_size
        w = self.frame_size
        if caps is not None:
            s = caps.get_structure(0)
            ok_w, w_c = self._caps_field(s, "get_int", "width")
            ok_h, h_c = self._caps_field(s, "get_int", "height")
            if ok_w and ok_h and w_c is not None and h_c is not None:
                w, h = int(w_c), int(h_c)
            ok_f, fmt_c = self._caps_field(s, "get_string", "format")
            if ok_f and fmt_c:
                fmt = str(fmt_c)
        return self._buffer_to_numpy(buf, h, w, fmt)

    def _pull_one_frame(
        self,
        sink: Any,
        bus: Any,
        fmt: str,
        timeout_ms: int = 2000,
    ) -> Optional[np.ndarray]:
        assert Gst is not None
        deadline = timeout_ms
        step = 50
        waited = 0
        while waited <= deadline:
            sample = sink.emit("try-pull-sample", step * Gst.MSECOND)
            if sample is not None:
                return self._sample_to_frame(sample, fmt)
            msg = bus.timed_pop_filtered(
                step * Gst.MSECOND,
                Gst.MessageType.EOS | Gst.MessageType.ERROR,
            )
            if msg is not None:
                if msg.type == Gst.MessageType.ERROR:
                    err, debug = msg.parse_error()
                    raise RuntimeError(f"GStreamer error: {err.message} ({debug})")
                return None
            waited += step
        return None

    def _seek_to(self, pipeline: Any, t_sec: float) -> None:
        assert Gst is not None
        ok = pipeline.seek_simple(
            Gst.Format.TIME,
            Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT,
            int(max(0.0, t_sec) * Gst.SECOND),
        )
        if not ok:
            # Some OMX stacks need ACCURATE; retry once
            pipeline.seek_simple(
                Gst.Format.TIME,
                Gst.SeekFlags.FLUSH | Gst.SeekFlags.ACCURATE,
                int(max(0.0, t_sec) * Gst.SECOND),
            )

    def _launch_pipeline(self, pixel_fmt: str) -> Tuple[Any, Any, Any, str]:
        """Parse/launch pipeline; return (pipeline, sink, bus, fmt_used)."""
        assert Gst is not None
        formats_try = [pixel_fmt]
        if pixel_fmt == "NV12":
            formats_try.append("BGRx")

        last_exc: Optional[Exception] = None
        for fmt in formats_try:
            pipe_str = self._build_gst_pipeline_string(fmt)
            logger.info("[VideoPipeline] GST launch (%s): %s", fmt, pipe_str)
            try:
                pipeline = Gst.parse_launch(pipe_str)
            except Exception as exc:
                last_exc = exc
                continue
            sink = pipeline.get_by_name("sink")
            if sink is None:
                pipeline.set_state(Gst.State.NULL)
                last_exc = RuntimeError("appsink 'sink' not found")
                continue
            ret = pipeline.set_state(Gst.State.PLAYING)
            if ret == Gst.StateChangeReturn.FAILURE:
                pipeline.set_state(Gst.State.NULL)
                last_exc = RuntimeError(f"Failed to set PLAYING ({fmt})")
                continue
            # Wait for preroll
            state_ret, _, _ = pipeline.get_state(2 * Gst.SECOND)
            if state_ret == Gst.StateChangeReturn.FAILURE:
                pipeline.set_state(Gst.State.NULL)
                last_exc = RuntimeError(f"Preroll failed ({fmt})")
                continue
            bus = pipeline.get_bus()
            self.output_pixel_format = "nv12" if fmt == "NV12" else "bgr"
            return pipeline, sink, bus, fmt

        raise RuntimeError(f"GStreamer pipeline failed: {last_exc}")

    # ------------------------------------------------------------------
    # GStreamer — sparse (P3) / full
    # ------------------------------------------------------------------

    def _uses_omx_decoder(self) -> bool:
        """True when VCU path uses gst-omx (seek-on-shared-pipeline is unreliable)."""
        if self.backend not in ("gstreamer_vcu", "gstreamer_vvas"):
            return False
        dec = self._resolve_vcu_decoder()
        return dec in ("omxh264dec", "omxh265dec")

    def _pull_frame_at_timestamp(
        self,
        t_sec: float,
        prefer: str,
        timeout_ms: int = 5000,
    ) -> Optional[np.ndarray]:
        """One-shot pipeline: launch → seek → one frame → teardown (OMX-safe)."""
        pipeline, sink, bus, fmt = self._launch_pipeline(prefer)
        try:
            self._seek_to(pipeline, t_sec)
            while True:
                stale = sink.emit("try-pull-sample", 0)
                if stale is None:
                    break
            return self._pull_one_frame(sink, bus, fmt, timeout_ms=timeout_ms)
        finally:
            pipeline.set_state(Gst.State.NULL)

    def _resize_sparse_frame(self, frame: np.ndarray, fmt: str) -> np.ndarray:
        if is_nv12_frame(frame):
            h = frame.shape[0] * 2 // 3
            w = frame.shape[1]
            if h != self.frame_size or w != self.frame_size:
                bgr = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_NV12)
                bgr = cv2.resize(
                    bgr,
                    (self.frame_size, self.frame_size),
                    interpolation=cv2.INTER_LINEAR,
                )
                return self._bgr_to_nv12(bgr)
            return frame
        if frame.shape[0] != self.frame_size or frame.shape[1] != self.frame_size:
            return cv2.resize(
                frame,
                (self.frame_size, self.frame_size),
                interpolation=cv2.INTER_LINEAR,
            )
        return frame

    def _build_sparse_segment_plan(
        self, duration: float
    ) -> List[Tuple[float, float, List[float]]]:
        """Segment windows and per-window sample timestamps (seconds)."""
        segments: List[Tuple[float, float, List[float]]] = []
        t_start = 0.0
        while t_start < duration:
            t_end = min(t_start + self.window_sec, duration)
            n = self.frames_per_window
            if n == 1:
                timestamps = [(t_start + t_end) / 2.0]
            else:
                step = (t_end - t_start) / (n - 1)
                timestamps = [t_start + i * step for i in range(n)]
            segments.append((t_start, t_end, timestamps))
            if t_end >= duration:
                break
            t_start += self.stride_sec
        return segments

    @staticmethod
    def _sample_pts_sec(sample: Any) -> Optional[float]:
        """Buffer presentation timestamp in seconds, or None."""
        assert Gst is not None
        buf = sample.get_buffer()
        if buf is None:
            return None
        pts = buf.pts
        if pts is None or pts == Gst.CLOCK_TIME_NONE:
            return None
        return float(pts) / float(Gst.SECOND)

    def _gstreamer_sparse_segments_omx_per_window(
        self,
        prefer: str,
        duration: float,
    ) -> Generator[Tuple[float, float, List[np.ndarray]], None, None]:
        """
        OMX VCU: one pipeline launch per segment window, forward pull inside window.

        17× launch+seek vs 85× (relaunch) or 1× full decode (forward-all).
        Seek on a fresh pipeline is OK; seek on a shared pipeline is not.
        """
        segments = self._build_sparse_segment_plan(duration)
        print(
            f"[VideoPipeline] OMX per-window: {len(segments)}× launch "
            f"({self.frames_per_window} sparse samples/window)",
            flush=True,
        )
        t_all = time.perf_counter()

        for si, (t_start, t_end, timestamps) in enumerate(segments, start=1):
            print(
                f"[VideoPipeline] OMX window {si}/{len(segments)}: "
                f"{t_start:.1f}s–{t_end:.1f}s",
                flush=True,
            )
            pipeline, sink, bus, fmt = self._launch_pipeline(prefer)
            slots: List[Optional[np.ndarray]] = [None] * len(timestamps)
            next_slot = 0
            try:
                self._seek_to(pipeline, t_start)
                while True:
                    stale = sink.emit("try-pull-sample", 0)
                    if stale is None:
                        break
                deadline = max(8.0, (t_end - t_start) + 4.0)
                t_window = time.perf_counter()
                while next_slot < len(timestamps):
                    if time.perf_counter() - t_window > deadline:
                        break
                    sample = sink.emit("try-pull-sample", 200 * Gst.MSECOND)
                    if sample is None:
                        msg = bus.timed_pop_filtered(
                            200 * Gst.MSECOND,
                            Gst.MessageType.EOS | Gst.MessageType.ERROR,
                        )
                        if msg is not None:
                            if msg.type == Gst.MessageType.ERROR:
                                err, debug = msg.parse_error()
                                raise RuntimeError(
                                    f"GStreamer error: {err.message} ({debug})"
                                )
                            break
                        continue
                    t_sec = self._sample_pts_sec(sample)
                    if t_sec is None:
                        continue
                    frame = self._resize_sparse_frame(
                        self._sample_to_frame(sample, fmt), fmt
                    )
                    while (
                        next_slot < len(timestamps)
                        and t_sec >= timestamps[next_slot]
                    ):
                        slots[next_slot] = frame
                        next_slot += 1
                    if t_sec > t_end + 0.5:
                        break
            finally:
                pipeline.set_state(Gst.State.NULL)

            frames = [f for f in slots if f is not None]
            if frames:
                yield t_start, t_end, frames

        print(
            f"[VideoPipeline] OMX per-window done in {time.perf_counter() - t_all:.1f}s",
            flush=True,
        )

    def _opencv_frame_at_timestamp(self, t_sec: float) -> Optional[np.ndarray]:
        """Software decode fallback for one sparse sample (OpenCV seek)."""
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return None
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_sec) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                return None
            if frame.shape[0] != self.frame_size or frame.shape[1] != self.frame_size:
                frame = cv2.resize(
                    frame,
                    (self.frame_size, self.frame_size),
                    interpolation=cv2.INTER_LINEAR,
                )
            return np.ascontiguousarray(frame)
        finally:
            cap.release()

    def _gstreamer_sparse_segments_omx_relaunch(
        self,
        prefer: str,
        duration: float,
    ) -> Generator[Tuple[float, float, List[np.ndarray]], None, None]:
        t_start = 0.0
        seg_idx = 0
        while t_start < duration:
            t_end = min(t_start + self.window_sec, duration)
            seg_idx += 1
            print(
                f"[VideoPipeline] OMX sparse segment {seg_idx}: "
                f"{t_start:.1f}s–{t_end:.1f}s ({self.frames_per_window} pulls)…",
                flush=True,
            )
            n = self.frames_per_window
            if n == 1:
                timestamps = [(t_start + t_end) / 2.0]
            else:
                step = (t_end - t_start) / (n - 1)
                timestamps = [t_start + i * step for i in range(n)]

            frames: List[np.ndarray] = []
            omx_ok = 0
            for t in timestamps:
                frame = self._pull_frame_at_timestamp(t, prefer, timeout_ms=4000)
                if frame is None:
                    frame_bgr = self._opencv_frame_at_timestamp(t)
                    if frame_bgr is not None:
                        if prefer == "NV12":
                            frame = self._bgr_to_nv12(frame_bgr)
                        else:
                            frame = frame_bgr
                        logger.warning(
                            "[VideoPipeline] OMX miss t=%.2fs — OpenCV fallback", t
                        )
                else:
                    omx_ok += 1
                    frame = self._resize_sparse_frame(frame, prefer)
                if frame is not None:
                    frames.append(frame)
            if omx_ok == 0 and frames:
                logger.warning(
                    "[VideoPipeline] segment %d: all samples OpenCV fallback", seg_idx
                )
            if frames:
                yield t_start, t_end, frames
            if t_end >= duration:
                break
            t_start += self.stride_sec

    def _gstreamer_sparse_segments(
        self,
    ) -> Generator[Tuple[float, float, List[np.ndarray]], None, None]:
        fps, duration = self._probe_meta_opencv()
        if duration <= 0:
            return

        prefer = self._resolve_pixel_format()
        if self._uses_omx_decoder():
            logger.info(
                "[VideoPipeline] OMX sparse: per-sample relaunch (fastest for sparse on KV260)"
            )
            yield from self._gstreamer_sparse_segments_omx_relaunch(prefer, duration)
            return

        pipeline, sink, bus, fmt = self._launch_pipeline(prefer)
        try:
            t_start = 0.0
            while t_start < duration:
                t_end = min(t_start + self.window_sec, duration)
                frames = self._read_n_frames_gst_sparse(
                    pipeline, sink, bus, fmt, t_start, t_end
                )
                if frames:
                    yield t_start, t_end, frames
                if t_end >= duration:
                    break
                t_start += self.stride_sec
        finally:
            pipeline.set_state(Gst.State.NULL)

    def _read_n_frames_gst_sparse(
        self,
        pipeline: Any,
        sink: Any,
        bus: Any,
        fmt: str,
        t_start: float,
        t_end: float,
    ) -> List[np.ndarray]:
        n = self.frames_per_window
        if n == 1:
            timestamps = [(t_start + t_end) / 2.0]
        else:
            step = (t_end - t_start) / (n - 1)
            timestamps = [t_start + i * step for i in range(n)]

        frames: List[np.ndarray] = []
        for t in timestamps:
            self._seek_to(pipeline, t)
            # Drain stale buffers after seek
            while True:
                stale = sink.emit("try-pull-sample", 0)
                if stale is None:
                    break
            frame = self._pull_one_frame(sink, bus, fmt, timeout_ms=3000)
            if frame is None:
                continue
            frames.append(self._resize_sparse_frame(frame, fmt))
        return frames

    @staticmethod
    def _bgr_to_nv12(bgr: np.ndarray) -> np.ndarray:
        """BGR (H,W,3) → packed NV12 (H*3//2, W)."""
        h, w = bgr.shape[:2]
        i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
        flat = np.ascontiguousarray(i420).reshape(-1)
        y_size = h * w
        uv_size = (h // 2) * (w // 2)
        if flat.size < y_size + 2 * uv_size:
            raise RuntimeError(
                f"I420 buffer too small: {flat.size} < {y_size + 2 * uv_size}"
            )
        y = flat[:y_size].reshape(h, w)
        u = flat[y_size : y_size + uv_size].reshape(h // 2, w // 2)
        v = flat[y_size + uv_size : y_size + 2 * uv_size].reshape(h // 2, w // 2)
        nv12 = np.empty((h * 3 // 2, w), dtype=np.uint8)
        nv12[:h, :] = y
        uv = nv12[h:, :].reshape(h // 2, w)
        uv[:, 0::2] = u
        uv[:, 1::2] = v
        return nv12

    def _gstreamer_full_segments(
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

    def _gst_decode_all_frames(self) -> Tuple[List[np.ndarray], float]:
        prefer = self._resolve_pixel_format()
        pipeline, sink, bus, fmt = self._launch_pipeline(prefer)
        collected: List[np.ndarray] = []
        err_msg = None
        try:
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
                collected.append(self._sample_to_frame(sample, fmt))
        finally:
            pipeline.set_state(Gst.State.NULL)

        if err_msg and not collected:
            raise RuntimeError(f"GStreamer error: {err_msg}")

        native_fps = 25.0
        try:
            pad = sink.get_static_pad("sink")
            caps = pad.get_current_caps() if pad else None
            if caps:
                s = caps.get_structure(0)
                ok, num, den = self._caps_fraction(s, "framerate")
                if ok and den and num is not None and den:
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
