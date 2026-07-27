#!/usr/bin/env python3
"""
benchmark_video_decode.py — P1 decode ablation: OpenCV vs GStreamer/VCU.

Measures wall time to extract N frames (or decode full sliding windows)
for NLVS index path. Run on KV260 after probe_vcu_hls.sh.

Examples
--------
  python3 scripts/benchmark_video_decode.py \\
    --video /path/to/video.mp4 --backends opencv gstreamer_vcu

  bash kv260/board/run_vcu_decode_bench.sh
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.gst_pipeline import VideoPipeline, probe_gstreamer_elements  # noqa: E402


def _bench_backend(video: str, backend: str, window_sec: float, stride: float, fpw: int) -> dict:
    t0 = time.perf_counter()
    vp = VideoPipeline(
        video,
        window_sec=window_sec,
        stride_sec=stride,
        frames_per_window=fpw,
        backend=backend,
    )
    n_seg = 0
    n_frames = 0
    for _t0, _t1, frames in vp.iter_segments():
        n_seg += 1
        n_frames += len(frames)
    elapsed = time.perf_counter() - t0
    return {
        "backend": backend,
        "segments": n_seg,
        "frames": n_frames,
        "seconds": round(elapsed, 3),
        "ms_per_frame": round(1000.0 * elapsed / max(n_frames, 1), 2),
        "segments_per_s": round(n_seg / max(elapsed, 1e-9), 2),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="NLVS P1 video decode benchmark")
    p.add_argument("--video", required=True)
    p.add_argument(
        "--backends",
        nargs="+",
        default=["opencv", "gstreamer_vcu"],
        help="opencv | gstreamer | gstreamer_vcu | gstreamer_vvas",
    )
    p.add_argument("--window-sec", type=float, default=10.0)
    p.add_argument("--overlap", type=float, default=0.30)
    p.add_argument("--frames-per-window", type=int, default=5)
    p.add_argument("-o", "--output", default="")
    args = p.parse_args()

    if not Path(args.video).is_file():
        print(f"ERROR: video not found: {args.video}", file=sys.stderr)
        return 1

    stride = args.window_sec * (1.0 - args.overlap)
    probe = probe_gstreamer_elements()
    print("GStreamer probe:", json.dumps(probe, indent=2))

    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "video": args.video,
        "probe": probe,
        "backends": [],
    }

    for be in args.backends:
        print(f"\n=== backend={be} ===")
        try:
            row = _bench_backend(
                args.video, be, args.window_sec, stride, args.frames_per_window
            )
            results["backends"].append(row)
            print(
                f"  {row['segments']} segments, {row['frames']} frames, "
                f"{row['seconds']:.2f}s ({row['ms_per_frame']:.1f} ms/frame)"
            )
        except Exception as exc:
            print(f"  FAIL: {exc}")
            results["backends"].append({"backend": be, "error": str(exc)})

    # Speedup vs opencv if both present
    by_name = {r["backend"]: r for r in results["backends"] if "seconds" in r}
    if "opencv" in by_name:
        base = by_name["opencv"]["seconds"]
        for name, row in by_name.items():
            if name != "opencv" and row["seconds"] > 0:
                row["speedup_vs_opencv"] = round(base / row["seconds"], 2)

    out = Path(args.output) if args.output else Path(
        f"results/vcu_decode_bench_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
