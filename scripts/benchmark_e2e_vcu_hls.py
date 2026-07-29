#!/usr/bin/env python3
"""
benchmark_e2e_vcu_hls.py — E2E A/B: baseline OpenCV+CPU vs VCU/HLS/P3 ingest.

Profiles (in-memory config overrides on a base RN50 yaml):
  baseline   — opencv + preprocess cpu          (luồng cũ)
  vcu_hls    — gstreamer_vcu sparse + hls       (P1+P2)
  vcu_cpu    — gstreamer_vcu sparse + cpu       (P1 only)
  opencv_hls — opencv + preprocess hls          (P2 only)
  p3         — gstreamer_vvas sparse + hls/NV12 (P3 peak, Route A–safe)

Measures:
  - index wall time + segments
  - optional micro preprocess ms/batch
  - warm search latency

Usage (board)::

  source kv260/board/setup_env.sh
  python3 scripts/benchmark_e2e_vcu_hls.py \\
    --video /path/to/video.mp4 \\
    --profiles baseline p3 \\
    -o results/e2e_p3.json

  bash kv260/board/run_e2e_p3_bench.sh /path/to/video.mp4
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config_loader import normalize_config  # noqa: E402
from src.gst_pipeline import probe_gstreamer_elements, probe_vcu_runtime  # noqa: E402
from src.preprocess_accel import (  # noqa: E402
    probe_preprocess_accel,
    timed_preprocess,
)
from src.searcher import NLVideoSearcher  # noqa: E402

DEFAULT_QUERIES = [
    "a person walking in the hallway",
    "security camera footage of an empty corridor",
    "a man carrying a bag",
    "someone near the entrance door",
]

PROFILE_OVERRIDES = {
    "baseline": {
        "pipeline": {"video_backend": "opencv"},
        "engine": {"preprocess_backend": "cpu"},
        "index": {"qdrant_collection": "nlvs_bench_e2e_baseline"},
        "search": {"stage2_reranker": "none"},
    },
    "vcu_hls": {
        "pipeline": {
            "video_backend": "gstreamer_vcu",
            "gst_decoder": "auto",
            "gst_sample_mode": "sparse",
            "gst_pixel_format": "auto",
        },
        "engine": {"preprocess_backend": "hls"},
        "index": {"qdrant_collection": "nlvs_bench_e2e_vcu_hls"},
        "search": {"stage2_reranker": "none"},
    },
    "vcu_cpu": {
        "pipeline": {
            "video_backend": "gstreamer_vcu",
            "gst_decoder": "auto",
            "gst_sample_mode": "sparse",
        },
        "engine": {"preprocess_backend": "cpu"},
        "index": {"qdrant_collection": "nlvs_bench_e2e_vcu_cpu"},
        "search": {"stage2_reranker": "none"},
    },
    "opencv_hls": {
        "pipeline": {"video_backend": "opencv"},
        "engine": {"preprocess_backend": "hls"},
        "index": {"qdrant_collection": "nlvs_bench_e2e_opencv_hls"},
        "search": {"stage2_reranker": "none"},
    },
    "p3": {
        "pipeline": {
            "video_backend": "gstreamer_vvas",
            "gst_decoder": "auto",
            "gst_sample_mode": "sparse",
            "gst_pixel_format": "auto",
        },
        "engine": {"preprocess_backend": "hls"},
        "index": {"qdrant_collection": "nlvs_bench_e2e_p3"},
        "search": {"stage2_reranker": "none"},
    },
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _delete_collection(cfg: dict) -> None:
    from qdrant_client import QdrantClient

    path = cfg.get("index", {}).get("qdrant_path", "./local_qdrant_db")
    name = cfg["index"]["qdrant_collection"]
    client = QdrantClient(path=path)
    try:
        names = {c.name for c in client.get_collections().collections}
        if name in names:
            client.delete_collection(name)
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()


def _rss_mb() -> float | None:
    status = Path("/proc/self/status")
    if not status.is_file():
        return None
    for line in status.read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return None


def _micro_preprocess(backend: str, size: int = 224, n: int = 8, repeats: int = 5) -> dict:
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(n)]
    # warmup
    timed_preprocess(frames, size=size, backend=backend)
    times = []
    for _ in range(repeats):
        _, ms = timed_preprocess(frames, size=size, backend=backend)
        times.append(ms / n)
    return {
        "backend": backend,
        "ms_per_frame_mean": round(float(np.mean(times)), 3),
        "ms_per_frame_std": round(float(np.std(times)), 3),
    }


def _run_profile(
    name: str,
    base_cfg: dict,
    video: str,
    queries: list[str],
    top_k: int,
    skip_index: bool,
) -> dict[str, Any]:
    over = PROFILE_OVERRIDES[name]
    cfg = normalize_config(_deep_merge(base_cfg, over))
    coll = cfg["index"]["qdrant_collection"]
    print(f"\n======== PROFILE {name} → {coll} ========", flush=True)
    print(
        f"  video_backend={cfg['pipeline'].get('video_backend')}  "
        f"preprocess={cfg['engine'].get('preprocess_backend')}  "
        f"sample_mode={cfg['pipeline'].get('gst_sample_mode', 'n/a')}",
        flush=True,
    )
    if name == "p3":
        print(
            "  NOTE: P3 + OMX VCU index ~1–2 min (no output between segments is normal "
            "without progress fix); wait for [Searcher] segment N lines.",
            flush=True,
        )

    row: dict[str, Any] = {
        "profile": name,
        "collection": coll,
        "video_backend": cfg["pipeline"].get("video_backend"),
        "preprocess_backend": cfg["engine"].get("preprocess_backend"),
        "gst_sample_mode": cfg["pipeline"].get("gst_sample_mode"),
        "gst_pixel_format": cfg["pipeline"].get("gst_pixel_format"),
    }

    if not skip_index:
        _delete_collection(cfg)
        t0 = time.perf_counter()
        searcher = NLVideoSearcher(cfg)
        try:
            n_seg = searcher.index_video(video)
            elapsed = time.perf_counter() - t0
            n_vec = searcher._qdrant_client.get_collection(coll).points_count
            row["index"] = {
                "seconds": round(elapsed, 2),
                "segments": n_seg,
                "vectors": n_vec,
                "seconds_per_segment": round(elapsed / max(n_seg, 1), 3),
                "rss_mb": _rss_mb(),
            }
            print(
                f"  index: {n_seg} seg in {elapsed:.1f}s "
                f"({row['index']['seconds_per_segment']:.2f}s/seg)"
            )
        finally:
            searcher.close()
            del searcher
            gc.collect()
    else:
        searcher = NLVideoSearcher(cfg)
        searcher.close()
        del searcher
        gc.collect()

    # Warm search
    searcher = NLVideoSearcher(cfg)
    try:
        _ = searcher.search(queries[0], top_k=top_k, use_reranker=False)
        lats = []
        tops = []
        for q in queries:
            t0 = time.perf_counter()
            res = searcher.search(q, top_k=top_k, use_reranker=False)
            lats.append((time.perf_counter() - t0) * 1000.0)
            tops.append(
                [
                    {
                        "rank": r.rank,
                        "score": round(r.score, 4),
                        "start": round(r.start_time, 2),
                        "end": round(r.end_time, 2),
                    }
                    for r in res
                ]
            )
        row["search"] = {
            "ms_per_query_mean": round(float(np.mean(lats)), 1),
            "ms_per_query_std": round(float(np.std(lats)), 1),
            "results": [{"query": q, "top": t} for q, t in zip(queries, tops)],
        }
        print(f"  search warm: {row['search']['ms_per_query_mean']:.0f} ms/query")
    finally:
        searcher.close()
        del searcher
        gc.collect()

    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="E2E VCU+HLS ingest benchmark")
    ap.add_argument("--config", default="config/kria_clip_rn50.yaml")
    ap.add_argument("--video", required=True)
    ap.add_argument(
        "--profiles",
        nargs="+",
        default=["baseline", "vcu_hls"],
        choices=list(PROFILE_OVERRIDES.keys()),
    )
    ap.add_argument("--queries", nargs="*", default=DEFAULT_QUERIES)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--skip-index", action="store_true")
    ap.add_argument("-o", "--output", default="")
    args = ap.parse_args()

    if not Path(args.video).is_file():
        print(f"ERROR: video not found: {args.video}", file=sys.stderr)
        return 1
    if not Path(args.config).is_file():
        print(f"ERROR: config not found: {args.config}", file=sys.stderr)
        return 1

    with open(args.config, encoding="utf-8") as f:
        base_cfg = normalize_config(yaml.safe_load(f))

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "base_config": args.config,
        "video": args.video,
        "probe_gst": probe_gstreamer_elements(),
        "probe_vcu_runtime": probe_vcu_runtime(),
        "probe_preprocess": probe_preprocess_accel(),
        "micro_preprocess": {
            "cpu": _micro_preprocess("cpu"),
            "hls": _micro_preprocess("hls"),
        },
        "profiles": [],
        "note": (
            "baseline = OpenCV + CPU preprocess (legacy). "
            "p3 = gstreamer_vvas sparse + hls/NV12 when Allegro VCU ready; "
            "else OpenCV fallback (only hls preprocess gain). "
            "Check probe_vcu_runtime.hw_ready before claiming VCU speedup."
        ),
    }

    vcu = report["probe_vcu_runtime"]
    print(
        f"VCU runtime: hw_ready={vcu.get('hw_ready')}  "
        f"effective_decode={vcu.get('effective_decode')}"
    )
    print(f"  → {vcu.get('interpretation')}")

    cpu_ms = report["micro_preprocess"]["cpu"]["ms_per_frame_mean"]
    hls_ms = report["micro_preprocess"]["hls"]["ms_per_frame_mean"]
    if hls_ms > 0:
        report["micro_preprocess"]["speedup_cpu_over_hls"] = round(cpu_ms / hls_ms, 2)
    print(
        f"Micro preprocess: cpu={cpu_ms:.2f} ms/f  hls={hls_ms:.2f} ms/f  "
        f"speedup={report['micro_preprocess'].get('speedup_cpu_over_hls', 'n/a')}"
    )

    for name in args.profiles:
        report["profiles"].append(
            _run_profile(
                name, base_cfg, args.video, args.queries, args.top_k, args.skip_index
            )
        )

    # Index speedup vs baseline
    by = {p["profile"]: p for p in report["profiles"]}
    if "baseline" in by and "index" in by["baseline"]:
        base_s = by["baseline"]["index"]["seconds"]
        for p in report["profiles"]:
            if p["profile"] != "baseline" and "index" in p and p["index"]["seconds"] > 0:
                p["index"]["speedup_vs_baseline"] = round(
                    base_s / p["index"]["seconds"], 2
                )

    out = Path(args.output) if args.output else Path(
        f"results/e2e_vcu_hls_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out}")

    print("\n===== SUMMARY =====")
    vcu = report.get("probe_vcu_runtime", {})
    print(
        f"  VCU hw_ready={vcu.get('hw_ready')}  "
        f"effective_decode={vcu.get('effective_decode')}"
    )
    for p in report["profiles"]:
        idx = p.get("index", {})
        srch = p.get("search", {})
        print(
            f"  {p['profile']:12s}  index={idx.get('seconds', 'skip')}s  "
            f"search={srch.get('ms_per_query_mean', '?')}ms  "
            f"speedup={idx.get('speedup_vs_baseline', '-')}"
        )
    if not vcu.get("hw_ready"):
        print(
            "  NOTE: Allegro VCU not ready — do not attribute index speedup to VCU HW; "
            "hls preprocess only. See skill nlvs-vcu-allegro."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
