#!/usr/bin/env python3
"""
benchmark_kria.py — KV260 latency + memory benchmark (Route A aware).

Logs results under logs/benchmark_<timestamp>/.

Usage
-----
CONFIG=config/kria_clip_blip1_safe.yaml python scripts/benchmark_kria.py
python scripts/benchmark_kria.py --config config/kria_clip_rn50.yaml -o results/rn50.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "board"))

from memory_profile import MemoryProfiler, default_log_dir  # noqa: E402
from src.config_loader import normalize_config  # noqa: E402

MOCK_QUERIES = [
    "a person walking near the entrance",
    "security camera footage of an empty corridor",
    "a man carrying a bag",
    "red car driving past the gate",
]


def generate_mock_frames(num_frames: int, h: int = 224, w: int = 224):
    return [
        np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        for _ in range(num_frames)
    ]


def _frame_size_for_config(config: dict) -> int:
    eng = config.get("engine", {})
    mode = eng.get("visual_mode", "")
    if mode == "blip1":
        return 384
    if eng.get("attnpool_path") or eng.get("clip_backend") == "rn50":
        return 224
    path = eng.get("xmodel_path", "")
    if "blip" in path.lower():
        return 384
    return 224


def _timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def main() -> int:
    parser = argparse.ArgumentParser(description="Kria KV260 benchmark + memory profile")
    parser.add_argument(
        "--config", default="config/kria_clip_blip1_safe.yaml",
        help="YAML config (default: Route A safe)",
    )
    parser.add_argument("--num-frames", type=int, default=50)
    parser.add_argument("--itm-candidates", type=int, default=5,
                        help="Simulated ITM rerank batch size")
    parser.add_argument("-o", "--output", help="Optional JSON results path")
    parser.add_argument("--log-dir", help="Override logs/benchmark_<ts>/ directory")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_file():
        print(f"ERROR: config not found: {config_path}", file=sys.stderr)
        return 1

    with open(config_path, encoding="utf-8") as f:
        config = normalize_config(yaml.safe_load(f))

    log_dir = Path(args.log_dir) if args.log_dir else default_log_dir(ROOT)
    log_dir.mkdir(parents=True, exist_ok=True)

    mem = MemoryProfiler()
    results: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "route_a": bool(config.get("engine", {}).get("dpu_exclusive")),
        "phases": {},
    }

    print("=" * 54)
    print("  Kria KV260 Benchmark (Route A memory-aware)")
    print("=" * 54)
    print(f"  Config     : {config_path}")
    print(f"  Log dir    : {log_dir}")
    print(f"  dpu_exclusive: {config.get('engine', {}).get('dpu_exclusive')}")
    mem.snapshot("start")

    # ── Engine init ──────────────────────────────────────────────────────
    print("\n[1/4] Engine init ...")
    from src.engines.factory import create_engine

    try:
        engine, init_s = _timed(create_engine, config)
    except ImportError as exc:
        print(f"SKIP: VART not available ({exc})")
        results["error"] = str(exc)
        mem.snapshot("engine_init_failed")
        mem.write_log(log_dir)
        return 0

    mem.snapshot("engine_init", init_seconds=round(init_s, 3))
    results["phases"]["engine_init"] = {"seconds": round(init_s, 3)}
    print(f"      Loaded in {init_s:.2f}s  RSS={mem.snapshots[-1].process_rss_mb:.0f} MB")

    # ── Stage-1 visual ───────────────────────────────────────────────────
    print("\n[2/4] Stage-1 visual (RN50 / primary xmodel) ...")
    frame_size = _frame_size_for_config(config)
    frames = generate_mock_frames(args.num_frames, h=frame_size, w=frame_size)

    _ = engine.encode_frames(frames[:1])  # warmup
    _, vis_s = _timed(engine.encode_frames, frames)
    mem.snapshot("stage1_visual", frames=args.num_frames, frame_size=frame_size)

    fps = args.num_frames / vis_s if vis_s > 0 else 0.0
    ms_pf = (vis_s / args.num_frames) * 1000 if args.num_frames else 0.0
    results["phases"]["stage1_visual"] = {
        "seconds": round(vis_s, 4),
        "fps": round(fps, 2),
        "ms_per_frame": round(ms_pf, 2),
        "frame_size": frame_size,
    }
    print(f"      {fps:.1f} FPS  ({ms_pf:.2f} ms/frame)  RSS={mem.snapshots[-1].process_rss_mb:.0f} MB")

    # ── Stage-1 text ─────────────────────────────────────────────────────
    print("\n[3/4] Stage-1 text encoder ...")
    _ = engine.encode_text([MOCK_QUERIES[0]])
    _, txt_s = _timed(engine.encode_text, MOCK_QUERIES)
    mem.snapshot("stage1_text", n_queries=len(MOCK_QUERIES))
    ms_pq = (txt_s / len(MOCK_QUERIES)) * 1000
    results["phases"]["stage1_text"] = {
        "seconds": round(txt_s, 4),
        "ms_per_query": round(ms_pq, 2),
    }
    print(f"      {ms_pq:.1f} ms/query  RSS={mem.snapshots[-1].process_rss_mb:.0f} MB")

    # ── Stage-2 rerank (ITM or FILIP) ────────────────────────────────────
    search_cfg = config.get("search", {})
    stage2 = str(search_cfg.get("stage2_reranker", "none")).lower()
    eng_cfg = config.get("engine", {})
    n_cands = args.itm_candidates
    n_filip_frames = int(search_cfg.get("filip_n_frames", 1))

    if stage2 == "filip" and hasattr(engine, "encode_frames_tokens"):
        print("\n[4/4] Stage-2 FILIP rerank (RN50 spatial tokens) ...")
        filip_frames = generate_mock_frames(n_filip_frames, h=frame_size, w=frame_size)
        _ = engine.encode_text_tokens(MOCK_QUERIES[0])
        _ = engine.encode_frames_tokens(filip_frames[:1])
        mem.snapshot("stage2_filip_warmup")

        t0 = time.perf_counter()
        for q in MOCK_QUERIES:
            _ = engine.encode_text_tokens(q)
            for _ in range(n_cands):
                _ = engine.encode_frames_tokens(filip_frames)
        filip_s = time.perf_counter() - t0
        mem.snapshot("stage2_filip_batch", candidates=n_cands, n_frames=n_filip_frames)
        ms_filip = (filip_s / len(MOCK_QUERIES)) * 1000
        results["phases"]["stage2_filip"] = {
            "seconds": round(filip_s, 4),
            "ms_per_query": round(ms_filip, 2),
            "candidates": n_cands,
            "filip_n_frames": n_filip_frames,
        }
        print(
            f"      {ms_filip:.1f} ms/query "
            f"(K={n_cands} × N={n_filip_frames} patch encodes)"
        )
        print(f"      RSS={mem.snapshots[-1].process_rss_mb:.0f} MB")

    elif hasattr(engine, "score_itm") and eng_cfg.get("awq_bert_path"):
        print("\n[4/4] Stage-2 ITM rerank (DPU swap → BLIP-1 + AWQ BERT) ...")
        itm_frames = generate_mock_frames(args.itm_candidates, h=384, w=384)
        active_before = getattr(
            getattr(engine, "_dpu_runner", None), "active_key", None
        )

        _ = engine.score_itm(itm_frames[:1], MOCK_QUERIES[0])
        mem.snapshot("stage2_itm_first_call", dpu_active_before=active_before)

        t0 = time.perf_counter()
        for q in MOCK_QUERIES:
            _ = engine.score_itm(itm_frames, q)
        itm_s = time.perf_counter() - t0
        mem.snapshot("stage2_itm_batch")

        active_after = getattr(
            getattr(engine, "_dpu_runner", None), "active_key", None
        )
        ms_itm = (itm_s / len(MOCK_QUERIES)) * 1000
        results["phases"]["stage2_itm"] = {
            "seconds": round(itm_s, 4),
            "ms_per_query": round(ms_itm, 2),
            "candidates": args.itm_candidates,
            "dpu_active_after": active_after,
        }
        print(f"      {ms_itm:.1f} ms/query×{args.itm_candidates} frames")
        print(f"      DPU active: {active_before} → {active_after}")
        print(f"      RSS={mem.snapshots[-1].process_rss_mb:.0f} MB")
    else:
        print("\n[4/4] Stage-2 rerank skipped (stage2_reranker=none or missing API)")

    # ── Summary ─────────────────────────────────────────────────────────
    mem_summary = mem.summary_dict()
    results["memory"] = mem_summary
    results["targets"] = {
        "peak_system_ram_mb_max": 3200,
        "peak_process_rss_mb_note": "Route A RN50-only baseline was ~288 MB",
    }

    peak_sys = mem_summary["peak_system_used_mb"]
    peak_rss = mem_summary["peak_process_rss_mb"]
    print("\n" + "=" * 54)
    print(f"  Peak process RSS : {peak_rss:.0f} MB")
    print(f"  Peak system used : {peak_sys:.0f} MB  (target < 3200 MB)")
    if peak_sys > 3200:
        print("  ⚠️  System RAM exceeds Route A target")
    else:
        print("  ✅ System RAM within Route A target")
    print("=" * 54)

    mem_json = mem.write_log(log_dir)
    results_path = Path(args.output) if args.output else log_dir / "benchmark_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nWrote: {results_path}")
    print(f"       {mem_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
