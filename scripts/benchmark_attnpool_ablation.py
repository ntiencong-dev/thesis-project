#!/usr/bin/env python3
"""
benchmark_attnpool_ablation.py — A/B E2E: torch vs numpy RN50 AttentionPool.

Compares ``attnpool_backend: torch`` (baseline / before rn50_attnpool_fast)
vs ``attnpool_backend: numpy`` (optimized / after).

What this measures
------------------
1. Micro  — per-frame ``encode_frames`` (DPU trunk + AttentionPool on CPU)
2. Quality — cosine similarity of segment embeddings (torch vs numpy, same frames)
3. E2E index — full ``index_video`` latency (where attnpool matters most)
4. E2E search — warm ``search()`` latency (expected ~unchanged; stage-1 is text-only)
5. Ranking — top-K overlap between indexes built with each backend

Run on KV260 (from repo root)::

    source kv260/board/setup_env.sh
    export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
    python3 scripts/benchmark_attnpool_ablation.py \\
        --config config/kria_clip_rn50.yaml \\
        --video /home/petalinux/Prototype/segments/indoor_03.mp4 \\
        -o results/attnpool_ablation.json

Or::

    bash kv260/board/run_attnpool_ablation.sh
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import platform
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
from src.engines.factory import create_engine  # noqa: E402
from src.searcher import NLVideoSearcher  # noqa: E402

DEFAULT_QUERIES = [
    "a person walking in the hallway",
    "security camera footage of an empty corridor",
    "a man carrying a bag",
    "someone near the entrance door",
]

BACKENDS = ("torch", "numpy")
COLLECTION_PREFIX = "nlvs_ablation_attnpool"


def _timed(fn, *args, **kwargs) -> tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def _peak_rss_mb() -> float | None:
    status = Path("/proc/self/status")
    if not status.is_file():
        return None
    for line in status.read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return None


def _load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return normalize_config(yaml.safe_load(f))


def _variant_config(base: dict, backend: str) -> dict:
    cfg = copy.deepcopy(base)
    eng = cfg.setdefault("engine", {})
    eng["attnpool_backend"] = backend
    coll = f"{COLLECTION_PREFIX}_{backend}"
    idx = cfg.setdefault("index", {})
    idx["qdrant_collection"] = coll
    if "qdrant" in cfg:
        cfg["qdrant"]["collection"] = coll
    # Stage-1 only for a clean attnpool ablation
    search = cfg.setdefault("search", {})
    search["stage2_reranker"] = "none"
    search.pop("use_filip_reranker", None)
    search.pop("use_itm_reranker", None)
    return cfg


def _delete_collection(cfg: dict, name: str) -> None:
    from qdrant_client import QdrantClient

    path = cfg.get("index", {}).get("qdrant_path", "./local_qdrant_db")
    client = QdrantClient(path=path)
    names = {c.name for c in client.get_collections().collections}
    if name in names:
        client.delete_collection(name)


def _read_video_frames(video_path: str, max_frames: int) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            while len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            return frames

        indices = np.linspace(0, max(total - 1, 0), num=min(max_frames, total), dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
    finally:
        cap.release()
    return frames


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _result_key_from_dict(d: dict) -> tuple:
    return (d["video_path"], d["start"], d["end"])


def run_micro(
    base_cfg: dict,
    frames: list[np.ndarray],
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    """Per-backend encode_frames latency (full DPU + AttentionPool path)."""
    out: dict[str, Any] = {}
    for backend in BACKENDS:
        cfg = _variant_config(base_cfg, backend)
        print(f"\n  [micro] backend={backend} — loading engine ...")
        engine, init_s = _timed(create_engine, cfg)
        try:
            for _ in range(warmup):
                engine.encode_frames(frames[:1])
            times_ms: list[float] = []
            for _ in range(repeats):
                _, elapsed = _timed(engine.encode_frames, frames)
                times_ms.append(elapsed * 1000.0 / max(len(frames), 1))
            out[backend] = {
                "engine_init_s": round(init_s, 3),
                "n_frames": len(frames),
                "warmup": warmup,
                "repeats": repeats,
                "ms_per_frame_mean": round(float(np.mean(times_ms)), 2),
                "ms_per_frame_std": round(float(np.std(times_ms)), 2),
                "ms_per_frame_min": round(float(np.min(times_ms)), 2),
                "rss_mb_after": _peak_rss_mb(),
            }
            print(
                f"    init={init_s:.2f}s  "
                f"mean={out[backend]['ms_per_frame_mean']:.1f} ms/frame"
            )
        finally:
            del engine
            gc.collect()
    if "torch" in out and "numpy" in out and out["numpy"]["ms_per_frame_mean"] > 0:
        out["speedup_micro"] = round(
            out["torch"]["ms_per_frame_mean"] / out["numpy"]["ms_per_frame_mean"],
            2,
        )
    return out


def run_quality(base_cfg: dict, frames: list[np.ndarray]) -> dict[str, Any]:
    """Cosine similarity between torch and numpy segment embeddings."""
    if len(frames) < 2:
        return {"skipped": True, "reason": "need >= 2 frames"}

    cfg_t = _variant_config(base_cfg, "torch")
    cfg_n = _variant_config(base_cfg, "numpy")
    eng_t = create_engine(cfg_t)
    eng_n = create_engine(cfg_n)
    try:
        emb_t = eng_t.encode_segment_frames(frames)
        emb_n = eng_n.encode_segment_frames(frames)
        cos = _cosine(emb_t, emb_n)
        return {
            "cosine_segment_embedding": round(cos, 6),
            "pass_threshold_0_999": cos > 0.999,
            "n_frames": len(frames),
        }
    finally:
        del eng_t, eng_n
        gc.collect()


def run_e2e_index(base_cfg: dict, video_path: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for backend in BACKENDS:
        cfg = _variant_config(base_cfg, backend)
        coll = cfg["index"]["qdrant_collection"]
        print(f"\n  [index] backend={backend} collection={coll}")
        _delete_collection(cfg, coll)
        searcher = NLVideoSearcher(cfg)
        try:
            t0 = time.perf_counter()
            n_seg = searcher.index_video(video_path)
            elapsed = time.perf_counter() - t0
            n_vec = searcher._qdrant_client.get_collection(coll).points_count
            out[backend] = {
                "seconds": round(elapsed, 2),
                "segments": n_seg,
                "vectors": n_vec,
                "seconds_per_segment": round(elapsed / max(n_seg, 1), 2),
                "rss_mb_after": _peak_rss_mb(),
            }
            print(f"    {n_seg} segments in {elapsed:.1f}s ({out[backend]['seconds_per_segment']:.2f}s/seg)")
        finally:
            del searcher
            gc.collect()
    if "torch" in out and "numpy" in out and out["numpy"]["seconds"] > 0:
        out["speedup_index"] = round(out["torch"]["seconds"] / out["numpy"]["seconds"], 2)
    return out


def run_e2e_search(
    base_cfg: dict,
    queries: list[str],
    top_k: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {"queries": queries, "top_k": top_k, "backends": {}}
    for backend in BACKENDS:
        cfg = _variant_config(base_cfg, backend)
        searcher = NLVideoSearcher(cfg)
        try:
            # Warm text encoder (same for both backends)
            _ = searcher.search(queries[0], top_k=top_k, use_reranker=False)
            latencies: list[float] = []
            all_results = []
            for q in queries:
                t0 = time.perf_counter()
                results = searcher.search(q, top_k=top_k, use_reranker=False)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                all_results.append(
                    {
                        "query": q,
                        "top": [
                            {
                                "rank": r.rank,
                                "score": round(r.score, 4),
                                "video_path": r.video_path,
                                "start": round(r.start_time, 2),
                                "end": round(r.end_time, 2),
                            }
                            for r in results
                        ],
                    }
                )
            out["backends"][backend] = {
                "ms_per_query_mean": round(float(np.mean(latencies)), 1),
                "ms_per_query_std": round(float(np.std(latencies)), 1),
                "results": all_results,
            }
            print(
                f"  [search] backend={backend} warm mean="
                f"{out['backends'][backend]['ms_per_query_mean']:.0f} ms/query"
            )
        finally:
            del searcher
            gc.collect()

    # Ranking agreement: compare numpy index rankings vs torch (reference)
    if "torch" in out["backends"] and "numpy" in out["backends"]:
        agreements = []
        for t_res, n_res in zip(
            out["backends"]["torch"]["results"],
            out["backends"]["numpy"]["results"],
        ):
            t_keys = [_result_key_from_dict(x) for x in t_res["top"]]
            n_keys = [_result_key_from_dict(x) for x in n_res["top"]]
            overlap = len(set(t_keys) & set(n_keys))
            agreements.append(
                {
                    "query": t_res["query"],
                    "top_k_overlap": overlap,
                    "top1_match": bool(t_keys[:1] == n_keys[:1]),
                }
            )
        out["ranking_agreement"] = agreements
    return out


def _check_artifacts(base_cfg: dict, repo_root: Path | None = None) -> dict[str, Any]:
    eng = base_cfg.get("engine", {})
    root = repo_root or ROOT
    paths = {
        "xmodel": eng.get("xmodel_path", ""),
        "attnpool": eng.get("attnpool_path", ""),
    }
    result: dict[str, Any] = {}
    for key, rel in paths.items():
        if not rel:
            result[key] = {"ok": False, "path": "", "reason": "not set in config"}
            continue
        p = Path(rel)
        if not p.is_absolute():
            p = root / p
        result[key] = {"ok": p.is_file(), "path": str(p)}
    return result


def _artifacts_ok(artifacts: dict[str, Any]) -> bool:
    return all(v.get("ok") for v in artifacts.values())


def _print_summary(report: dict) -> None:
    print("\n" + "=" * 60)
    print("  SUMMARY — attnpool torch vs numpy")
    print("=" * 60)
    micro = report.get("micro", {})
    if "speedup_micro" in micro:
        print(f"  Micro speedup (torch/numpy): {micro['speedup_micro']:.2f}x")
        for b in BACKENDS:
            if b in micro:
                print(f"    {b:5s}: {micro[b]['ms_per_frame_mean']:.1f} ms/frame")
    qual = report.get("quality", {})
    if "cosine_segment_embedding" in qual:
        print(f"  Embedding cosine (torch vs numpy): {qual['cosine_segment_embedding']:.6f}")
    idx = report.get("e2e_index", {})
    if "speedup_index" in idx:
        print(f"  E2E index speedup (torch/numpy): {idx['speedup_index']:.2f}x")
        for b in BACKENDS:
            if b in idx:
                print(f"    {b:5s}: {idx[b]['seconds']:.1f}s total index")
    srch = report.get("e2e_search", {}).get("backends", {})
    if srch:
        print("  E2E search (warm, text-only stage-1):")
        for b in BACKENDS:
            if b in srch:
                print(f"    {b:5s}: {srch[b]['ms_per_query_mean']:.0f} ms/query")
    agree = report.get("e2e_search", {}).get("ranking_agreement", [])
    if agree:
        top1 = sum(1 for a in agree if a["top1_match"])
        print(f"  Ranking top-1 match: {top1}/{len(agree)} queries")
    print("=" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="A/B benchmark: torch vs numpy RN50 AttentionPool (KV260)"
    )
    parser.add_argument(
        "--config",
        default="config/kria_clip_rn50.yaml",
        help="Base RN50 config (stage-1 recommended)",
    )
    parser.add_argument(
        "--video",
        default="/home/petalinux/Prototype/segments/indoor_03.mp4",
        help="Video path on board for E2E index/search",
    )
    parser.add_argument(
        "--queries",
        nargs="*",
        default=DEFAULT_QUERIES,
        help="Search queries (English)",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--micro-frames",
        type=int,
        default=8,
        help="Frames for micro + quality benchmark",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--skip-micro",
        action="store_true",
        help="Skip micro benchmark (if torch path too slow)",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Skip E2E index (use existing ablation collections)",
    )
    parser.add_argument(
        "--skip-search",
        action="store_true",
        help="Skip E2E search phase",
    )
    parser.add_argument("-o", "--output", help="JSON output path")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_file():
        print(f"ERROR: config not found: {config_path}", file=sys.stderr)
        return 1
    if not args.skip_index and not Path(args.video).is_file():
        print(f"ERROR: video not found: {args.video}", file=sys.stderr)
        return 1

    base_cfg = _load_config(config_path)
    artifacts = _check_artifacts(base_cfg, ROOT)
    if not _artifacts_ok(artifacts):
        print("ERROR: missing artifacts:", file=sys.stderr)
        for name, info in artifacts.items():
            status = "OK" if info.get("ok") else "MISSING"
            print(f"  [{status}] {name}: {info.get('path', info.get('reason', ''))}", file=sys.stderr)
        return 1

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = Path(args.output) if args.output else Path(f"results/attnpool_ablation_{ts}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "config": str(config_path),
        "video": args.video,
        "artifacts": artifacts,
        "note": (
            "attnpool_fast affects index + encode_frames only; "
            "search stage-1 is text+Qdrant (no AttentionPool)"
        ),
        "collections": {b: f"{COLLECTION_PREFIX}_{b}" for b in BACKENDS},
    }

    print("=" * 60)
    print("  RN50 AttentionPool A/B — torch (before) vs numpy (after)")
    print("=" * 60)
    print(f"  Config : {config_path}")
    print(f"  Video  : {args.video}")
    print(f"  Output : {out_path}")

    frames: list[np.ndarray] = []
    if not args.skip_micro or not args.skip_index:
        if Path(args.video).is_file():
            print(f"\n[0] Sampling {args.micro_frames} frames from video ...")
            frames = _read_video_frames(args.video, args.micro_frames)
            print(f"    loaded {len(frames)} frames")

    if not args.skip_micro:
        print("\n[1/4] Micro benchmark (encode_frames) ...")
        report["micro"] = run_micro(base_cfg, frames, args.warmup, args.repeats)
        print("\n[2/4] Embedding quality (torch vs numpy) ...")
        report["quality"] = run_quality(base_cfg, frames)
        print(f"    cosine={report['quality'].get('cosine_segment_embedding', 'n/a')}")
    else:
        print("\n[1-2/4] Skipped micro + quality")

    if not args.skip_index:
        print("\n[3/4] E2E index (full index_video) ...")
        report["e2e_index"] = run_e2e_index(base_cfg, args.video)
    else:
        print("\n[3/4] Skipped E2E index")

    if not args.skip_search:
        print("\n[4/4] E2E search (warm, stage-1 only) ...")
        report["e2e_search"] = run_e2e_search(base_cfg, args.queries, args.top_k)
    else:
        print("\n[4/4] Skipped E2E search")

    _print_summary(report)

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
