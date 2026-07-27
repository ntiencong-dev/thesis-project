#!/usr/bin/env python3
"""
benchmark_stage2_rerank.py — FILIP vs ITM stage-2 ablation benchmark.

Usage
-----
python scripts/benchmark_stage2_rerank.py \\
  --config config/pc_filip_eval.yaml \\
  --queries benchmarks/queries/eval_queries.json \\
  --reranker filip \\
  -o results/ablation_filip.json

python scripts/benchmark_stage2_rerank.py \\
  --config config/kria_filip_rn50.yaml \\
  --queries benchmarks/queries/eval_queries.json \\
  --reranker filip \\
  -o results/ablation_filip_kv260.json
"""

from __future__ import annotations

import argparse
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
from src.searcher import NLVideoSearcher  # noqa: E402


def _p_at_k(retrieved_ids: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return float("nan")
    hits = sum(1 for seg_id in retrieved_ids[:k] if seg_id in relevant)
    return hits / min(k, len(relevant))


def _mrr_at_k(retrieved_ids: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return float("nan")
    for rank, seg_id in enumerate(retrieved_ids[:k], start=1):
        if seg_id in relevant:
            return 1.0 / rank
    return 0.0


def _segment_id_from_result(res) -> str:
    cam = getattr(res, "cam_id", None) or getattr(res, "video_id", "")
    start = getattr(res, "start_time", 0.0)
    return f"{cam}_{int(start)}"


def _apply_reranker_flag(config: dict, reranker: str) -> dict:
    search = config.setdefault("search", {})
    if reranker in ("filip", "itm", "none"):
        search["stage2_reranker"] = reranker
    else:
        raise ValueError(f"Unknown reranker: {reranker}")
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-2 FILIP vs ITM benchmark")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--queries", required=True, help="eval_queries.json")
    parser.add_argument(
        "--reranker",
        choices=("filip", "itm", "none"),
        default="filip",
        help="Stage-2 reranker to benchmark",
    )
    parser.add_argument(
        "--retrieval-top-k",
        type=int,
        default=None,
        help="Override search.retrieval_top_k",
    )
    parser.add_argument("-o", "--output", help="Output JSON path")
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    config_path = Path(args.config)
    queries_path = Path(args.queries)
    if not config_path.is_file():
        print(f"ERROR: config not found: {config_path}", file=sys.stderr)
        return 1
    if not queries_path.is_file():
        print(f"ERROR: queries not found: {queries_path}", file=sys.stderr)
        return 1

    with open(config_path, encoding="utf-8") as f:
        config = _apply_reranker_flag(normalize_config(yaml.safe_load(f)), args.reranker)
    if args.retrieval_top_k is not None:
        config.setdefault("search", {})["retrieval_top_k"] = args.retrieval_top_k

    with open(queries_path, encoding="utf-8") as f:
        queries: list[dict[str, Any]] = json.load(f)

    retrieval_k = int(config.get("search", {}).get("retrieval_top_k", 25))
    top_k = int(config.get("search", {}).get("top_k", 5))

    print(f"Config: {config_path}")
    print(f"Reranker: {args.reranker}  retrieval_top_k={retrieval_k}")

    searcher = NLVideoSearcher(config)
    reranker = searcher._reranker
    if args.reranker != "none" and reranker is None:
        print(
            f"ERROR: reranker={args.reranker!r} not attached — check config/engine API",
            file=sys.stderr,
        )
        return 1

    rerank_times: list[float] = []
    search_times: list[float] = []
    text_times: list[float] = []
    per_query: list[dict[str, Any]] = []
    p_at_5_vals: list[float] = []
    mrr_vals: list[float] = []

    orig_rerank = None
    if reranker is not None:
        orig_rerank = reranker.rerank

        def _timed_rerank(candidates, query, top_k=None, _orig=orig_rerank):
            t0 = time.perf_counter()
            out = _orig(candidates, query, top_k=top_k)
            elapsed = (time.perf_counter() - t0) * 1000.0
            rerank_times.append(elapsed)
            return out

        reranker.rerank = _timed_rerank  # type: ignore[method-assign]

    for i, item in enumerate(queries):
        qid = item.get("id", f"q{i:02d}")
        text = item["text"]
        relevant = set(item.get("relevant_segment_ids") or [])

        if i < args.warmup:
            try:
                searcher.search(text, use_reranker=(args.reranker != "none"))
            except Exception as exc:
                print(f"Warmup query failed ({qid}): {exc}")
            continue

        t_text0 = time.perf_counter()
        try:
            results = searcher.search(text, use_reranker=(args.reranker != "none"))
        except Exception as exc:
            print(f"Query {qid} failed: {exc}", file=sys.stderr)
            per_query.append({"id": qid, "error": str(exc)})
            continue
        search_ms = (time.perf_counter() - t_text0) * 1000.0
        search_times.append(search_ms)

        retrieved_ids = [_segment_id_from_result(r) for r in results]
        p5 = _p_at_k(retrieved_ids, relevant, k=top_k)
        mrr = _mrr_at_k(retrieved_ids, relevant, k=top_k)
        if relevant:
            p_at_5_vals.append(p5)
            mrr_vals.append(mrr)

        last_rerank = rerank_times[-1] if rerank_times else 0.0
        per_query.append(
            {
                "id": qid,
                "text": text,
                "p_at_5": None if not relevant else p5,
                "mrr_at_5": None if not relevant else mrr,
                "search_ms": round(search_ms, 2),
                "rerank_ms": round(last_rerank, 2),
                "num_results": len(results),
            }
        )

    def _stats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {}
        arr = np.array(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 2),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
        }

    out = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "reranker": args.reranker,
        "retrieval_top_k": retrieval_k,
        "queries": len(queries) - args.warmup,
        "metrics": {
            "p_at_5": round(float(np.nanmean(p_at_5_vals)), 4) if p_at_5_vals else None,
            "mrr_at_5": round(float(np.nanmean(mrr_vals)), 4) if mrr_vals else None,
        },
        "latency_ms": {
            "search": _stats(search_times),
            "rerank": _stats(rerank_times),
        },
        "per_query": per_query,
        "notes": [],
    }
    if not p_at_5_vals:
        out["notes"].append(
            "No relevant_segment_ids in query file — latency only; add labels for P@5"
        )

    out_path = Path(args.output) if args.output else (
        ROOT / "results" / f"ablation_{args.reranker}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
