#!/usr/bin/env python3
"""
smoke_test_filip.py — KV260 FILIP stage-2 token API + reranker smoke test.

Usage (on board):
  source kv260/board/setup_env.sh
  python3 kv260/board/smoke_test_filip.py
  python3 kv260/board/smoke_test_filip.py --config config/kria_filip_rn50.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config_loader import normalize_config, resolve_stage2_reranker  # noqa: E402
from src.engines.factory import create_engine  # noqa: E402
from src.reranker_filip import FILIPReranker  # noqa: E402
from src.searcher import SearchResult  # noqa: E402


def _mock_frame(h: int = 224, w: int = 224) -> np.ndarray:
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser(description="FILIP stage-2 smoke test (KV260)")
    parser.add_argument(
        "--config",
        default="config/kria_filip_rn50.yaml",
        help="Config with stage2_reranker: filip",
    )
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--n-frames", type=int, default=1)
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        print(f"FAIL: config not found: {cfg_path}")
        return 1

    with open(cfg_path, encoding="utf-8") as f:
        config = normalize_config(yaml.safe_load(f))

    mode = resolve_stage2_reranker(config.get("search", {}))
    if mode != "filip":
        print(f"WARN: stage2_reranker={mode!r} (expected filip) — continuing token API test")

    print("=" * 54)
    print("  FILIP Stage-2 Smoke Test")
    print("=" * 54)
    print(f"  Config : {cfg_path}")
    print(f"  Mode   : {mode}")

    try:
        t0 = time.perf_counter()
        engine = create_engine(config)
        print(f"  Engine : {type(engine).__name__} ({time.perf_counter() - t0:.2f}s)")
    except Exception as exc:
        print(f"FAIL: engine init — {exc}")
        return 1

    for name in ("encode_frames_tokens", "encode_text_tokens"):
        if not hasattr(engine, name):
            print(f"FAIL: engine missing {name}()")
            return 1

    query = "a person walking near the entrance"
    frames = [_mock_frame() for _ in range(args.n_frames)]

    try:
        t0 = time.perf_counter()
        _ = engine.encode_text_tokens(query)
        text_ms = (time.perf_counter() - t0) * 1000
        tokens, mask = engine.encode_text_tokens(query)
        n_valid = int(mask[0].sum())
        print(f"  text tokens : {tokens.shape}  valid={n_valid}  ({text_ms:.0f} ms)")
    except Exception as exc:
        print(f"FAIL: encode_text_tokens — {exc}")
        return 1

    try:
        t0 = time.perf_counter()
        patches = engine.encode_frames_tokens(frames)
        patch_ms = (time.perf_counter() - t0) * 1000
        print(f"  patch tokens: {patches.shape}  ({patch_ms:.0f} ms for {len(frames)} frame(s))")
    except Exception as exc:
        print(f"FAIL: encode_frames_tokens — {exc}")
        return 1

    search_cfg = config.get("search", {})
    alpha = float(search_cfg.get("stage2_alpha", 0.6))
    reranker = FILIPReranker(
        engine=engine,
        alpha=alpha,
        n_frames=args.n_frames,
        normalize_filip=bool(search_cfg.get("filip_normalize", True)),
    )
    reranker._sample_frames = lambda *_a, **_k: frames  # noqa: SLF001

    candidates = [
        SearchResult(
            score=0.85 - i * 0.05,
            cam_id=f"cam{i}",
            video_path=f"/tmp/mock_{i}.mp4",
            start_time=0.0,
            end_time=10.0,
            rank=i + 1,
        )
        for i in range(args.candidates)
    ]

    try:
        t0 = time.perf_counter()
        _ = reranker.rerank(candidates, query, top_k=3)
        rerank_ms = (time.perf_counter() - t0) * 1000
        print(f"  FILIP rerank: {len(candidates)} cands → top-3  ({rerank_ms:.0f} ms)")
    except Exception as exc:
        print(f"FAIL: FILIPReranker.rerank — {exc}")
        return 1

    est_per_cand = patch_ms / max(len(frames), 1)
    print(f"\n  Est. patch cost per candidate (N={args.n_frames}): ~{est_per_cand * args.n_frames:.0f} ms")
    print("PASS — FILIP stage-2 token API + reranker OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
