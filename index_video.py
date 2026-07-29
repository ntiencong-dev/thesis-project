"""
index_video.py — CLI for indexing and searching with NLVideoSearcher.

Uses CONFIG env var (default: config/kria_clip_blip1_safe.yaml).

Examples
--------
# Index one video (stage-1 RN50)
CONFIG=config/kria_clip_rn50.yaml python index_video.py --video ./data/fi003.mp4

# Index a directory
python index_video.py --dir ./data/videos

# Search (requires existing Qdrant collection)
python index_video.py --query "person waving hand"
"""

from __future__ import annotations

import argparse
import os
import sys


def _default_config() -> str:
    return os.environ.get("CONFIG", "config/kria_clip_blip1_safe.yaml")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="NLVS — index videos and search (Qdrant + Kria/PC engine)",
    )
    p.add_argument(
        "--config", default=_default_config(),
        help="YAML config path (overrides CONFIG env)",
    )
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--video", metavar="PATH", help="Index a single video file")
    grp.add_argument("--dir", metavar="DIR", help="Index all videos in a directory")
    grp.add_argument("--query", metavar="TEXT", help="Search query (no indexing)")
    p.add_argument("--top-k", type=int, default=None, help="Override search top_k")
    p.add_argument(
        "--ingest",
        choices=("auto", "p3", "opencv_hls", "baseline", "vcu_hls"),
        default=None,
        help="Override pipeline.ingest_mode (P3 peak ingest — see nlvs-vcu-hls skill)",
    )
    return p


def _print_results(results) -> None:
    if not results:
        print("No results.")
        return
    print(f"\n{'Rank':<6} {'Score':<8} {'Video':<32} {'Start':>8} {'End':>8}")
    print("-" * 68)
    for r in results:
        vid = (r.video_id or r.cam_id or "")[:32]
        print(
            f"{r.rank:<6} {r.score:<8.4f} {vid:<32} "
            f"{r.start_time:>8.2f} {r.end_time:>8.2f}"
        )
    print()


def main() -> None:
    args = _build_parser().parse_args()
    if not os.path.isfile(args.config):
        print(f"ERROR: config not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    if not args.video and not args.dir and not args.query:
        print("ERROR: specify --video, --dir, or --query", file=sys.stderr)
        sys.exit(1)

    from src.ingest_p3 import describe_ingest
    from src.searcher import NLVideoSearcher

    searcher = NLVideoSearcher.from_config(args.config, ingest_mode=args.ingest)
    print(f"[index_video] {describe_ingest(searcher._config)}")

    if args.video:
        n = searcher.index_video(args.video, use_scene_detection=args.scene)
        print(f"Indexed {n} segments from {args.video}")

    if args.dir:
        n = searcher.index_directory(args.dir)
        print(f"Indexed {n} segments from {args.dir}")

    if args.query:
        results = searcher.search(
            args.query,
            top_k=args.top_k,
            use_reranker=True,
        )
        print(f'Query: "{args.query}"')
        _print_results(results)


if __name__ == "__main__":
    main()
