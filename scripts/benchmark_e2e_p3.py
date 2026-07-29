#!/usr/bin/env python3
"""Thin wrapper: E2E baseline vs P3 peak ingest (Route A–safe)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from benchmark_e2e_vcu_hls import main as _main  # noqa: E402


def main() -> int:
    argv = sys.argv[1:]
    if "--profiles" not in argv:
        argv = ["--profiles", "baseline", "p3", *argv]
    if "-o" not in argv and "--output" not in argv:
        from datetime import datetime, timezone

        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        argv = [*argv, "-o", f"results/e2e_p3_{ts}.json"]
    sys.argv = [sys.argv[0], *argv]
    return _main()


if __name__ == "__main__":
    raise SystemExit(main())
