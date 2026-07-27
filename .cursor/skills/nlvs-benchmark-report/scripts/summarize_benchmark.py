#!/usr/bin/env python3
"""Print AGENT_CONTEXT §6 markdown table from benchmark_results.json."""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: summarize_benchmark.py <benchmark_results.json>", file=sys.stderr)
        return 1

    p = Path(sys.argv[1])
    data = json.loads(p.read_text(encoding="utf-8"))
    phases = data.get("phases", {})
    mem = data.get("memory", {})
    target = data.get("targets", {}).get("peak_system_ram_mb_max", 3200)

    vis = phases.get("stage1_visual", {})
    txt = phases.get("stage1_text", {})
    itm = phases.get("stage2_itm", {})

    peak_sys = mem.get("peak_system_used_mb", 0)
    gate = "PASS" if peak_sys < target else "FAIL"

    itm_line = "—"
    if itm:
        itm_line = f"{itm.get('ms_per_query', '?')} ms/query×{itm.get('candidates', '?')} cands"

    print(f"## 6. Measured performance (KV260, {date.today().isoformat()})")
    print()
    print("| Metric | Value | Source |")
    print("|--------|-------|--------|")
    print(
        f"| Stage-1 visual | {vis.get('ms_per_frame', '?')} ms/frame "
        f"({vis.get('fps', '?')} FPS) | `{p}` |"
    )
    print(f"| Stage-1 text | {txt.get('ms_per_query', '?')} ms/query | same |")
    print(f"| Stage-2 ITM | {itm_line} | same |")
    print(f"| Peak process RSS | {mem.get('peak_process_rss_mb', '?')} MB | same |")
    print(f"| Peak system RAM | {peak_sys} / 3929 MB | same |")
    print(f"| RAM gate (<{target} MB) | {gate} | same |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
