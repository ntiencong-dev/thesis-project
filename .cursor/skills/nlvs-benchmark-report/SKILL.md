---
name: nlvs-benchmark-report
description: >-
  Parses benchmark_kria.py JSON output and updates AGENT_CONTEXT.md §6 performance
  table plus session logs. Use after board benchmark, run_benchmark.sh, or when
  the user shares benchmark_results.json or asks to record KV260 metrics.
---

# NLVS Benchmark Report

## Input

Primary: `logs/benchmark_*/benchmark_results.json` from:

```bash
cd /home/tienc/thesis-project
python scripts/benchmark_kria.py --config config/kria_clip_blip1_safe.yaml
# or on board with -o path/to/results.json
```

## Parse workflow

1. Find latest JSON:
   ```bash
   ls -t logs/benchmark_*/benchmark_results.json 2>/dev/null | head -1
   ```
2. Read fields:
   - `phases.stage1_visual.ms_per_frame`, `fps`
   - `phases.stage1_text.ms_per_query`
   - `phases.stage2_itm.ms_per_query`, `candidates` (if present)
   - `memory.peak_process_rss_mb`, `memory.peak_system_used_mb`
   - `targets.peak_system_ram_mb_max` (3200)
3. Gate check:
   - `peak_system_used_mb` < 3200 → ✅ Route A RAM
   - else → ⚠️ document + suggest split index/search

## Update AGENT_CONTEXT.md §6

Replace performance table with **measured** values only. Template:

```markdown
## 6. Measured performance (KV260, <date>)

| Metric | Value | Source |
|--------|-------|--------|
| Stage-1 visual | X.X ms/frame (Y.Y FPS) | `logs/benchmark_.../benchmark_results.json` |
| Stage-1 text | X.X ms/query | same |
| Stage-2 ITM | X.X ms/query×N cands | same |
| Peak process RSS | XXXX MB | same |
| Peak system RAM | XXXX / 3929 MB | same |
| RAM gate (<3200 MB) | PASS / FAIL | same |
```

Keep prior RN50 AdaQuant cosine row if unchanged.

## Session log

Create `logs/sessions/YYYYMMDDTHHMMSSZ_benchmark.md` with:
- Config path used
- Full JSON path
- Gate pass/fail
- One paragraph interpretation (bottleneck: vision vs text vs ITM)

## Report to user

```markdown
## Benchmark summary
- Config: ...
- Visual: ... ms/frame
- Text: ... ms/query
- ITM: ... ms/query (N candidates)
- Peak RAM: ... MB (gate: PASS/FAIL)

## Recommendation
[1–2 bullets: e.g. enable clip_text_awq, reduce templates, split processes]

## Related skills

- Bottleneck deep-dive → `nlvs-profiling`
- Route A gates → `nlvs-route-a`
```

## Helper script

```bash
python .cursor/skills/nlvs-benchmark-report/scripts/summarize_benchmark.py \
  logs/benchmark_<ts>/benchmark_results.json
```

Prints markdown table for paste into AGENT_CONTEXT.

## After update

Bump `Last updated:` in AGENT_CONTEXT header. Append §10 session log row.
