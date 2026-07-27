# Benchmark + memory profiling — 2026-07-18

## Added

- `scripts/board/memory_profile.py` — RSS + system RAM snapshots, JSON/txt logs
- `scripts/benchmark_kria.py` — rewritten: Route A phases, memory per phase, JSON output
- `scripts/awq_quantize_clip_rn50_text.py` — RN50 text AWQ wrapper

## Board command

```bash
cd ~/thesis-project
source kv260/board/setup_env.sh
bash kv260/board/run_benchmark.sh route_a
# → results/kria_route_a.json + logs/benchmark_<ts>/memory_*.json
```

## WSL (text AWQ export, no board)

```bash
python scripts/awq_quantize_clip_rn50_text.py
# then set engine.clip_text_awq_path in kria_clip_blip1_safe.yaml
```

## Targets

| Metric | Target |
|--------|--------|
| Peak system RAM (search+ITM) | < 3200 MB |
| RN50-only baseline (measured) | ~1385 MB system |
