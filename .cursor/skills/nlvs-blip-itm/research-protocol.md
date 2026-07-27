# BLIP-1 ITM — Research Protocol (KV260)

Companion to `nlvs-blip-itm/SKILL.md`. Read when running experiments or writing thesis tables.

## Scope

- **In:** Route A stage-2 ITM on KV260 (`stage2_reranker: itm`)
- **Out:** FILIP A/B (→ `nlvs-filip-benchmark`); PC-only BLIP FP32 unless used as quality oracle

## Fair comparison rules

1. **Same index** — one RN50 index; collection `nlvs_segments_kria_rn50` (1024d)
2. **Same queries** — `benchmarks/queries/eval_queries.json` (≥20; mix action + scene)
3. **Only stage-2 differs** — `none` vs `itm` (never enable FILIP in same run)
4. **Warmup** — discard first query after engine load (cold BERT + DPU swap)
5. **Report cold and warm separately** for ITM latency
6. **Instrument** — time `BLIP1ITMReranker.rerank()` / `score_itm` only for “rerank ms”

## Latency model

```
T_e2e ≈ T_text_stage1 + T_qdrant + T_itm_rerank
T_itm_rerank ≈ T_swap_once? + K × N_frames × T_score_itm_warm
```

| Symbol | Typical target (board) | Notes |
|--------|------------------------|-------|
| `T_score_itm_warm` | ~46 ms/cand | after BLIP DPU + BERT loaded |
| `T_swap_once` | hundreds of ms–seconds | first ITM after RN50 visual |
| `K` | 10–25 | `retrieval_top_k` |
| `N_frames` | 1–3 | `rerank_frames` |

If measured warm ≫ 46 ms: profile with `nlvs-profiling` (preprocess 384, DPU, BERT).

## Quality metrics

| Metric | Definition |
|--------|------------|
| P@5 | relevant ∩ top-5 / min(5, \|relevant\|) |
| MRR@5 | mean 1/rank first relevant |
| ΔP@5 | ITM − stage-1 only |
| Rank Spearman | ITM vs stage-1 orderings (no labels) |

Without labels: report latency + rank agreement only; mark quality as N/A.

## Thesis table template

| Mode | Platform | K | N_frames | α | P@5 | MRR@5 | Rerank ms/q | E2E warm ms/q | Peak RSS MB |
|------|----------|---|----------|---|-----|-------|-------------|---------------|-------------|
| stage-1 only | KV260 | 25 | — | — | | | 0 | | |
| ITM | KV260 | 10 | 1 | 0.6 | | | | | |
| ITM | KV260 | 25 | 1 | 0.6 | | | | | |
| ITM | KV260 | 25 | 3 | 0.6 | | | | | |

## Failure modes → next skill

| Symptom | Likely cause | Skill / action |
|---------|--------------|----------------|
| Missing `blip1_vision.xmodel` | compile not done | `nlvs-vitis-quantize` |
| `KeyError: 'config'` on AWQ load | wrong checkpoint format | `nlvs-awq-arm` |
| OOM during ITM | both DPU models resident | ensure `dpu_exclusive: true`, `macro_pool: false` |
| Smoke RN50 OK, ITM fail | BLIP subgraph / path | `smoke_test_dpu.py` full |
| First query 10–20 s, rest OK | cold load | document; use warm searcher for product numbers |
| CONFIG = `kria_blip1.yaml` | setup_env default | export Route A safe config |

## Board commands (cheat sheet)

```bash
# Env
source kv260/board/setup_env.sh
export CONFIG=config/kria_clip_blip1_safe.yaml

# Smoke
python3 kv260/board/smoke_test_dpu.py

# Latency / RAM
bash kv260/board/run_benchmark.sh route_a

# E2E validate (ITM profile)
bash kv260/board/run_e2e_validate.sh route_a_itm

# UI
bash kv260/board/run_streamlit.sh route_a_itm
```

## PC oracle (optional)

For quality upper bound without board noise:

```bash
# PC BLIP ITM FP32 — same query labels
python scripts/benchmark_stage2_rerank.py --reranker itm --config config/pc_blip1.yaml ...
```

Do **not** mix PC latency into KV260 rows; label platform clearly.
