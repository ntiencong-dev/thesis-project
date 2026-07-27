---
name: nlvs-filip-benchmark
description: >-
  Research and benchmark FILIP vs BLIP ITM for NLVS stage-2 reranking: fair A/B
  protocol, PC vs KV260 paths, quality metrics (P@5, MRR, nDCG), latency/RAM
  breakdown, and thesis ablation tables. Use when comparing FILIP and ITM,
  evaluating stage-2 rerankers, running rerank ablation, or deciding Route A
  stage-2 for the thesis.
---

# NLVS FILIP vs ITM Benchmark (Stage-2 Research)

## When to use

- User asks to **research FILIP** for stage-2 or **benchmark FILIP vs ITM**
- Thesis ablation: reranker quality vs latency on same query set
- Before committing Route A stage-2 choice in `AGENT_CONTEXT.md`
- After `nlvs-stage2-rerank` explains *why* FILIP is slow — this skill runs the *experiment*

## Research question

> Với cùng stage-1 (CLIP cosine → top-K), **FILIP** (token-level CLIP alignment) có cải thiện Precision@5 đủ lớn để bù chi phí latency so với **BLIP ITM** (cross-attention) trên workload thesis không?

**Hypothesis (document, don't assume):**
- FILIP: tốt hơn khi query mô tả **vị trí / chi tiết cục bộ** trong frame
- ITM: tốt hơn khi cần **ngữ nghĩa cấp cảnh** (hành động, ngữ cảnh)

## Prerequisites (verify before benchmark)

```bash
# Bootstrap
cat AGENT_CONTEXT.md | head -80
ls -la src/reranker_filip.py 2>/dev/null || echo "MISSING — copy from Prototype"
ls -la Prototype/src/reranker_filip.py 2>/dev/null  # reference
```

| Gate | FILIP path | ITM path |
|------|------------|----------|
| `src/reranker_filip.py` | **Required** (copy `Prototype/src/reranker_filip.py`) | N/A |
| Engine token API | `encode_frames_tokens`, `encode_text_tokens` on **PCEngine** | `score_itm()` on **KriaEngine** |
| Indexed corpus | Same Qdrant collection + segments for both runs | Same |
| Query set | Fixed file — do not change between A/B | Same |
| `retrieval_top_k` | **Identical** in both configs | Same |
| `top_k` (final) | 5 (thesis default) | Same |

**KV260 FILIP:** blocked until `KriaEngine.encode_frames_tokens()` exists (RN50 49×d or BLIP patches). Run **PC FILIP** first; KV260 **ITM-only** for deploy numbers. See `nlvs-stage2-rerank`.

## Fair A/B rules (mandatory)

1. **Same queries** — `benchmarks/queries/eval_queries.json` (create if missing; ≥20 queries, mix EN action + spatial)
2. **Same index** — one `index_video.py` run; note `qdrant_collection`, `embed_dim`, segment list
3. **Same K** — `search.retrieval_top_k` (recommend **25** for thesis; ablation at 10 optional)
4. **Only reranker differs** — toggle `use_filip_reranker` / `use_itm_reranker`; never both true
5. **Warmup** — 1 discard query before timing
6. **Report** — quality **and** `T_stage1 + T_rerank` separately (Qdrant search may be excluded on PC)

Details: [benchmark-protocol.md](benchmark-protocol.md)  
Config pairs: [config-templates.md](config-templates.md)

## Workflow

```
Task Progress:
- [ ] R0  Copy/port FILIP reranker + verify unit tests
- [ ] R1  Build fixed eval query set + ground-truth labels
- [ ] R2  Index corpus once (stage-1 only)
- [ ] R3  Run A: FILIP (PC) — latency + P@5
- [ ] R4  Run B: ITM (PC or KV260) — latency + P@5
- [ ] R5  Fill ablation table → AGENT_CONTEXT §6 + session log
```

### R0 — Port FILIP

```bash
cp /home/tienc/Prototype/src/reranker_filip.py src/
pytest tests/unit/test_reranker.py -k FILIP -q
```

If import fails: `searcher.py` already wires `use_filip_reranker` → `FILIPReranker`.

### R1 — Eval query set

Minimum schema (`benchmarks/queries/eval_queries.json`):

```json
[
  {"id": "q01", "text": "a person walking near the entrance", "relevant_segment_ids": ["cam1_00042", "cam1_00108"]},
  {"id": "q02", "text": "red car at the gate", "relevant_segment_ids": ["cam2_00015"]}
]
```

Label from manual review of indexed segments. Without labels → report **latency only** + pairwise rank correlation between rerankers.

### R2 — Index once

```bash
# PC ViT stage-1 (FILIP baseline)
python scripts/index_video.py --config config/pc_clip_filip.yaml --video /path/to/corpus.mp4

# Route A RN50 stage-1 (ITM comparison on same thesis track)
python scripts/index_video.py --config config/kria_clip_rn50.yaml --video /path/to/corpus.mp4
```

**Note:** FILIP (ViT 512d) and Route A (RN50 1024d) use **different** stage-1 spaces — for strict ablation compare:
- **PC:** FILIP vs BLIP ITM both on ViT or both after RN50 index (pick one axis per table row)
- **Thesis narrative:** PC FILIP ablation + KV260 ITM deploy numbers as separate rows

### R3 — Run FILIP (PC)

```bash
# Use Prototype config as base; copy to thesis-project/config/pc_filip_eval.yaml
python scripts/benchmark_stage2_rerank.py \
  --config config/pc_filip_eval.yaml \
  --queries benchmarks/queries/eval_queries.json \
  --reranker filip \
  -o results/ablation_filip.json
```

If `benchmark_stage2_rerank.py` does not exist yet, agent should **create it** following [benchmark-protocol.md](benchmark-protocol.md) §Script contract — do not hand-wave timings from `search()` without instrumentation.

**Tuning grid (FILIP only):** `filip_n_frames` ∈ {1, 2, 5}, `filip_alpha` ∈ {0.5, 0.6, 0.7}. Fix best on dev queries before final eval.

### R4 — Run ITM

**PC (apples-to-apples with BLIP on GPU):**

```bash
python scripts/benchmark_stage2_rerank.py \
  --config config/pc_itm_eval.yaml \
  --queries benchmarks/queries/eval_queries.json \
  --reranker itm \
  -o results/ablation_itm_pc.json
```

**KV260 (deploy target):**

```bash
bash kv260/board/run_benchmark.sh route_a
# + full search eval if index on board
```

Requires `blip1_bert_awq.pt` + `blip1_vision.xmodel` — see `nlvs-route-a`, `nlvs-awq-arm`.

### R5 — Ablation table (thesis output)

| Reranker | Platform | K | P@5 | MRR@5 | Rerank ms/query | E2E ms/query | Peak RSS MB |
|----------|----------|---|-----|-------|-----------------|--------------|-------------|
| None (stage-1) | … | 25 | … | … | 0 | … | … |
| FILIP (N=1) | PC | 25 | … | … | … | … | … |
| FILIP (N=5) | PC | 25 | … | … | … | … | … |
| BLIP ITM | KV260 | 25 | … | … | … | … | … |

**Decision rule (suggested):**
- If ΔP@5 < **3%** and FILIP > **10×** slower → **ITM for KV260** (document in thesis)
- If FILIP wins on spatial queries subset → note as future work (RN50 spatial tokens, P3 in `nlvs-stage2-rerank`)

Record via `nlvs-benchmark-report` + `nlvs-agent-context`.

For full deploy → search pipeline, use **`nlvs-e2e-workflow`**.

## Metrics

| Metric | Definition | Tool |
|--------|------------|------|
| P@5 | \|relevant in top-5\| / min(5, \|relevant\|) | per-query mean |
| MRR@5 | mean 1/rank of first relevant | same |
| Rerank latency | wall time of reranker only (exclude Qdrant) | `benchmark_stage2_rerank.py` |
| E2E latency | stage-1 text + Qdrant + rerank | optional, label clearly |
| Rank agreement | Spearman ρ between FILIP and ITM orderings | no labels needed |

## Key files

| File | Role |
|------|------|
| `Prototype/src/reranker_filip.py` | Reference FILIP implementation |
| `src/reranker_filip.py` | **Port target** (missing in thesis-project) |
| `src/reranker.py` | `BLIP1ITMReranker` |
| `src/feature_extractor.py` | `encode_frames_tokens`, `encode_text_tokens` (ViT hooks) |
| `src/searcher.py` | `_init_reranker_from_config()` |
| `Prototype/config/pc_clip_filip.yaml` | FILIP PC config reference |
| `config/kria_clip_blip1_safe.yaml` | Route A ITM production |
| `tests/unit/test_reranker.py` | FILIP unit tests (expect `reranker_filip`) |

## Script contract (`benchmark_stage2_rerank.py`)

When implementing, output JSON:

```json
{
  "reranker": "filip",
  "config": "config/pc_filip_eval.yaml",
  "retrieval_top_k": 25,
  "queries": 20,
  "metrics": {"p_at_5": 0.42, "mrr_at_5": 0.38},
  "latency_ms": {"rerank_mean": 8200, "rerank_p95": 12000, "stage1_text_mean": 45},
  "per_query": [{"id": "q01", "p_at_5": 1.0, "rerank_ms": 7500}]
}
```

Instrument inside `searcher.search(..., use_reranker=True)` with `time.perf_counter()` around `_reranker.rerank()` only.

## Related skills

| Need | Skill |
|------|-------|
| Why FILIP is slow / KV260 blockers | `nlvs-stage2-rerank` |
| KV260 deploy + smoke | `nlvs-kv260-deploy` |
| ITM AWQ + BLIP vision | `nlvs-awq-arm`, `nlvs-vitis-quantize` |
| Record board JSON | `nlvs-benchmark-report` |
| Route A gates | `nlvs-route-a` |
| Latency breakdown | `nlvs-profiling` |
| ITM-only research on KV260 | `nlvs-blip-itm` |
