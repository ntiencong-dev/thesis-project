# FILIP vs ITM — Benchmark Protocol

## Scope

Controlled comparison of **stage-2 rerankers** holding stage-1 retrieval fixed.

Out of scope (separate experiments):
- Template strategy (`mini` / `full`) — use profiling skill
- Stage-1 model swap (RN50 vs ViT) within same reranker table row

## Controlled variables

| Variable | Fixed value | Notes |
|----------|-------------|-------|
| `retrieval_top_k` | 25 | Match `kria_clip_blip1_safe.yaml` |
| `top_k` / `final_k` | 5 | Thesis reporting |
| `rerank_frames` (ITM) | 3 | ITM frame picker inside segment |
| `filip_n_frames` (FILIP) | 1 for speed sweep; 5 for quality ceiling | Document both |
| `itm_alpha` / `filip_alpha` | 0.6 | `combined = α·cosine + (1-α)·rerank_score` |
| Query list | `benchmarks/queries/eval_queries.json` | Version in git or session log |
| Index snapshot | Qdrant path + collection name | Hash or `ls` segment count in log |

## Independent variable

Exactly one reranker active per run:

```yaml
# FILIP run
search:
  use_filip_reranker: true
  use_itm_reranker: false

# ITM run
search:
  use_filip_reranker: false
  use_itm_reranker: true
```

## Measurement procedure

### Latency

1. Load searcher + engine (record cold-start RSS)
2. Warmup: 1 query, discard
3. For each eval query:
   - `t0 = perf_counter()`
   - `results = searcher.search(q, use_reranker=True)`
   - `t1 = perf_counter()`
   - Store `rerank_ms` if instrumented at reranker boundary; else `search_ms` minus estimated stage-1 text
4. Report mean, p50, p95 over query set
5. KV260: set `OPENBLAS_NUM_THREADS=4`, `source kv260/board/setup_env.sh`

### Quality (labeled set)

For each query `q` with relevant set `R`:

```
retrieved = [r.segment_id for r in results[:5]]
P@5(q) = |retrieved ∩ R| / min(5, |R|)   # if |R|==0 skip query
MRR@5(q) = 1/rank(first relevant) or 0
```

Aggregate: macro-average over queries.

### Quality (unlabeled fallback)

If no ground truth yet:

1. Run both rerankers on same queries
2. Report Spearman ρ on stage-1 cosine ranks vs final ranks
3. Report top-1 agreement rate
4. Manual review on 10 hard queries (screenshot/log segment paths)

## Platform matrix

| Experiment ID | Stage-1 | Reranker | Platform | Purpose |
|---------------|---------|----------|----------|---------|
| E1 | ViT-B/16 512d | FILIP N=1,5 | PC CUDA | FILIP quality ceiling |
| E2 | ViT-B/16 512d | BLIP ITM | PC CUDA | ITM vs FILIP same index |
| E3 | RN50 1024d | BLIP ITM | KV260 | Thesis deploy target |
| E4 | RN50 1024d | FILIP | KV260 | **Blocked** — no patch tokens |

Do not claim E1 ≈ E3 without noting stage-1 embedding change.

## FILIP cost sanity check

Before long eval, run micro-benchmark:

```python
K, N = 25, 5
# Expected ViT forwards = K * N = 125
# At 0.8 s/forward (ARM) → ~100 s/query
```

If projected time > 30 min for full query set, reduce `filip_n_frames` to 1 or `retrieval_top_k` to 10 for exploratory runs; keep final numbers at K=25,N=1.

## ITM cost sanity check (KV260 ref)

```
T_itm ≈ K × (T_blip_vit_dpu + T_bert_cross_attn)
      ≈ 25 × ~46 ms ≈ 1.15 s/query  (reference; measure fresh)
```

First query includes DPU swap RN50→BLIP + BERT load — report **cold** and **warm** separately.

## Output artifacts

```
results/ablation/
  filip_k25_n1_pc.json
  filip_k25_n5_pc.json
  itm_k25_pc.json
  itm_k25_kv260.json
logs/sessions/YYYYMMDD_filip_itm_ablation.md
```

Session log must include: config paths, git dirty status, query count, index stats, PASS/FAIL gates.

## Script contract (implementation spec)

`scripts/benchmark_stage2_rerank.py` CLI:

```
--config PATH          YAML config
--queries PATH         eval_queries.json
--reranker {filip,itm,none}
--retrieval-top-k N    override config (optional)
-o PATH                output JSON
--no-qdrant-timing      exclude vector search from E2E
```

Implementation steps for agent:

1. `NLVideoSearcher.from_config(config)`
2. Override `_template_strategy` if needed (use `mini` for fair KV260 text cost)
3. Loop queries; call `search(q, use_reranker=(reranker != "none"))`
4. Compute metrics from `relevant_segment_ids` in query file
5. Write JSON + print markdown table to stdout
