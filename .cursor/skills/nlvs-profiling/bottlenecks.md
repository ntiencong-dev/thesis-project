# Bottleneck reference (Route A / KV260)

## Latency budget per query (search)

```
T_total ≈ T_text + T_qdrant + T_stage1_frames + K × T_itm_per_cand
```

| Term | Typical | Dominant when |
|------|---------|---------------|
| `T_text` | 50–700 ms | FP32 CLIP on ARM; first query loads model |
| `T_qdrant` | 5–50 ms | large index; usually minor |
| `T_stage1_frames` | 17 ms × frames | indexing only; search uses cached embeddings |
| `K × T_itm` | 25 × ~46 ms ≈ 1.2 s | `retrieval_top_k=25`, `rerank_frames=3` |

Stage-2 FILIP (out of scope): **K × N × T_vit** → 60–120 s on CPU. See `nlvs-stage2-rerank`.

## Symptom → cause → fix

| Symptom | Layer | Cause | Fix | Skill |
|---------|-------|-------|-----|-------|
| smoke 14 ms, benchmark ~120 ms/frame | L1 vs L2 | AttnPool K/V GEMM ~89ms + DPU 14ms + pre 9ms | `attnpool_backend: numpy` (default); OpenBLAS 4 threads | nlvs-profiling |
| 600+ ms/query text | CPU | FP32 open_clip RN50 | `clip_text_awq_path` | nlvs-awq-arm |
| ITM skipped in benchmark | config | `awq_bert_path` missing or wrong config | `kria_clip_blip1_safe.yaml` | nlvs-route-a |
| ITM > 5 s/query | stage-2 | high K, DPU swap, cold BERT | lower `retrieval_top_k`; warm BERT | nlvs-stage2-rerank |
| Segfault on `encode_frames` | VART | XIR graph GC | `_xir_graphs` retention | nlvs-kv260-deploy |
| `no DPU subgraph` BLIP | artifact | raw `*_int.xmodel` | `vai_c_xir` compile | nlvs-vitis-quantize |
| OOM > 3.2 GB | RAM | macro_pool, dual DPU | `dpu_exclusive`, `lazy_blip1` | nlvs-architecture |
| `open device failed` | env | wrong xclbin | `/etc/vart.conf` via setup_env | nlvs-kv260-deploy |
| ValueError batch broadcast | config | batch_size > xmodel batch dim | auto-clamp in engine | nlvs-route-a |

## RAM contributors (approximate)

| Component | RSS ~ |
|-----------|-------|
| RN50 DPU runner + graph | 60–100 MB |
| AttentionPool FP32 | +50 MB |
| open_clip RN50 text FP32 | +400–600 MB |
| BLIP DPU runner (lazy) | +100–200 MB |
| AWQ BERT (lazy) | +150–250 MB |

Peak with Route A lazy load: target **< 3200 MB system** (measured RN50-only ~1121 MB on board 2026-07-23).

## Optimization priority (thesis)

1. **G2 compile BLIP** — unblock stage-2 (P0 blocker)
2. **CLIP text AWQ** — largest CPU latency win for search (P1)
3. **Tune `retrieval_top_k`** — linear ITM speedup (P1)
4. **Python visual pipeline** — batching, avoid redundant resize (P2)
5. **Split index/search** — only if RAM gate fails (P3)
