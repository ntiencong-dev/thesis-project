# Stage-2 latency budget

## FILIP cost model

Per query:

```
N_vit_forwards = retrieval_top_k × filip_n_frames
T_filip ≈ N_vit_forwards × T_vit_forward + T_text_tokens + K × T_video_seek
```

| Config | N_vit_forwards | @ 0.8 s/fwd | @ 0.2 s/fwd (GPU ViT-B) |
|--------|----------------|-------------|-------------------------|
| K=25, N=5 (default) | 125 | **100 s** | 25 s |
| K=25, N=1 | 25 | 20 s | 5 s |
| K=10, N=2 | 20 | 16 s | 4 s |
| K=10, N=1 | 10 | **8 s** | 2 s |

## BLIP ITM cost model (KV260 reference)

```
T_itm ≈ retrieval_top_k × ms_per_candidate
ms_per_candidate ≈ 46 ms  (12 ms DPU ViT + 34 ms BERT AWQ)
```

| retrieval_top_k | T_itm |
|-----------------|-------|
| 50 | ~2.3 s |
| 25 | ~1.2 s |
| 10 | ~0.5 s |

`rerank_frames` adds ITC frame selection inside segment (small vs ITM forward).

## Stage-1 reference (RN50 hybrid)

- Encode text: ~50–200 ms (FP32 or AWQ)
- Qdrant ANN: 2–8 ms
- Total without rerank: **<300 ms** typical

## Recommendation matrix

| Goal | Config |
|------|--------|
| Fastest interactive search | `use_itm_reranker: false`, rely on RN50 |
| Best KV260 balance | `use_itm_reranker: true`, `retrieval_top_k: 15–25` |
| PC FILIP demo <10 s | `filip_n_frames: 1`, `retrieval_top_k: 10`, ViT-B-16 |
| Thesis ablation FILIP vs ITM | Same `retrieval_top_k`, measure P@5 + wall time |
