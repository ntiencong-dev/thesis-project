---
name: nlvs-stage2-rerank
description: >-
  Stage-2 rerank strategy for NLVS Route A: FILIP vs BLIP ITM latency/quality
  tradeoffs, tuning knobs, RN50 spatial rerank, precomputed tokens, and KV260
  deployment constraints. Use when choosing reranker, FILIP is slow (>10s/query),
  or designing a faster stage-2.
---

# NLVS Stage-2 Rerank (FILIP vs ITM)

## When to use

- User reports slow search with FILIP (e.g. 100–120 s/query)
- Choosing between `use_filip_reranker` vs `use_itm_reranker`
- Designing faster fine-grained rerank on KV260
- Thesis ablation: latency vs Precision@K

**Running the FILIP vs ITM experiment** → use **`nlvs-filip-benchmark`** (A/B protocol, P@5, config pairs). This skill covers *why* and *tuning*; that skill covers *how to measure*.

## Latency budget (FILIP)

```
T_query ≈ T_stage1 + K × N_frames × T_vit_forward + T_filip_matmul
```

| Symbol | Meaning | Typical (KV260 / PC CPU) |
|--------|---------|--------------------------|
| `K` | `search.retrieval_top_k` | 25 (`kria_clip_blip1_safe.yaml`) |
| `N_frames` | `search.filip_n_frames` | 5 (FILIP default) |
| `T_vit_forward` | Full ViT + forward hook per frame | **0.4–1.0 s** (CPU/ARM); ~50–200 ms (PC GPU ViT-B) |
| `T_filip_matmul` | `(T_tokens × K×N×196)` dot products | small vs ViT |

**Example (your ~100 s):** `K=25`, `N=5` → **125 ViT forwards** → 100/125 ≈ **0.8 s/forward** (CPU or heavy model).

FILIP is slow because it **re-runs the entire visual encoder per frame per candidate** — not because of the FILIP dot-product.

### ITM comparison (Route A target)

```
T_itm ≈ K × (T_dpu_vit + T_bert_cross_attn) ≈ K × ~46 ms  (KV260 ref)
```

| Reranker | 25 candidates | Notes |
|----------|---------------|-------|
| FILIP (5 frames) | **~60–120 s** (CPU) / ~5–15 s (PC GPU) | 125× ViT forward |
| BLIP ITM | **~1–2 s** | 1 frame/cand, batched `score_itm` |
| Stage-1 only | **<100 ms** | No rerank |

See `latency-budget.md` for tuning table.

## Why FILIP hurts on Route A

1. **Missing in thesis-project:** `src/reranker_filip.py` only in `Prototype/` — config flag imports fail unless copied.
2. **ViT-legacy:** FILIP expects `(196, 768)` ViT patches; RN50 stage-1 uses **49 spatial locations** (7×7) — not wired in `KriaEngine`.
3. **No DPU path for patch tokens:** FILIP needs `encode_frames_tokens()` via PyTorch hooks; KV260 RN50 DPU exports global 1024d only.
4. **Default extractor is EVA02-L-14** (`feature_extractor.py`) — heavier than ViT-B/16 if FILIP runs on PC path.
5. **Per-candidate video I/O:** `_sample_frames()` opens `VideoCapture` + seek per candidate.

## Reranker decision tree

```
Need stage-2 on KV260?
├─ Yes, latency < 3 s → use_itm_reranker: true (BLIP ITM, Route A)
│     retrieval_top_k: 10–25, rerank_frames: 1–3
├─ Yes, fine-grained CLIP on PC only → FILIP with tuned K, N_frames
│     retrieval_top_k: ≤10, filip_n_frames: 1–2
└─ No / prototype → stage-1 only (RN50 cosine 0.90)
```

**Thesis Route A default:** `use_itm_reranker: true`, `use_filip_reranker: false` — see `config/kria_clip_blip1_safe.yaml`.

## Quick tuning (FILIP — if you must keep it)

```yaml
search:
  retrieval_top_k: 10      # was 25 — linear speedup
  filip_n_frames: 1        # was 5 — 5× speedup on ViT
  filip_alpha: 0.7         # lean on stage-1 cosine
  top_k: 5
```

Combined: 10×1 = 10 ViT forwards vs 125 → **~12× faster** (~8–10 s instead of 100 s).

Also set `engine.model_name: ViT-B-16` (not EVA02-L-14) for FILIP PC path.

## Medium-term improvements (ranked)

| Priority | Solution | Effort | Speed | Quality |
|----------|----------|--------|-------|---------|
| **P0** | Switch to **BLIP ITM** on KV260 | Done in Route A | ~1–2 s | BERT cross-attn > FILIP |
| **P1** | Reduce `retrieval_top_k` + `rerank_frames` | Config only | linear | small recall loss |
| **P2** | **Precompute patch tokens** at index time | 2–3 d | rerank ≈ matmul only | same as FILIP |
| **P3** | **RN50 spatial FILIP** (49 locs from conv map) | 3–5 d | 4× fewer patches vs ViT | needs Kria token API |
| **P4** | CLIP FILIP xmodel on DPU (patch output) | quant R&D | fast on board | blocked — no xmodel |
| **P5** | Lightweight cross-encoder (TinyCLIP, etc.) | research | varies | ablation |

## Precomputed tokens (P2 sketch)

At **index** time (already decoding frames):

1. Store per-segment: `patch_tokens` shape `(n_index_frames, P, D)` in Qdrant payload or sidecar `.npy`
2. At **search** time FILIP: load tokens, skip `encode_frames_tokens`
3. Cost: ~196×768×4 B × frames × segments storage; rerank drops to text encode + matmul

## RN50 spatial FILIP (P3 sketch)

- RN50 trunk output before attnpool: **7×7×2048** → project to 768d or score in 2048d
- FILIP formula unchanged; change `P=49` not `196`
- Implement `KriaEngine.encode_frames_tokens()` using CPU attnpool path or DPU feature map export
- Copy/adapt `Prototype/src/reranker_filip.py` → `thesis-project/src/`

## Config wiring

```yaml
# Route A — KV260 (recommended)
search:
  use_itm_reranker: true
  use_filip_reranker: false
  retrieval_top_k: 25
  rerank_frames: 3
  itm_alpha: 0.6

# PC FILIP experiment only
search:
  use_filip_reranker: true
  use_itm_reranker: false
  filip_n_frames: 2
  filip_alpha: 0.6
  retrieval_top_k: 10
```

## Key files

| File | Role |
|------|------|
| `src/searcher.py` | `_init_reranker_from_config()` |
| `src/reranker.py` | `BLIP1ITMReranker` |
| `Prototype/src/reranker_filip.py` | `FILIPReranker` (not yet in thesis-project) |
| `src/feature_extractor.py` | `encode_frames_tokens`, `encode_text_tokens` |
| `src/engines/kria_engine.py` | `score_itm`, DPU vision — no FILIP tokens yet |
| `config/kria_clip_blip1_safe.yaml` | Route A production config |

## Validation

After changing reranker:

```bash
python scripts/benchmark_kria.py --config config/kria_clip_blip1_safe.yaml
# Check phases.stage2_itm.ms_per_query (or add FILIP timing)
```

Log P@5 / latency tradeoff in `AGENT_CONTEXT.md` §6 via `nlvs-benchmark-report`.

## Related skills

- **FILIP vs ITM benchmark workflow** → `nlvs-filip-benchmark`
- Architecture overview → `nlvs-architecture`
- KV260 deploy gates → `nlvs-kv260-deploy`
- BLIP vision quant → `nlvs-vitis-quantize`
- Route A completion → `nlvs-route-a`
- Latency profiling → `nlvs-profiling`
