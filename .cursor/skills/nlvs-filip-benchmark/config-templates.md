# Config templates — FILIP vs ITM A/B

Copy and adjust paths. **Never enable both rerankers.**

## PC — FILIP (`config/pc_filip_eval.yaml`)

Based on `Prototype/config/pc_clip_filip.yaml`:

```yaml
backend: pc
engine:
  type: pc
  model_name: ViT-B-16
  pretrained: openai
  device: cuda
  batch_size: 16
  frames_per_window: 5

index:
  embed_dim: 512
  backend: qdrant
  qdrant_path: ./local_qdrant_db
  qdrant_collection: nlvs_segments_filip_eval

search:
  top_k: 5
  retrieval_top_k: 25
  score_threshold: 0.10
  nms_iou_threshold: 0.30
  use_filip_reranker: true
  use_itm_reranker: false
  filip_alpha: 0.6
  filip_n_frames: 1      # sweep: 1, 2, 5
  filip_normalize: true
  template_strategy: mini
```

## PC — BLIP ITM (`config/pc_itm_eval.yaml`)

Same index block as FILIP run if comparing on ViT stage-1; or use BLIP ITC index if testing ITM-native stage-1:

```yaml
backend: pc
engine:
  type: blip1
  model_name: Salesforce/blip-itm-base-coco
  device: cuda
  batch_size: 8
  frames_per_window: 5

index:
  embed_dim: 256
  qdrant_collection: nlvs_segments_itm_eval

search:
  top_k: 5
  retrieval_top_k: 25
  use_filip_reranker: false
  use_itm_reranker: true
  itm_alpha: 0.6
  rerank_frames: 3
```

For **same-index** FILIP vs ITM on PC: stage-1 must share `embed_dim` and collection — typically run FILIP (ViT 512d) with stage-1 only, then ITM reranker that accepts segment frames (ITM does not require same embedding space for rerank). Document that stage-1 vectors are identical; only stage-2 differs.

## KV260 — ITM Route A (`config/kria_clip_blip1_safe.yaml`)

Production ITM arm of ablation:

```yaml
search:
  retrieval_top_k: 25
  use_itm_reranker: true
  use_filip_reranker: false
  itm_alpha: 0.6
  rerank_frames: 3
  template_strategy: mini
```

FILIP arm on KV260: **not yet valid** — omit or mark N/A in table until `encode_frames_tokens` on `KriaEngine`.

## Sweep matrix (FILIP PC)

| Run | filip_n_frames | retrieval_top_k | Expected rerank time |
|-----|----------------|-----------------|----------------------|
| F1 | 1 | 25 | ~25× T_vit |
| F2 | 2 | 25 | ~50× T_vit |
| F3 | 5 | 25 | ~125× T_vit |
| F4 | 1 | 10 | ~10× T_vit (fast exploratory) |

## Alpha sweep (optional)

Fix `filip_n_frames: 1`, vary `filip_alpha` / `itm_alpha` ∈ {0.5, 0.6, 0.7}. Pick best on 5 dev queries before locked eval set.
