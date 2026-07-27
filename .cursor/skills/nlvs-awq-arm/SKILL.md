---
name: nlvs-awq-arm
description: >-
  AWQ INT4 quantization for ARM CPU text encoders in NLVS: CLIP RN50 text
  (stage-1 search) and BLIP-1 BERT (ITM rerank + optional ITC text). Use for
  RAM reduction, awq_quantize, clip_text_awq, blip1_bert_awq, or encode_text
  on KV260 without DPU.
---

# NLVS AWQ on ARM (CPU)

## Two text encoders (do not confuse)

| Encoder | Stage | Script / artifact | Dim |
|---------|-------|-------------------|-----|
| CLIP RN50 text | Stage-1 Qdrant search | `scripts/awq_quantize_clip_rn50_text.py` → `clip_text_awq.pt` | 1024 |
| BLIP BERT AWQ | Stage-2 ITM + optional ITC | `blip1_itm/scripts/awq_bert_itm.py` | ITM prob / 256 |

**CLIP text does not go on DPU** — AWQ on ARM is the correct path.

## CLIP RN50 text AWQ

```bash
cd /home/tienc/thesis-project
python scripts/awq_quantize_clip_rn50_text.py
# → exported_models/clip_rn50_text_awq_int4/clip_text_awq.pt (~80 MB vs 244 MB FP32)
```

Enable in config:
```yaml
clip_text_awq_path: exported_models/clip_rn50_text_awq_int4/
```

Quality gate at quant time (script output):
- PASS: mean cosine FP32 vs AWQ > 0.97
- MARGINAL: 0.93–0.97
- FAIL: < 0.93 → more calib or `group_size 256`

`KriaEngine.encode_text()` uses AWQ when `awq_text_path` set and `visual_mode=rn50_hybrid`.

## BLIP BERT AWQ

Pipeline step `awq_bert` in `blip1_itm/run_pipeline.sh`:

```
blip1_text_awq.pt  → encode_text (256d) when visual_mode=blip1
blip1_bert_awq.pt  → score_itm() cross-attention + itm_head
```

ITM validation gate: mean |Δ| prob < 0.05 (typical ~0.0004 in logs).

Copy to thesis:
```bash
cp clip_rn50_diag/blip1_itm/results/awq_bert/blip1_*.pt \
   thesis-project/exported_models/blip1_bert_awq_int4/
```

Route A (`kria_clip_blip1_safe.yaml`) needs **`blip1_bert_awq.pt`** for ITM; RN50 handles search text unless config changes.

## Implementation note

`QuantizedLinear` dequantizes weights each forward (pure PyTorch). Expect ~1.2–1.5× speedup on Cortex-A53, not 4×. Bottleneck is usually ITM rerank, not text encode.

## Speed tips (CPU, no DPU)

1. AWQ INT4 (RAM + modest speed)
2. Cache repeated query embeddings
3. Reduce CLIP prompt templates in `searcher.py` if benchmark allows
4. `torch.set_num_threads(4)` on KV260

## Experimental outcomes to report

When user runs AWQ experiments, document:
- Validation cosine (CLIP) or |Δ| ITM (BLIP)
- `ms_per_query` from benchmark FP32 vs AWQ
- Top-K overlap on fixed query set (not just embedding cosine)
