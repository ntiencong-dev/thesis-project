---
name: nlvs-session-bootstrap
description: >-
  Bootstrap every NLVS/thesis-project agent session on KV260 Route A. Reads
  AGENT_CONTEXT.md, verifies artifact and pipeline state, and reports blockers
  before coding. Use at session start, when resuming thesis work, or when the
  user asks about project status, next steps, or "what's left".
---

# NLVS Session Bootstrap

## Mandatory first actions

Before research or implementation in `thesis-project` or `clip_rn50_diag`:

1. Read `/home/tienc/thesis-project/AGENT_CONTEXT.md`
2. If task touches quantization, also check:
   - `/home/tienc/clip_rn50_diag/blip1_itm/results/pipeline_status.json`
   - `/home/tienc/clip_rn50_diag/blip1_itm/results/checkpoints/*.done`
   - Latest log in `results/logs/` (sort by mtime)
3. **Never assume** pipeline/board state from conversation memory — verify with files/shell

## Repo map

| Repo | Role |
|------|------|
| `/home/tienc/thesis-project` | NLVS app, config, board deploy, AWQ scripts |
| `/home/tienc/clip_rn50_diag/cursor` | RN50 trunk AdaQuant (canonical, cosine ≥ 0.90) |
| `/home/tienc/clip_rn50_diag/blip1_itm` | BLIP-1 vision PTQ + BERT AWQ pipeline |

## Architecture (Route A / Solution B′)

| Stage | Model | Hardware |
|-------|-------|----------|
| Stage-1 retrieval | CLIP RN50 hybrid → **1024d** | DPU trunk + CPU attnpool |
| Stage-2 rerank | BLIP-1 ITM | DPU ViT patches + BERT AWQ on ARM |

**RAM:** 4 GB KV260 — `macro_pool: false`, `dpu_exclusive: true`, `lazy_blip1: true`.

Config target: `config/kria_clip_blip1_safe.yaml`

## Artifact checklist (verify before deploy)

```
thesis-project/
  quantized/rn50/compiled/clip_rn50.xmodel      # DPU trunk (AdaQuant)
  quantized/rn50/clip_rn50_attnpool.pt          # CPU pool
  quantized/blip1/compiled/blip1_vision.xmodel  # BLIP DPU (compiled, NOT raw *_int.xmodel)
  exported_models/blip1_bert_awq_int4/blip1_bert_awq.pt
  exported_models/blip1_bert_awq_int4/blip1_text_awq.pt
  exported_models/clip_rn50_text_awq_int4/clip_text_awq.pt  # optional RAM save
```

**Do NOT deploy:** `quantized/rn50/param.pth`, old `CLIPVisualDPUWrapper_int.xmodel`.

## Quality gates

| Metric | Target | Where |
|--------|--------|-------|
| RN50 trunk cosine | ≥ 0.90 | `clip_rn50_diag/cursor/results/metrics.json` |
| BLIP vision CLS cosine | ≥ 0.90 (ideal) | `blip1_itm/results/metrics.json` |
| BLIP ITM \|Δ\| AWQ vs FP32 | ≤ 0.05 | `06_awq_bert_*.log` |
| Peak RAM search | < 3200 MB | `benchmark_kria.py` |

## Report format to user

After bootstrap, give a short status block:

```markdown
## Trạng thái
- [artifact]: ✅/❌/⚠️
## Blocker chính (nếu có)
- ...
## Việc tiếp theo (ưu tiên)
1. ...
```

## Related skills

- Update docs after work → `nlvs-agent-context`
- Vitis quantize → `nlvs-vitis-quantize`
- Board deploy → `nlvs-kv260-deploy`
- AWQ on ARM → `nlvs-awq-arm`
- Finish Route A → `nlvs-route-a`
- Bottleneck analysis → `nlvs-profiling`
