# BLIP-1 ITM — Artifact Gates (KV260)

Verify on **board** and/or WSL before any ITM experiment. Do not trust chat memory.

## Required for Route A ITM

| # | Artifact | Path | Gate |
|---|----------|------|------|
| A1 | RN50 DPU | `quantized/rn50/compiled/clip_rn50.xmodel` | `smoke_test_dpu.py --rn50-only` |
| A2 | RN50 AttnPool | `quantized/rn50/clip_rn50_attnpool.pt` | file exists |
| A3 | BLIP vision DPU | `quantized/blip1/compiled/blip1_vision.xmodel` | full smoke loads BLIP subgraph |
| A4 | BLIP vision proj | `quantized/blip1/blip1_vision_proj.pt` (or config `vision_proj_path`) | file exists |
| A5 | AWQ BERT dir | `exported_models/blip1_bert_awq_int4/` | loadable by `score_itm` |
| A6 | Config | `config/kria_clip_blip1_safe.yaml` | `stage2_reranker: itm`, `dpu_exclusive: true` |

## AWQ BERT checklist

`KriaEngine.score_itm` expects `awq_bert_path` pointing to a directory. Confirm:

```bash
ls -la exported_models/blip1_bert_awq_int4/
# Expect something like:
#   blip1_bert_awq.pt  OR  blip1_text_awq.pt
#   config / tokenizer files if required by loader
```

If load fails with `KeyError: 'config'` → fix format via `nlvs-awq-arm` (do not invent checkpoint layout).

## Config flags (must match Route A RAM story)

```yaml
engine:
  blip1_xmodel_path: quantized/blip1/compiled/blip1_vision.xmodel
  awq_bert_path: exported_models/blip1_bert_awq_int4/
  macro_pool: false
  lazy_blip1: true
  dpu_exclusive: true
  clip_text_only: true
search:
  stage2_reranker: itm
  retrieval_top_k: 25   # ablation may lower to 10
  rerank_frames: 3
  stage2_alpha: 0.6
```

**Forbidden on 4 GB for ITM research:** `macro_pool: true` (both DPU models resident).

## Quick verify script

```bash
cd "${NLVS_ROOT:-$HOME/thesis-project}"
python3 - <<'PY'
from pathlib import Path
need = [
  "quantized/rn50/compiled/clip_rn50.xmodel",
  "quantized/rn50/clip_rn50_attnpool.pt",
  "quantized/blip1/compiled/blip1_vision.xmodel",
  "config/kria_clip_blip1_safe.yaml",
]
for p in need:
    ok = Path(p).is_file()
    print(("OK " if ok else "MISS"), p)
awq = Path("exported_models/blip1_bert_awq_int4")
print(("OK " if awq.is_dir() else "MISS"), awq, list(awq.glob("*.pt")) if awq.is_dir() else "")
PY
```

## Status interpretation

| Result | Meaning |
|--------|---------|
| A1–A2 OK, A3 miss | Stage-1 only / FILIP possible; **ITM blocked** |
| A3 OK, A5 fail | DPU BLIP ready; ITM blocked on BERT |
| All OK, smoke fail | Firmware / VART / path — `nlvs-kv260-deploy` |
| All OK, smoke pass | Proceed I1–I5 in `SKILL.md` |
