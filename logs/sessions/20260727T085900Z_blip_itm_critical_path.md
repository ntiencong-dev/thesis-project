# Session — BLIP ITM critical path (2026-07-27)

## I0 gates

| Gate | Status |
|------|--------|
| RN50 xmodel + attnpool | OK |
| BLIP raw `BlipVisionModel_int.xmodel` | OK (536 MB) — **PTQ done** |
| BLIP compiled `blip1_vision.xmodel` | **MISS** — only remaining long step |
| `blip1_vision_proj.pt` | OK |
| AWQ `blip1_bert_awq.pt` (config+itm_head) | OK |
| AWQ `blip1_text_awq.pt` | ITC-only keys — do NOT prefer for ITM |
| `blip1_patch_embed.pt` | Exported this session |

## Actions taken

1. Started Docker `blip1_compile` with `conda activate vitis-ai-pytorch` + `vai_c_xir` (xcompiler running)
2. Fixed `KriaEngine._resolve_awq_checkpoint` → prefer `blip1_bert_awq.pt`
3. Exported `exported_models/blip1_patch_embed.pt` via `scripts/extract_proj_heads.py`
4. Updated skill `nlvs-blip-itm` with fastest-path compile-only recipe

## Monitor

```bash
docker ps --filter name=blip1_compile
docker logs -f blip1_compile
tail -f /home/tienc/clip_rn50_diag/blip1_itm/results/logs/07_compile_wsl_20260727_085851.log
test -f /home/tienc/thesis-project/quantized/blip1/compiled/blip1_vision.xmodel && echo DONE
```

## After compile completes

1. `bash kv260/rsync_to_board.sh`
2. Board: `CONFIG=config/kria_clip_blip1_safe.yaml` smoke + `score_itm` (I1)
3. Proceed I2–I4 per `nlvs-blip-itm`
