---
name: nlvs-vitis-quantize
description: >-
  Runs and debugs Vitis AI 3.0 PTQ/AdaQuant for CLIP RN50 trunk and BLIP-1 ViT
  vision in Docker (WSL). Covers CALIB_MISMATCH, compile vai_c_xir, DPU subgraph
  checks, and sync to thesis-project. Use for quantization, xmodel export, DPU
  compile, blip1_itm pipeline, or vision_deploy failures.
---

# NLVS Vitis AI Quantization

## Docker baseline

```bash
docker run -d --gpus all --name <job> \
  -v /home/tienc/clip_rn50_diag:/workspace/clip_rn50_diag \
  -v /home/tienc/thesis-project:/project \
  -v /home/tienc/.cache/huggingface:/home/vitis-ai-user/.cache/huggingface \
  eelements/vitis-ai-pytorch-gpu:3.0.0.001 \
  bash -c 'cd /workspace/clip_rn50_diag/blip1_itm && bash run_monitored.sh'
```

Image: `eelements/vitis-ai-pytorch-gpu:3.0.0.001` (PyTorch 1.12 — **no** `weights_only` in `torch.load`).

## Two pipelines

| Pipeline | Path | Output |
|----------|------|--------|
| RN50 trunk | `clip_rn50_diag/cursor/` | `compiled_trunk/clip_trunk.xmodel` |
| BLIP-1 vision | `clip_rn50_diag/blip1_itm/` | `compiled_vision/blip1_vision.xmodel` |

RN50 canonical metrics: adaquant cosine **0.900297** — do not replace with old PTQ wrapper.

## BLIP-1 step order

```
check_dataset → build_calib → vision_float → vision_calib → vision_test
→ adaquant_calib → adaquant_test → vision_deploy → awq_bert → compile
```

Monitor: `results/pipeline_status.json` (heartbeat every 60s).

## Critical flags (BLIP vision)

| Flag | Why |
|------|-----|
| `--no_hw_target` | Calib and test must match — else `CALIB_RESULT_MISMATCH` |
| `--fast_finetune --fast_finetune_subset 128` | AdaQuant ~4h not ~16h |
| Same flags on `vision_test`, `adaquant_*`, `vision_deploy` | Export fails if mismatch |

## vision_deploy failure pattern

If log ends with:
```
[VAIQ_ERROR][QUANTIZER_TORCH_CALIB_RESULT_MISMATCH]
```
→ Re-run deploy with **identical** quant flags as successful `adaquant_calib`. No xmodel = compile skipped.

## Compile (vai_c_xir)

```bash
COMPILE_ARCH=/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json
# fallback: blip1_itm/compile_arch.json → {"target": "DPUCZDX8G_ISA1_B4096"}

vai_c_xir --xmodel results/quantize_vision/BlipVisionModel_int.xmodel \
  --arch "$COMPILE_ARCH" --output_dir compiled_vision --net_name blip1_vision
```

Verify log: `DPU subgraph number` **> 0** for main graph. Many `DPU subgraph number 0` on small ops is normal.

## Post-success sync

```bash
cd /home/tienc/clip_rn50_diag/blip1_itm
bash sync_to_thesis.sh /home/tienc/thesis-project
cp results/awq_bert/blip1_*.pt /home/tienc/thesis-project/exported_models/blip1_bert_awq_int4/
```

Config must point to **compiled** path:
`blip1_xmodel_path: quantized/blip1/compiled/blip1_vision.xmodel`

## Long-running jobs

- AdaQuant: ~5 min/iter × 49 ≈ 4h on GTX 1650 Ti
- Compile ViT: 1–4h CPU-bound
- Use `run_monitored.sh` + `tail -f results/logs/*.log` — process at 99% CPU is normal

## BLIP vision quality

CLS cosine < 0.90 → model may run on DPU but ITM scores unreliable. Document actual cosine in `results/metrics.json`. Options: more calib images, check CLIP norm @ 384×384, accept and validate on board.

## RN50 trunk notes

- Quantize **trunk only**; AttentionPool stays CPU (`clip_rn50_attnpool.pt`)
- Copy AdaQuant xmodel to `thesis-project/quantized/rn50/compiled/clip_rn50.xmodel`
- Calib uses `--no_hw_target` → INT graph is **hw-agnostic** until `vai_c_xir`

### Dual DPU targets (B4096 vs SmartCam)

| Overlay | Board fingerprint | xmodel | Compile arch |
|---------|-------------------|--------|--------------|
| `kv260-benchmark-b4096` | `0x101000056010407` | `clip_rn50.xmodel` | `{"target":"DPUCZDX8G_ISA1_B4096"}` |
| `kv260-smartcam` | `0x101000016010406` | `clip_rn50_smartcam.xmodel` | `{"fingerprint":"0x101000016010406"}` from `xdputil query` |

**Trap:** `{"target":"DPUCZDX8G_ISA1_B3136"}` embeds `0x101000056010406` — wrong for this SmartCam. Use **fingerprint-only** arch (see `kv260/host/compile_rn50_smartcam.sh`). No re-PTQ.

See [pitfalls.md](pitfalls.md) for error catalog.
