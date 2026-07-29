---
name: nlvs-architecture
description: >-
  Explains NLVS two-stage retrieval architecture on KV260 Route A: CLIP RN50
  stage-1, BLIP-1 ITM stage-2, text encoders, DPU vs CPU split, and config
  modes. Use when designing features, explaining system behavior, choosing
  quant strategy, or answering architecture questions.
---

# NLVS Architecture (Route A)

## End-to-end flow

```
Query → [CLIP RN50 text] → 1024d vector
              ↓
        Qdrant cosine search (indexed RN50 visual 1024d)
              ↓
        Top-K segments (e.g. 25)
              ↓
        Pick best frame per segment (RN50 visual + text cosine)
              ↓
        [BLIP ITM] ViT DPU patches + BERT AWQ cross-attn → match prob
              ↓
        combined = α·cosine + (1-α)·ITM  →  Top-5
```

Default α = 0.6 (`BLIP1ITMReranker`).

## Hardware split

| Component | Model part | Where |
|-----------|------------|-------|
| Index/search visual | RN50 conv trunk | DPU INT8 |
| Index/search visual tail | AttentionPool2d | CPU FP32 |
| Search text | CLIP transformer | CPU (FP32 or AWQ) |
| Rerank visual | BLIP ViT patches | DPU INT8 |
| Rerank fusion | BERT + cross-attn + itm_head | CPU AWQ INT4 |

## Config modes

| `visual_mode` | Stage-1 | `encode_text` |
|---------------|---------|---------------|
| `rn50_hybrid` | RN50 DPU+CPU | CLIP RN50 (Route A default) |
| `blip1` | BLIP ITC 256d | BLIP BERT AWQ |

Route A uses `rn50_hybrid` + `use_itm_reranker: true`.

## DPU constraints (4 GB RAM)

- `dpu_exclusive: true` — one xmodel loaded at a time
- `lazy_blip1: true` — BLIP DPU on first ITM call
- `macro_pool: false` — dual MACRO caused OOM
- `clip_text_only: true` — don't load full CLIP visual FP32 on ARM

## What NOT to do

- Put CLIP text transformer on DPU (poor fit, conflicts with vision xmodel)
- Use raw `BlipVisionModel_int.xmodel` on board (need `vai_c_xir` compiled)
- Use old `CLIPVisualDPUWrapper` PTQ artifact (use AdaQuant trunk)
- Enable `macro_pool` until RAM profiling proves safe

## Key source files

| File | Role |
|------|------|
| `src/searcher.py` | Stage-1 search + reranker attach |
| `src/reranker.py` | `BLIP1ITMReranker` |
| `src/engines/kria_engine.py` | DPU runners, encode_text, score_itm |
| `src/engines/model_lifecycle.py` | `DpuExclusiveRunner` |
| `config/kria_clip_blip1_safe.yaml` | Production Route A config |

## External quant repos

- RN50: `/home/tienc/clip_rn50_diag/cursor/`
- BLIP: `/home/tienc/clip_rn50_diag/blip1_itm/`

## Video I/O accelerators (VCU / HLS)

VCU (H.264/H.265 hard decode) and Vitis HLS preprocess IPs sit **beside** DPU — they accelerate ingest, not CLIP/BLIP math.

| Accelerator | Helps | Does not help |
|-------------|-------|----------------|
| **VCU** | Index decode, RTSP, stage-2 frame seek I/O | Stage-1 text search, Qdrant |
| **HLS preprocess** | NV12→BGR, resize, INT8 pack on PL | AttnPool, BERT AWQ, templates |

Repo: `gstreamer_vcu` / `gstreamer_vvas` + **sparse** sample mode in `src/gst_pipeline.py`; P2/P3 `src/preprocess_accel.py` (BGR + NV12).
Execute: skill **`nlvs-vcu-hls`** (`probe_vcu_hls.sh`, `run_e2e_p3_bench.sh`, `kria_clip_rn50_p3.yaml`).

**Platform warning:** SmartCam/VVAS overlays may replace `kv260-benchmark-b4096` firmware — P3 peak path keeps B4096 and does **not** load SmartCam.

Full research: [vcu-hls.md](vcu-hls.md)