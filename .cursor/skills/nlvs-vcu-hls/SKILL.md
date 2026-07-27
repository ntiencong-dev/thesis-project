---
name: nlvs-vcu-hls
description: >-
  Implements NLVS P1 VCU hardware decode (GStreamer OMX) and P2 HLS-oriented
  batched preprocess on KV260, plus E2E ingest/search A/B benchmarks. Use when
  enabling gstreamer_vcu, preprocess_backend hls, probing omxh264dec, or running
  run_e2e_vcu_hls_bench.sh to compare vs OpenCV baseline.
---

# NLVS VCU (P1) + HLS preprocess (P2) — E2E

## Skills routing

| Task | Skill |
|------|-------|
| Why VCU/HLS vs DPU | `nlvs-architecture` + `vcu-hls.md` |
| **Run P1+P2 + E2E bench** | **This skill** |
| Board rsync | `nlvs-kv260-deploy` |
| BLIP ITM (P0) | `nlvs-blip-itm` |

## What is integrated

| Piece | Config | Implementation |
|-------|--------|----------------|
| **P1 VCU decode** | `pipeline.video_backend: gstreamer_vcu` | `omxh264dec` via `src/gst_pipeline.py` (OpenCV fallback) |
| **P2 HLS preprocess** | `engine.preprocess_backend: hls` | Batched CLIP→INT8 in `src/preprocess_accel.py` |
| **Production profile** | `config/kria_clip_rn50_vcu_hls.yaml` | VCU + hls + separate Qdrant collection |
| **E2E A/B** | `run_e2e_vcu_hls_bench.sh` | baseline vs vcu_hls index+search JSON |

Models (xmodel / attnpool / AWQ) **unchanged**.

`hls` here = **integrated batched preprocess** (same math as CPU, OpenBLAS-friendly). If SmartCam `libvvas_xpp.so` exists it is detected; true PL kernel still needs matching overlay (P3).

## Board workflow (your test)

```bash
# From WSL
bash kv260/rsync_to_board.sh

# On KV260
source kv260/board/setup_env.sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4

# 1) Probe
bash kv260/board/probe_vcu_hls.sh

# 2) Full E2E A/B (recommended)
bash kv260/board/run_e2e_vcu_hls_bench.sh /path/to/video.mp4

# Optional 4-way:
PROFILES="baseline vcu_hls vcu_cpu opencv_hls" \
  bash kv260/board/run_e2e_vcu_hls_bench.sh /path/to/video.mp4

# 3) Production index with integrated path
CONFIG=config/kria_clip_rn50_vcu_hls.yaml \
  python3 index_video.py --video /path/to/video.mp4
```

## How to read results

JSON: `results/e2e_vcu_hls_*.json`

| Field | Meaning |
|-------|---------|
| `micro_preprocess.speedup_cpu_over_hls` | P2-only preprocess gain |
| `profiles[].index.speedup_vs_baseline` | Full index gain (decode+DPU+pool) |
| `profiles[].search.ms_per_query_mean` | Should be ~same (search is text+Qdrant) |

Expect: **index** improves if VCU available; **search** ≈ unchanged; preprocess microbench shows hls ≤ cpu ms/frame.

## Firmware warning

Do **not** load SmartCam overlay solely for VVAS if it replaces `kv260-benchmark-b4096` needed for DPU/ITM.

## Key files

| File | Role |
|------|------|
| `src/preprocess_accel.py` | `hls` / `cpu` / `vvas` |
| `src/gst_pipeline.py` | `gstreamer_vcu` |
| `config/kria_clip_rn50_vcu_hls.yaml` | Production P1+P2 |
| `scripts/benchmark_e2e_vcu_hls.py` | E2E A/B |
| `kv260/board/run_e2e_vcu_hls_bench.sh` | Board launcher |
