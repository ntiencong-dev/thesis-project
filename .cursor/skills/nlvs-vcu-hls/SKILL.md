---
name: nlvs-vcu-hls
description: >-
  Implements NLVS P1 VCU decode, P2 batched HLS preprocess, and P3 Route-A-safe
  peak ingest (sparse VVAS/OMX + buffer map + NV12) on KV260, plus E2E A/B
  benchmarks vs OpenCV baseline. Use for gstreamer_vcu, gstreamer_vvas,
  gst_sample_mode sparse, preprocess_backend hls, probe_vcu_hls, or
  run_e2e_p3_bench.sh.
---

# NLVS VCU (P1) + HLS (P2) + Peak ingest (P3)

## Skills routing

| Task | Skill |
|------|-------|
| Why VCU/HLS vs DPU | `nlvs-architecture` + `vcu-hls.md` |
| **Run P1/P2/P3 + E2E bench** | **This skill** |
| Board rsync | `nlvs-kv260-deploy` |
| BLIP ITM (P0) | `nlvs-blip-itm` |
| **Allegro `/dev` / OMX fail** | **`nlvs-vcu-allegro`** |

## What is integrated

| Piece | Config | Implementation |
|-------|--------|----------------|
| **P1 VCU decode** | `pipeline.video_backend: gstreamer_vcu` | `omxh264dec` via `src/gst_pipeline.py` |
| **P2 HLS preprocess** | `engine.preprocess_backend: hls` | Batched CLIP→INT8 in `src/preprocess_accel.py` |
| **P3 peak ingest** | `config/kria_clip_rn50_p3.yaml` | `gstreamer_vvas` + **`gst_sample_mode: sparse`** + Gst buffer map + NV12-aware preprocess |
| **P3 auto ingest** | `pipeline.ingest_mode: auto` | `src/ingest_p3.py` — VCU hw_ready → p3, else opencv_hls |
| **E2E A/B** | `run_e2e_p3_bench.sh` | `baseline` (OpenCV+CPU) vs `p3` |

Models (xmodel / attnpool / AWQ) **unchanged**. DPU stays on Python VART + `kv260-benchmark-b4096`.

### P3 scope (Route A–safe)

- **In scope:** sparse window sampling (not full-decode), `Gst.Buffer.map`, NV12 appsink when negotiated, VVAS plugins if present else OMX, batched hls/NV12 preprocess.
- **Out of scope:** SmartCam overlay / `vvas_xdpuinfer` / new HLS bitstream (would replace B4096 firmware).

`hls` / `vvas` preprocess = batched CLIP math. SoftCam `.so` is **discovered only**.

## Board workflow

```bash
# From WSL
bash kv260/rsync_to_board.sh

# On KV260
source kv260/board/setup_env.sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4

bash kv260/board/probe_vcu_hls.sh

# Baseline (luồng cũ) vs P3 peak
bash kv260/board/run_e2e_p3_bench.sh /path/to/video.mp4

# Optional include P1+P2 profile
PROFILES="baseline p3 vcu_hls" bash kv260/board/run_e2e_p3_bench.sh /path/to/video.mp4

# Production P3 index (auto: VCU if ready, else opencv_hls)
CONFIG=config/kria_clip_rn50_p3.yaml \
  python3 index_video.py --video /path/to/video.mp4

# Override ingest mode
python3 index_video.py --config config/kria_clip_rn50.yaml --ingest opencv_hls --video VIDEO.mp4
```

## How to read results

JSON: `results/e2e_p3_*.json`

| Field | Meaning |
|-------|---------|
| `micro_preprocess.speedup_cpu_over_hls` | P2-only preprocess gain |
| `profiles[].index.speedup_vs_baseline` | Full index gain vs OpenCV+CPU |
| `profiles[].gst_sample_mode` | Expect `sparse` on p3 |
| `profiles[].search.ms_per_query_mean` | ~same (text + Qdrant) |

Expect: **index** improves when VCU/OMX **hw_ready** + sparse; **search** ≈ unchanged.

If `probe_vcu_runtime.hw_ready=false` (common on B4096): OpenCV fallback — attribute speedup to **hls preprocess only**. Deep diagnose: skill **`nlvs-vcu-allegro`**.

## Firmware warning

Do **not** `xmutil loadapp` SmartCam solely for VVAS if it replaces `kv260-benchmark-b4096`.

Before claiming VCU in thesis tables, run `bash kv260/board/probe_allegro_vcu.sh` — see **`nlvs-vcu-allegro`**.

## Key files

| File | Role |
|------|------|
| `src/ingest_p3.py` | Presets + `ingest_mode: auto` resolution |
| `src/gst_pipeline.py` | sparse/full, NV12/BGRx, buffer map, vvas/omx |
| `src/preprocess_accel.py` | `cpu` / `hls` / `vvas` + NV12 |
| `config/kria_clip_rn50_p3.yaml` | Production P3 |
| `config/kria_clip_rn50_vcu_hls.yaml` | P1+P2 |
| `scripts/benchmark_e2e_p3.py` | baseline vs p3 wrapper |
| `kv260/board/run_e2e_p3_bench.sh` | Board launcher |
| `kv260/board/probe_allegro_vcu.sh` | Allegro device/CMA/gst-launch (see `nlvs-vcu-allegro`) |
