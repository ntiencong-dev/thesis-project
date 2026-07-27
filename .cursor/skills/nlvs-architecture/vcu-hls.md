# VCU & HLS on KV260 — Architecture Research (NLVS)

Companion to `nlvs-architecture`. Maps **Video Codec Unit (VCU)** and **HLS (Vitis High-Level Synthesis)** onto Route A NLVS — where they help, where they conflict with DPU RAM/firmware, and what is already coded vs future work.

## Two meanings of “HLS” (do not confuse)

| Term | Meaning on KV260 | Role for NLVS |
|------|------------------|---------------|
| **Vitis HLS** | C/C++ → PL IP (resize, CSC, custom kernels) | Preprocess NV12→BGR / resize before DPU |
| **HTTP Live Streaming** | Adaptive streaming protocol | Optional ingest/serving — **not** PL; out of Route A scope unless thesis needs live cameras |

This note uses **HLS = Vitis HLS** unless stated otherwise.

---

## Hardware map (Zynq UltraScale+ / K26)

```
┌─────────────────────────────────────────────────────────────┐
│  PS (Cortex-A53)                                            │
│  OpenCV / GStreamer · CLIP text · AttnPool · BERT AWQ       │
│  Qdrant · NLVS Python                                       │
└───────────────┬─────────────────────────────┬───────────────┘
                │ AXI / CMA DMA-BUF           │
┌───────────────▼─────────────┐   ┌───────────▼───────────────┐
│  VCU (hard IP)              │   │  PL overlay (.xclbin)     │
│  H.264 / H.265 encode+dec   │   │  • DPU B4096 (AI)         │
│  CtrlSW → OMX → GStreamer   │   │  • HLS preprocess (opt)   │
│  omxh264dec / vvas_xvcudec  │   │  • VVAS kernels           │
└─────────────────────────────┘   └───────────────────────────┘
```

- **VCU**: fixed-function video codec in the SoC (PG252) — not synthesized by you; enabled by firmware + drivers.
- **DPU**: AI accelerator in PL (bitstream / `xclbin`) — currently `kv260-benchmark-b4096`.
- **HLS kernels**: optional PL accelerators (Vision Library: `cvtColor`, `resize`, `blobFromImage`) loaded via VVAS `vvas_xmultisrc` / `vvas_xfilter`.

**Critical platform constraint:** Many SmartCam / VVAS apps use an **application overlay** that includes VCU + preprocess + DPU. Route A today uses the **benchmark DPU firmware** (`XLNX_VART_FIRMWARE=.../kv260-benchmark-b4096.xclbin`). Loading a different app overlay can **replace** the DPU bitstream — VCU/HLS and DPU must share a **compatible** platform design, or you switch overlays and lose the other accelerator until reload.

---

## VCU — what it solves for NLVS

### Problem today

Route A index/search uses `pipeline.video_backend: opencv` → software decode (FFmpeg/OpenCV) on A53. That burns CPU cycles that could go to AttnPool / CLIP text / AWQ BERT, and adds latency when seeking many segments (FILIP/ITM sample frames).

### Capability

| Feature | Spec (typical) |
|---------|----------------|
| Codecs | H.264 (AVC), H.265 (HEVC) |
| Decode | Multi-stream (e.g. several 1080p30) |
| SW stack | Kernel module → CtrlSW → OMX IL → GStreamer (`omxh264dec` / VVAS `vvas_xvcudec`) |
| Buffer | DMA-BUF / CMA — can zero-copy to PL consumers |

### Fit into NLVS stages

| Stage | VCU useful? | Notes |
|-------|-------------|-------|
| **Index** (`index_video`) | **Yes (high)** | Decode once → frames → RN50 DPU; biggest win vs SW decode |
| **Search stage-1** | No | Text + Qdrant only |
| **FILIP / ITM stage-2** | **Yes (medium)** | Re-open video + seek per candidate; HW decode helps if many seeks / long clips |
| **Live RTSP ingest** | **Yes** | `rtspsrc → depay → VCU dec` (AIBox pattern) |

### Software path already in repo

`src/gst_pipeline.py` documents backend:

```
Kria (VVAS): vvas_xmultisrc → vvas_xdec → vvas_xfilter → appsink
Config: pipeline.video_backend: gstreamer_vvas
```

Default configs still use `opencv`. Enabling VCU = board packages (gst-omx / VVAS) + firmware + switch backend — **not** a model change.

Thesis refs: `docs/archive/DE_CUONG_LVTHS.md` §VVAS, `THESIS_OUTLINE.md` (VVAS/VCU 1080p60 claim).

---

## HLS — what it solves for NLVS

### Problem today

Python preprocess on ARM: BGR resize 224/384, normalize, INT8 quant for DPU — shows up in profiling as non-DPU visual time (~9+ ms/frame preprocess in board notes).

### Capability

Vitis HLS (+ Vitis Vision Library) builds a **preprocess IP** that typically does in one PL pipeline:

1. NV12 → BGR (or RGB)
2. Resize to model input
3. Quantize / scale to INT8 for DPU

SmartCam integrates this via `vvas_xmultisrc` + `libvvas_xpp.so` (HLS hard kernel).

### Fit into Route A

| Op | Current | With HLS preprocess |
|----|---------|---------------------|
| Decode | OpenCV SW | VCU → NV12 |
| Resize 224 / 384 | OpenCV / NumPy | HLS resize |
| Color convert | CPU | HLS cvtColor |
| INT8 packing | NumPy | HLS blob / scale |
| RN50 trunk | DPU | DPU (unchanged) |
| AttnPool | NumPy CPU | Still CPU (not HLS) |

**Does not replace:** AttentionPool, CLIP text, BERT AWQ, Qdrant — those stay on PS.

**Conflict with Route A:** Official SmartCam preprocess+DPU overlays often target **detection** models via Vitis AI library, not custom `vart` Python runners for RN50 hybrid + BLIP exclusive swap. Integrating HLS preprocess with **custom** `KriaEngine` means either:
- keep Python VART path and only accelerate decode/preprocess, or
- rebuild a **custom Vitis overlay** that includes DPU B4096 + HLS PP + (optional) VCU — engineering-heavy.

---

## Recommended architecture layers for thesis

```
Priority P0 (now)     Route A: OpenCV decode + Python VART DPU + exclusive swap
Priority P1 (VCU)     gstreamer_vcu / omxh264dec — skill **`nlvs-vcu-hls`**
Priority P2 (HLS)     preprocess_accel cpu|vvas stub — skill **`nlvs-vcu-hls`**
Priority P3           Full VVAS “decode→PP→DPU” zero-copy — new overlay + thesis scope control
```

### Decision rule

| Finding | Action |
|---------|--------|
| Index bottleneck = decode | Enable VCU (`gstreamer_vvas` or `omxh264dec`) |
| Index bottleneck = AttnPool / DPU | Keep OpenCV; VCU optional |
| Preprocess ms/frame ≫ DPU | Consider HLS PP IP |
| Need ITM + VCU same process | Verify **one** firmware: DPU B4096 + VCU present; CMA size; no overlay thrash |
| 4 GB RAM | VCU + DPU + AWQ BERT + Qdrant — profile CMA + RSS; never `macro_pool` |

---

## Example pipelines (reference)

**VCU decode only (GStreamer OMX):**
```bash
gst-launch-1.0 filesrc location=video.h264 ! h264parse ! omxh264dec ! \
  videoconvert ! video/x-raw,format=BGR ! appsink
```

**VVAS sketch (from đề cương — adapt model path):**
```
filesrc ! qtdemux ! h264parse ! vvas_xvcudec ! video/x-raw,format=NV12 ! \
  vvas_xdpuinfer model-path=... ! appsink
```
Note: `vvas_xdpuinfer` ≠ current `KriaEngine` Python path — bridging requires glue or rearchitecture.

**NLVS config switch (when board stack ready):**
```yaml
pipeline:
  video_backend: gstreamer_vvas   # was: opencv
```

---

## What NOT to claim without board evidence

- “VCU always 5× faster” — measure index FPS OpenCV vs VCU on **same** video
- “Zero-copy into DPU” — only if buffers stay DMA-BUF through VVAS into the **same** runner stack you use
- “HLS speeds up search query” — search stage-1 is text; HLS helps **index** / **rerank frame I/O**, not Qdrant

---

## Related skills / files

| Need | Where |
|------|-------|
| Route A DPU/ITM split | `nlvs-architecture/SKILL.md` |
| Latency of decode vs DPU | `nlvs-profiling` |
| Board firmware / rsync | `nlvs-kv260-deploy` |
| Code hook | `src/gst_pipeline.py` |
| Thesis narrative | `docs/archive/DE_CUONG_LVTHS.md` §VVAS |
| VCU IP | PG252; AMD wiki “Video Codec Unit” |
| SmartCam HLS PP | KV260 SmartCam hw/sw arch docs (kria-apps-docs) |
