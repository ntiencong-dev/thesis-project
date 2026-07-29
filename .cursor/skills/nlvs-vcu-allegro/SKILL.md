---
name: nlvs-vcu-allegro
description: >-
  Diagnoses KV260 Allegro VCU / OMX hardware decode for NLVS: /dev/allegroDecodeIP,
  al5d modules, CMA, gst-launch omxh264dec, and Route A firmware tradeoffs vs
  kv260-benchmark-b4096. Use when OMX dma allocator fails, P3 falls back to OpenCV,
  probe shows omxh264dec OK but decode fails, or user asks about Allegro/VCU on board.
---

# NLVS Allegro VCU runtime diagnosis (KV260)

Companion to **`nlvs-vcu-hls`** (P1/P2/P3 code + E2E bench). This skill answers:
**“Is VCU hardware actually usable on the loaded firmware?”**

## Board evidence (2026-07-27, starterkit 2022.2)

On `kv260-benchmark-b4096` (Route A DPU):

| Check | Result |
|-------|--------|
| `gst-inspect omxh264dec` | OK (userspace plugin only) |
| `/dev/allegro*` | **MISSING** |
| `lsmod` allegro/al5/vcu | **not loaded** |
| Modules on disk | `allegro.ko`, `al5d.ko`, `al5e.ko`, `xlnx_vcu.ko` present |
| Platform `*vcu*` devices | **none** |
| CMA | `cma=1536M` — **OK**, not the blocker |
| `gst-launch … omxh264dec` | Fail: `Couldnt allocate dma allocator (/dev/allegroDecodeIP)` |
| P3 E2E | OpenCV fallback; ~1.16× index ≈ **hls preprocess only** |

**Do not claim VCU speedup** on this firmware until `probe_vcu_runtime().hw_ready` is true.

## Causal chain

```
benchmark-b4096 overlay (DPU, no VCU IP in DT)
  → allegro/al5d not bound
    → no /dev/allegroDecodeIP
      → OMX_GetHandle fails
        → GStreamer P3 → OpenCV fallback
```

`omxh264dec` in gst-inspect ≠ hardware ready.

## Workflow (agent)

1. SSH/board: `bash kv260/board/probe_allegro_vcu.sh`
2. Or Python: `from src.gst_pipeline import probe_vcu_runtime; print(probe_vcu_runtime())`
3. Interpret:

| `hw_ready` | Meaning | Thesis / P3 claim |
|------------|---------|-------------------|
| `true` | Allegro node + optional gst smoke OK | Can attribute index gain to VCU |
| `false` | Missing device / OMX fail | Only claim P2 `hls` preprocess; keep B4096 |

4. After E2E bench: read JSON `probe_vcu_runtime` + `interpretation` — never ignore OpenCV fallback warnings.

## Enabling real VCU (trade-off — do not do casually)

### Path A — dnf package (Ubuntu / full SOM image)

```bash
sudo dnf update
sudo xmutil getpkgs          # must list packagegroup-kv260-smartcam
sudo dnf install -y packagegroup-kv260-smartcam.noarch
sudo xmutil unloadapp
sudo xmutil loadapp kv260-smartcam
```

### Path B — manual firmware (PetaLinux starterkit 2022.2, **verified 2026-07-27**)

When `getpkgs` is empty and `loadapp kv260-smartcam` fails with `-1`:

```bash
# on board (sudo, network for git clone)
sudo bash kv260/board/install_smartcam_firmware.sh
sudo xmutil unloadapp
sudo xmutil loadapp kv260-smartcam
bash kv260/board/probe_allegro_vcu.sh data/indoor_03.mp4
# expect: /dev/allegroDecodeIP, hw_ready=true, gst-launch omxh264dec OK
```

Restore Route A DPU after VCU/P3 experiment:

```bash
sudo bash kv260/board/restore_b4096_firmware.sh
```

### SmartCam P3 — compile with **board fingerprint** (not `target` B3136)

`xdputil query` on SmartCam reports `0x101000016010406`. Vitis `target` `DPUCZDX8G_ISA1_B3136` maps to **`0x101000056010406`** — different. Use fingerprint-only arch:

```bash
# board (smartcam loaded)
xdputil query | jq -r '.kernels[0].fingerprint'   # 0x101000016010406

# host — fetch FP + compile + sync
bash kv260/host/compile_rn50_smartcam.sh
bash kv260/rsync_to_board.sh

# board E2E P3
sudo xmutil loadapp kv260-smartcam
bash kv260/board/check_dpu_fingerprint.sh config/kria_clip_rn50_p3_smartcam.yaml
bash kv260/board/run_e2e_p3_bench.sh data/indoor_03.mp4 config/kria_clip_rn50_p3_smartcam.yaml
sudo bash kv260/board/restore_b4096_firmware.sh
```

Compiler log must show: `Target architecture: DPUCZDX8G_ISA1_B3136_0101000016010406`. No re-PTQ — same AdaQuant INT xmodel, different `vai_c_xir` arch.

| xmodel | When |
|--------|------|
| `clip_rn50.xmodel` | `kv260-benchmark-b4096` |
| `clip_rn50_smartcam.xmodel` | `kv260-smartcam` (board FP compile) |

## Scripts / API

| Path | Role |
|------|------|
| `kv260/board/probe_allegro_vcu.sh` | Deep Allegro/CMA/gst-launch probe |
| `kv260/board/install_smartcam_firmware.sh` | Manual smartcam install (PetaLinux, no dnf package) |
| `kv260/board/restore_b4096_firmware.sh` | Restore Route A DPU after VCU test |
| `src.gst_pipeline.probe_vcu_runtime()` | Machine-readable health for benches |
| `kv260/board/probe_vcu_hls.sh` | Includes runtime section |
| `run_e2e_p3_bench.sh` | Writes `probe_vcu_runtime` into JSON |

## Related

- Implement/bench P1–P3 → `nlvs-vcu-hls`
- Architecture narrative → `nlvs-architecture` / `vcu-hls.md`
- Deploy / firmware paths → `nlvs-kv260-deploy`
