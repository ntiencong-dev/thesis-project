# KV260 Deployment Kit — NLVS Thesis

Self-contained scripts to **quantize (host)**, **compile xmodels (host)**, **rsync to KV260**, and **benchmark on board**.

## Layout

```
kv260/
├── README.md                 ← this file
├── rsync_to_board.sh         ← sync artifacts + scripts to KV260
├── arch.json                 ← DPU fingerprint for vai_c_xir
├── host/                     ← run inside Vitis AI 3.0 Docker (x86)
│   ├── run_quantize_pipeline.sh
│   └── compile_xmodels.sh
├── board/                    ← run on KV260 (ARM)
│   ├── setup_env.sh
│   ├── smoke_test_dpu.py
│   ├── run_benchmark.sh
│   └── run_all_benchmarks.sh
├── scripts/                  ← Python tools (host + board)
│   ├── quantize_clip_rn50.py
│   ├── quantize_blip1.py
│   ├── prepare_calib_npy.py
│   ├── build_fp32_references.py
│   └── benchmark_kria.py
└── config/                   ← Kria YAML templates (copy into NLVS repo)
    ├── kria_blip1.yaml
    ├── kria_clip_rn50.yaml
    └── kria_clip_blip1.yaml
```

## Prerequisites

| Where | Requirement |
|-------|-------------|
| **Host** | Docker `xilinx/vitis-ai-pytorch-cpu:ubuntu2004-3.0.0.106`, conda `vitis-ai-pytorch` |
| **Host** | Calibration images in `calib_images/` (500+; 2000+ recommended) |
| **Board** | Petalinux Vitis AI 3.0, Python 3, `vart` / `xir`, OpenCV |
| **Board** | NLVS app repo with `src/` (merge configs from `kv260/config/`) |

Set board address before rsync (defaults in `kv260/board.env`):

```bash
# KV260 Starter Kit — xilinx-kv260-starterkit-20222 @ 192.168.1.42
export KV260_HOST=petalinux@192.168.1.42
export KV260_DIR=/home/petalinux/nlvs
bash kv260/rsync_to_board.sh
```

---

## Step 1 — Host: calibration tensors

Inside Vitis AI Docker, from **NLVS repo root** (mount repo as `/workspace`):

```bash
cd /workspace
pip install open-clip-torch transformers pillow opencv-python-headless -q

# Place images in calib_images/ then:
python kv260/scripts/prepare_calib_npy.py --check --min-images 200
python kv260/scripts/prepare_calib_npy.py --build-all
python kv260/scripts/build_fp32_references.py --all
```

Outputs:
- `exported_models/calibration_frames_clip.npy` (224×224, CLIP RN50)
- `exported_models/calibration_frames_blip1.npy` (384×384, BLIP-1)
- `exported_models/clip_visual_fp32_ref_rn50.npy`
- `exported_models/blip1_visual_fp32_ref.npy` (optional)

---

## Step 2 — Host: quantize + export xmodel

```bash
cd /workspace
bash kv260/host/run_quantize_pipeline.sh
```

Or step-by-step:

```bash
python kv260/scripts/quantize_clip_rn50.py --step ref
python kv260/scripts/quantize_clip_rn50.py --step calib
python kv260/scripts/quantize_clip_rn50.py --step export

python kv260/scripts/quantize_blip1.py --step calib --output-dir quantized/blip1
python kv260/scripts/quantize_blip1.py --step export --output-dir quantized/blip1
```

---

## Step 3 — Host: compile for KV260 DPU

```bash
bash kv260/host/compile_xmodels.sh
```

Produces:
- `quantized/rn50/compiled/clip_rn50.xmodel`
- `quantized/blip1/compiled/blip1_vision.xmodel`

Update `config/kria_*.yaml` `xmodel_path` to **compiled** paths if VART fails on `*_int.xmodel`.

---

## Step 4 — Rsync to KV260

From your dev machine (repo root):

```bash
bash kv260/rsync_to_board.sh
# or override:
# KV260_HOST=petalinux@192.168.1.42 KV260_DIR=/home/petalinux/nlvs bash kv260/rsync_to_board.sh
```

Syncs: `quantized/`, `exported_models/`, `src/`, `api/`, `kv260/board/`, configs, `smartcam_arch.json` → `kv260/arch.json`.

---

## Step 5 — Board: smoke test

```bash
ssh petalinux@192.168.1.42
cd /home/petalinux/nlvs
source kv260/board/setup_env.sh

python3 kv260/board/smoke_test_dpu.py
python3 kv260/board/smoke_test_dpu.py --rn50-only
```

---

## Step 6 — Board: benchmark

```bash
source kv260/board/setup_env.sh

# Baseline BLIP-1
bash kv260/board/run_benchmark.sh baseline

# Full thesis comparison (after RN50 hybrid path in KriaEngine)
bash kv260/board/run_all_benchmarks.sh
```

Results → `results/kria_*.json`

---

## Config merge into NLVS

Copy templates into your NLVS repo:

```bash
cp kv260/config/kria_blip1.yaml      config/
cp kv260/config/kria_clip_rn50.yaml   config/
cp kv260/config/kria_clip_blip1.yaml config/
```

Adjust paths if your board layout differs.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `xmodel not found` | Run host quantize + compile; rsync `quantized/` |
| VART load fails | Use **compiled** xmodel from `compiled/` subdirs |
| Cosine < 0.90 | Re-calibrate with more images; check CLIP preprocess |
| `create_engine` import error | Run benchmark from NLVS repo root with `src/` |
| BLIP-1 HF download fails | Mount HuggingFace cache into Docker |

---

*KV260-only thesis evaluation — see `THESIS_DIRECTION_PROPOSAL.md`.*
