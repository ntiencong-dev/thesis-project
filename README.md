# thesis-project — NLVS KV260 Route A

Slim fork of NLVS **Prototype** for thesis: **CLIP RN50 (stage-1) + BLIP-1 ITM (stage-2)** on AMD Kria KV260 with **4 GB RAM**.

## Start here

1. Read **`AGENT_CONTEXT.md`** (mandatory for Cursor Agent).
2. Original repo: `/home/tienc/Prototype` (unchanged).
3. AdaQuant RN50 pipeline: `/home/tienc/clip_rn50_diag` (symlink: `host-quantize`).

## Quick start (WSL)

```bash
cd /home/tienc/thesis-project
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt  # if present; else install from Prototype venv export

export CONFIG=config/kria_clip_blip1_safe.yaml
python scripts/benchmark_kria.py --config "$CONFIG"
```

## Configs

| File | Purpose |
|------|---------|
| `kria_clip_rn50.yaml` | Index only |
| `kria_clip_blip1_safe.yaml` | **Route A** search + ITM |
| `kria_blip1.yaml` | Baseline Hướng 2 |

## Status

- [x] Repo forked and pruned (~2 GB)
- [x] Route A config created
- [ ] `KriaEngine` RAM lifecycle (lazy BLIP, exclusive DPU)
- [ ] RN50 text AWQ
- [ ] E2E benchmark on KV260 with RAM < 3.2 GB
