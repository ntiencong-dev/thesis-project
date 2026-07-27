---
name: nlvs-kv260-deploy
description: >-
  Deploys NLVS Route A to Xilinx Kria KV260: rsync artifacts, smoke_test_dpu,
  benchmark_kria RAM/latency gates, and config validation. Use for board deploy,
  KV260, petalinux, rsync, smoke test, benchmark, or OOM on 4GB RAM.
---

# NLVS KV260 Board Deploy

## Prerequisites

Board: `petalinux@192.168.1.42` (adjust if different). DPU: `DPUCZDX8G_ISA1_B4096`.

Config: `config/kria_clip_blip1_safe.yaml`

```yaml
engine:
  visual_mode: rn50_hybrid
  macro_pool: false
  dpu_exclusive: true
  lazy_blip1: true
  clip_text_only: true
  xmodel_path: quantized/rn50/compiled/clip_rn50.xmodel
  attnpool_path: quantized/rn50/clip_rn50_attnpool.pt
  blip1_xmodel_path: quantized/blip1/compiled/blip1_vision.xmodel
  awq_bert_path: exported_models/blip1_bert_awq_int4/
  # clip_text_awq_path: exported_models/clip_rn50_text_awq_int4/  # after AWQ
```

## Rsync (exclude host-only files)

```bash
BOARD=petalinux@192.168.1.42
rsync -avz --progress \
  --exclude='logs/' --exclude='docs/' --exclude='tests/' --exclude='.git/' \
  --exclude='quantized/rn50/param.pth' \
  --exclude='host-quantize/' \
  /home/tienc/thesis-project/ $BOARD:~/thesis-project/
```

Or: `kv260/rsync_to_board.sh` (verify paths).

**Never rsync:** `param.pth`, full `host-quantize/`, vendored `.pydeps/`.

## On-board validation sequence

```bash
cd ~/thesis-project
source kv260/board/setup_env.sh

# 1. DPU load + subgraph check
python3 kv260/board/smoke_test_dpu.py

# 2. Latency + RAM
python scripts/benchmark_kria.py --config config/kria_clip_blip1_safe.yaml

# 3. Optional full route
bash kv260/board/run_benchmark.sh route_a
```

## Success gates

| Gate | Target |
|------|--------|
| smoke_test_dpu | BLIP + RN50 xmodels load; DPU subgraph > 0 |
| Peak system RAM (search) | < 3200 MB / 3929 MB |
| RN50 hybrid E2E | ~17 ms/frame (reference) |
| ITM rerank | ~46 ms/candidate × top-K |

If RAM exceeds gate → split index/search process; do **not** enable `macro_pool: true`.

## Route A runtime behavior

- One DPU xmodel active at a time (`dpu_exclusive`)
- BLIP vision loaded lazily on first `score_itm`
- Stage-1 search uses RN50 text (FP32 or AWQ); stage-2 ITM uses BERT AWQ

## Common board failures

| Symptom | Check |
|---------|-------|
| `no DPU subgraph` | Compiled xmodel path in config |
| `blip1_bert_awq.pt not found` | Copy from `blip1_itm/results/awq_bert/` |
| OOM at startup | `clip_text_only: true`; AWQ text; lazy BLIP |
| VART load fail | xmodel target matches board DPU arch |
| Segfault on `encode_frames` | rsync latest `kria_engine.py` (XIR `_xir_graphs` fix) |
| `open device failed` | `source setup_env.sh` — reads `/etc/vart.conf` |

## After benchmark

Update `AGENT_CONTEXT.md` §6 with real numbers + log path. Use skill `nlvs-agent-context`.

## Related skills

- Route A completion gates → `nlvs-route-a`
- Bottleneck analysis → `nlvs-profiling`
- Parse benchmark JSON → `nlvs-benchmark-report`
