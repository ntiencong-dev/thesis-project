# AGENT_CONTEXT.md — Thesis Project (Route A / Solution B′)

> **Single source of truth for Cursor Agent.** Đọc file này TRƯỚC mỗi session.
> **Agent skills:** `.cursor/skills/README.md` — bootstrap, route-a, profiling, quantize, deploy, AWQ, benchmark-report.  
> **Cursor rule:** `.cursor/rules/nlvs-bootstrap.mdc` (`alwaysApply`) — bắt buộc đọc file này trước khi implement.
> **Last updated:** 2026-07-27 (session: P3 peak ingest + Allegro VCU probe — HW VCU unavailable on B4096)
> **Repo path (WSL):** `/home/tienc/thesis-project`
> **Original (archived):** `/home/tienc/Prototype` — không xóa; chỉ fork.
> **Quant pipeline (external):** `/home/tienc/clip_rn50_diag` — RN50 trunk AdaQuant canonical.

---

## 1. Mission

Xây dựng **NLVS end-to-end trên KV260 (4 GB RAM)**:

| Stage | Model | Hardware |
|-------|-------|----------|
| **Stage-1 retrieval** | CLIP RN50 hybrid (DPU INT8 trunk + CPU attnpool) → **1024d** | DPU + CPU |
| **Stage-2 rerank** | BLIP-1 ITM (ViT DPU + BERT AWQ INT4) | DPU + CPU |

**Quality gate:** RN50 trunk cosine ≥ **0.90** vs float → **đạt 0.9003** (AdaQuant).

**RAM constraint:** Solution B (`macro_pool: true`) **OOM trên 4 GB**. Route A = **Solution B′** (lifecycle, lazy BLIP, một DPU runner tại một thời điểm).

---

## 2. Xác minh thông tin môi trường (2026-07-18)

| Thông tin | Đúng? | Chi tiết |
|-----------|-------|----------|
| RN50 trunk ở `/home/tienc/clip_rn50_diag` | **ĐÚNG** | `cursor/compiled_trunk/clip_trunk.xmodel` (24 MB); `metrics.json` → adaquant **0.900297** |
| Docker Vitis AI GPU 3.0 trong WSL | **CẦN KIỂM TRA LẠI** | Shell Cursor không thấy `docker` (cần Docker Desktop WSL integration). User chạy: `docker images \| grep vitis` |
| Image đề xuất | — | `eelements/vitis-ai-pytorch-gpu:3.0.0.001` (hoặc tương đương vitis-ai-gpu 3.0 user đã cài) |
| Board KV260 | — | `petalinux@192.168.1.42`, DPU `DPUCZDX8G_ISA1_B4096` |

Chi tiết log: `logs/sessions/20260718T074900Z_verification.md`

---

## 3. Trạng thái repo sau prune

### Đã xóa (tiết kiệm ~1.3 GB)

| Đã xóa | Lý do |
|--------|-------|
| `qdrant_storage/` (~593 MB) | Runtime DB — tạo lại khi index |
| `segments/` (~23 MB) | Runtime video segments |
| `CLIPVisualDPUWrapper_int.xmodel` (~700 MB) | **Artifact cũ** — thay bằng AdaQuant `clip_rn50.xmodel` |
| `CLIPVisualDPUWrapper.py`, `CLIPVisualWrapper.py` | Wrapper cũ, không dùng |

### Giữ lại (cần cho deploy board)

| Path | Size ~ | Mục đích |
|------|--------|----------|
| `quantized/rn50/compiled/clip_rn50.xmodel` | 24 MB | DPU trunk AdaQuant (copy từ clip_rn50_diag) |
| `quantized/rn50/clip_rn50_attnpool.pt` | 57 MB | CPU AttentionPool2d — **CẦN COPY** (xem §5) |
| `quantized/rn50/param.pth` | 90 MB | Host quant only — **không rsync lên board** |
| `quantized/blip1/BlipVisionModel_int.xmodel` | 512 MB | BLIP vision DPU |
| `exported_models/blip1_bert_awq_int4/` | ~206 MB | BLIP text AWQ — **thiếu blip1_text_awq.pt** |
| `model_cache/RN50.pt` | 244 MB | CLIP text FP32 (đến khi có RN50 text AWQ) |
| `src/`, `api/`, `config/`, `scripts/`, `kv260/board/` | <1 MB | Source + board kit |

### Chưa hoàn tất (chạy `scripts/finish_prune.sh` trong WSL)

- [ ] Copy `clip_rn50_attnpool.pt` từ Prototype
- [ ] Copy `blip1_text_awq.pt` từ Prototype
- [ ] Xóa `kv260/.pydeps/` (vendored open_clip, không cần runtime)
- [ ] Xóa file rác root (`test_nlvs.py`, `Dockerfile`, …)
- [ ] Tạo symlink `host-quantize` → `clip_rn50_diag`

---

## 4. Directory map (sau prune)

```
thesis-project/
├── AGENT_CONTEXT.md          ← FILE NÀY
├── README.md
├── logs/                     ← MỌI hoạt động ghi log ở đây
│   ├── README.md
│   ├── sessions/
│   └── prune_20260718T074844Z/
├── config/
│   ├── kria_clip_rn50.yaml       # Stage-1 index only
│   ├── kria_clip_blip1_safe.yaml # Route A target (macro=false, lazy BLIP)
│   ├── kria_clip_blip1.yaml      # OLD Solution B — tham khảo
│   └── kria_blip1.yaml           # Baseline Hướng 2
├── src/
│   ├── engines/kria_engine.py    # TODO: model_lifecycle, lazy_blip1
│   ├── engines/blip1_engine.py
│   ├── searcher.py, reranker.py
│   └── ...
├── api/main.py
├── scripts/
│   ├── finish_prune.sh           # Hoàn tất dọn repo
│   ├── prune_and_verify.sh
│   ├── benchmark_kria.py
│   └── quantize_clip_rn50.py
├── quantized/
│   ├── rn50/compiled/clip_rn50.xmodel
│   └── blip1/BlipVisionModel_int.xmodel
├── exported_models/blip1_bert_awq_int4/
├── model_cache/RN50.pt
├── host-quantize/            → symlink clip_rn50_diag (external)
├── kv260/                    # board scripts + rsync kit
└── docs/archive/             # tài liệu nghiên cứu (không cần board)
```

---

## 5. Artifact sources (critical)

### RN50 DPU — CHỈ dùng AdaQuant từ `clip_rn50_diag`

```
/home/tienc/clip_rn50_diag/cursor/compiled_trunk/clip_trunk.xmodel
/home/tienc/clip_rn50_diag/cursor/results/quantize_trunk/param.pth
/home/tienc/clip_rn50_diag/cursor/results/metrics.json
```

**KHÔNG dùng** `Prototype/quantized/rn50/CLIPVisualDPUWrapper_int.xmodel` (PTQ cũ).

Trong repo: `quantized/rn50/compiled/clip_rn50.xmodel` — verify md5 với diag trước deploy.

### RN50 attnpool (CPU)

```
quantized/rn50/clip_rn50_attnpool.pt   # export từ open_clip RN50 visual.attnpool
```

Nếu thiếu: `cp /home/tienc/Prototype/quantized/rn50/clip_rn50_attnpool.pt quantized/rn50/`

### BLIP-1

- Vision DPU: `quantized/blip1/BlipVisionModel_int.xmodel`
- AWQ BERT: `exported_models/blip1_bert_awq_int4/blip1_text_awq.pt` (+ tokenizer files)

### Quantization trên host (khi cần)

```bash
# Docker Vitis AI GPU 3.0 — chạy từ WSL terminal user
docker run --gpus all -it \
  -v /home/tienc/clip_rn50_diag:/workspace \
  -v /home/tienc/thesis-project:/project \
  eelements/vitis-ai-pytorch-gpu:3.0.0.001 bash
```

Pipeline scripts: `clip_rn50_diag/cursor/scripts/` hoặc `thesis-project/scripts/quantize_clip_rn50.py`

---

## 6. Measured performance (KV260, July 2026)

| Metric | Value |
|--------|-------|
| DPU trunk only | 14.2 ms/frame |
| CPU attnpool | ~3 ms/frame |
| Hybrid E2E | 17.2 ms/frame (**58.1 FPS**) |
| Process RSS (RN50-only) | 288 MB peak |
| System RAM peak (RN50-only) | ~1385 MB / 3929 MB |
| AdaQuant cosine | **0.9003** |

Solution B dual-model + MACRO: **OOM** (user confirmed).

---

## 7. Route A — implementation checklist

### Config (done)
- [x] `kria_clip_blip1_safe.yaml`
- [x] `kria_clip_rn50.yaml` updated → `clip_rn50.xmodel`

### Code (Route A — 2026-07-18)
- [x] `src/engines/model_lifecycle.py` — `DpuExclusiveRunner`
- [x] `kria_engine.py` — `lazy_blip1`, `dpu_exclusive`, `clip_text_only`
- [x] `src/config_loader.py` — normalise safe YAML
- [x] Fix `index_video.py` — `NLVideoSearcher.from_config()`
- [x] `scripts/board/memory_profile.py`
- [x] `scripts/benchmark_kria.py` — memory per phase + JSON logs
- [x] `scripts/awq_quantize_clip_rn50_text.py`
- [ ] Split index vs search process

### Validation
- [ ] `benchmark_kria.py --config config/kria_clip_blip1_safe.yaml`
- [ ] Peak RAM < 3200 MB during search

---

## 8. Board transfer (rsync)

**Chỉ sync những gì cần** (~800 MB–1 GB sau khi hoàn tất):

```bash
# Từ WSL — điều chỉnh BOARD_USER/HOST
BOARD=petalinux@192.168.1.42
rsync -avz --progress \
  --exclude='logs/' \
  --exclude='docs/' \
  --exclude='tests/' \
  --exclude='.git/' \
  --exclude='quantized/rn50/param.pth' \
  --exclude='host-quantize/' \
  --exclude='kv260/host/' \
  --exclude='kv260/scripts/' \
  /home/tienc/thesis-project/ $BOARD:~/thesis-project/
```

Hoặc dùng `kv260/rsync_to_board.sh` (cập nhật path nếu cần).

---

## 9. Commands cheat sheet

```bash
cd /home/tienc/thesis-project

# Hoàn tất dọn repo (chạy trong WSL terminal)
bash scripts/finish_prune.sh

# Kiểm tra size
du -sh . quantized/* exported_models/* model_cache/*

# Metrics AdaQuant
cat host-quantize/cursor/results/metrics.json

# Benchmark (board)
python scripts/benchmark_kria.py --config config/kria_clip_blip1_safe.yaml
```

---

## 10. Session log

| Date | Agent action | Result |
|------|--------------|--------|
| 2026-07-18 | Fork Prototype → thesis-project, prune Route A | ~2.4 GB → đang giảm |
| 2026-07-18 | Prune batch 1: xóa qdrant/segments/old RN50, sync AdaQuant xmodel | Log: `logs/prune_20260718T074844Z/` |
| 2026-07-18 | Benchmark + memory_profile + RN50 text AWQ script | `logs/sessions/20260718T082000Z_benchmark_memory.md` |
| 2026-07-21 | Agent skills suite `.cursor/skills/` | `nlvs-session-bootstrap`, vitis-quantize, kv260-deploy, awq-arm, agent-context |
| 2026-07-27 | P3 peak ingest + Allegro VCU board probe | VCU HW missing on B4096; P3≈hls 1.16×; skill `nlvs-vcu-allegro` |

---

## 11. Out of scope (không thêm lại)

- FILIP / `reranker_filip.py`
- PC engines, xclip, siglip, languagebind, internvideo2
- `macro_pool: true` cho đến khi profiling RAM OK
- QAT distillation (cosine 0.28 — tệ hơn PTQ)
- `Prototype/kv260/datasets` (6.4 GB calib)

---

## 12. Next agent task

**VCU / P3 (2026-07-27):** Code P1–P3 + E2E bench ✅. On `kv260-benchmark-b4096`, Allegro `/dev/allegroDecodeIP` **missing** → OMX fail → OpenCV fallback. Measured index speedup **~1.16×** = batched `hls` preprocess only — **do not claim VCU HW**. Skill: `nlvs-vcu-allegro`.

**Pipeline BLIP:** still need compiled `blip1_vision.xmodel` for Route A ITM.

1. Keep production index on RN50 + `preprocess_backend: hls` (P2 gain real); optional `kria_clip_rn50_p3.yaml` (same decode until Allegro exists)
2. BLIP: finish `vai_c_xir` → `quantized/blip1/compiled/blip1_vision.xmodel` → board smoke ITM
3. (Optional thesis branch) co-designed overlay with DPU B4096 **and** VCU — only if thesis requires HW decode numbers
4. Sau mỗi milestone: skill `nlvs-agent-context`
