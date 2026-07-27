---
name: nlvs-blip-itm
description: >-
  Research BLIP-1 ITM stage-2 on KV260 Route A: artifact gates, DPU exclusive
  swap RN50↔BLIP, AWQ BERT, score_itm latency/RAM/quality ablations, and board
  E2E search with stage2_reranker=itm. Use when studying ITM on board, fixing
  ITM deploy, measuring ITM ms/candidate, or finishing Route A stage-2 ITM
  (not FILIP A/B — use nlvs-filip-benchmark for that).
---

# NLVS BLIP-1 ITM Research (KV260)

## When to use

- Nghiên cứu / debug **BLIP-1 ITM** trên board (không phải so sánh FILIP)
- Fix blocker: `blip1_vision.xmodel`, AWQ BERT `KeyError: config`, DPU swap OOM
- Đo latency ITM (`ms/candidate`), RAM peak, P@5 với `stage2_reranker: itm`
- Ablation knobs: `retrieval_top_k`, `rerank_frames`, `stage2_alpha`
- User hỏi: *"ITM trên KV260 còn gì"*, *"score_itm chậm"*, *"Route A ITM research"*

**Không dùng skill này khi:**
- So sánh FILIP vs ITM → `nlvs-filip-benchmark`
- Chỉ compile/quantize BLIP vision → `nlvs-vitis-quantize`
- Chỉ AWQ BERT export → `nlvs-awq-arm`
- Checklist “done Route A” tổng → `nlvs-route-a` (skill này = **research depth** cho ITM)

## Research questions

1. Với cùng stage-1 RN50 + Qdrant, **ITM** cải thiện P@5 / MRR bao nhiêu so với stage-1 only?
2. Latency thực trên KV260: `T_itm ≈ K × (T_dpu_swap? + T_blip_vit + T_bert)` — swap DPU chiếm bao nhiêu?
3. RAM 4 GB: `dpu_exclusive` + `lazy_blip1` có giữ peak **< 3200 MB** khi ITM warm không?
4. Tradeoff: `retrieval_top_k` ∈ {10, 25} × `rerank_frames` ∈ {1, 3} — quality vs ms/query?

Hypothesis (document, don't assume):
- ITM thắng stage-1 khi query cần **ngữ nghĩa cảnh / hành động**
- Bottleneck chính trên board thường là **DPU model swap** + **BERT AWQ load cold**, không phải matmul ITM head

## Bootstrap (bắt buộc)

1. Đọc `AGENT_CONTEXT.md` (BLIP / Route A blockers)
2. Verify artifacts — [artifact-gates.md](artifact-gates.md)
3. Config nghiên cứu: **`config/kria_clip_blip1_safe.yaml`** (`stage2_reranker: itm`)

```bash
source kv260/board/setup_env.sh
export CONFIG=config/kria_clip_blip1_safe.yaml   # không dùng default kria_blip1.yaml
```

## Fastest path to board ITM (critical)

**Không re-run PTQ/AdaQuant** nếu đã có `BlipVisionModel_int.xmodel`. Blocker duy nhất thường là **`vai_c_xir` compile**.

| Gate | Status pattern | Action |
|------|----------------|--------|
| Raw INT8 xmodel | `quantized/blip1/BlipVisionModel_int.xmodel` | Already done → skip quant |
| Compiled DPU | `quantized/blip1/compiled/blip1_vision.xmodel` | **Only this is long** (~1–4h CPU) |
| AWQ ITM | `exported_models/blip1_bert_awq_int4/blip1_bert_awq.pt` | Prefer this file (has `config`+`itm_head`); not `blip1_text_awq.pt` |
| Patch embed CPU | `exported_models/blip1_patch_embed.pt` | `python scripts/extract_proj_heads.py` (~1 min) |

Compile-only Docker (WSL):

```bash
docker run -d --name blip1_compile \
  -v /home/tienc/clip_rn50_diag:/workspace/clip_rn50_diag \
  -v /home/tienc/thesis-project:/project \
  -w /workspace/clip_rn50_diag/blip1_itm \
  xilinx/vitis-ai-pytorch-gpu:3.0.0.001 \
  bash -lc 'source /opt/vitis_ai/conda/etc/profile.d/conda.sh && conda activate vitis-ai-pytorch && \
    vai_c_xir --xmodel results/quantize_vision/BlipVisionModel_int.xmodel \
      --arch /opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json \
      --output_dir compiled_vision --net_name blip1_vision && \
    cp compiled_vision/blip1_vision.xmodel /project/quantized/blip1/compiled/blip1_vision.xmodel && \
    echo ok > results/checkpoints/compile.done'

# Monitor:
docker logs -f blip1_compile
# Done when: test -f thesis-project/quantized/blip1/compiled/blip1_vision.xmodel
```

Then: `bash kv260/rsync_to_board.sh` → `smoke_test_dpu.py` → I1 `score_itm`.

**Parallel while compile runs:** fix AWQ resolve order, export patch_embed, rsync RN50+AWQ+code, prepare index collection.
## Architecture (ITM-only)

```
Query text
  → RN50 text (stage-1) → Qdrant top-K
  → BLIP1ITMReranker
       → per candidate: sample frames → KriaEngine.score_itm()
            → DPU BLIP ViT (swap RN50→BLIP nếu dpu_exclusive)
            → AWQ BERT cross-attn on ARM
            → ITM logit / prob
  → fusion: α·cosine + (1-α)·itm → top_k
```

| Component | Path | Device |
|-----------|------|--------|
| Stage-1 visual | `clip_rn50.xmodel` + numpy attnpool | DPU + CPU |
| Stage-1 text | CLIP RN50 FP32/AWQ | ARM |
| Stage-2 visual | `blip1_vision.xmodel` | DPU (exclusive swap) |
| Stage-2 text | `awq_bert_path` BERT INT4 | ARM |
| Orchestration | `src/reranker.py` → `BLIP1ITMReranker` | — |

Details: [research-protocol.md](research-protocol.md)

## Workflow

```
Task Progress:
- [ ] I0  Artifact gates (xmodel + AWQ + proj)
- [ ] I1  Smoke DPU BLIP + score_itm single call
- [ ] I2  Microbench: cold vs warm ITM, swap cost
- [ ] I3  Index once (RN50 stage-1 collection)
- [ ] I4  E2E search: stage1-only vs ITM
- [ ] I5  Ablation K / rerank_frames / alpha
- [ ] I6  Record JSON → AGENT_CONTEXT + session log
```

### I0 — Gates

```bash
test -f quantized/blip1/compiled/blip1_vision.xmodel || echo MISSING_XMODEL
test -f quantized/blip1/blip1_vision_proj.pt || echo MISSING_PROJ
ls exported_models/blip1_bert_awq_int4/   # need bert checkpoint + config
python3 kv260/board/smoke_test_dpu.py     # full (not --rn50-only)
```

Nếu thiếu xmodel → `nlvs-vitis-quantize`. Nếu AWQ lỗi format → `nlvs-awq-arm`.

### I1 — Smoke `score_itm`

```bash
cd ~/thesis-project && source kv260/board/setup_env.sh
export CONFIG=config/kria_clip_blip1_safe.yaml
python3 - <<'PY'
import time, numpy as np, yaml
from src.config_loader import normalize_config
from src.engines.factory import create_engine
cfg = normalize_config(yaml.safe_load(open("config/kria_clip_blip1_safe.yaml")))
eng = create_engine(cfg)
frames = [np.random.randint(0,255,(384,384,3),dtype=np.uint8)]
t0=time.perf_counter(); s=eng.score_itm(frames, "a person walking"); print("cold", (time.perf_counter()-t0)*1e3, "ms", float(s))
t0=time.perf_counter(); s=eng.score_itm(frames, "a person walking"); print("warm", (time.perf_counter()-t0)*1e3, "ms", float(s))
PY
```

**Pass:** warm < ~100 ms/cand (target thesis ~46 ms/cand); no OOM; score finite.

### I2 — Microbench (swap + phases)

Prefer `scripts/benchmark_kria.py --config config/kria_clip_blip1_safe.yaml`  
or `bash kv260/board/run_benchmark.sh route_a`.

Report separately:
| Metric | Meaning |
|--------|---------|
| `itm_warmup_ms` | cold BERT + first BLIP DPU load |
| `itm_ms_per_cand` | warm `score_itm` |
| `peak_rss_mb` | process RSS during ITM |
| DPU swap | time RN50→BLIP on first ITM after RN50 encode |

Profiling tips: `nlvs-profiling`.

### I3 — Index (stage-1)

ITM **không** rebuild visual index — dùng cùng collection RN50:

```bash
CONFIG=config/kria_clip_blip1_safe.yaml python3 index_video.py --video /path/to/video.mp4
# collection: nlvs_segments_kria_rn50 (1024d)
```

### I4 — E2E search A/B (stage1 vs ITM)

Same queries, same index; only `use_reranker` / `stage2_reranker` differs.

```bash
# A: stage-1 only
python3 scripts/benchmark_stage2_rerank.py \
  --config config/kria_clip_blip1_safe.yaml \
  --queries benchmarks/queries/eval_queries.json \
  --reranker none -o results/itm_ablation_none.json

# B: ITM
python3 scripts/benchmark_stage2_rerank.py \
  --config config/kria_clip_blip1_safe.yaml \
  --queries benchmarks/queries/eval_queries.json \
  --reranker itm -o results/itm_ablation_itm.json
```

Streamlit: `bash kv260/board/run_streamlit.sh route_a_itm` (warm searcher).

### I5 — Knob ablation (board)

| Knob | Values | Expectation |
|------|--------|-------------|
| `retrieval_top_k` | 10, 25 | latency ~linear in K |
| `rerank_frames` | 1, 3 | quality ↑, latency ↑ |
| `stage2_alpha` | 0.5, 0.6, 0.7 | lean stage-1 vs ITM |

Fix best on ≥20 labeled queries before thesis table.

### I6 — Record

- JSON → `nlvs-benchmark-report`
- Narrative → `nlvs-agent-context` + `logs/sessions/`
- Update Route A gates in `AGENT_CONTEXT` when I0–I4 pass

## Decision rules (suggested)

| Finding | Action |
|---------|--------|
| Warm ITM > 100 ms/cand @ K=25 → E2E > 3 s | Lower `retrieval_top_k` to 10; profile swap |
| ΔP@5 vs stage-1 < 3% | Document ITM cost; consider FILIP research track separately |
| Peak RSS ≥ 3200 MB | Keep `dpu_exclusive`; never `macro_pool` on 4 GB |
| Cold first query >> warm | Report both; production = warm singleton (`api` / Streamlit cache) |

## Key files

| File | Role |
|------|------|
| `config/kria_clip_blip1_safe.yaml` | Route A ITM production config |
| `src/reranker.py` | `BLIP1ITMReranker` |
| `src/engines/kria_engine.py` | `score_itm()`, `encode_frames_blip1()`, DPU exclusive |
| `src/engines/model_lifecycle.py` | RN50↔BLIP runner swap |
| `quantized/blip1/compiled/blip1_vision.xmodel` | BLIP DPU (blocker nếu thiếu) |
| `exported_models/blip1_bert_awq_int4/` | AWQ BERT for ITM |
| `kv260/board/run_benchmark.sh route_a` | Board latency/RAM preset |

## Related skills

| Need | Skill |
|------|-------|
| FILIP vs ITM A/B | `nlvs-filip-benchmark` |
| Why choose ITM / FILIP slow | `nlvs-stage2-rerank` |
| Compile BLIP xmodel | `nlvs-vitis-quantize` |
| AWQ BERT format / RAM | `nlvs-awq-arm` |
| Route A checklist | `nlvs-route-a` |
| Board rsync / smoke | `nlvs-kv260-deploy` |
| Bottleneck phases | `nlvs-profiling` |
| Full index→search | `nlvs-e2e-workflow` |
