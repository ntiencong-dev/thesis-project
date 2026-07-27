---
name: nlvs-e2e-workflow
description: >-
  End-to-end NLVS workflow on KV260 applying all thesis research: RN50 stage-1
  (DPU + numpy attnpool), template mini, stage2_reranker switch (itm|filip|none),
  board deploy, smoke, benchmark, index, and search validation. Use when running
  full E2E pipeline, applying research to production, switching ITM/FILIP, or
  validating index→search on the board.
---

# NLVS E2E Workflow (Research → Production)

Orchestrates **all applied research** into one executable path on KV260.

**Not a replacement** for specialist skills — this skill **sequences** them.

## When to use

- *"Chạy E2E workflow"*, *"áp dụng research vào pipeline"*
- Switch stage-2 **ITM ↔ FILIP** and re-validate
- Index video → search query → verify top-5 + latency + RAM
- Before thesis demo / milestone sign-off

## Research already in production (do not re-invent)

| Research | Applied in | Config / code |
|----------|------------|---------------|
| RN50 AdaQuant DPU trunk | stage-1 visual | `xmodel_path: quantized/rn50/compiled/clip_rn50.xmodel` |
| NumPy AttentionPool (~117 ms/frame) | stage-1 post-DPU | `attnpool_backend: numpy` |
| CLIP text AWQ | stage-1 text RAM | `clip_text_awq_path` |
| Template mini (~3× faster text) | query encode | `template_strategy: mini` |
| **Single stage-2 switch** | reranker | `stage2_reranker: itm \| filip \| none` |
| FILIP RN50 spatial (49×512) | stage-2 option B | `KriaEngine.encode_frames_tokens` |
| BLIP ITM + DPU exclusive | stage-2 option C | `score_itm`, `lazy_blip1`, `dpu_exclusive` |
| Batch clamp DPU batch=1 | encode_frames | `kria_engine._clamp_batch_size_to_runner` |

Details: `nlvs-architecture`, `nlvs-stage2-rerank`, `nlvs-profiling`.

## Config profiles

Pick **one** profile — see [profiles.md](profiles.md).

| Profile | Config | `stage2_reranker` | When |
|---------|--------|-------------------|------|
| **route_a_itm** | `config/kria_clip_blip1_safe.yaml` | `itm` | Thesis demo default |
| **filip** | `config/kria_filip_rn50.yaml` | `filip` | Spatial rerank, no BLIP RAM |
| **rn50_only** | `config/kria_clip_rn50.yaml` | `none` | Index / stage-1 only |

**Switch stage-2** — edit only:

```yaml
search:
  stage2_reranker: filip   # itm | filip | none
  stage2_alpha: 0.6
```

## E2E pipeline (execute in order)

```
E0 Bootstrap          → nlvs-session-bootstrap + AGENT_CONTEXT.md
E1 Artifacts          → verify xmodel, attnpool, AWQ, template residuals
E2 Deploy board       → nlvs-kv260-deploy (rsync)
E3 Smoke              → DPU + (FILIP or ITM per profile)
E4 Benchmark          → benchmark_kria.py → JSON + RAM gate
E5 Index              → index_video.py on corpus
E6 Search E2E         → NLVideoSearcher.search() or API
E7 Ablation (opt.)    → nlvs-filip-benchmark (FILIP vs ITM)
E8 Record             → nlvs-benchmark-report + nlvs-agent-context
```

### E0 — Bootstrap

```bash
cd /home/tienc/thesis-project
# Agent: read AGENT_CONTEXT.md, pipeline_status.json (BLIP compile)
```

### E1 — Artifact gates (profile-dependent)

```bash
# Always
test -f quantized/rn50/compiled/clip_rn50.xmodel
test -f quantized/rn50/clip_rn50_attnpool.pt
test -f exported_models/clip_rn50_text_awq_int4/clip_text_awq.pt
test -f exported_models/clip_rn50_template_residuals.npz

# stage2_reranker=itm only
test -f quantized/blip1/compiled/blip1_vision.xmodel
test -f exported_models/blip1_bert_awq_int4/blip1_bert_awq.pt \
  || test -f exported_models/blip1_bert_awq_int4/blip1_text_awq.pt

# stage2_reranker=filip — no BLIP artifacts required
test -f src/reranker_filip.py
```

Full gate table: [gates.md](gates.md)

### E2 — Deploy

```bash
KV260_DIR=/home/petalinux/thesis-project bash kv260/rsync_to_board.sh
```

Board: `petalinux@192.168.1.42`, firmware via `kv260/board/setup_env.sh`.

### E3 — Smoke (on board)

```bash
source kv260/board/setup_env.sh
python3 kv260/board/smoke_test_dpu.py

# If stage2_reranker=filip:
python3 kv260/board/smoke_test_filip.py --config config/kria_filip_rn50.yaml

# If stage2_reranker=itm (after BLIP compile + AWQ):
# python3 scripts/benchmark_kria.py --config config/kria_clip_blip1_safe.yaml
# (first score_itm call = ITM smoke)
```

**Or one script:**

```bash
bash kv260/board/run_e2e_validate.sh filip    # or route_a_itm | rn50_only
```

### E4 — Benchmark

```bash
# Profile presets
bash kv260/board/run_benchmark.sh route_a   # ITM config
bash kv260/board/run_benchmark.sh filip   # FILIP config
bash kv260/board/run_benchmark.sh rn50    # stage-1 only

# Direct
python3 scripts/benchmark_kria.py --config config/kria_filip_rn50.yaml \
  -o results/kria_filip_benchmark.json
```

**Reference numbers (KV260, 2026-07):**

| Phase | FILIP profile | ITM profile (when ready) |
|-------|---------------|--------------------------|
| Visual | ~117 ms/frame | ~117 ms/frame |
| Text (mini) | ~655 ms/query | ~655 ms/query |
| Stage-2 | ~1593 ms/query (K=25,N=1) | ~1–2 s/query (ref) |
| Peak RAM | ~1505 MB | target <3200 MB |

### E5 — Index

```bash
# On board (or WSL with same config)
export CONFIG=config/kria_filip_rn50.yaml   # or route_a config
python3 scripts/index_video.py --dir ./segments
# or: python3 index_video.py --video /path/to/video.mp4
```

Verify Qdrant collection matches config `index.qdrant_collection`.

### E6 — Search E2E

```bash
python3 -u <<'PY'
from src.searcher import NLVideoSearcher
s = NLVideoSearcher.from_config("config/kria_filip_rn50.yaml")
results = s.search("a person walking near the entrance", top_k=5)
for r in results:
    print(r.rank, f"{r.score:.3f}", r.video_path, r.start_time, r.end_time)
PY
```

**Streamlit UI (recommended for manual test):**

```bash
source kv260/board/setup_env.sh
bash kv260/board/run_streamlit.sh filip
# Browser: http://<board-ip>:8501
```

API (optional): `uvicorn api.main:app` with same `CONFIG` env.

**E2E passes when:** returns 5 results, no OOM, reranker attached if `stage2_reranker != none`.

### E7 — Ablation (optional)

```bash
python3 scripts/benchmark_stage2_rerank.py \
  --config config/kria_filip_rn50.yaml \
  --queries benchmarks/queries/eval_queries.json \
  --reranker filip -o results/ablation_filip.json

python3 scripts/benchmark_stage2_rerank.py \
  --config config/kria_clip_blip1_safe.yaml \
  --queries benchmarks/queries/eval_queries.json \
  --reranker itm -o results/ablation_itm.json
```

Skill: `nlvs-filip-benchmark`

### E8 — Record

```bash
# Agent: nlvs-benchmark-report → AGENT_CONTEXT.md §6
# Agent: logs/sessions/YYYYMMDD_e2e_<profile>.md
```

## Decision: ITM vs FILIP for demo

```
Need BLIP cross-attention quality + artifacts ready?
  → stage2_reranker: itm  (kria_clip_blip1_safe.yaml)

Need stage-2 without BLIP RAM / faster to ship?
  → stage2_reranker: filip (kria_filip_rn50.yaml)

Latency-sensitive interactive only?
  → stage2_reranker: none  (kria_clip_rn50.yaml)
```

Measured FILIP @ K=25: ~2.2 s E2E (text + rerank). See `nlvs-filip-benchmark`.

## Agent execution rules

1. **Always E0** before E2–E6 — never assume board state from chat.
2. **Pick profile first** — do not mix ITM artifacts with FILIP config.
3. **One knob for stage-2:** `stage2_reranker` only (do not toggle legacy booleans manually).
4. **After engine fix** — re-rsync `src/` before re-benchmark.
5. **Fail fast:** if E3 smoke fails, skip E5–E6 until fixed.
6. **Delegate:** quant → `nlvs-vitis-quantize`; bottleneck → `nlvs-profiling`.

## Report template (end of E2E run)

```markdown
## E2E workflow — <profile>
- Config: ...
- E1 artifacts: ✅/❌
- E3 smoke DPU: ✅/❌
- E3 smoke stage-2: ✅/❌/skipped
- E4 benchmark: visual X ms/frame, text X ms/q, stage2 X ms/q, RAM X MB
- E5 index: N segments
- E6 search: top-5 OK / FAIL

## Blocker
- ...

## Next
1. ...
```

## Related skills

| Step | Skill |
|------|-------|
| Bootstrap | `nlvs-session-bootstrap` |
| Route A gates | `nlvs-route-a` |
| Deploy | `nlvs-kv260-deploy` |
| FILIP vs ITM | `nlvs-filip-benchmark`, `nlvs-stage2-rerank` |
| Profiling | `nlvs-profiling` |
| Metrics doc | `nlvs-benchmark-report`, `nlvs-agent-context` |
| Architecture | `nlvs-architecture` |
