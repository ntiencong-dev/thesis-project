---
name: nlvs-route-a
description: >-
  End-to-end completion checklist for NLVS Route A (Solution B′) on KV260:
  artifact gates, BLIP compile, board validation, benchmark targets, and
  prioritized fixes. Use when finishing Route A, asking what's left, milestone
  planning, or coordinating quantize + deploy + profiling skills.
---

# NLVS Route A — Completion Playbook

Route A = **CLIP RN50 stage-1** (1024d) + **BLIP-1 ITM stage-2** on KV260 4 GB RAM.

Config: `config/kria_clip_blip1_safe.yaml`

## Definition of done

Route A is **complete** when all gates pass:

| # | Gate | Command / artifact | Target |
|---|------|------------------|--------|
| G1 | RN50 xmodel + attnpool | `smoke_test_dpu.py --rn50-only` | DPU subgraph ≥ 1, infer < 20 ms |
| G2 | BLIP vision compiled | `smoke_test_dpu.py` (full) | `blip1_vision.xmodel` DPU subgraph ≥ 1 |
| G3 | AWQ BERT | `ls exported_models/blip1_bert_awq_int4/blip1_bert_awq.pt` | file exists |
| G4 | Route A benchmark | `benchmark_kria.py --config kria_clip_blip1_safe.yaml` | JSON written, no crash |
| G5 | RAM gate | benchmark `memory.peak_system_used_mb` | **< 3200 MB** |
| G6 | Latency (reference) | benchmark phases | visual ~17 ms/frame DPU path; ITM ~46 ms/cand |
| G7 | End-to-end search | `index_video.py` + API search with ITM | returns top-5 without OOM |

Detailed checklist: [checklist.md](checklist.md)

## Bootstrap first

1. Read `AGENT_CONTEXT.md`
2. Apply `nlvs-session-bootstrap` — verify artifacts (do not trust chat memory)
3. Check BLIP pipeline: `clip_rn50_diag/blip1_itm/results/pipeline_status.json`

## Milestone order (do not skip)

```
M1 RN50 AdaQuant xmodel          ✅ (clip_rn50.xmodel on board)
M2 BLIP PTQ + AdaQuant           ✅ (BlipVisionModel_int.xmodel)
M3 BLIP vai_c_xir compile        ⏳ → compiled/blip1_vision.xmodel
M4 sync_to_thesis + rsync board
M5 smoke_test_dpu (full)
M6 benchmark_kria Route A
M7 (optional) CLIP text AWQ      → nlvs-awq-arm
M8 (optional) split index/search   → RAM headroom
M9 AGENT_CONTEXT §6 update       → nlvs-agent-context
```

### M3 — BLIP compile (current blocker)

```bash
# WSL — monitor
docker exec blip1_compile_wsl bash -c 'ps aux | grep xcompiler | grep -v grep; ls -la compiled_vision/'
# When done:
ls -la /home/tienc/clip_rn50_diag/blip1_itm/compiled_vision/blip1_vision.xmodel
bash /home/tienc/clip_rn50_diag/blip1_itm/sync_to_thesis.sh
```

**Never use** raw `BlipVisionModel_int.xmodel` on board — no DPU subgraph.

Skill: `nlvs-vitis-quantize`

### M4 — Board deploy

```bash
cd /home/tienc/thesis-project
KV260_DIR=/home/petalinux/thesis-project bash kv260/rsync_to_board.sh
```

Board firmware (this image): `/lib/firmware/xilinx/kv260-benchmark-b4096/kv260-benchmark-b4096.xclbin`  
`setup_env.sh` reads `/etc/vart.conf` automatically.

Skill: `nlvs-kv260-deploy`

### M5–M6 — Validation

```bash
ssh petalinux@192.168.1.42
cd ~/thesis-project && source kv260/board/setup_env.sh
python3 kv260/board/smoke_test_dpu.py
python3 scripts/benchmark_kria.py --config config/kria_clip_blip1_safe.yaml \
  -o logs/benchmark_route_a.json
```

Skill: `nlvs-benchmark-report` after JSON exists.

## Known board fixes (already in repo)

| Issue | Fix | File |
|-------|-----|------|
| DPU segfault after engine init | Keep XIR graph alive in `_xir_graphs` | `kria_engine.py`, `model_lifecycle.py` |
| batch_size 4 vs xmodel batch 1 | `_clamp_batch_size_to_runner()` | `kria_engine.py` |
| Wrong xclbin path | Read `/etc/vart.conf` | `kv260/board/setup_env.sh` |
| ITM benchmark on RN50-only config | Skip when no `awq_bert_path` | `benchmark_kria.py` |

Re-rsync `src/` after any engine fix.

## Performance optimization (after G1–G5 pass)

Use `nlvs-profiling` to rank bottlenecks, then:

| Priority | Bottleneck | Skill | Action |
|----------|------------|-------|--------|
| P0 | Text ~600+ ms/query (FP32 CLIP) | `nlvs-awq-arm` | `clip_text_awq_path` |
| P1 | E2E visual >> DPU-only (Python/cv2 loop) | `nlvs-profiling` | batch pipeline, reduce resize |
| P2 | ITM slow | `nlvs-stage2-rerank` | lower `retrieval_top_k`, `rerank_frames` |
| P3 | OOM on search | `nlvs-kv260-deploy` | split index/search process |

## Skill routing

| Task | Skill |
|------|-------|
| What's left / plan | **nlvs-route-a** (this) |
| Bottleneck analysis | `nlvs-profiling` |
| Quantize / compile | `nlvs-vitis-quantize` |
| Deploy / smoke | `nlvs-kv260-deploy` |
| Text AWQ | `nlvs-awq-arm` |
| Stage-2 tuning | `nlvs-stage2-rerank` |
| BLIP ITM research on board | `nlvs-blip-itm` |
| Record metrics | `nlvs-benchmark-report` |
| Architecture why | `nlvs-architecture` |
| Update docs | `nlvs-agent-context` |

## Report to user (milestone)

```markdown
## Route A status
- G1 RN50 smoke: ✅/❌
- G2 BLIP compile: ✅/⏳/❌
- G3 AWQ BERT: ✅/❌
- G4 benchmark: ✅/❌
- G5 RAM: XXXX MB (PASS/FAIL)

## Blocker
- ...

## Next (1–3 steps)
1. ...
```

After any gate flips to ✅, run `nlvs-agent-context` to sync `AGENT_CONTEXT.md` §6–§7.

For **full E2E** (deploy → smoke → benchmark → index → search), use **`nlvs-e2e-workflow`**.
