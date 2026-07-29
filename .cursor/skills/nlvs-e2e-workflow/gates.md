# E2E validation gates

## Universal (all profiles)

| ID | Check | Command | Pass |
|----|-------|---------|------|
| U1 | RN50 xmodel | `test -f quantized/rn50/compiled/clip_rn50.xmodel` | exists |
| U2 | Attnpool weights | `test -f quantized/rn50/clip_rn50_attnpool.pt` | exists |
| U3 | DPU smoke | `python3 kv260/board/smoke_test_dpu.py` | RN50 subgraph ≥ 1 |
| U4 | RAM gate | benchmark `memory.peak_system_used_mb` | < 3200 |
| U5 | Visual latency | benchmark `stage1_visual.ms_per_frame` | < 200 ms (ref ~117) |
| U6 | Text latency | benchmark `stage1_text.ms_per_query` | < 1000 ms (ref ~655 mini) |

## stage2_reranker=none (rn50_only)

| ID | Check | Pass |
|----|-------|------|
| N1 | No reranker attached | search returns stage-1 cosine order |
| N2 | Index + search | `index_video.py` + `searcher.search()` top-5 |

## stage2_reranker=filip

| ID | Check | Command | Pass |
|----|-------|---------|------|
| F1 | FILIP module | `test -f src/reranker_filip.py` | exists |
| F2 | Token API smoke | `smoke_test_filip.py` | PASS |
| F3 | Stage-2 benchmark | `phases.stage2_filip` in JSON | present |
| F4 | FILIP latency | `stage2_filip.ms_per_query` | document (ref ~1593 @ K=25,N=1) |
| F5 | E2E search | `search()` with reranker | 5 results, no crash |

## stage2_reranker=itm (route_a_itm)

| ID | Check | Command | Pass |
|----|-------|---------|------|
| I1 | BLIP compiled xmodel | `test -f quantized/blip1/compiled/blip1_vision.xmodel` | exists, DPU subgraph |
| I2 | AWQ BERT | `ls exported_models/blip1_bert_awq_int4/*.pt` | checkpoint exists |
| I3 | ITM smoke | first `score_itm()` in benchmark | no KeyError / OOM |
| I4 | Stage-2 benchmark | `phases.stage2_itm` in JSON | present |
| I5 | E2E search + ITM | `search()` top-5 | reranked scores |

## P3 peak ingest (p3_peak / p3_smartcam / p3_hls)

| ID | Check | Command | Pass |
|----|-------|---------|------|
| P1 | Ingest module | `test -f src/ingest_p3.py` | exists |
| P2 | GStreamer pipeline | `test -f src/gst_pipeline.py` | exists |
| P3 | HLS preprocess | `test -f src/preprocess_accel.py` | exists |
| P4 | DPU xmodel (profile) | B4096: `clip_rn50.xmodel`; SmartCam: `clip_rn50_smartcam.xmodel` | exists + fingerprint match |
| P5 | VCU probe | `bash kv260/board/probe_allegro_vcu.sh` | `hw_ready` documented |
| P6 | DPU fingerprint | `bash kv260/board/check_dpu_fingerprint.sh CONFIG` | OK on active firmware |
| P7 | Ingest auto-resolve | index log `[Searcher] ingest=...` | matches probe (p3 or opencv_hls) |
| P8 | P3 A/B bench | `run_e2e_p3_bench.sh` JSON | baseline + p3 profiles complete |
| P9 | Index + search | `index_video.py` + `search()` | top-5, no Qdrant lock |

**SmartCam firmware:** `sudo xmutil loadapp kv260-smartcam` before P5–P8. Restore B4096 after: `bash kv260/board/restore_b4096_firmware.sh`.

**Fail → action (P3):**

| Failure | Action | Skill |
|---------|--------|-------|
| `/dev/allegroDecodeIP` missing | SmartCam firmware or accept opencv_hls fallback | `nlvs-vcu-allegro` |
| DPU fingerprint mismatch | compile `clip_rn50_smartcam.xmodel` | `nlvs-vcu-hls` |
| OMX sparse hang | per-sample relaunch (in repo) | `nlvs-vcu-hls` |
| Qdrant AlreadyLocked | kill stale PID, `searcher.close()` | `nlvs-kv260-deploy` |

## Fail → action map

| Failure | Action | Skill |
|---------|--------|-------|
| DPU no subgraph | recompile xmodel | `nlvs-vitis-quantize` |
| batch broadcast error | rsync `kria_engine.py` clamp fix | `nlvs-kv260-deploy` |
| ITM KeyError config | fix AWQ checkpoint | `nlvs-awq-arm` |
| FILIP ptp error | `np.ptp()` in reranker_filip | fixed in repo |
| Text > 2 s/query | `template_strategy: mini` | `nlvs-profiling` |
| OOM > 3200 MB | `stage2_reranker: filip` or split process | `nlvs-kv260-deploy` |

## Sign-off checklist

```
[ ] Profile selected and documented
[ ] U1–U6 pass on board
[ ] Profile-specific gates (F* or I* or N* or P*) pass
[ ] E5 index run on demo corpus
[ ] E6 search demo query returns sensible top-5
[ ] AGENT_CONTEXT.md §6 updated
[ ] logs/sessions/ E2E log written
```
