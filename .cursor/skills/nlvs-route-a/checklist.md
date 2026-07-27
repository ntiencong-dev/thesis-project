# Route A checklist (copy & track)

## Artifacts (WSL `thesis-project/`)

- [ ] `quantized/rn50/compiled/clip_rn50.xmodel` (24 MB, AdaQuant cosine ≥ 0.90)
- [ ] `quantized/rn50/clip_rn50_attnpool.pt`
- [ ] `quantized/blip1/compiled/blip1_vision.xmodel` (**compiled**, not `*_int.xmodel`)
- [ ] `quantized/blip1/blip1_vision_proj.pt`
- [ ] `exported_models/blip1_bert_awq_int4/blip1_bert_awq.pt`
- [ ] `exported_models/blip1_bert_awq_int4/blip1_text_awq.pt` (optional ITC)
- [ ] `exported_models/blip1_patch_embed.pt` (ITM patch CPU preproc)
- [ ] `model_cache/RN50.pt` or `clip_text_awq_path` AWQ
- [ ] **Excluded from board:** `param.pth`, `host-quantize/`, old `CLIPVisualDPUWrapper*`

## Code (Route A)

- [x] `model_lifecycle.py` — `DpuExclusiveRunner`
- [x] `kria_engine.py` — `dpu_exclusive`, `lazy_blip1`, `clip_text_only`, `score_itm`
- [x] `kria_engine.py` — XIR graph retention (`_xir_graphs`)
- [x] `config/kria_clip_blip1_safe.yaml`
- [x] `benchmark_kria.py` + `memory_profile.py`
- [ ] Split index vs search process (optional RAM)
- [ ] `clip_text_awq_path` enabled in safe config

## Board validation

- [ ] `source kv260/board/setup_env.sh` → `XLNX_VART_FIRMWARE` set
- [ ] `python3 kv260/board/smoke_test_dpu.py` — ALL PASS
- [ ] `benchmark_kria.py --config config/kria_clip_blip1_safe.yaml`
- [ ] `peak_system_used_mb` < 3200
- [ ] Stage-2 ITM phase present in JSON (not skipped)

## Thesis deliverables

- [ ] AGENT_CONTEXT §6 table with measured KV260 numbers
- [ ] Session log `logs/sessions/*_route_a.md`
- [ ] Ablation note: FILIP vs ITM measured (`nlvs-filip-benchmark`)
