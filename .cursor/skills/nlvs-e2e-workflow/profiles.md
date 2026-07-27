# E2E config profiles

## route_a_itm (thesis default)

**File:** `config/kria_clip_blip1_safe.yaml`

```yaml
engine:
  visual_mode: rn50_hybrid
  dpu_exclusive: true
  lazy_blip1: true
  clip_text_only: true
  attnpool_backend: numpy
  xmodel_path: quantized/rn50/compiled/clip_rn50.xmodel
  attnpool_path: quantized/rn50/clip_rn50_attnpool.pt
  blip1_xmodel_path: quantized/blip1/compiled/blip1_vision.xmodel
  awq_bert_path: exported_models/blip1_bert_awq_int4/
  clip_text_awq_path: exported_models/clip_rn50_text_awq_int4/

search:
  stage2_reranker: itm
  stage2_alpha: 0.6
  retrieval_top_k: 25
  rerank_frames: 3
  template_strategy: mini
```

**Requires:** compiled `blip1_vision.xmodel`, AWQ BERT checkpoint.

**Benchmark:** `bash kv260/board/run_benchmark.sh route_a`

---

## filip (spatial stage-2, no BLIP)

**File:** `config/kria_filip_rn50.yaml`

```yaml
engine:
  visual_mode: rn50_hybrid
  attnpool_backend: numpy
  xmodel_path: quantized/rn50/compiled/clip_rn50.xmodel
  attnpool_path: quantized/rn50/clip_rn50_attnpool.pt
  clip_text_awq_path: exported_models/clip_rn50_text_awq_int4/

search:
  stage2_reranker: filip
  stage2_alpha: 0.6
  filip_n_frames: 1
  filip_normalize: true
  retrieval_top_k: 25
  template_strategy: mini
```

**Requires:** `src/reranker_filip.py`, `KriaEngine.encode_frames_tokens`.

**Does NOT require:** BLIP xmodel, BERT AWQ.

**Benchmark:** `bash kv260/board/run_benchmark.sh filip`  
**Smoke:** `python3 kv260/board/smoke_test_filip.py`

---

## rn50_only (stage-1 retrieval)

**File:** `config/kria_clip_rn50.yaml`

```yaml
search:
  stage2_reranker: none   # or omit — defaults to none
  template_strategy: mini
```

**Use for:** indexing, stage-1 latency baseline, Qdrant-only search.

**Benchmark:** `bash kv260/board/run_benchmark.sh rn50`

---

## Switching profile without changing files

Copy profile config or override at runtime:

```bash
# FILIP → ITM: edit one line in active config
sed -i 's/stage2_reranker: filip/stage2_reranker: itm/' config/kria_filip_rn50.yaml
# Better: use the correct profile YAML (engine blocks differ — BLIP paths)
```

**Important:** ITM profile needs `blip1_xmodel_path` + `awq_bert_path` in `engine:` — do not only flip `stage2_reranker` on `kria_filip_rn50.yaml` if you need ITM.

---

## Tuning knobs (after E4 benchmark)

| Knob | Effect | Skill |
|------|--------|-------|
| `template_strategy: mini` | ~3× faster text vs full | `nlvs-profiling` |
| `filip_n_frames: 1` | linear FILIP speedup | `nlvs-stage2-rerank` |
| `retrieval_top_k: 10` | linear stage-2 cost | `nlvs-stage2-rerank` |
| `attnpool_backend: numpy` | ~2× faster visual vs torch | applied default |
| `clip_text_awq_path` | RAM ↓, latency ≈ same on A53 | `nlvs-awq-arm` |
