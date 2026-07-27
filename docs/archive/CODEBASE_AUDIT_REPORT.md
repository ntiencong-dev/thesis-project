# NLVS Codebase Audit Report — Thesis Direction Decision

> **Date**: 2026-07-11  
> **Branch audited**: `v.1.0.3_CLIP_RN50_compiled_xmodel` (HEAD `c965bb3 apply fast finetuning`)  
> **Reference**: [THESIS_DIRECTION_PROPOSAL.md](THESIS_DIRECTION_PROPOSAL.md)  
> **Method**: File reads, grep, artifact inspection, `pytest` (reranker subset). Claims marked **VERIFIED** or **UNVERIFIED**.

---

## Executive Summary

| Item | Finding | Status |
|------|---------|--------|
| **RN50 Migration Status** | Quantization artifacts exist; **runtime pipeline still ViT/EVA-CLIP** | **PARTIAL** |
| **Mandatory baseline (Hướng 2)** | BLIP-1 ITC + ITM fully wired, tested, Kria-ready | **VERIFIED — closest to Kria demo** |
| **Solution A (RN50 + spatial FILIP)** | FILIP is **ViT-legacy (196×768)**; no RN50 configs; KriaEngine has no trunk+attnpool path | **PARTIAL / blocked** |
| **Solution B (RN50 + BLIP-1 ITM)** | BLIP-1 ITM + MACRO exist; dual Kria config exists but **CLIP stage-1 still ViT-B/16/512d**; PC dual config broken | **PARTIAL** |
| **`quant_trunk.py`** | Not present; equivalent is `scripts/quantize_clip_rn50.py` | **VERIFIED** |
| **`cursor/` subfolder** | Not in repo; RN50 quant lives in same repo under `scripts/` | **VERIFIED** |

**Recommendation (code evidence only)**: Ship **Hướng 2 baseline** on Kria first (~3–5 days). **Solution B** is the faster thesis path after RN50 stage-1 migration (~2–3 weeks). **Solution A** requires a spatial-reranker rewrite and is ~3–5 weeks from a credible Kria demo.

---

## 1. Repository Map

### 1.1 Top-level structure

| Path | Role |
|------|------|
| `src/` | Core pipeline: `searcher.py`, `indexer.py`, `continuous_indexer.py`, `feature_extractor.py`, `reranker.py`, `reranker_filip.py` |
| `src/engines/` | `pc_engine.py`, `kria_engine.py`, `blip1_engine.py`, `factory.py`, alt engines (siglip, xclip, …) |
| `api/` | FastAPI service (`main.py`) — lazy-loads `NLVideoSearcher` from `CONFIG` env |
| `config/` | YAML configs per backend / model / reranker combo |
| `scripts/` | Quantization (RN50, BLIP-1), AWQ, benchmarks, calibration |
| `tests/` | `unit/` + `integration/` (138+ tests per AGENTS.md) |
| `quantized/` | Compiled `.xmodel` artifacts (RN50 trunk, BLIP-1 ViT) |
| `exported_models/` | Calibration data, AWQ exports, BLIP projection weights |
| `model_cache/` | `RN50.pt` weights cache (244 MB) |
| `clip_rn50_diag/` | Diagnostic stub (`scripts/extract_vision_encoder.py` only) |

### 1.2 Git state

| Item | Value | Status |
|------|-------|--------|
| Current branch | `v.1.0.3_CLIP_RN50_compiled_xmodel` | **VERIFIED** |
| Related branches | `v1.0.3_clip_FILIP_reranker`, `v1.0.3_blip_b_16_compiled_xmodel`, … | **VERIFIED** |
| Uncommitted | `scripts/auto_quantize_vlm.sh`, `scripts/quantize_clip_rn50.py` modified | **VERIFIED** |

### 1.3 NLVS vs RN50 quantization project

There is **no separate `cursor/` submodule**. RN50 PTQ workflow is **in-repo**:

- `scripts/quantize_clip_rn50.py` — `CLIPVisualDPUWrapper` (trunk → `[B, 2048, 7, 7]`)
- `scripts/inspector_kv260.py` — DPU inspector for RN50
- Output: `quantized/rn50/CLIPVisualDPUWrapper_int.xmodel` (90 MB)

Proposal reference to `cursor/scripts/quant_trunk.py` maps to **`scripts/quantize_clip_rn50.py`** in this repo. **VERIFIED**

---

## 2. Implementation Status

| Component | Status | Path / Notes |
|-----------|--------|--------------|
| **PCEngine** | **EXISTS** (ViT/EVA default, not RN50) | `src/engines/pc_engine.py` — delegates to `CLIPFeatureExtractor`; default `model_name: ViT-B-16` |
| **BLIP1Engine** | **EXISTS** | `src/engines/blip1_engine.py` — ITC 256d + `score_itm()` for ITM |
| **KriaEngine** | **PARTIAL** | `src/engines/kria_engine.py` — BLIP-1 + MACRO paths exist; **no RN50 trunk+attnpool**; hardcoded `_EMBED_DIM = 512` |
| **CLIPFeatureExtractor** | **EXISTS** (ViT hooks) | `src/feature_extractor.py` — default `EVA02-L-14` / 768d; FILIP hooks on `visual.transformer.resblocks[-1]` |
| **FILIPReranker** | **EXISTS — VIT-LEGACY** | `src/reranker_filip.py` — assumes `(N, 196, 768)` patch tokens |
| **BLIP1ITMReranker** | **EXISTS** | `src/reranker.py:280` — ITC-guided best-frame + `score_itm()` |
| **encode_frames_tokens()** | **EXISTS — VIT-LEGACY** | `src/feature_extractor.py:171` — ViT last-block hook; empty fallback shape `(0, 196, 768)` |
| **encode_text_tokens()** | **EXISTS — VIT-LEGACY** | `src/feature_extractor.py:236` — text transformer hook |
| **MacroRunnerPool** | **EXISTS** | `src/engines/kria_engine.py:43` — preloads CLIP + BLIP-1 DPU runners |
| **quant_trunk.py** | **MISSING** | Use `scripts/quantize_clip_rn50.py` instead |
| **quantize_clip_rn50.py** | **EXISTS** | `scripts/quantize_clip_rn50.py` — calib/export/ref; cosine gate ≥ 0.90 |
| **awq_quantize_clip_text.py** | **EXISTS — ViT-B/16** | `scripts/awq_quantize_clip_text.py` — `MODEL_NAME = "ViT-B-16"` |
| **awq_quantize_bert.py** | **EXISTS** | `scripts/awq_quantize_bert.py` |
| **awq_validate_filip_tokens.py** | **EXISTS** | `scripts/awq_validate_filip_tokens.py` — validates ViT token AWQ for FILIP |
| **pc_blip1.yaml** | **EXISTS** | Baseline Hướng 2 PC |
| **kria_blip1.yaml** | **EXISTS** | Baseline Hướng 2 Kria |
| **pc_clip_filip.yaml** | **EXISTS — MIGRATION REQUIRED** | ViT-B/16, 512d |
| **pc_clip_blip1.yaml** | **EXISTS — MIGRATION REQUIRED** | ViT-B/16, 512d; `engine.type: pc` (dual-model wiring issue, see §4) |
| **kria_clip_blip1.yaml** | **EXISTS — MIGRATION REQUIRED** | `clip_vit_b16` paths, 512d; MACRO enabled |
| **pc_clip_rn50.yaml** | **MISSING** | — |
| **kria_clip_rn50.yaml** | **MISSING** | — |
| **pc_clip_rn50_filip.yaml** | **MISSING** | Proposed in thesis doc only |
| **factory `clip_blip1`** | **EXISTS — UNWIRED** | `src/engines/factory.py:70` — no YAML uses `engine.type: clip_blip1` |

---

## 3. CLIP Backbone Verification (CRITICAL)

### 3.1 Confirmed thesis decision vs codebase reality

| Property | Thesis target (stage-1 CLIP) | Current codebase default | Match? |
|----------|------------------------------|--------------------------|--------|
| Model | **RN50** / `openai` | EVA02-L-14 (`pc.yaml`), ViT-B-16 (`pc_clip_*.yaml`), ViT xmodel (`kria.yaml`) | **FAIL** |
| embed_dim | **1024** | 768 (`pc.yaml`), 512 (`pc_clip_*`, `kria.yaml`, `kria_clip_blip1`) | **FAIL** |
| Spatial tokens | **7×7 = 49** (conv map) | 196 patches × 768 (ViT FILIP hooks) | **FAIL** |
| DPU graph | Trunk-only `[B, 2048, 7, 7]` + CPU AttentionPool | ViT full/partial graph or raw 512d vector assumption | **FAIL** |
| Qdrant collection (CLIP) | 1024d collection needed | `nlvs_segments` @ 512d or 768d | **FAIL** |

BLIP-1 ViT-B/16 for stage-2 / baseline is **correct and intentional** (`pc_blip1.yaml`, `kria_blip1.yaml`, 256d ITC). **VERIFIED**

### 3.2 Model loading evidence

```31:37:src/engines/pc_engine.py
    def __init__(self, engine_cfg: dict) -> None:
        self._extractor = CLIPFeatureExtractor(
            model_name=engine_cfg.get("model_name", "ViT-B-16"),
            pretrained=engine_cfg.get("pretrained", "openai"),
```

```63:65:src/feature_extractor.py
    MODEL_NAME  = "EVA02-L-14"
    PRETRAINED  = "merged2b_s4b_b131k"
    EMBED_DIM   = 768          # ViT-L/14 joint embedding dimension (up from 512)
```

```146:147:src/engines/kria_engine.py
    # DPU output from ViT-B/16 INT8 projected back to 512-d float32
    _EMBED_DIM = 512
```

```28:29:scripts/quantize_clip_rn50.py
MODEL_NAME  = "RN50"
PRETRAINED  = "openai"
```

RN50 quant script is **isolated from runtime engines**. **VERIFIED**

### 3.3 RN50 hybrid deployment artifacts

| Artifact | Path | Size | Status |
|----------|------|------|--------|
| RN50 trunk xmodel | `quantized/rn50/CLIPVisualDPUWrapper_int.xmodel` | 90 MB | **VERIFIED** |
| CPU AttentionPool weights | `quantized/rn50/clip_rn50_attnpool.pt` | 57 MB | **VERIFIED** |
| FP32 reference embeddings | `exported_models/clip_visual_fp32_ref_rn50.npy` | 65 KB | **VERIFIED** |
| Calibration frames | `exported_models/clip_ref_pixel_values_rn50.npy` | 9.2 MB | **VERIFIED** |
| BLIP-1 ViT xmodel | `quantized/blip1/BlipVisionModel_int.xmodel` | 512 MB | **VERIFIED** (size differs from doc ~161 MB — may be pre-strip or different compile) |
| BLIP-1 quant quality | `quantized/blip1/quant_info.json` | `mean_cosine_sim: 1.0` | **VERIFIED** (file exists; Kria deploy **UNVERIFIED**) |

`KriaEngine` has **no code** to load `clip_rn50_attnpool.pt`, run trunk xmodel → CPU pool → 1024d, or expose 7×7 spatial tokens. **VERIFIED gap**

---

## 4. Re-ranker Analysis

### 4.1 FILIPReranker — **VIT-LEGACY**

| Item | Detail | Status |
|------|--------|--------|
| Class / file | `FILIPReranker` — `src/reranker_filip.py` | **VERIFIED** |
| Signature | `rerank(candidates, query, top_k=None) → List[RerankResult]` | **VERIFIED** |
| Spatial assumption | `(N, 196, 768)` ViT patches; docstring lines 15–16, 216–238 | **VERIFIED — VIT-LEGACY** |
| Engine API | `encode_frames_tokens()`, `encode_text_tokens()` via PCEngine only | **VERIFIED** |
| Kria support | No `KriaEngine.encode_frames_tokens()` | **VERIFIED — MISSING** |
| Config wiring | `search.use_filip_reranker: true` → auto-attach in `searcher.py:279` | **VERIFIED** |
| Tests | FILIP-01..06 mock tests; DUAL-02 config wiring | **37 passed, 3 skipped** in reranker subset | **VERIFIED** |

### 4.2 BLIP1ITMReranker — **COMPLETE**

| Item | Detail | Status |
|------|--------|--------|
| Class / file | `BLIP1ITMReranker` — `src/reranker.py:280` | **VERIFIED** |
| Signature | `rerank(candidates, query, top_k=None) → List[RerankResult]` | **VERIFIED** |
| Engine calls | `encode_text()` (ITC query vec), `_extract_best_frame()` (5 frames), `score_itm()` | **VERIFIED** |
| Kria path | `KriaEngine.score_itm()` + `encode_frames_blip1()` via MACRO | **VERIFIED** |
| Config wiring | `search.use_itm_reranker: true` → `searcher.py:264` | **VERIFIED** |
| Tests | ITM-01..11 (mock), DUAL-01 | **VERIFIED passed** |

### 4.3 api/main.py wiring

- Default config: `config/pc_blip1.yaml` (**baseline**) — **VERIFIED** (`api/main.py:51`)
- Reranker not wired in `main.py` directly; delegated to `NLVideoSearcher._init_reranker_from_config()` — **VERIFIED**
- End-to-end `query_ms` measured in `/search` via `time.perf_counter()` — **VERIFIED** (wall-clock only, no per-stage breakdown)

### 4.4 Dual-model (Solution B) wiring gap

`config/pc_clip_blip1.yaml` sets `engine.type: pc` + `use_itm_reranker: true`.  
`_init_reranker_from_config` does:

```python
blip1_eng = getattr(self._engine, "_blip1_engine", None) or self._engine
```

With `type: pc`, `blip1_eng` = `PCEngine`, which **lacks `score_itm()`**. Factory type `clip_blip1` (which attaches `_blip1_engine`) exists but **no config uses it**. **VERIFIED — PC dual-model config is broken**

`config/kria_clip_blip1.yaml` uses `type: kria` + `macro_pool: true` + `awq_bert_path`; `KriaEngine.score_itm()` is implemented. **VERIFIED — Kria dual path is code-complete for ViT CLIP + BLIP-1, not RN50**

---

## 5. Quantization & Kria Deployment

### 5.1 xmodels present (in repo)

| Model | File | Output shape (expected) | Deployed on Kria? |
|-------|------|-------------------------|-------------------|
| CLIP RN50 trunk | `quantized/rn50/CLIPVisualDPUWrapper_int.xmodel` | `[B, 2048, 7, 7]` per wrapper | **UNVERIFIED** (artifact only) |
| BLIP-1 ViT | `quantized/blip1/BlipVisionModel_int.xmodel` | `(B, 577, 768)` patches per `KriaEngine` | **UNVERIFIED** |
| CLIP ViT-B/16 (legacy) | Referenced in `kria.yaml` / `kria_clip_blip1.yaml` paths | 512d vector | **Not in repo** — paths point to `/usr/share/vitis_ai_library/...` |

### 5.2 AWQ exports

| Export | Path | Model | Status |
|--------|------|-------|--------|
| CLIP text AWQ | `exported_models/clip_text_awq_int4/` | ViT-B/16 (implicit; checkpoint has no `model_name` key) | **VERIFIED** |
| BLIP-1 BERT AWQ | `exported_models/blip1_bert_awq_int4/` | BLIP-1 BERT | **VERIFIED** |
| RN50 CLIP text AWQ | — | — | **MISSING** |

### 5.3 DPU runner management today

| Mode | Behavior | File |
|------|----------|------|
| Standard | Single `_vision_runner`; load per `xmodel_path` | `kria_engine.py:180` |
| MACRO | `MacroRunnerPool` keeps CLIP + BLIP-1 runners alive | `kria_engine.py:168–177` |
| Reload cost claim | ~420 ms/query saved | **ESTIMATE** in docstrings — not measured in repo |

`MacroRunnerPool` is **implemented** and gated by `engine.macro_pool: true` + `blip1_xmodel_path`. **VERIFIED**

### 5.4 Can RN50 trunk + BLIP-1 ViT coexist?

Code supports two runners in `MacroRunnerPool`. **VERIFIED at code level**  
Hardware validation on KV260 with both xmodels loaded simultaneously: **UNVERIFIED**

---

## 6. Memory & Latency — End-to-End Query Trace

### 6.1 Baseline Hướng 2 (`pc_blip1.yaml` / `kria_blip1.yaml`)

```
Query text
  → _normalize_query()                          [CPU, negligible]
  → encode_text() × 12 templates (if templates) [GPU/ARM — BLIP-1 BERT ITC]
  → Qdrant query_points() top-50                [local Qdrant]
  → temporal_nms() → top-5 candidates
  → BLIP1ITMReranker.rerank():
       encode_text(query) once                  [ITC 256d]
       per candidate: _extract_best_frame (5 frames + encode_frames)
       score_itm(frames, query)                 [BERT cross-attn on ARM]
```

**Models resident at query time (PC, baseline)**:
- BLIP-1 full model (~440 MB VRAM per `pc_clip_blip1.yaml` comments) — **ESTIMATE**
- Qdrant in-process — **VERIFIED**

**Models resident (Kria, baseline)**:
- BLIP-1 vision xmodel in DDR
- AWQ BERT on ARM (`awq_bert_path`)
- Projection heads: `blip1_vision_proj.pt`, `blip1_text_proj.pt` (loaded if present)

### 6.2 Latency numbers in docs vs code

| Claim | Source | Measured in repo? |
|-------|--------|-------------------|
| ~2300 ms/query Kria (50 ITM cands) | `THESIS_DIRECTION_PROPOSAL.md`, `kria_blip1.yaml` comments | **ESTIMATE** — derived from ~46 ms/cand × 50 |
| ~46 ms/candidate ITM on ARM | `blip1_engine.py:18`, `reranker.py:298` | **ESTIMATE** |
| ~12 ms/frame ViT DPU | `kria_blip1.yaml:14` | **ESTIMATE** |
| ~420 ms MACRO savings | `kria_engine.py:16` | **ESTIMATE** |
| ~6–20 ms/image RN50 on Kria | Thesis proposal | **UNVERIFIED** — no benchmark output in repo |
| API `query_ms` | `api/main.py:239–267` | **MEASURED** (aggregate wall-clock on host running API) |

`scripts/benchmark_kria.py` exists for staged benchmarking but **no committed results**. **VERIFIED**

### 6.3 Memory estimates in thesis docs

| Claim | Status |
|-------|--------|
| Solution B ~494 MB weights | **ESTIMATE** — weight-only; ignores OS, Qdrant, buffers |
| Baseline ~271 MB | **ESTIMATE** |
| FILIP single-model ~223 MB | **ESTIMATE** |

---

## 7. Framework Pros/Cons (Code Evidence Only)

### Pros

| # | Evidence |
|---|----------|
| 1 | **Config-driven pipeline** — `NLVideoSearcher.from_config()`, reranker auto-attach (`searcher.py:250`) |
| 2 | **Engine factory** — clean swap `pc` / `kria` / `blip1` / `clip_blip1` (`factory.py`) |
| 3 | **Baseline Hướng 2 production-ready** — `pc_blip1.yaml`, `kria_blip1.yaml`, `BLIP1ITMReranker`, tests ITM-01..11 |
| 4 | **Qdrant sole vector backend** with dim validation on startup (`searcher.py:176`) |
| 5 | **FILIP on PC (ViT)** — `encode_frames_tokens`, `FILIPReranker`, AWQ validation script |
| 6 | **MACRO runner pool implemented** for dual DPU models (`MacroRunnerPool`) |
| 7 | **RN50 PTQ pipeline scripted** with cosine quality gate (`quantize_clip_rn50.py:187`) |
| 8 | **Both target xmodels compiled in-repo** (`quantized/rn50/`, `quantized/blip1/`) |

### Cons / tech debt

| # | Evidence |
|---|----------|
| 1 | **RN50 decision not reflected in runtime** — engines, configs, FILIP, AWQ all ViT/EVA |
| 2 | **FILIPReranker ViT-specific** — will crash or silently mis-score on RN50 ResNet backbone |
| 3 | **`KriaEngine._EMBED_DIM = 512` hardcoded** — wrong for RN50 1024d |
| 4 | **No RN50 hybrid path in KriaEngine** — no attnpool load, no 7×7 token export |
| 5 | **`pc_clip_blip1.yaml` broken** — `type: pc` cannot run ITM; `clip_blip1` factory unused |
| 6 | **Multiple incompatible CLIP configs** — EVA 768d (`pc.yaml`), ViT 512d (`pc_clip_*`), no 1024d |
| 7 | **Doc drift** — `DIRECTION_ANALYSIS.md`, `AGENTS.md` still describe ViT CLIP stage-1 |
| 8 | **Latency/memory claims are estimates** — no checked-in Kria benchmark results |

### Risks (unvalidated)

| Risk | Status |
|------|--------|
| AWQ INT4 on ARM A53 (fallback to slow paths) | **UNVERIFIED** |
| Dual DPU runners peak DDR on 4 GB KV260 | **UNVERIFIED** |
| RN50 trunk cosine ≥ 0.90 on real Kria hardware | **UNVERIFIED** (script asserts on PC export) |
| FILIP 7×7 spatial resolution vs ITM quality | **UNVERIFIED** |

---

## 8. Solution A Feasibility — CLIP RN50 + Spatial Re-ranker

| Question | Answer | Status |
|----------|--------|--------|
| RN50 trunk quantization on track? | Script + 90 MB xmodel + attnpool weights exist; fast finetune commit on branch | **PARTIAL — VERIFIED artifacts** |
| Reranker uses 7×7 map (not ViT 196)? | **No** — hooks `visual.transformer.resblocks[-1]` | **FAIL — VIT-LEGACY** |
| AWQ text encoder for CLIP RN50? | Only ViT-B/16 AWQ script/export exists | **MISSING** |
| `encode_frames_tokens` on Kria? | Not implemented on `KriaEngine` | **MISSING** |
| RN50-specific configs? | `pc_clip_rn50*.yaml` absent | **MISSING** |
| PC FILIP demo today? | Works with `pc_clip_filip.yaml` (ViT-B/16 only) | **VERIFIED for ViT only** |

### Blockers for Kria demo

1. Wire `KriaEngine` RN50 path: trunk xmodel → CPU `AttentionPool2d` → 1024d ITC
2. Rewrite `encode_frames_tokens()` for ResNet 7×7×2048 (or 49×d spatial tokens)
3. Adapt `FILIPReranker` scoring for 49 locations (not 196)
4. RN50 CLIP text encoder AWQ + per-token validation
5. New configs + re-index Qdrant at 1024d
6. Kria latency/quality benchmark

**Estimated critical path**: 15–25 days to credible Kria demo

---

## 9. Solution B Feasibility — CLIP RN50 + BLIP-1 ITM

| Question | Answer | Status |
|----------|--------|--------|
| BLIP1ITMReranker complete? | Yes, tested, Kria `score_itm()` path | **VERIFIED** |
| RN50 trunk + BLIP-1 xmodel available? | Both in `quantized/` | **VERIFIED** |
| Dual-model API wiring? | Kria: `kria_clip_blip1.yaml` + MACRO; PC: broken (`type: pc`) | **PARTIAL** |
| MACRO implemented? | Yes (`MacroRunnerPool`) | **VERIFIED** |
| Stage-1 CLIP is RN50? | Configs still ViT-B/16 / 512d | **FAIL — MIGRATION REQUIRED** |
| `engine.type: clip_blip1` used? | Factory exists, no YAML | **UNWIRED** |

### Blockers for Kria demo

1. Same RN50 stage-1 `KriaEngine` work as Solution A (without spatial token export)
2. Update `kria_clip_blip1.yaml`: RN50 xmodel path, `embed_dim: 1024`, new Qdrant collection
3. RN50 CLIP text AWQ (or FP32 fallback on ARM initially)
4. Fix PC path: `engine.type: clip_blip1` in `pc_clip_blip1.yaml`
5. Validate MACRO with RN50 + BLIP-1 on hardware
6. Re-index + benchmark vs baseline

**Estimated critical path**: 10–18 days to credible Kria demo (reuses existing ITM stack)

---

## 10. Recommendation

### 10.1 Which solution is closer to a Kria demo?

| Rank | Option | Readiness | Rationale |
|------|--------|-----------|-----------|
| **1** | **Hướng 2 baseline** | **~85%** | Configs, reranker, AWQ exports, BLIP xmodel in repo; `kria_blip1.yaml` ready pending board deploy |
| **2** | **Solution B** | **~45%** | ITM + MACRO done; stage-1 still ViT not RN50; configs need migration |
| **3** | **Solution A** | **~30%** | RN50 artifacts + ViT FILIP on PC; spatial rerank + Kria integration missing |

### 10.2 Ordered critical paths (day estimates)

**Baseline (Hướng 2) → Kria demo: 3–5 days**

1. Deploy `quantized/blip1/BlipVisionModel_int.xmodel` + AWQ BERT to board (1 d)
2. Run `scripts/benchmark_kria.py --config config/kria_blip1.yaml` (0.5 d)
3. Index segments into `nlvs_segments_kria_blip1` (0.5 d)
4. Measure P@5 / latency / peak RSS; fix deploy blockers (1–3 d)

**Solution B: 10–18 days** (after baseline works)

1. RN50 `KriaEngine` hybrid encode path (3–5 d)
2. RN50 configs + Qdrant 1024d re-index (1–2 d)
3. Fix `pc_clip_blip1` → `clip_blip1` factory (0.5 d)
4. `kria_clip_blip1.yaml` migration to RN50 paths (1 d)
5. MACRO dual-runner hardware validation (2–3 d)
6. AWQ CLIP RN50 text + experiments (3–5 d)

**Solution A: 15–25 days**

1. All Solution B stage-1 items (5–8 d)
2. Spatial token extraction from 7×7 trunk (3–5 d)
3. FILIPReranker RN50 rewrite + tests (3–5 d)
4. Kria FILIP benchmark + paper ablations (4–7 d)

### 10.3 Is Hướng 2 alone sufficient?

**Yes, for a defensible thesis demo today.** It is the only path with end-to-end **VERIFIED** code + tests + artifacts without RN50 migration. Solutions A/B add measurable novelty only **after** RN50 stage-1 lands and beats baseline on your dataset (≥3% P@5 per proposal thresholds).

### 10.4 ViT-B/16 / 512d CLIP stage-1 — MIGRATION REQUIRED list

| File | Issue |
|------|-------|
| `config/pc_clip_filip.yaml` | `model_name: ViT-B-16`, `embed_dim: 512` |
| `config/pc_clip_blip1.yaml` | `model_name: ViT-B-16`, `embed_dim: 512`, broken `type: pc` for ITM |
| `config/kria_clip_blip1.yaml` | `clip_vit_b16` xmodel paths, `embed_dim: 512` |
| `config/kria.yaml` | `clip_vit_b16` paths, `embed_dim: 512` |
| `src/engines/pc_engine.py` | Default `ViT-B-16`; docstring says ViT |
| `src/feature_extractor.py` | EVA02 default; FILIP ViT hooks `(196, 768)` |
| `src/engines/kria_engine.py` | `_EMBED_DIM=512`; ViT-B/16 AWQ/fallback loaders |
| `src/reranker_filip.py` | 196×768 assumptions throughout |
| `scripts/awq_quantize_clip_text.py` | `MODEL_NAME = "ViT-B-16"` |
| `scripts/awq_validate_filip_tokens.py` | ViT token validation |
| `tests/unit/test_reranker.py` | FILIP mocks use `(3, 196, 768)` |
| `tests/unit/test_feature_extractor.py` | Expects 512d ViT outputs |
| `tests/conftest.py` | `EMBED_DIM = 768` (EVA) |
| `DIRECTION_ANALYSIS.md` | States CLIP ViT-B/16 512d stage-1 |
| `AGENTS.md` | BLIP-1-centric; no RN50 stage-1 |
| `api/main.py` description | "CLIP + Qdrant" generic |

**Not migration targets** (correct as-is): `pc_blip1.yaml`, `kria_blip1.yaml`, `blip1_engine.py`, BLIP-1 xmodel, BLIP1ITMReranker.

---

## RN50 Migration Status: **PARTIAL**

| Layer | Status | Notes |
|-------|--------|-------|
| Quantization script | **PASS** | `scripts/quantize_clip_rn50.py` |
| Compiled trunk xmodel | **PASS** | `quantized/rn50/CLIPVisualDPUWrapper_int.xmodel` |
| CPU attnpool export | **PASS** | `quantized/rn50/clip_rn50_attnpool.pt` |
| FP32 reference / calib | **PASS** | `exported_models/*_rn50.npy` |
| `KriaEngine` hybrid runtime | **FAIL** | No trunk+pool integration |
| `PCEngine` / configs 1024d | **FAIL** | Still ViT/EVA |
| FILIP / spatial tokens | **FAIL** | ViT-legacy |
| AWQ CLIP text RN50 | **FAIL** | ViT-B/16 only |
| Qdrant 1024d collection | **FAIL** | Collections at 256/512/768d |
| End-to-end RN50 search | **FAIL** | Not runnable |

**Overall: PARTIAL** — quantization branch work is real, but **application runtime has not migrated**.

---

## Test Results (this audit)

| Suite | Command | Result | Status |
|-------|---------|--------|--------|
| Reranker (ITM, FILIP, DUAL, RR) | `pytest tests/unit/test_reranker.py -k "ITM or FILIP or DUAL or RR"` | **37 passed, 3 skipped** in 217 s | **VERIFIED** |
| Reranker (mock-only) | `pytest tests/unit/test_reranker.py -m "not integration"` | **37 passed, 3 skipped** in 219 s | **VERIFIED** |
| Engines + feature extractor | `pytest tests/unit/test_reranker.py tests/unit/test_engines.py tests/unit/test_feature_extractor.py` | **67 passed, 4 skipped, 3 failed, 22 errors** in 645 s | **VERIFIED** (env failure) |
| Kria hardware benchmark | `scripts/benchmark_kria.py` | Not run (requires VART/Kria) | **UNVERIFIED** |

**Engines/feature-extractor failures are environmental, not logic regressions.** All 3 failures and 22 errors trace to `RuntimeError` / `ProxyError` when `open_clip` / HuggingFace tried to download `EVA02-L-14` or `blip-itm-base-coco` via a blocked proxy (`Tunnel connection failed: 403 Forbidden`). Mock-based reranker tests (ITM, FILIP, DUAL) all pass.

Skipped tests: likely Qdrant/model unavailable for DUAL-01/DUAL-02 live instantiation.

---

## Appendix: Config ↔ Collection ↔ Dim Matrix

| Config | engine.type | Stage-1 model | embed_dim | Collection | Reranker |
|--------|-------------|---------------|-----------|------------|----------|
| `pc_blip1.yaml` | blip1 | BLIP-1 ViT ITC | 256 | `nlvs_segments_blip1` | ITM |
| `kria_blip1.yaml` | kria | BLIP-1 ViT DPU | 256 | `nlvs_segments_kria_blip1` | ITM |
| `pc.yaml` | pc | EVA02-L-14 | 768 | `nlvs_segments` | none |
| `pc_clip_filip.yaml` | pc | ViT-B/16 **MIGRATE** | 512 **MIGRATE** | `nlvs_segments` | FILIP |
| `pc_clip_blip1.yaml` | pc **broken** | ViT-B/16 **MIGRATE** | 512 **MIGRATE** | `nlvs_segments` | ITM (needs clip_blip1) |
| `kria_clip_blip1.yaml` | kria | ViT CLIP **MIGRATE** | 512 **MIGRATE** | `nlvs_segments` | ITM + MACRO |
| `kria.yaml` | kria | ViT CLIP **MIGRATE** | 512 **MIGRATE** | `nlvs_segments` | none |
| *(missing)* | pc/kria | **RN50** | **1024** | `nlvs_segments_rn50` (proposed) | FILIP or via Sol. B |

---

*Audit performed against live tree on branch `v.1.0.3_CLIP_RN50_compiled_xmodel`. Re-run after RN50 runtime migration to upgrade Migration Status to PASS.*
