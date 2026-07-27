---
name: nlvs-profiling
description: >-
  Diagnoses NLVS Route A latency and RAM bottlenecks on KV260: separates DPU-only
  vs Python E2E, phase breakdown (visual/text/ITM), symptom-to-fix mapping, and
  micro-benchmark commands. Use when benchmark is slow, smoke passes but E2E fails,
  profiling bottlenecks, or optimizing ms/frame and ms/query.
---

# NLVS Profiling & Bottleneck Analysis

## When to use

- Smoke DPU fast (~14 ms) but `benchmark_kria` slow (~200+ ms/frame)
- Text encoder > 500 ms/query on ARM
- ITM rerank > 3 s/query
- RAM approaching 3200 MB gate
- User asks "bottleneck ở đâu?" or "tại sao chậm?"

**Prerequisite:** `nlvs-session-bootstrap` + latest benchmark JSON or board access.

## Three measurement layers

| Layer | Tool | Measures |
|-------|------|----------|
| **L1 DPU-only** | `kv260/board/smoke_test_dpu.py` | VART load + one `execute_async` |
| **L2 Phase E2E** | `scripts/benchmark_kria.py` | visual / text / ITM + RSS per phase |
| **L3 Micro** | Python snippets below | isolate preprocess, attnpool, DPU swap |

Always compare L1 vs L2 — gap = **CPU/Python overhead**, not DPU.

## Workflow

```
1. Run benchmark (or read existing JSON)
2. Parse phases + memory          → nlvs-benchmark-report
3. If visual gap (L2 >> L1):     → microbench preprocess + attnpool
4. If text slow:                 → nlvs-awq-arm
5. If ITM slow:                  → nlvs-stage2-rerank
6. If RAM high:                  → nlvs-kv260-deploy + nlvs-architecture
7. Re-benchmark → update §6      → nlvs-agent-context
```

## Reference targets (KV260 Route A)

| Phase | Target | Red flag |
|-------|--------|----------|
| DPU RN50 (L1) | ~14 ms/frame | > 30 ms or segfault |
| Hybrid visual E2E (L2) | ~17–25 ms/frame | > 100 ms (Python loop) |
| CLIP text FP32 | 200–700 ms/query | acceptable cold; optimize with AWQ |
| CLIP text AWQ | 50–150 ms/query | > 300 ms |
| ITM rerank | ~46 ms × candidates | > 200 ms/cand |
| Peak system RAM | < 3200 MB | > 3200 → split processes |

Full symptom table: [bottlenecks.md](bottlenecks.md)

## Board commands

### L1 — DPU smoke

```bash
cd ~/thesis-project && source kv260/board/setup_env.sh
python3 kv260/board/smoke_test_dpu.py --rn50-only
```

### L2 — Phase benchmark

```bash
python3 scripts/benchmark_kria.py --config config/kria_clip_blip1_safe.yaml \
  -o logs/benchmark_route_a.json
python3 -c "import json; d=json.load(open('logs/benchmark_route_a.json')); print(json.dumps(d.get('phases',{}), indent=2)); print(d.get('memory',{}))"
```

### L3 — Micro: engine vs smoke gap

```bash
python3 -u <<'PY'
import sys, time, numpy as np, yaml
sys.path.insert(0, ".")
from src.config_loader import normalize_config
from src.engines.factory import create_engine

with open("config/kria_clip_rn50.yaml") as f:
    cfg = normalize_config(yaml.safe_load(f))
engine = create_engine(cfg)
frame = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

t0 = time.perf_counter()
pre = engine._preprocess_frames([frame], 224)
t_pre = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
raw = engine._run_vision_dpu(engine._vision_runner, pre, 1)
t_dpu = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
_ = engine._postprocess_vision_features(raw)
t_post = (time.perf_counter() - t0) * 1000

print(f"preprocess={t_pre:.1f}ms  dpu={t_dpu:.1f}ms  attnpool={t_post:.1f}ms  total={t_pre+t_dpu+t_post:.1f}ms")
PY
```

Expected: `dpu` ≈ smoke infer (~14 ms). If `preprocess` or `attnpool` dominates → optimize Python path, not quant.

### L3 — DPU swap cost (Route A)

```bash
# After RN50 encode, first score_itm triggers BLIP load
python3 -c "
import sys, time, numpy as np, yaml
sys.path.insert(0,'.')
from src.config_loader import normalize_config
from src.engines.factory import create_engine
with open('config/kria_clip_blip1_safe.yaml') as f: cfg=normalize_config(yaml.safe_load(f))
e=create_engine(cfg)
f=[np.zeros((384,384,3),dtype=np.uint8)]
t0=time.perf_counter(); e.encode_frames([np.zeros((224,224,3),dtype=np.uint8)]); print('rn50', (time.perf_counter()-t0)*1e3,'ms')
t0=time.perf_counter(); e.score_itm(f,'test query'); print('itm_first', (time.perf_counter()-t0)*1e3,'ms')
t0=time.perf_counter(); e.score_itm(f,'test query'); print('itm_warm', (time.perf_counter()-t0)*1e3,'ms')
"
```

First ITM call includes **DPU swap RN50→BLIP** + AWQ BERT lazy load.

## JSON fields to read

```json
"phases": {
  "stage1_visual": { "ms_per_frame", "fps" },
  "stage1_text":   { "ms_per_query" },
  "stage2_itm":    { "ms_per_query", "candidates" }
},
"memory": {
  "peak_process_rss_mb",
  "peak_system_used_mb"
}
```

## Fix decision tree

```
benchmark slow?
├─ stage1_visual high, smoke DPU OK
│   ├─ preprocess high → cv2 loop, batch_size=1, 50 frames in benchmark
│   └─ attnpool high → torch CPU; ensure single load (not per-frame reload)
├─ stage1_text high → nlvs-awq-arm (clip_text_awq_path)
├─ stage2_itm high → nlvs-stage2-rerank (retrieval_top_k, rerank_frames)
├─ peak RAM high → dpu_exclusive + lazy_blip1; no macro_pool; split processes
└─ segfault on encode → XIR graph GC; rsync latest kria_engine.py
```

## Known pitfalls

| Symptom | Not the cause | Actual cause |
|---------|---------------|--------------|
| 238 ms/frame benchmark | DPU slow | 50-frame Python loop, batch=1, includes attnpool |
| `CONFIG=...` env ignored | config bug | `benchmark_kria.py` uses `--config` flag |
| BLIP smoke fail | quant bad | missing `vai_c_xir` compile |
| Engine segfault, smoke OK | wrong xmodel | XIR graph freed after `_load_runner` |

## Output template

```markdown
## Profiling summary
- Config: ...
- L1 DPU smoke: X ms/frame
- L2 benchmark visual: X ms/frame (gap: Y ms → CPU/Python)
- L2 text: X ms/query
- L2 ITM: X ms/query × N cands
- Peak RAM: X MB (gate PASS/FAIL)

## Bottleneck rank
1. [P0] ...
2. [P1] ...

## Recommended fixes
| Fix | Skill | Est. impact |
|-----|-------|-------------|
| ... | nlvs-awq-arm | ... |
```

After fixes, re-run benchmark and `nlvs-benchmark-report`.

## Related skills

- Completion gates → `nlvs-route-a`
- Record results → `nlvs-benchmark-report`
- Text AWQ → `nlvs-awq-arm`
- ITM tuning → `nlvs-stage2-rerank`
- Deploy → `nlvs-kv260-deploy`
