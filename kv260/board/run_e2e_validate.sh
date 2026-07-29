#!/usr/bin/env bash
# Run E2E validation sequence on KV260 for a config profile.
#
# Usage:
#   source kv260/board/setup_env.sh
#   bash kv260/board/run_e2e_validate.sh filip
#   bash kv260/board/run_e2e_validate.sh route_a_itm
#   bash kv260/board/run_e2e_validate.sh rn50_only
#   bash kv260/board/run_e2e_validate.sh p3_peak
#   bash kv260/board/run_e2e_validate.sh p3_smartcam

set -euo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"

# shellcheck disable=SC1091
source "${NLVS_ROOT}/kv260/board/setup_env.sh"

PROFILE="${1:-filip}"
OUT_DIR="${NLVS_ROOT}/results/e2e"
mkdir -p "${OUT_DIR}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="${OUT_DIR}/e2e_${PROFILE}_${TS}.log"

exec > >(tee -a "${LOG}") 2>&1

echo "=============================================="
echo "  NLVS E2E Validate — profile=${PROFILE}"
echo "  Log: ${LOG}"
echo "=============================================="

case "${PROFILE}" in
  route_a_itm|itm|route_a|safe)
    CONFIG="config/kria_clip_blip1_safe.yaml"
    BENCH_PRESET="route_a"
    STAGE2="itm"
    ;;
  filip)
    CONFIG="config/kria_filip_rn50.yaml"
    BENCH_PRESET="filip"
    STAGE2="filip"
    ;;
  rn50_only|rn50)
    CONFIG="config/kria_clip_rn50.yaml"
    BENCH_PRESET="rn50"
    STAGE2="none"
    ;;
  p3|p3_peak|peak)
    CONFIG="config/kria_clip_rn50_p3.yaml"
    BENCH_PRESET="p3"
    STAGE2="none"
    P3_MODE="b4096"
    ;;
  p3_smartcam|smartcam|p3_filip)
    CONFIG="config/kria_filip_rn50_p3_smartcam.yaml"
    BENCH_PRESET="p3"
    STAGE2="filip"
    P3_MODE="smartcam"
    ;;
  p3_smartcam_stage1|p3_smartcam_rn50)
    CONFIG="config/kria_clip_rn50_p3_smartcam.yaml"
    BENCH_PRESET="p3"
    STAGE2="none"
    P3_MODE="smartcam"
    ;;
  p3_hls|opencv_hls)
    CONFIG="config/kria_clip_rn50_p3_hls.yaml"
    BENCH_PRESET="p3"
    STAGE2="none"
    P3_MODE="hls"
    ;;
  *)
    echo "Unknown profile: ${PROFILE}"
    echo "Use: filip | route_a_itm | rn50_only | p3_peak | p3_smartcam | p3_hls"
    exit 1
    ;;
esac

P3_MODE="${P3_MODE:-}"

echo "[E1] Artifact checks (host paths)..."
XMODEL="quantized/rn50/compiled/clip_rn50.xmodel"
if [[ "${P3_MODE}" == "smartcam" ]]; then
  XMODEL="quantized/rn50/compiled/clip_rn50_smartcam.xmodel"
fi
for f in \
  "${XMODEL}" \
  quantized/rn50/clip_rn50_attnpool.pt \
  src/reranker_filip.py
do
  if [[ -f "${NLVS_ROOT}/${f}" ]]; then
    echo "  OK ${f}"
  else
    echo "  MISSING ${f}"
  fi
done

if [[ -n "${P3_MODE}" ]]; then
  for f in src/ingest_p3.py src/gst_pipeline.py src/preprocess_accel.py; do
    if [[ -f "${NLVS_ROOT}/${f}" ]]; then
      echo "  OK ${f}"
    else
      echo "  MISSING ${f}"
    fi
  done
fi

if [[ "${STAGE2}" == "itm" ]]; then
  for f in \
    quantized/blip1/compiled/blip1_vision.xmodel \
    exported_models/blip1_bert_awq_int4/blip1_text_awq.pt \
    exported_models/blip1_bert_awq_int4/blip1_bert_awq.pt
  do
    if [[ -f "${NLVS_ROOT}/${f}" ]]; then
      echo "  OK ${f}"
      break
    fi
  done || echo "  WARN: no BLIP ITM AWQ checkpoint found (ITM may fail)"
fi

echo ""
echo "[E3] DPU smoke..."
if [[ "${STAGE2}" == "itm" ]]; then
  python3 "${NLVS_ROOT}/kv260/board/smoke_test_dpu.py"
else
  python3 "${NLVS_ROOT}/kv260/board/smoke_test_dpu.py" --rn50-only
fi

if [[ "${STAGE2}" == "filip" ]]; then
  echo ""
  echo "[E3] FILIP smoke..."
  python3 "${NLVS_ROOT}/kv260/board/smoke_test_filip.py" --config "${CONFIG}"
fi

if [[ -n "${P3_MODE}" ]]; then
  echo ""
  echo "[E3] VCU probe..."
  PROBE_VIDEO="${NLVS_ROOT}/data/indoor_03.mp4"
  if [[ -f "${PROBE_VIDEO}" ]]; then
    bash "${NLVS_ROOT}/kv260/board/probe_allegro_vcu.sh" "${PROBE_VIDEO}" || true
  else
    bash "${NLVS_ROOT}/kv260/board/probe_allegro_vcu.sh" || true
  fi
  echo ""
  echo "[E3] DPU fingerprint vs config..."
  bash "${NLVS_ROOT}/kv260/board/check_dpu_fingerprint.sh" "${CONFIG}" || true
fi

echo ""
if [[ "${BENCH_PRESET}" == "p3" ]]; then
  echo "[E4] P3 ingest A/B benchmark..."
  BENCH_VIDEO="${NLVS_ROOT}/data/indoor_03.mp4"
  PROFILES="${PROFILES:-baseline opencv_hls p3}"
  PROFILES="${PROFILES}" bash "${NLVS_ROOT}/kv260/board/run_e2e_p3_bench.sh" \
    "${BENCH_VIDEO}" "${CONFIG}"
else
  echo "[E4] Benchmark (${BENCH_PRESET})..."
  bash "${NLVS_ROOT}/kv260/board/run_benchmark.sh" "${BENCH_PRESET}"
fi

OUT_JSON="${NLVS_ROOT}/results/kria_${BENCH_PRESET}.json"
if [[ "${BENCH_PRESET}" == "route_a" ]]; then
  OUT_JSON="${NLVS_ROOT}/results/kria_route_a.json"
fi
if [[ "${BENCH_PRESET}" == "p3" ]]; then
  OUT_JSON="$(ls -t "${NLVS_ROOT}"/results/e2e_p3_*.json 2>/dev/null | head -1 || true)"
fi
if [[ -n "${OUT_JSON:-}" && -f "${OUT_JSON}" ]]; then
  echo ""
  echo "[E4] Summary from ${OUT_JSON}:"
  if [[ "${BENCH_PRESET}" == "p3" ]]; then
    python3 -c "
import json
d=json.load(open('${OUT_JSON}'))
for p in d.get('profiles', []):
    idx = p.get('index', {})
    print(f\"  {p.get('profile')}: index={idx.get('seconds')}s speedup={idx.get('speedup_vs_baseline', '-')}\")
vcu = d.get('probe_vcu_runtime', {})
print(f\"  vcu hw_ready={vcu.get('hw_ready')} decode={vcu.get('decode_backend')}\")
"
  else
    python3 -c "
import json
d=json.load(open('${OUT_JSON}'))
for k,v in d.get('phases',{}).items():
    print(f'  {k}: {v}')
m=d.get('memory',{})
print(f'  peak_rss={m.get(\"peak_process_rss_mb\")}MB peak_sys={m.get(\"peak_system_used_mb\")}MB')
"
  fi
fi

echo ""
echo "=============================================="
echo "  E2E validate done — profile=${PROFILE}"
echo "  Next: CONFIG=${CONFIG} python3 index_video.py --video data/indoor_03.mp4 (E5)"
echo "        python3 -c \"from src.searcher import NLVideoSearcher; ...\" (E6)"
echo "  Skill: nlvs-e2e-workflow"
echo "=============================================="
