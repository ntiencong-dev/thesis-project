#!/usr/bin/env bash
# Run E2E validation sequence on KV260 for a config profile.
#
# Usage:
#   source kv260/board/setup_env.sh
#   bash kv260/board/run_e2e_validate.sh filip
#   bash kv260/board/run_e2e_validate.sh route_a_itm
#   bash kv260/board/run_e2e_validate.sh rn50_only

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
  *)
    echo "Unknown profile: ${PROFILE}"
    echo "Use: filip | route_a_itm | rn50_only"
    exit 1
    ;;
esac

echo "[E1] Artifact checks (host paths)..."
for f in \
  quantized/rn50/compiled/clip_rn50.xmodel \
  quantized/rn50/clip_rn50_attnpool.pt \
  src/reranker_filip.py
do
  if [[ -f "${NLVS_ROOT}/${f}" ]]; then
    echo "  OK ${f}"
  else
    echo "  MISSING ${f}"
  fi
done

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

echo ""
echo "[E4] Benchmark (${BENCH_PRESET})..."
bash "${NLVS_ROOT}/kv260/board/run_benchmark.sh" "${BENCH_PRESET}"

OUT_JSON="${NLVS_ROOT}/results/kria_${BENCH_PRESET}.json"
if [[ "${BENCH_PRESET}" == "route_a" ]]; then
  OUT_JSON="${NLVS_ROOT}/results/kria_route_a.json"
fi
if [[ -f "${OUT_JSON}" ]]; then
  echo ""
  echo "[E4] Summary from ${OUT_JSON}:"
  python3 -c "
import json
d=json.load(open('${OUT_JSON}'))
for k,v in d.get('phases',{}).items():
    print(f'  {k}: {v}')
m=d.get('memory',{})
print(f'  peak_rss={m.get(\"peak_process_rss_mb\")}MB peak_sys={m.get(\"peak_system_used_mb\")}MB')
"
fi

echo ""
echo "=============================================="
echo "  E2E validate done — profile=${PROFILE}"
echo "  Next: index_video.py + searcher.search() (E5–E6)"
echo "  Skill: nlvs-e2e-workflow"
echo "=============================================="
