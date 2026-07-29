#!/usr/bin/env bash
# Full E2E A/B: OpenCV+CPU baseline (luồng cũ) vs P3 peak ingest on KV260.
#
# Usage:
#   source kv260/board/setup_env.sh
#   bash kv260/board/run_e2e_p3_bench.sh
#   bash kv260/board/run_e2e_p3_bench.sh /path/to/video.mp4
#   bash kv260/board/run_e2e_p3_bench.sh /path/to/video.mp4 config/kria_clip_rn50_p3_smartcam.yaml
#
# SmartCam (VCU + B3136 DPU): load kv260-smartcam first, use p3_smartcam config + clip_rn50_b3136.xmodel.
# Optional:
#   CONFIG=config/kria_clip_rn50_p3_smartcam.yaml PROFILES="baseline p3" bash kv260/board/run_e2e_p3_bench.sh

set -euo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"
# shellcheck disable=SC1091
source "${NLVS_ROOT}/kv260/board/setup_env.sh"

export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

VIDEO="${1:-}"
CONFIG="${2:-${CONFIG:-config/kria_clip_rn50.yaml}}"
if [[ -z "${VIDEO}" ]]; then
  for c in \
    "${NLVS_ROOT}/data/indoor_03.mp4" \
    /home/petalinux/Prototype/segments/indoor_03.mp4 \
    /home/petalinux/thesis-project/data/indoor_03.mp4
  do
    [[ -f "${c}" ]] && VIDEO="${c}" && break
  done
fi
if [[ -z "${VIDEO}" || ! -f "${VIDEO}" ]]; then
  echo "ERROR: pass video: bash kv260/board/run_e2e_p3_bench.sh /path/to.mp4" >&2
  exit 1
fi

# shellcheck disable=SC2206
PROFILES=(${PROFILES:-baseline p3})
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="${NLVS_ROOT}/results/e2e_p3_${TS}.json"
LOG="${NLVS_ROOT}/logs/e2e_p3_${TS}.log"
mkdir -p "${NLVS_ROOT}/results" "${NLVS_ROOT}/logs"

echo "============================================================"
echo "  E2E P3 peak ingest bench (Route A–safe)"
echo "  VIDEO=${VIDEO}"
echo "  CONFIG=${CONFIG}"
echo "  PROFILES=${PROFILES[*]}"
echo "  OUT=${OUT}"
echo "============================================================"

{
  bash "${NLVS_ROOT}/kv260/board/probe_vcu_hls.sh"
  echo ""
  # Allegro runtime (gst-inspect alone is not enough)
  bash "${NLVS_ROOT}/kv260/board/probe_allegro_vcu.sh" "${VIDEO}" || true
  echo ""
  "${PYTHON}" "${NLVS_ROOT}/scripts/benchmark_e2e_p3.py" \
    --config "${CONFIG}" \
    --video "${VIDEO}" \
    --profiles "${PROFILES[@]}" \
    -o "${OUT}"
} 2>&1 | tee "${LOG}"

echo ""
echo "JSON: ${OUT}"
echo "Log : ${LOG}"
echo "Compare: profiles[].index.seconds and index.speedup_vs_baseline"
echo "Production P3 index:"
echo "  CONFIG=config/kria_clip_rn50_p3.yaml python3 index_video.py --video ${VIDEO}"
echo "SmartCam full P3 (VCU+DPU): sudo xmutil loadapp kv260-smartcam"
echo "  CONFIG=config/kria_clip_rn50_p3_smartcam.yaml bash kv260/board/run_e2e_p3_bench.sh ${VIDEO}"
