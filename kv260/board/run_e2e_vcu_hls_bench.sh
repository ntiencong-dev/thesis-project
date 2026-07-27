#!/usr/bin/env bash
# Full E2E A/B: OpenCV+CPU baseline vs VCU+HLS ingest on KV260.
#
# Usage:
#   source kv260/board/setup_env.sh
#   bash kv260/board/run_e2e_vcu_hls_bench.sh
#   bash kv260/board/run_e2e_vcu_hls_bench.sh /path/to/video.mp4
#
# Optional:
#   PROFILES="baseline vcu_hls vcu_cpu opencv_hls" bash kv260/board/run_e2e_vcu_hls_bench.sh

set -euo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"
# shellcheck disable=SC1091
source "${NLVS_ROOT}/kv260/board/setup_env.sh"

export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

VIDEO="${1:-}"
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
  echo "ERROR: pass video: bash kv260/board/run_e2e_vcu_hls_bench.sh /path/to.mp4" >&2
  exit 1
fi

# shellcheck disable=SC2206
PROFILES=(${PROFILES:-baseline vcu_hls})
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="${NLVS_ROOT}/results/e2e_vcu_hls_${TS}.json"
LOG="${NLVS_ROOT}/logs/e2e_vcu_hls_${TS}.log"
mkdir -p "${NLVS_ROOT}/results" "${NLVS_ROOT}/logs"

echo "============================================================"
echo "  E2E VCU+HLS bench"
echo "  VIDEO=${VIDEO}"
echo "  PROFILES=${PROFILES[*]}"
echo "  OUT=${OUT}"
echo "============================================================"

{
  bash "${NLVS_ROOT}/kv260/board/probe_vcu_hls.sh"
  echo ""
  "${PYTHON}" "${NLVS_ROOT}/scripts/benchmark_e2e_vcu_hls.py" \
    --config config/kria_clip_rn50.yaml \
    --video "${VIDEO}" \
    --profiles "${PROFILES[@]}" \
    -o "${OUT}"
} 2>&1 | tee "${LOG}"

echo ""
echo "JSON: ${OUT}"
echo "Log : ${LOG}"
echo "Production config for VCU+HLS index:"
echo "  CONFIG=config/kria_clip_rn50_vcu_hls.yaml python3 index_video.py --video ${VIDEO}"
