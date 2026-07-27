#!/usr/bin/env bash
# A/B benchmark: torch vs numpy RN50 AttentionPool on KV260.
#
# Compares E2E before/after rn50_attnpool_fast.py:
#   - torch  = baseline (slow PyTorch AttentionPool2d on ARM)
#   - numpy  = optimized (RN50AttentionPoolFast)
#
# Usage (on board):
#   source kv260/board/setup_env.sh
#   bash kv260/board/run_attnpool_ablation.sh
#   bash kv260/board/run_attnpool_ablation.sh /path/to/video.mp4
#
# From WSL (rsync first):
#   bash kv260/rsync_to_board.sh
#   ssh petalinux@192.168.1.42 'cd ~/thesis-project && bash kv260/board/run_attnpool_ablation.sh'
#
# Quick micro-only (skip slow torch E2E index):
#   SKIP_INDEX=1 bash kv260/board/run_attnpool_ablation.sh

set -euo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"

# shellcheck disable=SC1091
source "${NLVS_ROOT}/kv260/board/setup_env.sh"

# RN50 hybrid required — do not inherit setup_env's BLIP default (kria_blip1.yaml).
CONFIG="${ATTNPOOL_CONFIG:-config/kria_clip_rn50.yaml}"
export CONFIG

if [[ -n "${1:-}" ]]; then
  VIDEO="$1"
else
  VIDEO=""
  for candidate in \
    "${NLVS_ROOT}/data/indoor_03.mp4" \
    "/home/petalinux/Prototype/segments/indoor_03.mp4" \
    "${NLVS_ROOT}/segments/indoor_03.mp4"
  do
    if [[ -f "${candidate}" ]]; then
      VIDEO="${candidate}"
      break
    fi
  done
  VIDEO="${VIDEO:-${NLVS_ROOT}/data/indoor_03.mp4}"
fi

TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="${NLVS_ROOT}/results/attnpool_ablation_${TS}.json"
LOG="${NLVS_ROOT}/logs/attnpool_ablation_${TS}.log"

export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

mkdir -p "${NLVS_ROOT}/results" "${NLVS_ROOT}/logs"

REQUIRED=(
  "quantized/rn50/compiled/clip_rn50.xmodel"
  "quantized/rn50/clip_rn50_attnpool.pt"
)
MISSING=0
for rel in "${REQUIRED[@]}"; do
  if [[ ! -f "${NLVS_ROOT}/${rel}" ]]; then
    echo "ERROR: missing artifact: ${NLVS_ROOT}/${rel}" >&2
    MISSING=1
  fi
done
if [[ ! -f "${CONFIG}" && ! -f "${NLVS_ROOT}/${CONFIG}" ]]; then
  echo "ERROR: config not found: ${CONFIG}" >&2
  MISSING=1
fi
if [[ ! -f "${VIDEO}" ]]; then
  echo "ERROR: video not found: ${VIDEO}" >&2
  echo "       pass path: bash kv260/board/run_attnpool_ablation.sh /path/to/video.mp4" >&2
  MISSING=1
fi
if [[ "${MISSING}" -ne 0 ]]; then
  echo "" >&2
  echo "Hint: rsync from WSL — bash kv260/rsync_to_board.sh" >&2
  exit 1
fi

EXTRA_ARGS=()
[[ "${SKIP_MICRO:-0}" == "1" ]] && EXTRA_ARGS+=(--skip-micro)
[[ "${SKIP_INDEX:-0}" == "1" ]] && EXTRA_ARGS+=(--skip-index)
[[ "${SKIP_SEARCH:-0}" == "1" ]] && EXTRA_ARGS+=(--skip-search)

echo "============================================================"
echo "  RN50 AttentionPool A/B — torch vs numpy"
echo "  CONFIG=${CONFIG}"
echo "  VIDEO=${VIDEO}"
echo "  OUT=${OUT}"
echo "  OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS}"
echo "============================================================"

exec > >(tee -a "${LOG}") 2>&1

"${PYTHON}" "${NLVS_ROOT}/scripts/benchmark_attnpool_ablation.py" \
  --config "${CONFIG}" \
  --video "${VIDEO}" \
  -o "${OUT}" \
  "${EXTRA_ARGS[@]}"

echo ""
echo "Done."
echo "  JSON: ${OUT}"
echo "  Log : ${LOG}"
