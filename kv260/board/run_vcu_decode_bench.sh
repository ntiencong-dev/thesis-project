#!/usr/bin/env bash
# P1 decode benchmark: OpenCV vs GStreamer VCU on KV260.
#
# Usage:
#   source kv260/board/setup_env.sh
#   bash kv260/board/run_vcu_decode_bench.sh
#   bash kv260/board/run_vcu_decode_bench.sh /path/to/video.mp4

set -euo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"
# shellcheck disable=SC1091
source "${NLVS_ROOT}/kv260/board/setup_env.sh"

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
  echo "ERROR: pass video path: bash kv260/board/run_vcu_decode_bench.sh /path/to.mp4" >&2
  exit 1
fi

mkdir -p "${NLVS_ROOT}/results" "${NLVS_ROOT}/logs"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="${NLVS_ROOT}/results/vcu_decode_bench_${TS}.json"

echo "Probing stack..."
bash "${NLVS_ROOT}/kv260/board/probe_vcu_hls.sh" | tee "${NLVS_ROOT}/logs/probe_vcu_hls_${TS}.log"

echo ""
echo "Benchmark decode backends on ${VIDEO}"
"${PYTHON}" "${NLVS_ROOT}/scripts/benchmark_video_decode.py" \
  --video "${VIDEO}" \
  --backends opencv gstreamer gstreamer_vcu \
  -o "${OUT}"

echo "JSON: ${OUT}"
