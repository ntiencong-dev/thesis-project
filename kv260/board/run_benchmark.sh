#!/usr/bin/env bash
# Run a single benchmark on KV260.
#
# Usage:
#   source kv260/board/setup_env.sh
#   bash kv260/board/run_benchmark.sh baseline
#   bash kv260/board/run_benchmark.sh rn50
#   bash kv260/board/run_benchmark.sh hybrid
#   bash kv260/board/run_benchmark.sh vision
#   bash kv260/board/run_benchmark.sh attnpool_ablation [video.mp4]
#   bash kv260/board/run_benchmark.sh p3 [video.mp4]

set -euo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"

# shellcheck disable=SC1091
source "${NLVS_ROOT}/kv260/board/setup_env.sh"

PRESET="${1:-baseline}"
OUT_DIR="${NLVS_ROOT}/results"
mkdir -p "${OUT_DIR}"

BENCH="${NLVS_ROOT}/kv260/scripts/benchmark_kria.py"
if [[ ! -f "${BENCH}" ]]; then
  BENCH="${NLVS_ROOT}/benchmark_kria.py"
fi

case "${PRESET}" in
  baseline)
    "${PYTHON}" "${NLVS_ROOT}/scripts/benchmark_kria.py" \
      --config config/kria_blip1.yaml \
      -o "${OUT_DIR}/kria_baseline.json"
    ;;
  rn50)
    "${PYTHON}" "${NLVS_ROOT}/scripts/benchmark_kria.py" \
      --config config/kria_clip_rn50.yaml \
      -o "${OUT_DIR}/kria_rn50.json"
    ;;
  hybrid|solution_b)
    "${PYTHON}" "${NLVS_ROOT}/scripts/benchmark_kria.py" \
      --config config/kria_clip_blip1.yaml \
      -o "${OUT_DIR}/kria_hybrid.json"
    ;;
  route_a|safe)
    "${PYTHON}" "${NLVS_ROOT}/scripts/benchmark_kria.py" \
      --config config/kria_clip_blip1_safe.yaml \
      -o "${OUT_DIR}/kria_route_a.json"
    ;;
  filip)
    "${PYTHON}" "${NLVS_ROOT}/scripts/benchmark_kria.py" \
      --config config/kria_filip_rn50.yaml \
      -o "${OUT_DIR}/kria_filip.json"
    ;;
  vision|dpu)
    "${PYTHON}" "${BENCH}" --mode vision --compare-vision \
      -o "${OUT_DIR}/kria_vision_dpu.json"
    ;;
  attnpool|attnpool_ablation|attnpool-ablation)
    shift || true
    exec bash "${NLVS_ROOT}/kv260/board/run_attnpool_ablation.sh" "$@"
    ;;
  p3|e2e_p3|peak)
    shift || true
    exec bash "${NLVS_ROOT}/kv260/board/run_e2e_p3_bench.sh" "$@"
    ;;
  *)
    echo "Unknown preset: ${PRESET}"
    echo "Use: baseline | rn50 | hybrid | route_a | filip | vision | attnpool_ablation | p3"
    exit 1
    ;;
esac

echo "Results in ${OUT_DIR}/"
