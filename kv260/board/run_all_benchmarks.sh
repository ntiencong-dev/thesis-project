#!/usr/bin/env bash
# Full thesis benchmark suite on KV260.
#
#   source kv260/board/setup_env.sh
#   bash kv260/board/run_all_benchmarks.sh

set -euo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"

# shellcheck disable=SC1091
source "${NLVS_ROOT}/kv260/board/setup_env.sh"

BENCH="${NLVS_ROOT}/kv260/scripts/benchmark_kria.py"
[[ -f "${BENCH}" ]] || BENCH="${NLVS_ROOT}/benchmark_kria.py"

OUT="${NLVS_ROOT}/results/kria_thesis_compare.json"
mkdir -p "${NLVS_ROOT}/results"

echo "=== [1/3] DPU vision compare (RN50 trunk vs BLIP-1 ViT) ==="
"${PYTHON}" "${BENCH}" --mode vision --compare-vision \
  -o "${NLVS_ROOT}/results/kria_vision_dpu.json"

echo "=== [2/3] Pipeline smoke test (xmodel load) ==="
"${PYTHON}" "${NLVS_ROOT}/kv260/board/smoke_test_dpu.py" || true

echo "=== [3/3] Thesis config comparison ==="
"${PYTHON}" "${BENCH}" --compare thesis -o "${OUT}"

echo ""
echo "All benchmarks done."
echo "  results/kria_vision_dpu.json"
echo "  results/kria_thesis_compare.json"
