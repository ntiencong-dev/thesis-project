#!/usr/bin/env bash
# Run inside Vitis AI 3.0 Docker (host). Quantizes CLIP RN50 + BLIP-1 vision encoders.
#
#   docker run -v $(pwd):/workspace -it xilinx/vitis-ai-pytorch-cpu:ubuntu2004-3.0.0.106 bash
#   conda activate vitis-ai-pytorch
#   cd /workspace && bash kv260/host/run_quantize_pipeline.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${REPO_ROOT}"

export NLVS_CALIB_N="${NLVS_CALIB_N:-200}"

echo "=== [1/4] Prepare calibration NPY ==="
python kv260/scripts/prepare_calib_npy.py --build-all || {
  echo "WARN: prepare_calib_npy failed — ensure calib_images/ exists"
}

echo "=== [2/4] FP32 references (patched BLIP graph) ==="
python kv260/scripts/build_fp32_references.py --all || true
python kv260/scripts/quantize_blip1.py --step ref --output-dir quantized/blip1 || true

echo "=== [3/4] Quantize CLIP RN50 trunk ==="
python kv260/scripts/quantize_clip_rn50.py --step ref
python kv260/scripts/quantize_clip_rn50.py --step calib
python kv260/scripts/quantize_clip_rn50.py --step export

echo "=== [4/4] Quantize BLIP-1 vision ==="
python kv260/scripts/quantize_blip1.py --step calib --output-dir quantized/blip1
python kv260/scripts/quantize_blip1.py --step export --output-dir quantized/blip1

echo ""
echo "Quantization done. Next:"
echo "  bash kv260/host/compile_xmodels.sh"
