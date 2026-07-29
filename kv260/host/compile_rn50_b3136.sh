#!/usr/bin/env bash
# Compile CLIP RN50 AdaQuant INT xmodel for kv260-smartcam (DPU B3136).
# Run inside Vitis AI Docker with vitis-ai-pytorch conda env.
#
#   docker exec -it blip1_compile bash -lc \
#     'cd /workspace/clip_rn50_diag/cursor && bash compile_b3136_smartcam.sh'
#
# Then copy to thesis (or run from cursor repo):
#   cp compiled_trunk_b3136/clip_trunk_b3136.xmodel \
#      /project/quantized/rn50/compiled/clip_rn50_b3136.xmodel

set -euo pipefail

CURSOR="${CLIP_RN50_CURSOR:-/workspace/clip_rn50_diag/cursor}"
THESIS="${THESIS_PROJECT:-/project}"

if [[ -f "${CURSOR}/compile_b3136_smartcam.sh" ]]; then
  bash "${CURSOR}/compile_b3136_smartcam.sh"
else
  echo "ERROR: ${CURSOR}/compile_b3136_smartcam.sh not found" >&2
  exit 1
fi

SRC="${CURSOR}/compiled_trunk_b3136/clip_trunk_b3136.xmodel"
DST="${THESIS}/quantized/rn50/compiled/clip_rn50_b3136.xmodel"
if [[ -d "${THESIS}/quantized/rn50/compiled" && -f "${SRC}" ]]; then
  cp "${SRC}" "${DST}"
  cp "${CURSOR}/compiled_trunk_b3136/meta.json" \
    "${THESIS}/quantized/rn50/compiled/clip_rn50_b3136.meta.json" 2>/dev/null || true
  echo "Synced → ${DST}"
fi
