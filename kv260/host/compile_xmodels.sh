#!/usr/bin/env bash
# Compile INT8 xmodels for KV260 DPU (DPUCZDX8G_ISA1_B4096).
# Run inside Vitis AI Docker after quantization.
#
#   bash kv260/host/compile_xmodels.sh
#
# NOTE: vai_c_xir needs a *compiler* arch.json ({"target": "DPUCZDX8G_ISA1_B4096"}),
# NOT the full smartcam_arch.json from xdputil query on the board.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${REPO_ROOT}"

if [[ -f "${REPO_ROOT}/kv260/board.env" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/kv260/board.env"
fi

resolve_compiler_arch() {
  local candidates=(
    "/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json"
    "${REPO_ROOT}/arch/kv260_arch.json"
    "${REPO_ROOT}/kv260/arch.json"
    "${REPO_ROOT}/arch.json"
  )
  local path
  for path in "${candidates[@]}"; do
    if [[ -f "${path}" ]]; then
      echo "${path}"
      return 0
    fi
  done

  local fallback="${REPO_ROOT}/kv260/compile_arch.json"
  printf '%s\n' '{"target": "DPUCZDX8G_ISA1_B4096"}' > "${fallback}"
  echo "${fallback}"
}

ARCH="$(resolve_compiler_arch)"

find_xmodel() {
  local dir="$1"
  local found
  found="$(find "${dir}" -maxdepth 1 -name '*_int.xmodel' 2>/dev/null | head -1)"
  if [[ -z "${found}" ]]; then
    found="$(find "${dir}" -maxdepth 1 -name '*.xmodel' ! -path '*/compiled/*' 2>/dev/null | head -1)"
  fi
  echo "${found}"
}

compile_one() {
  local name="$1"
  local src_dir="$2"
  local out_dir="$3"
  local out_name="$4"

  local xmodel
  xmodel="$(find_xmodel "${src_dir}")"
  if [[ -z "${xmodel}" ]]; then
    echo "[SKIP] No xmodel in ${src_dir}"
    return 0
  fi

  mkdir -p "${out_dir}"
  rm -f "${out_dir}"/*.xmodel "${out_dir}"/meta.json "${out_dir}"/md5sum.txt 2>/dev/null || true

  echo "------------------------------------------------------------"
  echo "Compiling ${name}"
  echo "  Input : ${xmodel}"
  echo "  Arch  : ${ARCH}"
  echo "  Output: ${out_dir}/${out_name}.xmodel"
  echo "------------------------------------------------------------"

  # Long flags — required by vai_c_xir in Vitis AI 3.x (short -x/-a often fails).
  if ! vai_c_xir \
    --xmodel "${xmodel}" \
    --arch "${ARCH}" \
    --output_dir "${out_dir}" \
    --net_name "${out_name}"; then
    echo "[FAIL] vai_c_xir exited non-zero for ${name}"
    return 1
  fi

  local compiled="${out_dir}/${out_name}.xmodel"
  if [[ ! -f "${compiled}" ]]; then
    compiled="$(find "${out_dir}" -maxdepth 1 -name '*.xmodel' | head -1)"
  fi
  if [[ -n "${compiled}" && -f "${compiled}" ]]; then
    echo "[OK] ${compiled} ($(du -h "${compiled}" | cut -f1))"
  else
    echo "[FAIL] No compiled xmodel in ${out_dir}"
    return 1
  fi
}

if ! command -v vai_c_xir &>/dev/null; then
  echo "ERROR: vai_c_xir not found. Activate Vitis AI conda env."
  exit 1
fi

echo "Compiler arch: ${ARCH}"
if grep -q '"kernels"' "${ARCH}" 2>/dev/null; then
  echo "WARN: ${ARCH} looks like xdputil smartcam output, not a compiler arch."
  echo "      Use arch/kv260_arch.json or /opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json"
  exit 1
fi

FAIL=0
compile_one "CLIP RN50 trunk" \
  "${REPO_ROOT}/quantized/rn50" \
  "${REPO_ROOT}/quantized/rn50/compiled" \
  "clip_rn50" || FAIL=1

compile_one "BLIP-1 ViT vision" \
  "${REPO_ROOT}/quantized/blip1" \
  "${REPO_ROOT}/quantized/blip1/compiled" \
  "blip1_vision" || FAIL=1

echo ""
if [[ "${FAIL}" -eq 0 ]]; then
  echo "Compile finished."
else
  echo "Compile finished with errors."
fi
echo "Prefer compiled paths in config YAML:"
echo "  quantized/rn50/compiled/clip_rn50.xmodel"
echo "  quantized/blip1/compiled/blip1_vision.xmodel"
echo ""
echo "Next: bash kv260/rsync_to_board.sh"
exit "${FAIL}"
