#!/usr/bin/env bash
# Finish interrupted prune — safe to re-run. Logs to logs/finish_prune_<ts>/
set -euo pipefail
ROOT="/home/tienc/thesis-project"
DIAG="/home/tienc/clip_rn50_diag"
PROTO="/home/tienc/Prototype"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_DIR="$ROOT/logs/finish_prune_${TS}"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/run.log") 2>&1

echo "=== finish_prune ${TS} ==="

# Symlink quant pipeline (not copied — stays external)
ln -sfn "$DIAG" "$ROOT/host-quantize"

# attnpool weights (CPU FP32, ~57 MB)
for src in \
  "$PROTO/quantized/rn50/clip_rn50_attnpool.pt" \
  "$DIAG/quantized/rn50/clip_rn50_attnpool.pt"; do
  if [ -f "$src" ]; then
    cp -f "$src" "$ROOT/quantized/rn50/clip_rn50_attnpool.pt"
    echo "COPIED attnpool from $src"
    break
  fi
done

# BLIP AWQ weights
AWQ_SRC="$PROTO/exported_models/blip1_bert_awq_int4/blip1_text_awq.pt"
AWQ_DST="$ROOT/exported_models/blip1_bert_awq_int4/blip1_text_awq.pt"
if [ -f "$AWQ_SRC" ] && [ ! -f "$AWQ_DST" ]; then
  cp -f "$AWQ_SRC" "$AWQ_DST"
  echo "COPIED blip1_text_awq.pt"
fi

# Remove vendored pydeps (not needed at runtime on board)
rm -rf "$ROOT/kv260/.pydeps"

# Root clutter
rm -f "$ROOT/windows_capture_server.py" "$ROOT/test_nlvs.py" "$ROOT/test_clip_shapes.py" \
  "$ROOT/prepare_calib_data.py" "$ROOT/diem_nhan_y_tuong.txt" "$ROOT/=1.7.0" \
  "$ROOT/.coverage" "$ROOT/smartcam_arch.json" "$ROOT/kv260_arch.json" \
  "$ROOT/nlvs_kv260_agent_blueprint.md" "$ROOT/Dockerfile" "$ROOT/THESIS_DIRECTION_PROPOSAL.md"
rm -rf "$ROOT/compiled_vlm" "$ROOT/calib_images" "$ROOT/arch" "$ROOT/skill"

# Runtime data (regenerated on board)
rm -rf "$ROOT/qdrant_storage" "$ROOT/segments" "$ROOT/local_qdrant_db"

# Optional: remove large test video (tests skip if missing)
# rm -f "$ROOT/data/fi003.mp4"

# param.pth is host-only quant artifact — not needed on board
# Keep in repo for re-quant; exclude from rsync via kv260/MANIFEST.txt

ln -sfn "$LOG_DIR" "$ROOT/logs/latest"
du -sh "$ROOT" "$ROOT"/* 2>/dev/null | sort -hr | tee "$LOG_DIR/after_du.txt"
echo "DONE — log: $LOG_DIR"
