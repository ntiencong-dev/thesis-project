#!/usr/bin/env bash
# One-shot prune + verify for thesis-project. Logs everything under logs/
set -euo pipefail
ROOT="/home/tienc/thesis-project"
DIAG="/home/tienc/clip_rn50_diag"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_DIR="$ROOT/logs/prune_${TS}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG_DIR/prune.log"; }

log "=== VERIFY USER CLAIMS ==="

log "--- clip_rn50_diag trunk artifacts ---"
{
  ls -lah "$DIAG/cursor/compiled_trunk/" 2>&1 || true
  ls -lah "$DIAG/cursor/results/quantize_trunk/" 2>&1 || true
  if [ -f "$DIAG/cursor/results/metrics.json" ]; then
    head -40 "$DIAG/cursor/results/metrics.json"
  else
    echo "MISSING: metrics.json"
  fi
} | tee "$LOG_DIR/verify_clip_rn50_diag.txt"

log "--- docker vitis images ---"
docker images 2>&1 | tee "$LOG_DIR/verify_docker_images.txt" || log "docker not available in this shell"

log "--- BEFORE sizes ---"
du -sh "$ROOT" "$ROOT"/* 2>/dev/null | sort -hr | tee "$LOG_DIR/before_du.txt"

log "=== PRUNE RUNTIME / CACHE DATA ==="
for d in qdrant_storage segments local_qdrant_db; do
  if [ -e "$ROOT/$d" ]; then
    log "REMOVE $d"
    rm -rf "$ROOT/$d"
  fi
done

log "=== PRUNE OLD RN50 ARTIFACTS (canonical: clip_rn50_diag) ==="
for f in \
  "$ROOT/quantized/rn50/CLIPVisualDPUWrapper_int.xmodel" \
  "$ROOT/quantized/rn50/CLIPVisualDPUWrapper.py" \
  "$ROOT/quantized/CLIPVisualWrapper.py" \
  "$ROOT/quantized/quant_info.json"; do
  if [ -e "$f" ]; then
    log "REMOVE $(basename "$f")"
    rm -f "$f"
  fi
done

log "=== SYNC AdaQuant RN50 deploy bundle from clip_rn50_diag ==="
mkdir -p "$ROOT/quantized/rn50/compiled"
if [ -f "$DIAG/cursor/compiled_trunk/clip_trunk.xmodel" ]; then
  cp -f "$DIAG/cursor/compiled_trunk/clip_trunk.xmodel" "$ROOT/quantized/rn50/compiled/clip_rn50.xmodel"
  log "COPIED clip_trunk.xmodel -> quantized/rn50/compiled/clip_rn50.xmodel"
else
  log "WARN: missing $DIAG/cursor/compiled_trunk/clip_trunk.xmodel"
fi
for src in \
  "$DIAG/cursor/results/quantize_trunk/param.pth" \
  "$DIAG/cursor/results/quantize_trunk/Quant_info.json"; do
  if [ -f "$src" ]; then
    cp -f "$src" "$ROOT/quantized/rn50/"
    log "COPIED $(basename "$src")"
  fi
done
for attnpool in \
  "$DIAG/cursor/results/quantize_trunk/clip_rn50_attnpool.pt" \
  "$DIAG/quantized/rn50/clip_rn50_attnpool.pt" \
  "$ROOT/quantized/rn50/clip_rn50_attnpool.pt"; do
  if [ -f "$attnpool" ]; then
    cp -f "$attnpool" "$ROOT/quantized/rn50/clip_rn50_attnpool.pt"
    log "COPIED attnpool from $attnpool"
    break
  fi
done

log "=== PRUNE exported_models refs (keep AWQ BERT only) ==="
for f in "$ROOT/exported_models"/*.npy; do
  [ -e "$f" ] || continue
  log "REMOVE $(basename "$f")"
  rm -f "$f"
done

log "=== PRUNE kv260 vendored pydeps ==="
if [ -d "$ROOT/kv260/.pydeps" ]; then
  log "REMOVE kv260/.pydeps"
  rm -rf "$ROOT/kv260/.pydeps"
fi

log "=== PRUNE root clutter ==="
for f in \
  app.py windows_capture_server.py test_nlvs.py test_clip_shapes.py \
  prepare_calib_data.py diem_nhan_y_tuong.txt "=1.7.0" .coverage \
  smartcam_arch.json kv260_arch.json nlvs_kv260_agent_blueprint.md \
  Dockerfile; do
  if [ -e "$ROOT/$f" ]; then
    log "REMOVE $f"
    rm -f "$ROOT/$f"
  fi
done
for d in compiled_vlm calib_images arch skill; do
  if [ -d "$ROOT/$d" ]; then
    log "REMOVE dir $d"
    rm -rf "$ROOT/$d"
  fi
done

log "=== MOVE docs to docs/archive ==="
mkdir -p "$ROOT/docs/archive"
for f in THESIS_DIRECTION_PROPOSAL.md RN50_HYBRID_IMPLEMENTATION.md; do
  if [ -f "$ROOT/$f" ]; then
    mv -f "$ROOT/$f" "$ROOT/docs/archive/"
    log "ARCHIVE $f"
  fi
done

log "=== RECREATE host-quantize symlink ==="
ln -sfn "$DIAG" "$ROOT/host-quantize"

log "=== ENSURE logs dir + session pointer ==="
mkdir -p "$ROOT/logs"
ln -sfn "$LOG_DIR" "$ROOT/logs/latest"
echo "$TS" > "$ROOT/logs/.latest_session"

log "--- AFTER sizes ---"
du -sh "$ROOT" "$ROOT"/* 2>/dev/null | sort -hr | tee "$LOG_DIR/after_du.txt"

log "=== PRUNE COMPLETE ==="
log "Log directory: $LOG_DIR"
