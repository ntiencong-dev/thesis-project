#!/usr/bin/env bash
# Restore kv260-benchmark-b4096 after SmartCam / VCU testing.
set -euo pipefail
if [[ "$(id -u)" -ne 0 ]]; then
  echo "Re-run with sudo: sudo bash $0" >&2
  exit 1
fi
xmutil unloadapp 2>/dev/null || true
xmutil loadapp kv260-benchmark-b4096
xmutil listapps
echo "Restored kv260-benchmark-b4096 (Route A DPU)."
