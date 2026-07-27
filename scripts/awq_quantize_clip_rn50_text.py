#!/usr/bin/env python3
"""
awq_quantize_clip_rn50_text.py — AWQ INT4 for CLIP RN50 text encoder.

Reduces ARM text encoder RAM vs full FP32 RN50.pt (~244 MB → ~80 MB).

Run on WSL/PC (no Docker required):
    cd /home/tienc/thesis-project
  python scripts/awq_quantize_clip_rn50_text.py

Output:
    exported_models/clip_rn50_text_awq_int4/clip_text_awq.pt

Then enable in config:
    engine.clip_text_awq_path: exported_models/clip_rn50_text_awq_int4/
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_AWQ = ROOT / "scripts" / "awq_quantize_clip_text.py"
_spec = importlib.util.spec_from_file_location("awq_clip_text", _AWQ)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
run_awq_clip_text = _mod.run_awq_clip_text

MODEL_NAME = "RN50"
PRETRAINED = "openai"
DEFAULT_OUT = "exported_models/clip_rn50_text_awq_int4"


def main() -> None:
    p = argparse.ArgumentParser(description="AWQ INT4 for CLIP RN50 text encoder")
    p.add_argument("--output", default=DEFAULT_OUT)
    p.add_argument("--n_calib", type=int, default=200)
    p.add_argument("--cache_dir", default="./model_cache")
    args = p.parse_args()

    run_awq_clip_text(
        model_name=MODEL_NAME,
        pretrained=PRETRAINED,
        output_dir=args.output,
        n_calib=args.n_calib,
    )

    print("\nNext: uncomment in config/kria_clip_blip1_safe.yaml:")
    print(f"  clip_text_awq_path: {args.output}/")


if __name__ == "__main__":
    main()
