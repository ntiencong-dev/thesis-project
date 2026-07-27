#!/usr/bin/env python3
"""Build FP32 reference embeddings for quantization quality checks."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_clip_rn50_ref(out_dir: Path, calib_npy: Path, n: int = 32) -> None:
    import open_clip

    out_dir.mkdir(parents=True, exist_ok=True)
    model, _, _ = open_clip.create_model_and_transforms(
        "RN50", pretrained="openai", cache_dir=str(repo_root() / "model_cache")
    )
    model.eval()
    if calib_npy.is_file():
        pv = torch.from_numpy(np.load(str(calib_npy))[:n])
    else:
        pv = torch.randn(n, 3, 224, 224)
    with torch.no_grad():
        emb = model.visual(pv)
        emb = F.normalize(emb.float(), dim=-1).numpy()
    np.save(str(out_dir / "clip_visual_fp32_ref_rn50.npy"), emb)
    np.save(str(out_dir / "clip_ref_pixel_values_rn50.npy"), pv.numpy())
    log.info("CLIP RN50 ref: %s shape=%s", out_dir / "clip_visual_fp32_ref_rn50.npy", emb.shape)


def build_blip1_ref(out_dir: Path, calib_npy: Path, n: int = 32) -> None:
    import sys

    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    from blip_quant_common import itc_embeddings_from_vision, load_patched_blip, load_vision_proj

    out_dir.mkdir(parents=True, exist_ok=True)
    quant_dir = repo_root() / "quantized" / "blip1"
    if calib_npy.is_file():
        pv = torch.from_numpy(np.load(str(calib_npy))[:n])
    else:
        pv = torch.randn(n, 3, 384, 384)

    vision, proj_path = load_patched_blip(quant_dir)
    vision_proj = load_vision_proj(proj_path)
    emb = itc_embeddings_from_vision(vision, vision_proj, pv, torch.device("cpu"))

    np.save(str(out_dir / "blip1_visual_fp32_ref.npy"), emb)
    np.save(str(out_dir / "blip1_ref_pixel_values.npy"), pv.numpy())
    log.info("BLIP-1 patched ref: %s shape=%s", out_dir / "blip1_visual_fp32_ref.npy", emb.shape)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--clip", action="store_true")
    p.add_argument("--blip1", action="store_true")
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    if args.all:
        args.clip = args.blip1 = True
    if not args.clip and not args.blip1:
        args.all = True
        args.clip = args.blip1 = True

    root = repo_root()
    out = root / "exported_models"
    if args.clip:
        build_clip_rn50_ref(out, out / "calibration_frames_clip.npy")
    if args.blip1:
        build_blip1_ref(out, out / "calibration_frames_blip1.npy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
