#!/usr/bin/env python3
"""
Build calibration .npy tensors for CLIP RN50 (224) and BLIP-1 (384) PTQ.

Usage (from NLVS repo root):
  python kv260/scripts/prepare_calib_npy.py --check --min-images 200
  python kv260/scripts/prepare_calib_npy.py --build-all
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def list_images(calib_dir: Path, max_images: int) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    paths = sorted(
        p for p in calib_dir.rglob("*")
        if p.suffix.lower() in exts and p.is_file()
    )
    return paths[:max_images]


def load_bgr(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Cannot read {path}")
    return img


def preprocess_clip(bgr: np.ndarray, size: int) -> np.ndarray:
    import cv2

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    x = rgb.astype(np.float32) / 255.0
    x = (x - CLIP_MEAN) / CLIP_STD
    return np.transpose(x, (2, 0, 1))  # CHW


def preprocess_blip(bgr: np.ndarray, size: int = 384) -> np.ndarray:
    import cv2

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    x = rgb.astype(np.float32) / 255.0
    # BlipProcessor / BlipImageProcessor uses CLIP normalization (not ImageNet).
    x = (x - CLIP_MEAN) / CLIP_STD
    return np.transpose(x, (2, 0, 1))


def build_npy(
    calib_dir: Path,
    out_path: Path,
    preprocess_fn,
    max_images: int,
) -> int:
    paths = list_images(calib_dir, max_images)
    if not paths:
        raise FileNotFoundError(f"No images in {calib_dir}")

    tensors = [preprocess_fn(load_bgr(p)) for p in paths]
    arr = np.stack(tensors, axis=0).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), arr)
    log.info("Saved %s shape=%s (%d frames)", out_path, arr.shape, len(paths))
    return len(paths)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--calib-dir", type=str, default="kv260/datasets")
    p.add_argument("--max-images", type=int, default=500)
    p.add_argument("--min-images", type=int, default=200)
    p.add_argument("--check", action="store_true")
    p.add_argument("--build-clip", action="store_true")
    p.add_argument("--build-blip1", action="store_true")
    p.add_argument("--build-all", action="store_true")
    args = p.parse_args()

    root = repo_root()
    calib_dir = root / args.calib_dir
    paths = list_images(calib_dir, args.max_images)

    if args.check:
        print(f"calib_dir: {calib_dir}")
        print(f"images: {len(paths)} (min recommended: {args.min_images})")
        if len(paths) < args.min_images:
            print("WARN: below recommended count")
            return 1
        print("OK")
        return 0

    if args.build_all:
        args.build_clip = args.build_blip1 = True

    if not (args.build_clip or args.build_blip1):
        p.print_help()
        return 1

    out_dir = root / "exported_models"
    if args.build_clip:
        build_npy(
            calib_dir,
            out_dir / "calibration_frames_clip.npy",
            lambda b: preprocess_clip(b, 224),
            args.max_images,
        )
    if args.build_blip1:
        build_npy(
            calib_dir,
            out_dir / "calibration_frames_blip1.npy",
            preprocess_blip,
            args.max_images,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
