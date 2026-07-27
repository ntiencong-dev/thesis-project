#!/usr/bin/env python3
"""Smoke-test DPU xmodels on KV260 (VART load + one inference)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent.parent.parent, here.parent.parent]:
        if (p / "quantized").exists() or (p / "src").exists():
            return p
    return here.parent.parent.parent


def preprocess_clip(frame_bgr: np.ndarray, size: int) -> np.ndarray:
    import cv2

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    x = rgb.astype(np.float32) / 255.0
    return ((x - CLIP_MEAN) / CLIP_STD)[np.newaxis, ...]


def test_xmodel(label: str, xmodel_path: Path, frame_size: int) -> bool:
    print(f"\n--- {label} ---")
    print(f"  path: {xmodel_path}")
    if not xmodel_path.is_file():
        print("  FAIL: file not found")
        return False

    try:
        import xir
        import vart
    except ImportError as exc:
        print(f"  FAIL: VART not available ({exc})")
        return False

    t0 = time.perf_counter()
    graph = xir.Graph.deserialize(str(xmodel_path))
    root = graph.get_root_subgraph()
    dpu_subs = [
        s for s in root.get_children()
        if s.has_attr("device") and s.get_attr("device").upper() == "DPU"
    ]
    if not dpu_subs:
        print("  FAIL: no DPU subgraph")
        return False

    runner = vart.Runner.create_runner(dpu_subs[0], "run")
    load_ms = (time.perf_counter() - t0) * 1000.0

    in_t = runner.get_input_tensors()[0]
    out_t = runner.get_output_tensors()[0]
    in_shape = tuple(in_t.dims)
    out_shape = tuple(out_t.dims)
    scale = 2 ** in_t.get_attr("fix_point")

    frame = np.random.randint(0, 255, (frame_size, frame_size, 3), dtype=np.uint8)
    inp = preprocess_clip(frame, frame_size)
    if inp.shape != in_shape and len(in_shape) == 4 and in_shape[1] == 3:
        inp = np.transpose(inp, (0, 3, 1, 2))
    inp_q = (inp * scale).astype(np.int8)
    out_q = np.empty(out_shape, dtype=np.int8, order="C")

    t0 = time.perf_counter()
    job = runner.execute_async([inp_q], [out_q])
    runner.wait(job)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    print(f"  OK: load={load_ms:.0f}ms infer={infer_ms:.1f}ms")
    print(f"  DPU subgraphs: {len(dpu_subs)}")
    print(f"  in={in_shape} out={out_shape}")
    return True


def test_attnpool(attnpool_path: Path) -> bool:
    print("\n--- CLIP RN50 CPU AttentionPool ---")
    print(f"  path: {attnpool_path}")
    if not attnpool_path.is_file():
        print("  FAIL: file not found")
        return False
    try:
        import torch
        sd = torch.load(str(attnpool_path), map_location="cpu")
        print(f"  OK: {len(sd)} tensors loaded")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL: {exc}")
        return False


def main() -> int:
    p = argparse.ArgumentParser(description="KV260 DPU xmodel smoke test")
    p.add_argument("--rn50-only", action="store_true")
    p.add_argument("--blip1-only", action="store_true")
    args = p.parse_args()

    root = repo_root()
    print(f"Repo root: {root}")

    rn50_candidates = [
        root / "quantized/rn50/compiled/clip_rn50.xmodel",
        root / "quantized/rn50/CLIPVisualDPUWrapper_int.xmodel",
    ]
    blip1_candidates = [
        root / "quantized/blip1/compiled/blip1_vision.xmodel",
        root / "quantized/blip1/BlipVisionModel_int.xmodel",
    ]
    attnpool = root / "quantized/rn50/clip_rn50_attnpool.pt"

    def pick(cands: list[Path]) -> Path:
        for c in cands:
            if c.is_file():
                return c
        return cands[-1]

    ok = True
    if not args.blip1_only:
        ok &= test_xmodel("CLIP RN50 DPU trunk", pick(rn50_candidates), 224)
        ok &= test_attnpool(attnpool)
    if not args.rn50_only:
        ok &= test_xmodel("BLIP-1 ViT DPU", pick(blip1_candidates), 384)

    print("\n" + ("ALL PASS" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
