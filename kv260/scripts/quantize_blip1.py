"""
scripts/quantize_blip1.py
--------------------------
Post-Training Quantization BLIP-1 visual encoder with vai_q_pytorch.

Requires:
  exported_models/calibration_frames_blip1.npy
  HuggingFace cache: Salesforce/blip-itm-base-coco

Output:
  quantized/blip1/BlipVisionModel_int.xmodel
  quantized/blip1/blip1_vision_proj.pt
  quantized/blip1/quant_info.json
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import time
from pathlib import Path

import sys

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import numpy as np
import torch
import torch.nn as nn

from blip_quant_common import (
    cosine_rows,
    itc_embeddings_from_vision,
    load_patched_blip,
    load_vision_proj,
    patches_from_vision,
    vision_output_tensor,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

CALIB_NPY = Path("exported_models/calibration_frames_blip1.npy")
OUTPUT_DIR = Path("quantized/blip1")
BATCH_SIZE = 1
INPUT_SHAPE = (1, 3, 384, 384)


def get_device() -> torch.device:
    forced = os.environ.get("NLVS_QUANT_DEVICE", "").strip().lower()
    if forced in ("cpu", "cuda"):
        return torch.device(forced)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model(output_dir: Path) -> nn.Module:
    vision, proj_path = load_patched_blip(output_dir)
    log.info("Exported vision_proj to %s", proj_path)
    log.info(
        "BLIP-1 patched vision_model loaded. Params: %d M",
        sum(p.numel() for p in vision.parameters()) // 1_000_000,
    )
    return vision


def build_fp32_reference(output_dir: Path, ref_dir: Path, n_ref: int = 32) -> None:
    """FP32 ITC embeddings using the same XIR-patched vision graph as PTQ."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    if not CALIB_NPY.is_file():
        log.warning("Calibration NPY missing — skipping BLIP-1 FP32 reference")
        return

    vision, proj_path = load_patched_blip(output_dir)
    vision_proj = load_vision_proj(proj_path)
    pv = torch.from_numpy(np.load(str(CALIB_NPY))[:n_ref])
    emb = itc_embeddings_from_vision(vision, vision_proj, pv, torch.device("cpu"))

    np.save(str(ref_dir / "blip1_visual_fp32_ref.npy"), emb)
    np.save(str(ref_dir / "blip1_ref_pixel_values.npy"), pv.numpy())
    log.info("BLIP-1 patched FP32 ref saved shape=%s", emb.shape)


def run_calibration(output_dir: Path) -> None:
    try:
        from pytorch_nndct.apis import torch_quantizer
    except ImportError:
        raise ImportError("Must run inside Vitis AI Docker with conda activate vitis-ai-pytorch")

    output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    model = _load_model(output_dir)

    calib_np = np.load(str(CALIB_NPY))
    n_calib = int(os.environ.get("NLVS_CALIB_N", "200"))
    calib_tensor = torch.from_numpy(calib_np[:n_calib]).to(device)
    log.info("Using %d calibration frames on %s", n_calib, device)

    dummy_input = torch.randn(*INPUT_SHAPE, device=device)
    quantizer = torch_quantizer(
        quant_mode="calib",
        module=model,
        input_args=(dummy_input,),
        output_dir=str(output_dir),
        device=device,
        quant_config_file=None,
    )
    quant_model = quantizer.quant_model

    log.info("Running calibration (%d frames, batch=%d) ...", n_calib, BATCH_SIZE)
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(calib_tensor), BATCH_SIZE):
            quant_model(calib_tensor[i : i + BATCH_SIZE])
            if i % (BATCH_SIZE * 5) == 0:
                log.info("  %d / %d frames", i, n_calib)
    log.info("Calibration done in %.1f s", time.perf_counter() - t0)
    quantizer.export_quant_config()
    log.info("Quant config saved -> %s/", output_dir)


def _require_calib_artifacts(output_dir: Path) -> None:
    bias = output_dir / "bias_corr.pth"
    if not bias.is_file():
        raise FileNotFoundError(
            f"Missing {bias} — run calib first:\n"
            f"  python kv260/scripts/quantize_blip1.py --step calib --output-dir {output_dir}"
        )


def run_export(output_dir: Path) -> None:
    try:
        from pytorch_nndct.apis import torch_quantizer
    except ImportError:
        raise ImportError("Must run inside Vitis AI Docker with conda activate vitis-ai-pytorch")

    output_dir.mkdir(parents=True, exist_ok=True)
    _require_calib_artifacts(output_dir)
    device = get_device()
    model = _load_model(output_dir)
    fp32_model = copy.deepcopy(model).cpu().eval()
    vision_proj = load_vision_proj(output_dir / "blip1_vision_proj.pt")

    dummy_input = torch.randn(*INPUT_SHAPE, device=device)
    log.info("Setting up quantizer (mode=test/export) device=%s ...", device)
    quantizer = torch_quantizer(
        quant_mode="test",
        module=model,
        input_args=(dummy_input,),
        output_dir=str(output_dir),
        device=device,
    )
    quant_model = quantizer.quant_model
    quant_model.eval()

    ref_pv = Path("exported_models/blip1_ref_pixel_values.npy")
    if not ref_pv.is_file() and CALIB_NPY.is_file():
        build_fp32_reference(output_dir, Path("exported_models"))
        ref_pv = Path("exported_models/blip1_ref_pixel_values.npy")

    if ref_pv.is_file():
        log.info("Quality check vs patched FP32 reference (before xmodel export) ...")
        pv_batch = torch.from_numpy(np.load(str(ref_pv)))
        fp32_patches = patches_from_vision(fp32_model, pv_batch, torch.device("cpu"))
        int8_patches = patches_from_vision(quant_model, pv_batch, device)

        cls_cos = cosine_rows(
            fp32_patches[:, 0, :].numpy(),
            int8_patches[:, 0, :].numpy(),
        )
        fp32_emb = itc_embeddings_from_vision(
            fp32_model, vision_proj, pv_batch, torch.device("cpu")
        )
        int8_emb = itc_embeddings_from_vision(
            quant_model, vision_proj, pv_batch, device
        )
        emb_cos = cosine_rows(fp32_emb, int8_emb)

        log.info("  CLS patch cosine (INT8 vs patched FP32): mean=%.4f  min=%.4f", cls_cos.mean(), cls_cos.min())
        log.info("  ITC embedding cosine (INT8 vs patched FP32): mean=%.4f  min=%.4f", emb_cos.mean(), emb_cos.min())
        passed = float(emb_cos.mean()) >= 0.90
        log.info("  Quality: %s", "PASS" if passed else "WARN — recalibrate")
        stats = {
            "cls_patch_mean_cosine": float(cls_cos.mean()),
            "cls_patch_min_cosine": float(cls_cos.min()),
            "mean_cosine_sim": float(emb_cos.mean()),
            "min_cosine_sim": float(emb_cos.min()),
            "threshold": 0.90,
            "passed": passed,
        }
        (output_dir / "quant_info.json").write_text(json.dumps(stats, indent=2))
    else:
        log.warning("Reference pixel values not found — skipping quality check")

    with torch.no_grad():
        quant_out = quant_model(dummy_input)
    log.info("Output shape: %s", list(vision_output_tensor(quant_out).shape))

    log.info("Exporting xmodel ...")
    quantizer.export_xmodel(output_dir=str(output_dir), deploy_check=True)

    xmodel_files = list(output_dir.glob("*.xmodel"))
    if not xmodel_files:
        raise RuntimeError("No .xmodel produced — check Vitis AI logs above.")
    for f in xmodel_files:
        log.info("Produced: %s  (%.1f MB)", f, f.stat().st_size / 1e6)

    log.info("=== Done. Next: bash kv260/host/compile_xmodels.sh ===")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--step", choices=["ref", "calib", "export", "all"], default="all")
    p.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = p.parse_args()
    out = Path(args.output_dir)
    ref_dir = Path("exported_models")

    if args.step in ("ref", "all"):
        build_fp32_reference(out, ref_dir)
    if args.step in ("calib", "all"):
        run_calibration(out)
    if args.step in ("export", "all"):
        run_export(out)
