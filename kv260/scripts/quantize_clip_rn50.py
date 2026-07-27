"""
scripts/quantize_clip_rn50.py
--------------------------------
Post-Training Quantization (PTQ INT8) cho CLIP RN50 visual encoder.
Chiến lược tối ưu cho Kria KV260:
- CNN Backbone (ResNet stem + layers 1-4) -> Chạy trên DPU (INT8)
- AttentionPool2d + L2 Normalization -> Chạy trên CPU (FP32)

Calib / export are separate runs (Vitis AI 3.0). AdaQuant optional via --fast_finetune.
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

MODEL_NAME = "RN50"
PRETRAINED = "openai"
CALIB_NPY = Path("exported_models/calibration_frames_clip.npy")
OUTPUT_DIR = Path("quantized/rn50")
BATCH_SIZE = 1
INPUT_SHAPE = (1, 3, 224, 224)
DPU_TARGET = "DPUCZDX8G_ISA1_B4096"
ADAQUANT_PARAM = "param.pth"


def get_device() -> torch.device:
    forced = os.environ.get("NLVS_QUANT_DEVICE", "").strip().lower()
    if forced in ("cpu", "cuda"):
        return torch.device(forced)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def stem_forward(v: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """OpenCLIP RN50 stem — use act1/2/3; never x.type(...) (inserts CPU nndct_cast)."""
    x = v.act1(v.bn1(v.conv1(x)))
    x = v.act2(v.bn2(v.conv2(x)))
    x = v.act3(v.bn3(v.conv3(x)))
    x = v.avgpool(x)
    return x


class CLIPVisualDPUWrapper(nn.Module):
    """
    Conv trunk only (stem + layer1..4). Output: [B, 2048, 7, 7].
    Matches CLIPVisionTrunkWrapper in scripts/clip_common.py.
    """

    def __init__(self, visual: nn.Module) -> None:
        super().__init__()
        self.visual = visual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.visual
        x = stem_forward(v, x)
        x = v.layer1(x)
        x = v.layer2(x)
        x = v.layer3(x)
        x = v.layer4(x)
        return x


def _load_components(output_dir: Path):
    try:
        import open_clip
    except ImportError as exc:
        raise ImportError("Run: pip install open-clip-torch -q") from exc

    log.info("Loading CLIP %s (%s) ...", MODEL_NAME, PRETRAINED)
    model, _, _ = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, cache_dir="./model_cache"
    )
    model.eval().cpu()

    output_dir.mkdir(parents=True, exist_ok=True)
    cpu_pool_path = output_dir / "clip_rn50_attnpool.pt"
    attnpool_sd = model.visual.attnpool.state_dict()
    torch.save(attnpool_sd, cpu_pool_path)
    log.info("Exported AttentionPool2d (CPU) to %s", cpu_pool_path)

    # Detach attnpool from wrapper.visual — quantizer moves wrapper to GPU and
    # would drag the shared module to CUDA while DPU features stay on CPU.
    cpu_pool = copy.deepcopy(model.visual.attnpool).cpu().eval()

    wrapper = CLIPVisualDPUWrapper(model.visual).cpu().eval()
    return wrapper, cpu_pool


def _make_quantizer(quant_mode: str, wrapper: nn.Module, output_dir: Path, device: torch.device, no_hw_target: bool):
    from pytorch_nndct.apis import torch_quantizer

    dummy_input = torch.randn(*INPUT_SHAPE, device=device)
    hw_target = None if no_hw_target else DPU_TARGET
    log.info(
        "torch_quantizer mode=%s device=%s target=%s out=%s",
        quant_mode, device, hw_target or "none", output_dir,
    )
    return torch_quantizer(
        quant_mode=quant_mode,
        module=wrapper,
        input_args=(dummy_input,),
        output_dir=str(output_dir),
        device=device,
        target=hw_target,
    )


def _load_adaquant_if_present(quantizer, output_dir: Path) -> bool:
    param_path = output_dir / ADAQUANT_PARAM
    if not param_path.is_file():
        return False
    quantizer.processor.quantizer.fast_finetuned = True
    quantizer.load_ft_param()
    log.info("Loaded AdaQuant parameters from %s", param_path)
    return True


def run_calibration(output_dir: Path, *, fast_finetune: bool, no_hw_target: bool) -> None:
    if not CALIB_NPY.is_file():
        raise FileNotFoundError(f"Calibration NPY not found: {CALIB_NPY}")

    device = get_device()
    wrapper, _ = _load_components(output_dir)

    calib_np = np.load(str(CALIB_NPY))
    n_calib = int(os.environ.get("NLVS_CALIB_N", "200"))
    calib_tensor = torch.from_numpy(calib_np[:n_calib]).to(device)
    log.info("Calibration frames: %d on %s", n_calib, device)

    quantizer = _make_quantizer("calib", wrapper, output_dir, device, no_hw_target)
    quant_model = quantizer.quant_model

    def forward_only(run_model, data_tensor):
        run_model.eval()
        with torch.no_grad():
            for i in range(len(data_tensor)):
                run_model(data_tensor[i : i + 1])
        return 0.0, 0.0, 0.0

    if fast_finetune:
        ft_cap = int(os.environ.get("NLVS_ADAQUANT_N", str(n_calib)))
        ft_len = min(ft_cap, n_calib)
        log.info("AdaQuant fast_finetune on %d frames ...", ft_len)
        quantizer.fast_finetune(forward_only, (quant_model, calib_tensor[:ft_len]))

    log.info("PTQ calibration forward pass (%d frames) ...", n_calib)
    with torch.no_grad():
        for i in range(0, n_calib, BATCH_SIZE):
            batch = calib_tensor[i : i + BATCH_SIZE]
            quant_model(batch)

    quantizer.export_quant_config()
    log.info("Calibration done → %s", output_dir)


def run_export(output_dir: Path, *, no_hw_target: bool) -> None:
    device = get_device()
    wrapper, cpu_pool = _load_components(output_dir)

    quantizer = _make_quantizer("test", wrapper, output_dir, device, no_hw_target)
    _load_adaquant_if_present(quantizer, output_dir)

    dummy_input = torch.randn(*INPUT_SHAPE, device=device)
    with torch.no_grad():
        quantizer.quant_model(dummy_input)

    quantizer.export_xmodel(output_dir=str(output_dir), deploy_check=True)

    ref_npy = Path("exported_models/clip_visual_fp32_ref_rn50.npy")
    ref_pv = Path("exported_models/clip_ref_pixel_values_rn50.npy")
    if ref_npy.is_file() and ref_pv.is_file():
        fp32_ref = np.load(str(ref_npy))
        pv_batch = torch.from_numpy(np.load(str(ref_pv))).to(device)
        int8_outs = []
        with torch.no_grad():
            for i in range(pv_batch.shape[0]):
                int8_outs.append(quantizer.quant_model(pv_batch[i : i + 1]))
        dpu_features = torch.cat(int8_outs, dim=0).float().cpu()
        cpu_pool.cpu().eval()
        with torch.no_grad():
            final_out = cpu_pool(dpu_features)
        final_out = F.normalize(final_out, dim=-1).numpy()
        cos_sims = (fp32_ref * final_out).sum(axis=1)
        mean_sim = float(cos_sims.mean())
        min_sim = float(cos_sims.min())
        log.info("  Mean cosine sim (INT8 DPU + FP32 CPU vs Full FP32): %.4f", mean_sim)
        log.info("  Min  cosine sim: %.4f", min_sim)
        stats = {
            "mean_cosine_sim": mean_sim,
            "min_cosine_sim": min_sim,
            "threshold": 0.90,
            "passed": mean_sim >= 0.90,
        }
        (output_dir / "quant_info.json").write_text(
            __import__("json").dumps(stats, indent=2)
        )
        if mean_sim < 0.90:
            raise RuntimeError(f"Quality check failed — cosine {mean_sim:.4f} < 0.90")
        log.info("  Quality check passed.")
    else:
        log.warning("FP32 reference not found — skipping quality check.")

    log.info("Export done → %s", output_dir)


def build_fp32_reference(output_dir: Path) -> None:
    try:
        import open_clip
    except ImportError as exc:
        raise ImportError("Run: pip install open-clip-torch -q") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    model, _, _ = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, cache_dir="./model_cache"
    )
    model.eval()

    if CALIB_NPY.exists():
        pv = torch.from_numpy(np.load(str(CALIB_NPY))[:32])
    else:
        pv = torch.randn(32, 3, 224, 224)

    with torch.no_grad():
        fp32_embs = model.visual(pv)
        fp32_embs = F.normalize(fp32_embs.float(), dim=-1).numpy()

    np.save(str(output_dir / "clip_visual_fp32_ref_rn50.npy"), fp32_embs)
    np.save(str(output_dir / "clip_ref_pixel_values_rn50.npy"), pv.numpy())
    log.info("FP32 reference saved → %s", output_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="PTQ INT8 — CLIP RN50 (CNN on DPU)")
    p.add_argument("--step", choices=["calib", "export", "ref", "all"], default="all")
    p.add_argument("--output-dir", default=str(OUTPUT_DIR))
    p.add_argument(
        "--no-fast-finetune",
        action="store_true",
        help="Plain PTQ only (skip AdaQuant fast_finetune during calib)",
    )
    p.add_argument(
        "--no-hw-target",
        action="store_true",
        help="Calibrate without DPU hw target (often better cosine; compile still uses arch.json)",
    )
    args = p.parse_args()
    out = Path(args.output_dir)

    if args.step in ("ref", "all"):
        build_fp32_reference(Path("exported_models"))
    if args.step in ("calib", "all"):
        run_calibration(
            out,
            fast_finetune=not args.no_fast_finetune,
            no_hw_target=args.no_hw_target,
        )
    if args.step in ("export", "all"):
        run_export(out, no_hw_target=args.no_hw_target)
