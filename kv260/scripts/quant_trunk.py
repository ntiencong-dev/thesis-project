"""
PTQ calibration / test / xmodel export for CLIP RN50 conv trunk (DPU subgraph).

Each successful step can write a checkpoint via --save_checkpoint <name>.
"""

import argparse
import os
import random
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from pytorch_nndct.apis import torch_quantizer
from torch.utils.data import DataLoader, Dataset

from checkpoint_utils import save_checkpoint, save_metrics
from clip_common import (
    CALIB_DIR,
    CLIP_MEAN,
    CLIP_STD,
    DPU_TARGET,
    INPUT_SIZE,
    RESULTS_DIR,
    CLIPVisionTrunkWrapper,
    ensure_dirs,
    dataloader_pin_memory,
    get_device,
    load_clip_visual,
    load_image_paths,
)

QUANT_DIR = os.path.join(RESULTS_DIR, "quantize_trunk")
ADAQUANT_PARAM = os.path.join(QUANT_DIR, "param.pth")


class CalibImageDataset(Dataset):
    def __init__(
        self,
        image_dir: str,
        subset_len: int = None,
        sample_method: str = "sequential",
        paths: list = None,
        seed: int = 42,
    ):
        if paths is not None:
            self.paths = list(paths)
        else:
            self.paths = load_image_paths(image_dir)
            if not self.paths:
                raise RuntimeError(f"No images in {image_dir}")
            if subset_len is not None:
                subset_len = min(subset_len, len(self.paths))
                if sample_method == "random":
                    rng = random.Random(seed)
                    self.paths = rng.sample(self.paths, subset_len)
                else:
                    self.paths = self.paths[:subset_len]

        self.transform = T.Compose([
            T.Resize(INPUT_SIZE, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(INPUT_SIZE),
            T.ToTensor(),
            T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)


def build_dataloader(
    image_dir,
    batch_size,
    subset_len,
    shuffle=False,
    sample_method="sequential",
    paths=None,
    seed=42,
    num_workers=6,
):
    ds = CalibImageDataset(
        image_dir, subset_len=subset_len, sample_method=sample_method,
        paths=paths, seed=seed,
    )
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=dataloader_pin_memory(),
    )


@torch.no_grad()
def evaluate_trunk_cosine(quant_model, data_loader, device, float_cache_path):
    if not os.path.isfile(float_cache_path):
        print(f"[WARN] Float trunk cache not found: {float_cache_path}")
        return None

    cache = torch.load(float_cache_path, map_location="cpu")
    float_feats = cache["features"]
    cached_paths = cache.get("paths")
    quant_model.eval().to(device)

    if cached_paths is not None:
        if list(data_loader.dataset.paths) != list(cached_paths):
            print("[ERROR] Eval image list does not match float_trunk_features.pt")
            return None

    cosines = []
    idx = 0
    for images in data_loader:
        images = images.to(device)
        q_feat = quant_model(images).flatten(1).cpu()
        b = q_feat.shape[0]
        f_feat = float_feats[idx: idx + b]
        idx += b
        if q_feat.shape[1] != f_feat.shape[1]:
            print(f"[ERROR] Feature dim mismatch: quant={q_feat.shape[1]} float={f_feat.shape[1]}")
            return None
        q_norm = q_feat / (q_feat.norm(dim=-1, keepdim=True) + 1e-8)
        f_norm = f_feat / (f_feat.norm(dim=-1, keepdim=True) + 1e-8)
        cosines.extend((q_norm * f_norm).sum(dim=-1).tolist())

    mean_cos = float(np.mean(cosines))
    min_cos = float(min(cosines))
    print(f"Trunk cosine vs float: mean={mean_cos:.4f}  min={min_cos:.4f}")
    return mean_cos, min_cos


@torch.no_grad()
def save_float_trunk_cache(model, data_loader, device, out_path):
    model.eval().to(device)
    feats = []
    for images in data_loader:
        feats.append(model(images.to(device)).flatten(1).cpu())
    features = torch.cat(feats, dim=0)
    torch.save(
        {
            "features": features,
            "num_images": features.shape[0],
            "paths": list(data_loader.dataset.paths),
            "feature_dim": features.shape[1],
        },
        out_path,
    )
    print(f"Saved float trunk cache: {out_path}  shape={tuple(features.shape)}")


def quantization(args):
    ensure_dirs()
    device = get_device(require_cuda=True)
    os.makedirs(QUANT_DIR, exist_ok=True)

    visual, _ = load_clip_visual(device)
    model = CLIPVisionTrunkWrapper(visual).cpu().eval()

    batch_size = args.batch_size
    subset_len = args.subset_len
    deploy = args.deploy
    hw_target = None if args.no_hw_target else DPU_TARGET

    if args.quant_mode != "test" and deploy:
        deploy = False
        print("[WARN] --deploy only valid with --quant_mode test")

    if deploy and (batch_size != 1 or subset_len != 1):
        print("[WARN] Export xmodel: forcing batch_size=1, subset_len=1")
        batch_size = 1
        subset_len = 1

    input_tensor = torch.randn([batch_size, 3, INPUT_SIZE, INPUT_SIZE])
    float_cache = os.path.join(QUANT_DIR, "float_trunk_features.pt")

    if args.inspect:
        from pytorch_nndct.apis import Inspector
        Inspector(DPU_TARGET).inspect(model, (input_tensor,), device, QUANT_DIR, 2, None)
        sys.exit(0)

    if args.quant_mode == "float":
        loader = build_dataloader(
            args.data_dir, batch_size, subset_len,
            sample_method="sequential", seed=args.eval_seed,
            num_workers=args.num_workers,
        )
        if args.save_float_cache:
            save_float_trunk_cache(model.to(device), loader, device, float_cache)
            if args.save_checkpoint:
                save_checkpoint(args.save_checkpoint)
        return

    quantizer = torch_quantizer(
        args.quant_mode, model, (input_tensor,),
        device=device, output_dir=QUANT_DIR, target=hw_target,
    )
    quant_model = quantizer.quant_model

    eval_paths = None
    if args.quant_mode == "test" and os.path.isfile(float_cache):
        cached = torch.load(float_cache, map_location="cpu")
        eval_paths = cached.get("paths")
        if eval_paths is not None:
            subset_len = len(eval_paths)
            print(f"[INFO] Using {subset_len} images from float_trunk_features.pt for eval")

    calib_sample = "random" if args.quant_mode == "calib" else "sequential"
    loader = build_dataloader(
        args.data_dir, batch_size, subset_len,
        sample_method=calib_sample, seed=args.eval_seed,
        paths=eval_paths, num_workers=args.num_workers,
    )

    def forward_only(run_model, run_loader, run_device):
        """AdaQuant callback — signature must match Vitis run_fn(*run_args) unpacking."""
        run_model.eval()
        for batch in run_loader:
            run_model(batch.to(run_device))
        return 0.0, 0.0, 0.0

    if args.fast_finetune:
        if args.quant_mode == "calib":
            ft_len = min(args.fast_finetune_subset, subset_len or args.fast_finetune_subset)
            ft_loader = build_dataloader(
                args.data_dir, batch_size, ft_len,
                sample_method="random", seed=args.eval_seed,
                num_workers=args.num_workers,
            )
            quantizer.fast_finetune(forward_only, (quant_model, ft_loader, device))
        elif args.quant_mode == "test":
            if not os.path.isfile(ADAQUANT_PARAM):
                print(f"[ERROR] AdaQuant param missing: {ADAQUANT_PARAM}")
                print("        Run: quant_trunk.py --quant_mode calib --fast_finetune")
                sys.exit(1)
            # Required when calib and test are separate processes (Vitis AI 3.0)
            quantizer.processor.quantizer.fast_finetuned = True
            quantizer.load_ft_param()
            print("[INFO] Loaded AdaQuant finetune parameters.")

    if args.quant_mode == "calib":
        for images in loader:
            quant_model(images.to(device))
        quantizer.export_quant_config()
        print("Calibration done. Quant config exported.")
        if args.save_checkpoint:
            save_checkpoint(args.save_checkpoint)
        return

    if args.quant_mode == "test":
        for images in loader:
            quant_model(images.to(device))

        result = evaluate_trunk_cosine(quant_model, loader, device, float_cache)
        if result is not None:
            mean_cos, min_cos = result
            tag = "ptq_test"
            if args.fast_finetune:
                tag = "adaquant_test"
            save_metrics({
                tag: {"mean_cosine": mean_cos, "min_cosine": min_cos,
                      "subset_len": subset_len, "hw_target": hw_target or "none"},
            })

        if deploy:
            quantizer.export_xmodel(deploy_check=False)
            print(f"xmodel exported under {QUANT_DIR}/")

        if args.save_checkpoint:
            save_checkpoint(args.save_checkpoint)
        return


def main():
    parser = argparse.ArgumentParser(description="Quantize CLIP RN50 conv trunk for KV260 DPU")
    parser.add_argument("--data_dir", default=CALIB_DIR)
    parser.add_argument("--quant_mode", default="calib", choices=["float", "calib", "test"])
    parser.add_argument("--subset_len", type=int, default=2000)
    default_bs = 32 if torch.cuda.is_available() else 16
    if "BATCH_SIZE" in os.environ:
        default_bs = int(os.environ["BATCH_SIZE"])
    parser.add_argument("--batch_size", type=int, default=default_bs)
    parser.add_argument("--num_workers", type=int, default=6,
                        help="DataLoader workers (use 0 if Docker shm is small)")
    parser.add_argument("--fast_finetune", action="store_true")
    parser.add_argument("--fast_finetune_subset", type=int, default=2000,
                        help="Images for AdaQuant finetune phase (can be < --subset_len)")
    parser.add_argument("--no_hw_target", action="store_true",
                        help="Calibrate without DPU hardware-aware target (often better accuracy)")
    parser.add_argument("--deploy", action="store_true")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--save_float_cache", action="store_true")
    parser.add_argument("--save_checkpoint", type=str, default="",
                        help="Checkpoint name to save on success, e.g. ptq_calib")
    parser.add_argument("--eval_seed", type=int, default=42)
    args = parser.parse_args()

    target_msg = "none" if args.no_hw_target else DPU_TARGET
    dev = get_device(require_cuda=True)
    print(f"=== quant_trunk | device={dev} | mode={args.quant_mode} | target={target_msg} | "
          f"subset={args.subset_len} | batch={args.batch_size} ===")
    quantization(args)


if __name__ == "__main__":
    main()
