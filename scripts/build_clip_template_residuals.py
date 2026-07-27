#!/usr/bin/env python3
"""
build_clip_template_residuals.py — offline Template Residual Ensemble (TRE) calib.

Approximates full multi-template CLIP encoding with ONE forward pass:

    e(q) ≈ normalize( encode(q) + Σ_j R_j )

where R_j = mean_q [ normalize(encode(T_j.format(q))) − normalize(encode(q)) ]

Run on WSL/PC (needs open_clip + RN50):
    cd /home/tienc/thesis-project
    venv/bin/python scripts/build_clip_template_residuals.py

Output:
    exported_models/clip_rn50_template_residuals.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.searcher import (  # noqa: E402
    _CLIP_TEMPLATES_ACTION,
    _CLIP_TEMPLATES_MINI,
    _CLIP_TEMPLATES_MINI_ACTION,
    _CLIP_TEMPLATES_VISUAL,
    _is_action_query,
)

DEFAULT_CALIB = [
    "a person walking near the entrance",
    "red car parked in the lot",
    "security camera footage of an empty corridor",
    "a man carrying a bag",
    "a woman climbing a fence",
    "delivery truck passing the gate",
    "someone running in the hallway",
    "a dog on a leash",
    "bicycle near the wall",
    "a person in a yellow jacket",
    "an empty parking lot at night",
    "footage of a man with a backpack",
    "dryer in the laundry room",
    "person opening a door",
    "two people talking near a door",
]


def _encode_batch(model, tokenizer, texts: list[str]) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    tokens = tokenizer(texts)
    with torch.inference_mode():
        embs = model.encode_text(tokens)
        embs = F.normalize(embs.float(), dim=-1)
    return embs.numpy().astype(np.float32)


def compute_residuals(
    model_name: str = "RN50",
    pretrained: str = "openai",
    calib_texts: list[str] | None = None,
) -> dict[str, np.ndarray]:
    import open_clip
    import torch

    texts = calib_texts or DEFAULT_CALIB
    model, _, _ = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, cache_dir="./model_cache"
    )
    if hasattr(model, "visual"):
        del model.visual
    model.eval()
    torch.set_num_threads(4)
    tokenizer = open_clip.get_tokenizer(model_name)

    base = _encode_batch(model, tokenizer, texts)

    def residuals_for(templates: list[str]) -> np.ndarray:
        mats = []
        for tmpl in templates:
            if tmpl == "{}":
                mats.append(np.zeros(base.shape[1], dtype=np.float32))
                continue
            ttexts = [tmpl.format(q) for q in texts]
            temb = _encode_batch(model, tokenizer, ttexts)
            delta = temb - base
            mats.append(delta.mean(axis=0).astype(np.float32))
        return np.stack(mats, axis=0)

    visual = residuals_for(_CLIP_TEMPLATES_VISUAL)
    mini = residuals_for(_CLIP_TEMPLATES_MINI)
    action = residuals_for(_CLIP_TEMPLATES_ACTION)
    mini_action = residuals_for(_CLIP_TEMPLATES_MINI_ACTION)

    return {
        "visual_residuals": visual,
        "mini_residuals": mini,
        "action_residuals": action,
        "mini_action_residuals": mini_action,
        "visual_templates": np.array(_CLIP_TEMPLATES_VISUAL, dtype=object),
        "mini_templates": np.array(_CLIP_TEMPLATES_MINI, dtype=object),
        "action_templates": np.array(_CLIP_TEMPLATES_ACTION, dtype=object),
        "mini_action_templates": np.array(_CLIP_TEMPLATES_MINI_ACTION, dtype=object),
        "model_name": np.array(model_name),
        "pretrained": np.array(pretrained),
        "n_calib": np.array(len(texts)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build CLIP template residual vectors")
    p.add_argument(
        "--output",
        default="exported_models/clip_rn50_template_residuals.npz",
    )
    p.add_argument("--model_name", default="RN50")
    p.add_argument("--pretrained", default="openai")
    args = p.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = compute_residuals(args.model_name, args.pretrained)
    np.savez_compressed(out, **data)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"  visual: {len(_CLIP_TEMPLATES_VISUAL)} residuals")
    print(f"  mini:   {len(_CLIP_TEMPLATES_MINI)} residuals")


if __name__ == "__main__":
    main()
