"""Shared BLIP-1 vision helpers for PTQ (patched graph must match calib + ref)."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAME = "Salesforce/blip-itm-base-coco"


def apply_xir_patches(blip) -> None:
    """Static-shape forwards required for Vitis AI XIR / DPU export (batch=1)."""
    from typing import Optional, Tuple as TypingTuple

    def _bf_blip_embeddings_forward(self, pixel_values: torch.FloatTensor, **kwargs) -> torch.Tensor:
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values)
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2).contiguous()

        class_embeds = self.class_embedding.view(1, 1, -1).to(target_dtype)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)

        pos_emb = self.position_embedding[:, : embeddings.size(1), :].to(target_dtype)
        embeddings = embeddings + pos_emb
        return embeddings

    blip.vision_model.embeddings.forward = types.MethodType(
        _bf_blip_embeddings_forward, blip.vision_model.embeddings
    )

    def _bf_blip_attn_forward(
        self,
        hidden_states: torch.Tensor,
        head_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = False,
    ) -> TypingTuple[torch.Tensor, Optional[torch.Tensor], Optional[TypingTuple[torch.Tensor]]]:
        tgt_len = hidden_states.size(1)
        embed_dim = self.embed_dim

        mixed_qkv = self.qkv(hidden_states)
        mixed_qkv = mixed_qkv.view(1, tgt_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).contiguous()

        query_states, key_states, value_states = mixed_qkv[0], mixed_qkv[1], mixed_qkv[2]

        attention_scores = torch.matmul(query_states, key_states.transpose(2, 3))
        attention_scores = attention_scores * self.scale
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)

        if head_mask is not None:
            attention_probs = attention_probs * head_mask

        context_layer = torch.matmul(attention_probs, value_states).permute(0, 2, 1, 3).contiguous()
        context_layer = context_layer.view(1, tgt_len, embed_dim)

        output = self.projection(context_layer)
        return (output, attention_probs) if output_attentions else (output, None)

    for layer in blip.vision_model.encoder.layers:
        layer.self_attn.forward = types.MethodType(_bf_blip_attn_forward, layer.self_attn)


def vision_output_tensor(out) -> torch.Tensor:
    """Return patch sequence [B, 577, 768] from HF BaseModelOutput or NNDCT tuple."""
    if isinstance(out, tuple):
        first = out[0]
        if isinstance(first, torch.Tensor) and first.ndim == 3:
            return first
        if len(out) > 1 and isinstance(out[1], torch.Tensor) and out[1].ndim == 2:
            return out[1].unsqueeze(1)
    if isinstance(out, torch.Tensor):
        if out.ndim == 2:
            return out.unsqueeze(1)
        return out
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    raise TypeError(f"Unexpected vision output type: {type(out)}")


def load_vision_proj(proj_path: Path) -> nn.Linear:
    sd = torch.load(str(proj_path), map_location="cpu")
    in_features = sd["weight"].shape[1]
    out_features = sd["weight"].shape[0]
    proj = nn.Linear(in_features, out_features)
    proj.load_state_dict(sd)
    return proj.eval()


@torch.no_grad()
def patches_from_vision(vision_model: nn.Module, pixel_values: torch.Tensor, device: torch.device) -> torch.Tensor:
    outs = []
    for i in range(pixel_values.shape[0]):
        out = vision_model(pixel_values[i : i + 1].to(device))
        outs.append(vision_output_tensor(out))
    return torch.cat(outs, dim=0).float().cpu()


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    denom = np.maximum(denom, 1e-12)
    return (a * b).sum(axis=1) / denom


@torch.no_grad()
def itc_embeddings_from_vision(
    vision_model: nn.Module,
    vision_proj: nn.Linear,
    pixel_values: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """INT8 or FP32 patched vision_model → L2-normalised 256d ITC vectors."""
    patches = patches_from_vision(vision_model, pixel_values, device)
    cls_feat = patches[:, 0, :]
    emb = F.normalize(vision_proj(cls_feat).float(), dim=-1)
    return emb.numpy()


def load_patched_blip(output_dir: Path):
    from transformers import BlipForImageTextRetrieval

    blip = BlipForImageTextRetrieval.from_pretrained(MODEL_NAME)
    blip.eval().cpu()
    apply_xir_patches(blip)

    output_dir.mkdir(parents=True, exist_ok=True)
    proj_path = output_dir / "blip1_vision_proj.pt"
    torch.save(blip.vision_proj.state_dict(), proj_path)

    vision = blip.vision_model
    vision.eval()
    return vision, proj_path
