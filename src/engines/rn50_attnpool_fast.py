"""
rn50_attnpool_fast.py — NumPy AttentionPool2d for CLIP RN50 hybrid on ARM.

OpenCLIP torch AttentionPool2d is ~200 ms/frame on KV260 A53 (slow SDPA).
This module targets ~15–30 ms/frame via:
  - single-query attention (only token-0 output is used)
  - fused K/V GEMM
  - preallocated buffers
  - OpenBLAS multi-thread (optional)
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

_SPATIAL = 7
_SEQ_LEN = _SPATIAL * _SPATIAL + 1
_EMBED = 2048
_NUM_HEADS = 32
_HEAD_DIM = _EMBED // _NUM_HEADS


def _configure_blas_threads(num_threads: int = 4) -> None:
    """Allow OpenBLAS to use multiple A53 cores for GEMM."""
    val = str(max(1, num_threads))
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(key, val)


class RN50AttentionPoolFast:
    """Fused NumPy forward for CLIP RN50 AttentionPool2d."""

    def __init__(
        self,
        pos: np.ndarray,
        wq: np.ndarray,
        bq: np.ndarray,
        wk: np.ndarray,
        bk: np.ndarray,
        wv: np.ndarray,
        bv: np.ndarray,
        wc: np.ndarray,
        bc: np.ndarray,
        output_dim: int = 1024,
        blas_threads: int = 4,
    ) -> None:
        _configure_blas_threads(blas_threads)
        self.output_dim = output_dim
        self._scale = float(_HEAD_DIM**-0.5)

        self.pos = np.ascontiguousarray(pos, dtype=np.float32)
        self.wq = np.ascontiguousarray(wq, dtype=np.float32)
        self.bq = np.ascontiguousarray(bq, dtype=np.float32)
        self.wc = np.ascontiguousarray(wc[:output_dim], dtype=np.float32)
        self.bc = np.ascontiguousarray(bc[:output_dim], dtype=np.float32)

        # Fused K/V weights for one GEMM: (50,2048) @ (2048,4096)
        self.w_kv = np.ascontiguousarray(
            np.concatenate([wk, wv], axis=0), dtype=np.float32
        )
        self.b_kv = np.ascontiguousarray(
            np.concatenate([bk, bv], axis=0), dtype=np.float32
        )

        self._seq = np.zeros((_SEQ_LEN, _EMBED), dtype=np.float32)
        self._kv = np.zeros((_SEQ_LEN, _EMBED * 2), dtype=np.float32)
        self._k = np.zeros((_SEQ_LEN, _EMBED), dtype=np.float32)
        self._v = np.zeros((_SEQ_LEN, _EMBED), dtype=np.float32)
        self._hidden = np.zeros(_EMBED, dtype=np.float32)
        self._out = np.zeros(output_dim, dtype=np.float32)

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any], output_dim: int = 1024) -> RN50AttentionPoolFast:
        return cls(
            pos=_to_numpy(state["positional_embedding"]),
            wq=_to_numpy(state["q_proj.weight"]),
            bq=_to_numpy(state["q_proj.bias"]),
            wk=_to_numpy(state["k_proj.weight"]),
            bk=_to_numpy(state["k_proj.bias"]),
            wv=_to_numpy(state["v_proj.weight"]),
            bv=_to_numpy(state["v_proj.bias"]),
            wc=_to_numpy(state["c_proj.weight"]),
            bc=_to_numpy(state["c_proj.bias"]),
            output_dim=output_dim,
        )

    @classmethod
    def from_checkpoint(cls, path: str, output_dim: int = 1024) -> RN50AttentionPoolFast:
        import torch

        state = torch.load(path, map_location="cpu", weights_only=False)
        return cls.from_state_dict(state, output_dim=output_dim)

    def __call__(self, trunk: np.ndarray) -> np.ndarray:
        return self.forward(trunk)

    def forward(self, trunk: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        trunk : float32 (B, 2048, 7, 7) NCHW or (B, 7, 7, 2048) NHWC

        Returns
        -------
        (B, output_dim) L2-normalised float32
        """
        x = _to_nchw(trunk)
        batch = x.shape[0]
        outs = np.empty((batch, self.output_dim), dtype=np.float32)

        for bi in range(batch):
            outs[bi] = self._forward_one(x[bi])

        return outs

    def _forward_one(self, feat_nchw: np.ndarray) -> np.ndarray:
        """Single image (2048,7,7) → (output_dim,) unit vector."""
        seq = self._seq
        patches = feat_nchw.reshape(_EMBED, _SPATIAL * _SPATIAL).T
        seq[0] = patches.mean(axis=0)
        seq[1:] = patches
        seq += self.pos

        # Q from CLS token only; K/V from all tokens (fused GEMM)
        q = self.wq @ seq[0] + self.bq
        np.dot(seq, self.w_kv.T, out=self._kv)
        self._kv += self.b_kv
        k = self._kv[:, :_EMBED]
        v = self._kv[:, _EMBED:]

        # Batched over heads: (H, L, D)
        k_h = k.reshape(_SEQ_LEN, _NUM_HEADS, _HEAD_DIM).transpose(1, 0, 2)
        v_h = v.reshape(_SEQ_LEN, _NUM_HEADS, _HEAD_DIM).transpose(1, 0, 2)
        q_h = q.reshape(_NUM_HEADS, _HEAD_DIM)

        scores = np.matmul(k_h, q_h[:, :, None]).squeeze(-1) * self._scale
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)

        hidden = self._hidden
        attn_out = np.matmul(scores[:, None, :], v_h)  # (H, 1, D)
        hidden[:] = attn_out.reshape(_EMBED)

        out = self._out
        out[:] = self.wc @ hidden + self.bc
        norm = float(np.linalg.norm(out))
        if norm < 1e-8:
            return out
        out /= norm
        return out


def _to_numpy(t: Any) -> np.ndarray:
    if hasattr(t, "detach"):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def _to_nchw(trunk: np.ndarray) -> np.ndarray:
    if trunk.ndim != 4:
        raise ValueError(f"Expected 4D trunk, got {trunk.shape}")
    if trunk.shape[1] == _EMBED:
        return trunk.astype(np.float32, copy=False)
    if trunk.shape[-1] == _EMBED:
        return np.ascontiguousarray(trunk.transpose(0, 3, 1, 2))
    raise ValueError(f"Unexpected trunk layout: {trunk.shape}")


def torch_attnpool_forward(trunk: np.ndarray, pool: Any) -> np.ndarray:
    """Reference torch path (for tests / fallback)."""
    import torch
    import torch.nn.functional as F

    t = _to_nchw(trunk)
    t = torch.from_numpy(t)
    with torch.inference_mode():
        out = pool(t)
        out = F.normalize(out.float(), dim=-1)
    return out.numpy().astype(np.float32)


def load_torch_attnpool(path: str, embed_dim: int = 1024) -> Any:
    import torch
    from open_clip.modified_resnet import AttentionPool2d

    pool = AttentionPool2d(_SPATIAL, _EMBED, _NUM_HEADS, embed_dim)
    pool.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
    pool.eval()
    return pool
