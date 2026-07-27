"""
engines/pc_engine.py — PC backend: CLIP via open_clip (PyTorch).

Used for FILIP stage-2 research and PC ablation vs BLIP ITM.
"""

from __future__ import annotations

from typing import List, Union

import numpy as np

from .base_engine import InferenceEngine
from ..feature_extractor import CLIPFeatureExtractor


class PCEngine(InferenceEngine):
    """CLIP ViT/RN50 on PC — delegates to CLIPFeatureExtractor."""

    def __init__(self, engine_cfg: dict) -> None:
        self._extractor = CLIPFeatureExtractor(
            model_name=engine_cfg.get("model_name", "ViT-B-16"),
            pretrained=engine_cfg.get("pretrained", "openai"),
            device=engine_cfg.get("device", None),
            batch_size=engine_cfg.get("batch_size", 32),
        )

    @property
    def embed_dim(self) -> int:
        return self._extractor.EMBED_DIM

    def encode_frames(self, frames_bgr: List[np.ndarray]) -> np.ndarray:
        return self._extractor.encode_frames(frames_bgr)

    def encode_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        return self._extractor.encode_text(texts)

    def encode_frames_tokens(self, frames_bgr: List[np.ndarray]) -> np.ndarray:
        return self._extractor.encode_frames_tokens(frames_bgr)

    def encode_text_tokens(self, texts: Union[str, List[str]]) -> tuple:
        return self._extractor.encode_text_tokens(texts)
