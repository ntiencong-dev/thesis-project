"""
reranker_filip.py — Stage-2 FILIP token-level CLIP reranker (Option B).

See Prototype/src/reranker_filip.py for architecture notes.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import cv2
import numpy as np

from .reranker import RerankResult

logger = logging.getLogger(__name__)


class FILIPReranker:
    """Stage-2 reranker using FILIP token-level CLIP matching."""

    DEFAULT_ALPHA: float = 0.6

    def __init__(
        self,
        engine,
        alpha: float = DEFAULT_ALPHA,
        n_frames: int = 5,
        normalize_filip: bool = True,
    ) -> None:
        self._engine = engine
        self.alpha = alpha
        self.n_frames = n_frames
        self.normalize_filip = normalize_filip

        if not (
            hasattr(engine, "encode_frames_tokens")
            and hasattr(engine, "encode_text_tokens")
        ):
            raise AttributeError(
                "FILIPReranker requires encode_frames_tokens() and "
                "encode_text_tokens() on the engine (PCEngine or KriaEngine)."
            )

        logger.info(
            "[FILIPReranker] alpha=%.2f n_frames=%d normalize=%s",
            alpha,
            n_frames,
            normalize_filip,
        )

    def rerank(
        self,
        candidates: list,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[RerankResult]:
        if not candidates:
            return []

        text_tokens_batch, text_mask_batch = self._engine.encode_text_tokens(query)
        text_tokens = text_tokens_batch[0]
        text_mask = text_mask_batch[0]
        valid_text = text_tokens[text_mask]
        if valid_text.shape[0] == 0:
            logger.warning("[FILIPReranker] No valid text tokens for query: %r", query)
            valid_text = text_tokens[:1]

        filip_scores: List[float] = []
        for cand in candidates:
            filip_scores.append(self._score_candidate(cand, valid_text))

        filip_arr = np.array(filip_scores, dtype=np.float32)
        if self.normalize_filip and np.ptp(filip_arr) > 1e-8:
            filip_arr = (filip_arr - filip_arr.min()) / np.ptp(filip_arr)

        scored: list = []
        for cand, filip_s in zip(candidates, filip_arr.tolist()):
            combined = self.alpha * cand.score + (1.0 - self.alpha) * filip_s
            scored.append((combined, cand.score, filip_s, cand))

        scored.sort(key=lambda x: -x[0])
        if top_k is not None:
            scored = scored[:top_k]

        return [
            RerankResult(
                score=combined,
                cosine_score=cosine,
                blip_score=filip_s,
                video_id=cand.video_id,
                video_path=cand.video_path,
                start_time=cand.start_time,
                end_time=cand.end_time,
                rank=i + 1,
                absolute_start=getattr(cand, "absolute_start", 0.0),
                absolute_end=getattr(cand, "absolute_end", 0.0),
            )
            for i, (combined, cosine, filip_s, cand) in enumerate(scored)
        ]

    def _score_candidate(self, cand, valid_text_tokens: np.ndarray) -> float:
        frames = self._sample_frames(cand.video_path, cand.start_time, cand.end_time)
        if not frames:
            return 0.0

        patch_tokens = self._engine.encode_frames_tokens(frames)
        n, p, h = patch_tokens.shape
        all_patches = patch_tokens.reshape(n * p, h).astype(np.float32)

        patch_norms = np.linalg.norm(all_patches, axis=1, keepdims=True)
        patch_norms = np.where(patch_norms < 1e-8, 1.0, patch_norms)
        all_patches = all_patches / patch_norms

        text_norms = np.linalg.norm(valid_text_tokens, axis=1, keepdims=True)
        text_norms = np.where(text_norms < 1e-8, 1.0, text_norms)
        valid_text_tokens = valid_text_tokens / text_norms

        dot_matrix = valid_text_tokens @ all_patches.T
        max_per_text = dot_matrix.max(axis=1)
        return float(max_per_text.mean())

    def _sample_frames(
        self,
        video_path: str,
        start_time: float,
        end_time: float,
    ) -> List[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.warning("[FILIPReranker] Cannot open: %s", video_path)
            return []

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n_total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = n_total / fps if n_total > 0 else (end_time - start_time)
        t1 = min(end_time, duration)

        n = self.n_frames
        if n == 1:
            timestamps = [(start_time + t1) / 2.0]
        else:
            step = (t1 - start_time) / max(n - 1, 1)
            timestamps = [start_time + i * step for i in range(n)]

        frames: List[np.ndarray] = []
        for t in timestamps:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
        cap.release()
        return frames
