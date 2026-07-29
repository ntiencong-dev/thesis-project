"""
engines/kria_engine.py
-----------------------
Edge backend for AMD Kria KV260 (PetaLinux): vision encoders as .xmodel on
DPU B4096 via VART/XIR, text encoders on ARM Cortex-A53.

Supported visual backends (``engine.visual_mode``)
-------------------------------------------------
``rn50_hybrid`` — CLIP RN50 stage-1: DPU INT8 conv trunk + CPU AttentionPool → 1024d
``blip1``       — BLIP-1 ViT-B/16 baseline: DPU patches + CPU vision_proj → 256d ITC

MACRO (``engine.macro_pool: true``)
-----------------------------------
Keeps retrieval (RN50) and BLIP-1 DPU runners alive for dual-model reranking
(Solution B — not yet wired in configs).

Text encoding priority
----------------------
BLIP-1: ``awq_bert_path`` → AWQ BERT on ARM
RN50:   ``text_model_name`` + FP32 open_clip on ARM (default RN50/openai)
"""

from __future__ import annotations

import logging
import os
from typing import List, Union

import numpy as np

from .base_engine import InferenceEngine
from .rn50_attnpool_fast import RN50AttentionPoolFast, load_torch_attnpool, torch_attnpool_forward
from .model_lifecycle import BLIP1, RETRIEVAL, DpuExclusiveRunner

logger = logging.getLogger(__name__)

# ITC embedding dims per Kria visual backend
_VISUAL_MODE_DIMS = {
    "rn50_hybrid": 1024,
    "blip1":       256,
}


class MacroRunnerPool:
    """
    MACRO: keep retrieval + BLIP-1 DPU runners alive in DDR across queries.

    Usage::
        pool = MacroRunnerPool(retrieval_xmodel="...", blip1_xmodel="...", ...)
        stage1 = pool.run_vision(MacroRunnerPool.RETRIEVAL, frames_int8)
        blip1  = pool.run_vision(MacroRunnerPool.BLIP1, frames_int8)
    """

    RETRIEVAL = "retrieval"
    BLIP1     = "blip1"

    def __init__(
        self,
        retrieval_xmodel: str,
        blip1_xmodel: str,
        vart,
        xir,
        device_id: int = 0,
    ) -> None:
        import logging
        self._log = logging.getLogger(__name__)
        self._vart = vart
        self._xir  = xir

        # VART runners hold dangling refs to XIR subgraphs; keep graphs alive.
        self._xir_graphs: list = []

        self._log.info("[MacroRunnerPool] Preloading retrieval (RN50) runner...")
        self._retrieval_runner = self._load_runner(retrieval_xmodel, device_id)

        self._log.info("[MacroRunnerPool] Preloading BLIP-1 runner...")
        self._blip1_runner = self._load_runner(blip1_xmodel, device_id)

        self._log.info("[MacroRunnerPool] Both DPU runners active — MACRO ready.")

    def run_vision(self, model_key: str, frames_int8: np.ndarray) -> np.ndarray:
        """
        Run DPU inference without reloading weights.

        Parameters
        ----------
        model_key  : ``MacroRunnerPool.RETRIEVAL`` or ``MacroRunnerPool.BLIP1``
        frames_int8: (N, H, W, C) INT8 NHWC tensor
        """
        runner = (
            self._retrieval_runner if model_key == self.RETRIEVAL else self._blip1_runner
        )
        return self._dpu_infer(runner, frames_int8)

    def _dpu_infer(self, runner, frames_int8: np.ndarray) -> np.ndarray:
        """Shared DPU inference — returns raw float tensor (post-process in KriaEngine)."""
        input_tensors  = runner.get_input_tensors()
        output_tensors = runner.get_output_tensors()
        n = len(frames_int8)

        inputs  = [np.empty(t.dims, dtype=np.int8) for t in input_tensors]
        outputs = [np.empty(t.dims, dtype=np.int8) for t in output_tensors]
        inputs[0][:n] = frames_int8

        job_id = runner.execute_async(inputs, outputs)
        runner.wait(job_id)

        scale = output_tensors[0].get_attr("fix_point")
        feats = outputs[0][:n].astype(np.float32) * (2.0 ** (-scale))

        # RN50 trunk (4D) and BLIP-1 patches (3D) need CPU post-processing.
        if feats.ndim >= 3:
            return feats

        # Pooled 2D vector — L2-normalise (unusual; most paths emit spatial tensors).
        norms = np.linalg.norm(feats, axis=1, keepdims=True).clip(1e-8)
        return (feats / norms).astype(np.float32)

    def _load_runner(self, xmodel_path: str, device_id: int):
        graph = self._xir.Graph.deserialize(xmodel_path)
        subgraph = KriaEngine._get_dpu_subgraph(graph)
        self._xir_graphs.append(graph)
        return self._vart.Runner.create_runner(subgraph, "run")


class KriaEngine(InferenceEngine):
    """
    Parameters (from config['engine'] dict)
    ----------------------------------------
    visual_mode      : str   ``rn50_hybrid`` | ``blip1`` (required unless auto-detected)
    xmodel_path      : str   path to compiled vision encoder (.xmodel)
    attnpool_path    : str   RN50 CPU AttentionPool2d weights (.pt) [rn50_hybrid only]
    blip1_xmodel_path: str   BLIP-1 vision xmodel [MACRO / ITM only]
    awq_text_path    : str   AWQ INT4 CLIP text encoder dir [optional, future]
    awq_bert_path    : str   AWQ INT4 BLIP-1 BERT dir [blip1 only]
    text_model_name  : str   open_clip model for FP32 text on ARM (default RN50)
    text_pretrained  : str   open_clip pretrained tag (default openai)
    embed_dim        : int   1024 (RN50) or 256 (BLIP-1)
    macro_pool       : bool  enable MacroRunnerPool (default False)
    device_id        : int   DPU device index (default 0)
    batch_size       : int   DPU batch size (default 4)
    """

    def __init__(self, engine_cfg: dict) -> None:
        try:
            import vart          # Vitis AI Runtime
            import xir           # XIR graph loader
        except ImportError as exc:
            raise ImportError(
                "VART / XIR Python packages not found. "
                "Install Vitis AI 3.5 runtime on AMD Kria KV260. "
                "On PC prototype, set engine.type = 'pc' in config."
            ) from exc

        self._vart = vart
        self._xir  = xir
        # VART runners reference XIR subgraphs; graph must outlive the runner.
        self._xir_graphs: list = []
        self._engine_cfg = engine_cfg
        self._batch_size = engine_cfg.get("batch_size", 4)
        device_id = engine_cfg.get("device_id", 0)

        self._visual_mode = self._resolve_visual_mode(engine_cfg)
        self._embed_dim = int(
            engine_cfg.get("embed_dim", _VISUAL_MODE_DIMS[self._visual_mode])
        )
        self._attnpool_path = engine_cfg.get("attnpool_path")
        self._attnpool = None
        # "numpy" (default, fast on ARM) | "torch" (reference / debug)
        self._attnpool_backend = str(
            engine_cfg.get("attnpool_backend", "numpy")
        ).lower()
        # FP32 text encoder on ARM (RN50 for stage-1; ignored when awq_bert_path set)
        self._text_model_name = engine_cfg.get(
            "text_model_name",
            engine_cfg.get("clip_model_name", "RN50"),  # clip_model_name: deprecated alias
        )
        self._text_pretrained = engine_cfg.get(
            "text_pretrained",
            engine_cfg.get("clip_pretrained", "openai"),
        )

        if self._visual_mode == "rn50_hybrid" and not self._attnpool_path:
            raise RuntimeError(
                "[KriaEngine] visual_mode=rn50_hybrid requires engine.attnpool_path "
                "(CPU AttentionPool2d weights from quantize_clip_rn50.py)."
            )

        self._lazy_blip1 = bool(engine_cfg.get("lazy_blip1", False))
        self._dpu_exclusive = bool(engine_cfg.get("dpu_exclusive", False))
        self._clip_text_only = bool(engine_cfg.get("clip_text_only", False))
        self._blip1_xmodel_path = engine_cfg.get("blip1_xmodel_path")
        self._vision_proj_path = engine_cfg.get(
            "vision_proj_path", "exported_models/blip1_vision_proj.pt"
        )
        self._preprocess_backend = str(
            engine_cfg.get("preprocess_backend", "hls")
        ).lower()
        self._preprocess_vvas_lib = engine_cfg.get("preprocess_vvas_lib")

        logger.info(
            "[KriaEngine] visual_mode=%s embed_dim=%d xmodel=%s "
            "dpu_exclusive=%s lazy_blip1=%s preprocess=%s",
            self._visual_mode, self._embed_dim, engine_cfg.get("xmodel_path"),
            self._dpu_exclusive, self._lazy_blip1, self._preprocess_backend,
        )

        use_macro = engine_cfg.get("macro_pool", False) and not self._dpu_exclusive
        blip1_path = self._blip1_xmodel_path

        if use_macro and blip1_path:
            self._macro_pool = MacroRunnerPool(
                retrieval_xmodel=engine_cfg["xmodel_path"],
                blip1_xmodel=blip1_path,
                vart=vart,
                xir=xir,
                device_id=device_id,
            )
            self._vision_runner = None
            self._dpu_runner = None
        elif self._dpu_exclusive and blip1_path:
            # Route A: one DPU model at a time; BLIP-1 loaded on first ITM call
            preload = RETRIEVAL if not self._lazy_blip1 else None
            if self._visual_mode == "rn50_hybrid":
                preload = RETRIEVAL  # stage-1 always needs RN50 for index/search
            self._macro_pool = None
            self._vision_runner = None
            self._dpu_runner = DpuExclusiveRunner(
                retrieval_xmodel=engine_cfg["xmodel_path"],
                blip1_xmodel=blip1_path,
                vart=vart,
                xir=xir,
                device_id=device_id,
                preload=preload,
                get_dpu_subgraph=self._get_dpu_subgraph,
            )
            active = self._dpu_runner.active_key
            if active is not None:
                self._clamp_batch_size_to_runner(self._dpu_runner._runners[active])
        else:
            self._macro_pool = None
            self._dpu_runner = None
            self._vision_runner = self._load_runner(
                engine_cfg["xmodel_path"], device_id=device_id
            )
            self._clamp_batch_size_to_runner(self._vision_runner)

        self._awq_text_path = engine_cfg.get("awq_text_path")
        self._awq_bert_path = engine_cfg.get("awq_bert_path")

        # BLIP-1 ITC projection (768 → 256) — lazy unless visual_mode=blip1
        self._vision_proj = None
        if self._visual_mode == "blip1" and not self._clip_text_only:
            self._load_vision_proj(required=True)

    # ------------------------------------------------------------------
    # InferenceEngine contract
    # ------------------------------------------------------------------

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def encode_frames(self, frames_bgr: List[np.ndarray]) -> np.ndarray:
        """
        Run DPU inference on BGR or NV12 frames using the compiled vision xmodel.
        RN50 hybrid: DPU trunk → CPU AttentionPool2d → 1024d L2-normalised.
        BLIP-1: DPU patches → CPU vision_proj([CLS]) → 256d L2-normalised.

        NV12 frames use packed shape (H*3//2, W) uint8 (P3 peak ingest).
        """
        results: List[np.ndarray] = []
        target_size = 384 if self._visual_mode == "blip1" else 224

        for i in range(0, len(frames_bgr), self._batch_size):
            batch = frames_bgr[i : i + self._batch_size]
            preprocessed = self._preprocess_frames(batch, size=target_size)

            if getattr(self, "_macro_pool", None) is not None:
                raw = self._macro_pool.run_vision(MacroRunnerPool.RETRIEVAL, preprocessed)
                feats = self._postprocess_vision_features(raw)
                results.append(feats)
                continue

            if getattr(self, "_dpu_runner", None) is not None:
                raw = self._dpu_runner.run(RETRIEVAL, preprocessed)
                feats = self._postprocess_vision_features(raw)
                results.append(feats)
                continue

            raw = self._run_vision_dpu(self._vision_runner, preprocessed, len(batch))
            feats = self._postprocess_vision_features(raw)
            results.append(feats)

        return np.vstack(results)

    def encode_frames_tokens(self, frames_bgr: List[np.ndarray]) -> np.ndarray:
        """
        Per-patch RN50 spatial embeddings for FILIP stage-2.

        Returns (N, 49, token_dim) float32 — 7×7 grid before AttentionPool,
        projected to CLIP text transformer width for token dot-product.
        """
        if self._visual_mode != "rn50_hybrid":
            raise RuntimeError(
                f"[KriaEngine] encode_frames_tokens requires visual_mode=rn50_hybrid "
                f"(got {self._visual_mode!r})"
            )
        if not frames_bgr:
            return np.empty((0, 49, self._filip_token_dim()), dtype=np.float32)

        patches_all: List[np.ndarray] = []
        for i in range(0, len(frames_bgr), self._batch_size):
            batch = frames_bgr[i : i + self._batch_size]
            preprocessed = self._preprocess_frames(batch, size=224)
            trunk = self._run_rn50_trunk_dpu(preprocessed)
            patches_all.append(self._trunk_to_filip_patches(trunk))
        return np.concatenate(patches_all, axis=0).astype(np.float32)

    def encode_text_tokens(self, texts: Union[str, List[str]]) -> tuple:
        """
        Word-level CLIP text embeddings for FILIP (last transformer block).

        Returns (tokens, mask) with tokens shape (N, seq_len, token_dim).
        """
        import torch

        if isinstance(texts, str):
            texts = [texts]

        self._ensure_fp32_text_model()
        model = self._fp32_text_model
        tokenizer = self._fp32_tokenizer
        token_dim = self._filip_token_dim()

        all_tokens: List[np.ndarray] = []
        all_masks: List[np.ndarray] = []

        for text in texts:
            tok_ids = tokenizer([text])
            mask_bool = (tok_ids != 0)
            captured: dict = {}

            def _txt_hook(module, inp, out, cap=captured) -> None:
                cap["tokens"] = out[0] if isinstance(out, tuple) else out

            last_block = model.transformer.resblocks[-1]
            handle = last_block.register_forward_hook(_txt_hook)
            with torch.inference_mode():
                model.encode_text(tok_ids)
            handle.remove()

            tok = captured["tokens"]
            if tok.dim() == 3 and tok.shape[0] != 1:
                tok = tok.permute(1, 0, 2)
            arr = tok[0].float().cpu().numpy()
            if arr.shape[1] > token_dim:
                arr = arr[:, :token_dim]
            all_tokens.append(arr)
            all_masks.append(mask_bool[0].cpu().numpy())

        max_seq = max(t.shape[0] for t in all_tokens)
        padded = np.zeros((len(texts), max_seq, token_dim), dtype=np.float32)
        masks = np.zeros((len(texts), max_seq), dtype=bool)
        for i, (tok, msk) in enumerate(zip(all_tokens, all_masks)):
            seq_len = tok.shape[0]
            padded[i, :seq_len, :] = tok
            masks[i, :seq_len] = msk[:seq_len]
        return padded, masks

    def encode_frames_blip1(self, frames_bgr: List[np.ndarray]) -> np.ndarray:
        """
        BLIP-1 visual encoder for stage-2 ITM reranking.

        Route A (``dpu_exclusive``): swaps DPU from RN50 → BLIP-1 on demand.
        Legacy (``macro_pool``): both runners preloaded.
        """
        if self._macro_pool is None and self._dpu_runner is None:
            raise RuntimeError(
                "encode_frames_blip1() requires blip1_xmodel_path with "
                "dpu_exclusive=true or macro_pool=true."
            )
        results: List[np.ndarray] = []
        for i in range(0, len(frames_bgr), self._batch_size):
            batch = frames_bgr[i : i + self._batch_size]
            preprocessed = self._preprocess_frames(batch, size=384)
            if self._macro_pool is not None:
                raw = self._macro_pool.run_vision(MacroRunnerPool.BLIP1, preprocessed)
            else:
                raw = self._run_blip1_dpu(preprocessed, len(batch))
            results.append(raw)
        return np.vstack(results)
        
    def score_itm(self, frames_bgr: List[np.ndarray], text: str) -> np.ndarray:
        """
        Stage 2 Reranking: ITM Cross-Attention on ARM CPU.
        Takes the (1, 577, 768) raw patches from DPU, and passes them to AWQ BERT.
        """
        import torch
        import torch.nn.functional as F

        if not frames_bgr:
            return np.zeros(0, dtype=np.float32)

        if not self._awq_bert_path:
            raise RuntimeError("score_itm requires awq_bert_path to be set in config!")

        # Lazy-load AWQ BERT text encoder on CPU (first ITM call only)
        if not hasattr(self, "_awq_bert_model"):
            from transformers import BertConfig
            from .quantized_linear import replace_with_quantized_linear
            from transformers.models.blip.modeling_blip import BlipTextModel

            awq_pt = self._resolve_awq_checkpoint()
            awq_data = torch.load(awq_pt, map_location="cpu", weights_only=False)
            config = BertConfig.from_dict(awq_data["config"])
            model = BlipTextModel(config, add_pooling_layer=False)
            replace_with_quantized_linear(model, awq_data["state_dict"])
            model.load_state_dict(awq_data["state_dict"], strict=False)
            model.eval()
            self._awq_bert_model = model

            from transformers import BertTokenizer
            self._awq_bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

            self._itm_head = torch.nn.Linear(config.hidden_size, 2)
            self._itm_head.load_state_dict(awq_data["itm_head"])
            self._itm_head.eval()

        # 1. Get raw patches from DPU!
        image_feats_np = self.encode_frames_blip1(frames_bgr) # (B, 577, 768)
        B = image_feats_np.shape[0]
        image_feats = torch.from_numpy(image_feats_np).to(torch.float32)

        # 2. Tokenize text (Query repeated B times)
        txt_inputs = self._awq_bert_tokenizer(
            text=[text] * B,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        input_ids = txt_inputs.input_ids
        attention_mask = txt_inputs.attention_mask

        # 3. ITM Cross-Attention on ARM CPU
        with torch.no_grad():
            img_att = torch.ones(image_feats.shape[:2], dtype=torch.long)
            
            text_out = self._awq_bert_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                encoder_hidden_states=image_feats,
                encoder_attention_mask=img_att,
                return_dict=True,
            )
            
            # Get [CLS] token from BERT output
            cls_out = text_out.last_hidden_state[:, 0, :]
            itm_logits = self._itm_head(cls_out)
            
            # Probability of "Match" (index 1)
            probs = F.softmax(itm_logits, dim=1)[:, 1]

        return probs.numpy()

    def encode_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Encode text queries.

        BLIP-1 (``visual_mode=blip1``): AWQ BERT via ``awq_bert_path``.
        RN50   (``visual_mode=rn50_hybrid``): AWQ CLIP text if ``awq_text_path`` set,
                 else FP32 open_clip on ARM (``text_model_name``, default RN50).
        """
        if isinstance(texts, str):
            texts = [texts]

        if self._visual_mode == "blip1" and self._awq_bert_path:
            return self._encode_text_blip1_awq(texts)

        if self._awq_text_path:
            return self._encode_text_awq(texts)

        return self._encode_text_fp32_fallback(texts)

    def _encode_text_blip1_awq(self, texts: List[str]) -> np.ndarray:
        """Sử dụng AWQ BERT model trên ARM CPU để encode text query thành 256-D (BLIP-1)."""
        import torch, torch.nn.functional as F
        
        # 1. Đảm bảo model BERT đã được load (giống hệt logic của score_itm)
        if not hasattr(self, "_awq_bert_model"):
            from transformers import BertConfig
            from .quantized_linear import replace_with_quantized_linear
            from transformers.models.blip.modeling_blip import BlipTextModel

            config = BertConfig.from_pretrained("Salesforce/blip-itm-base-coco")
            config.is_decoder = True
            config.add_cross_attention = True
            model = BlipTextModel(config)

            awq_ckpt = torch.load(f"{self._awq_bert_path}/blip1_text_awq.pt", map_location="cpu", weights_only=False)
            replace_with_quantized_linear(model, awq_ckpt["model_state_dict"])
            model.load_state_dict(awq_ckpt["model_state_dict"])
            model.eval()
            self._awq_bert_model = model

            from transformers import AutoTokenizer
            self._awq_bert_tokenizer = AutoTokenizer.from_pretrained(self._awq_bert_path)
            
        # 2. Đảm bảo text projection layer (768 -> 256) được load
        if getattr(self, "_blip1_text_proj", None) is None:
            proj_path = "exported_models/blip1_text_proj.pt"
            if os.path.exists(proj_path):
                self._blip1_text_proj = torch.nn.Linear(768, 256)
                self._blip1_text_proj.load_state_dict(torch.load(proj_path, map_location="cpu", weights_only=False))
                self._blip1_text_proj.eval()
            else:
                raise RuntimeError(f"Missing {proj_path}. Please run python3 scripts/download_hf_weights.py on the board.")

        # 3. Chạy tokenizer và encode
        inputs = self._awq_bert_tokenizer(
            texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        with torch.no_grad():
            out = self._awq_bert_model(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                return_dict=True
            )
            cls_feat = out.last_hidden_state[:, 0, :]  # (B, 768)
            embed = self._blip1_text_proj(cls_feat)    # (B, 256)
            embed = F.normalize(embed, dim=-1)
            
        return embed.numpy()

    def _encode_text_awq(self, texts: List[str]) -> np.ndarray:
        """AWQ INT4 CLIP text encoder on ARM CPU."""
        import os

        import torch
        import torch.nn.functional as F

        try:
            import open_clip
        except ImportError:
            return self._encode_text_fp32_fallback(texts)

        if not hasattr(self, "_awq_clip_model"):
            torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

            awq_path = f"{self._awq_text_path.rstrip('/')}/clip_text_awq.pt"
            awq_data = torch.load(awq_path, map_location="cpu", weights_only=False)
            model_name = awq_data.get("quant_config", {}).get(
                "model_name", awq_data.get("model_name", self._text_model_name)
            )
            pretrained = awq_data.get("quant_config", {}).get(
                "pretrained", awq_data.get("pretrained", self._text_pretrained)
            )

            model, _, _ = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
                cache_dir="./model_cache",
            )
            from .quantized_linear import (
                materialize_quantized_linear,
                replace_with_quantized_linear,
            )

            replace_with_quantized_linear(
                model.transformer, awq_data["text_transformer_state_dict"]
            )
            model.transformer.load_state_dict(awq_data["text_transformer_state_dict"])
            proj = awq_data["text_projection"]
            if isinstance(proj, torch.Tensor):
                model.text_projection = torch.nn.Parameter(proj.float().clone())
            else:
                model.text_projection = proj
            n_mat = materialize_quantized_linear(model.transformer)

            # Drop visual branch — text-only inference on KV260
            if hasattr(model, "visual"):
                del model.visual
            model.eval()
            self._awq_clip_model = model
            self._awq_clip_tokenizer = open_clip.get_tokenizer(model_name)
            logger.info(
                "[KriaEngine] CLIP text AWQ loaded from %s (%s, %d layers materialized)",
                awq_path,
                model_name,
                n_mat,
            )

        tokens = self._awq_clip_tokenizer(texts)
        with torch.inference_mode():
            embs = self._awq_clip_model.encode_text(tokens)
            embs = F.normalize(embs.float(), dim=-1)
        return embs.numpy()

    def _encode_text_fp32_fallback(self, texts: List[str]) -> np.ndarray:
        """FP32 open_clip text encoding on ARM CPU."""
        import torch
        import torch.nn.functional as F

        self._ensure_fp32_text_model()
        tokens = self._fp32_tokenizer(texts)
        with torch.inference_mode():
            embs = self._fp32_text_model.encode_text(tokens)
            embs = F.normalize(embs.float(), dim=-1)
        return embs.numpy()

    def _ensure_fp32_text_model(self) -> None:
        """Lazy-load CLIP text-only FP32 model (shared by encode_text + FILIP tokens)."""
        import os

        import open_clip
        import torch

        if hasattr(self, "_fp32_text_model"):
            return
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        model, _, _ = open_clip.create_model_and_transforms(
            self._text_model_name,
            pretrained=self._text_pretrained,
            cache_dir="./model_cache",
        )
        if hasattr(model, "visual"):
            del model.visual
        model.eval()
        self._fp32_text_model = model
        self._fp32_tokenizer = open_clip.get_tokenizer(self._text_model_name)
        width = int(getattr(model.transformer, "width", 512))
        self._filip_text_width = width
        logger.info(
            "[KriaEngine] FP32 text model loaded (%s) transformer_width=%d",
            self._text_model_name,
            width,
        )

    def _filip_token_dim(self) -> int:
        self._ensure_fp32_text_model()
        return int(self._filip_text_width)

    def _ensure_filip_spatial_proj(self) -> None:
        """Project RN50 trunk 2048-d patches → text transformer width."""
        if hasattr(self, "_filip_spatial_proj"):
            return
        self._ensure_fp32_text_model()
        import torch

        state = torch.load(self._attnpool_path, map_location="cpu", weights_only=False)
        wc = state["c_proj.weight"].float().cpu().numpy()  # (out_dim, 2048)
        token_dim = self._filip_token_dim()
        out_dim = wc.shape[0]
        rows = min(token_dim, out_dim)
        self._filip_spatial_proj = np.ascontiguousarray(wc[:rows, :], dtype=np.float32)
        if rows < token_dim:
            pad = np.zeros((token_dim - rows, wc.shape[1]), dtype=np.float32)
            self._filip_spatial_proj = np.vstack([self._filip_spatial_proj, pad])
        logger.info(
            "[KriaEngine] FILIP spatial proj %s → token_dim=%d",
            wc.shape,
            token_dim,
        )

    def _run_rn50_trunk_dpu(self, frames_int8: np.ndarray) -> np.ndarray:
        """DPU RN50 trunk only — (B, 2048, 7, 7) float32, no AttentionPool."""
        if getattr(self, "_macro_pool", None) is not None:
            return self._macro_pool.run_vision(MacroRunnerPool.RETRIEVAL, frames_int8)
        if getattr(self, "_dpu_runner", None) is not None:
            return self._dpu_runner.run(RETRIEVAL, frames_int8)
        if self._vision_runner is None:
            raise RuntimeError("[KriaEngine] No RN50 DPU runner available")
        return self._run_vision_dpu(
            self._vision_runner, frames_int8, len(frames_int8)
        )

    def _trunk_to_filip_patches(self, trunk: np.ndarray) -> np.ndarray:
        """(B,2048,7,7) → (B,49,token_dim) spatial tokens."""
        self._ensure_filip_spatial_proj()
        if trunk.ndim == 4 and trunk.shape[1] == 2048:
            b, _, h, w = trunk.shape
            spatial = trunk.transpose(0, 2, 3, 1).reshape(b, h * w, 2048)
        elif trunk.ndim == 4 and trunk.shape[-1] == 2048:
            b, h, w, _ = trunk.shape
            spatial = trunk.reshape(b, h * w, 2048)
        else:
            raise RuntimeError(f"[KriaEngine] Unexpected RN50 trunk shape {trunk.shape}")
        return spatial @ self._filip_spatial_proj.T

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_vision_proj(self, required: bool = False) -> None:
        """Lazy-load BLIP-1 vision projection head (768 → 256)."""
        if self._vision_proj is not None:
            return
        if not os.path.exists(self._vision_proj_path):
            if required:
                raise RuntimeError(
                    f"Missing {self._vision_proj_path}. "
                    "Run scripts/download_hf_weights.py on the board."
                )
            return
        import torch
        self._vision_proj = torch.nn.Linear(768, 256)
        self._vision_proj.load_state_dict(
            torch.load(self._vision_proj_path, map_location="cpu", weights_only=False)
        )
        self._vision_proj.eval()
        logger.info("[KriaEngine] Loaded BLIP vision_proj from %s", self._vision_proj_path)

    def _resolve_awq_checkpoint(self) -> str:
        """Return path to BLIP-1 AWQ checkpoint (supports both export naming conventions)."""
        if not self._awq_bert_path:
            raise RuntimeError("score_itm requires awq_bert_path in config")
        base = self._awq_bert_path.rstrip("/")
        # Prefer blip1_bert_awq.pt (ITM: config + state_dict + itm_head).
        # blip1_text_awq.pt is ITC-only export and lacks those keys.
        for name in ("blip1_bert_awq.pt", "blip1_text_awq.pt"):
            path = f"{base}/{name}"
            if os.path.isfile(path):
                return path
        raise FileNotFoundError(
            f"No AWQ checkpoint in {base}/ "
            "(expected blip1_bert_awq.pt or blip1_text_awq.pt)"
        )

    def _run_blip1_dpu(self, frames_int8: np.ndarray, batch_len: int) -> np.ndarray:
        """BLIP-1 DPU path with patch-embed CPU pre-processing (Route A exclusive runner)."""
        assert self._dpu_runner is not None
        runner = self._dpu_runner.activate(BLIP1)
        input_tensors = runner.get_input_tensors()
        output_tensors = runner.get_output_tensors()
        inputs = [np.empty(t.dims, dtype=np.int8) for t in input_tensors]
        outputs = [np.empty(t.dims, dtype=np.int8) for t in output_tensors]

        if input_tensors[0].dims[1:] == [577, 768]:
            if not hasattr(self, "_patch_embedder"):
                import torch
                from transformers.models.blip.modeling_blip import BlipVisionEmbeddings
                from transformers import BlipConfig

                embed_path = "exported_models/blip1_patch_embed.pt"
                if not os.path.exists(embed_path):
                    raise RuntimeError(
                        f"Missing {embed_path}. "
                        "Run scripts/download_hf_weights.py on the board."
                    )
                config = BlipConfig.from_pretrained(
                    "Salesforce/blip-itm-base-coco"
                ).vision_config
                self._patch_embedder = BlipVisionEmbeddings(config)
                self._patch_embedder.load_state_dict(
                    torch.load(embed_path, map_location="cpu", weights_only=False)
                )
                self._patch_embedder.eval()

            import torch
            with torch.no_grad():
                pixel_values = torch.from_numpy(frames_int8).permute(0, 3, 1, 2).float()
                patch_embeds = self._patch_embedder(pixel_values).numpy()

            scale = input_tensors[0].get_attr("fix_point")
            patch_embeds_int8 = np.clip(
                np.round(patch_embeds * (2.0 ** scale)), -128, 127
            ).astype(np.int8)
            inputs[0][:batch_len] = patch_embeds_int8
        else:
            inputs[0][:batch_len] = frames_int8

        job_id = runner.execute_async(inputs, outputs)
        runner.wait(job_id)
        scale = output_tensors[0].get_attr("fix_point")
        return outputs[0][:batch_len].astype(np.float32) * (2.0 ** (-scale))

    @staticmethod
    def _resolve_visual_mode(engine_cfg: dict) -> str:
        """
        Resolve Kria visual backend. Explicit ``visual_mode`` wins; otherwise infer
        from ``attnpool_path`` (RN50) or ``awq_bert_path`` (BLIP-1).
        """
        explicit = engine_cfg.get("visual_mode")
        if explicit:
            mode = str(explicit).lower()
            if mode not in _VISUAL_MODE_DIMS:
                raise ValueError(
                    f"[KriaEngine] Unknown visual_mode={mode!r}. "
                    f"Use one of: {sorted(_VISUAL_MODE_DIMS)}"
                )
            return mode
        if engine_cfg.get("attnpool_path"):
            return "rn50_hybrid"
        if engine_cfg.get("awq_bert_path"):
            return "blip1"
        raise ValueError(
            "[KriaEngine] engine.visual_mode is required (rn50_hybrid or blip1). "
            "Set visual_mode explicitly, or provide attnpool_path (RN50) / "
            "awq_bert_path (BLIP-1). "
            "See config/kria_clip_rn50.yaml or config/kria_blip1.yaml."
        )

    def _ensure_rn50_attnpool(self) -> None:
        """Lazy-load CPU AttentionPool for RN50 hybrid post-processing."""
        if self._attnpool is not None:
            return
        if self._attnpool_backend == "torch":
            self._attnpool = load_torch_attnpool(
                self._attnpool_path, embed_dim=self._embed_dim
            )
            logger.info(
                "[KriaEngine] Loaded RN50 AttentionPool2d (torch) from %s",
                self._attnpool_path,
            )
            return

        self._attnpool = RN50AttentionPoolFast.from_checkpoint(
            self._attnpool_path, output_dim=self._embed_dim
        )
        logger.info(
            "[KriaEngine] Loaded RN50 AttentionPool (numpy) from %s",
            self._attnpool_path,
        )

    def _apply_rn50_attnpool(self, trunk_feats: np.ndarray) -> np.ndarray:
        """DPU trunk feature map → 1024d ITC embedding on ARM CPU."""
        self._ensure_rn50_attnpool()
        if self._attnpool_backend == "torch":
            return torch_attnpool_forward(trunk_feats, self._attnpool)
        return self._attnpool.forward(trunk_feats)

    def _postprocess_vision_features(self, feats: np.ndarray) -> np.ndarray:
        """
        Convert raw DPU float tensors to L2-normalised ITC embeddings.

        RN50 hybrid : (B, 2048, 7, 7) or (B, 7, 7, 2048) → AttentionPool → (B, 1024)
        BLIP-1      : (B, 577, 768) patches → vision_proj([CLS]) → (B, 256)
        """
        if self._visual_mode == "rn50_hybrid":
            if feats.ndim == 2 and feats.shape[1] == self._embed_dim:
                norms = np.linalg.norm(feats, axis=1, keepdims=True).clip(1e-8)
                return (feats / norms).astype(np.float32)
            if feats.ndim == 4:
                return self._apply_rn50_attnpool(feats)
            raise RuntimeError(
                f"[KriaEngine] RN50 hybrid expected 4D trunk output, got shape {feats.shape}"
            )

        if self._visual_mode == "blip1":
            if feats.ndim != 3:
                raise RuntimeError(
                    f"[KriaEngine] BLIP-1 expected 3D patch output, got shape {feats.shape}"
                )
            if self._vision_proj is None:
                raise RuntimeError(
                    "blip1_vision_proj.pt is missing — cannot run BLIP-1 ITC retrieval."
                )
            import torch
            with torch.no_grad():
                cls_feat = torch.from_numpy(feats[:, 0, :])
                embed = self._vision_proj(cls_feat)
                norm = embed.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                return (embed / norm).numpy().astype(np.float32)

        raise RuntimeError(
            f"[KriaEngine] Cannot post-process vision output shape {feats.shape} "
            f"for visual_mode={self._visual_mode!r}"
        )

    def _run_vision_dpu(
        self, runner, frames_int8: np.ndarray, batch_len: int
    ) -> np.ndarray:
        """Execute vision xmodel on DPU and return dequantised float32 tensor."""
        input_tensors  = runner.get_input_tensors()
        output_tensors = runner.get_output_tensors()
        inputs  = [np.empty(t.dims, dtype=np.int8) for t in input_tensors]
        outputs = [np.empty(t.dims, dtype=np.int8) for t in output_tensors]

        # BLIP-1: DPU expects pre-quantised patch embeddings (B, 577, 768)
        if input_tensors[0].dims[1:] == [577, 768]:
            if not hasattr(self, "_patch_embedder"):
                import torch
                from transformers.models.blip.modeling_blip import BlipVisionEmbeddings
                from transformers import BlipConfig

                embed_path = "exported_models/blip1_patch_embed.pt"
                if not os.path.exists(embed_path):
                    raise RuntimeError(
                        f"Missing {embed_path}. "
                        "Please run python3 scripts/download_hf_weights.py on the board."
                    )

                config = BlipConfig.from_pretrained(
                    "Salesforce/blip-itm-base-coco"
                ).vision_config
                self._patch_embedder = BlipVisionEmbeddings(config)
                self._patch_embedder.load_state_dict(
                    torch.load(embed_path, map_location="cpu", weights_only=False)
                )
                self._patch_embedder.eval()

            import torch
            with torch.no_grad():
                pixel_values = torch.from_numpy(frames_int8).permute(0, 3, 1, 2).float()
                patch_embeds = self._patch_embedder(pixel_values).numpy()

            scale = input_tensors[0].get_attr("fix_point")
            patch_embeds_int8 = np.clip(
                np.round(patch_embeds * (2.0 ** scale)), -128, 127
            ).astype(np.int8)
            inputs[0][:batch_len] = patch_embeds_int8
        else:
            inputs[0][:batch_len] = frames_int8

        job_id = runner.execute_async(inputs, outputs)
        runner.wait(job_id)

        scale = output_tensors[0].get_attr("fix_point")
        return outputs[0][:batch_len].astype(np.float32) * (2.0 ** (-scale))

    def _load_runner(self, xmodel_path: str, device_id: int):
        graph = self._xir.Graph.deserialize(xmodel_path)
        subgraph = self._get_dpu_subgraph(graph)
        self._xir_graphs.append(graph)
        return self._vart.Runner.create_runner(subgraph, "run")

    def _clamp_batch_size_to_runner(self, runner) -> None:
        """Match config batch_size to compiled xmodel input batch dim."""
        try:
            in_bs = int(runner.get_input_tensors()[0].dims[0])
        except (IndexError, TypeError, ValueError):
            return
        if in_bs > 0 and in_bs < self._batch_size:
            logger.info(
                "[KriaEngine] Clamping batch_size %d → %d (xmodel limit)",
                self._batch_size,
                in_bs,
            )
            self._batch_size = in_bs

    @staticmethod
    def _get_dpu_subgraph(graph):
        """Return the first DPU-type subgraph in the compiled xmodel."""
        for sg in graph.get_root_subgraph().toposort_child_subgraph():
            if sg.has_attr("device") and sg.get_attr("device").upper() == "DPU":
                return sg
        raise RuntimeError("No DPU subgraph found in xmodel.")

    def _preprocess_frames(self, frames_bgr: List[np.ndarray], size: int = 224) -> np.ndarray:
        """
        Convert BGR or NV12 frames to INT8 NHWC for DPU (CLIP mean/std → ×128).

        Backend: ``engine.preprocess_backend`` (cpu | hls | vvas).
        NV12 packed as (H*3//2, W) is accepted for P3 peak ingest.
        """
        from ..preprocess_accel import preprocess_frames_to_int8

        return preprocess_frames_to_int8(
            frames_bgr,
            size=size,
            backend=getattr(self, "_preprocess_backend", "hls"),
            vvas_lib=getattr(self, "_preprocess_vvas_lib", None),
        )