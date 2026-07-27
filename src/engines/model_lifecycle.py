"""
model_lifecycle.py — Route A (Solution B′) DPU memory management.

Only one DPU xmodel runner is resident at a time.  Switching models releases
the previous runner so peak DDR stays within KV260 4 GB budget.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

RETRIEVAL = "retrieval"  # CLIP RN50 trunk
BLIP1 = "blip1"          # BLIP-1 ViT vision


class DpuExclusiveRunner:
    """
    Lazy, exclusive DPU runner pool for dual-model NLVS without MACRO.

    Parameters
    ----------
    retrieval_xmodel : str
        RN50 hybrid trunk .xmodel (stage-1).
    blip1_xmodel : str
        BLIP-1 vision .xmodel (stage-2 ITM frames).
    preload : str | None
        Optional key to load at init (``RETRIEVAL`` or ``BLIP1``).
        Route A default: ``None`` — load on first ``run()`` call.
    """

    def __init__(
        self,
        retrieval_xmodel: str,
        blip1_xmodel: str,
        vart,
        xir,
        device_id: int = 0,
        preload: Optional[str] = None,
        get_dpu_subgraph=None,
    ) -> None:
        self._paths = {RETRIEVAL: retrieval_xmodel, BLIP1: blip1_xmodel}
        self._vart = vart
        self._xir = xir
        self._device_id = device_id
        self._get_dpu_subgraph = get_dpu_subgraph
        self._runners: Dict[str, object] = {}
        self._xir_graphs: list = []
        self._active: Optional[str] = None

        if preload and preload in self._paths:
            self.activate(preload)

        logger.info(
            "[DpuExclusiveRunner] Ready (exclusive). retrieval=%s blip1=%s preload=%s",
            retrieval_xmodel,
            blip1_xmodel,
            preload or "lazy",
        )

    @property
    def active_key(self) -> Optional[str]:
        return self._active

    def activate(self, model_key: str):
        """Load *model_key* runner and release any other resident runner."""
        if model_key not in self._paths:
            raise ValueError(
                f"Unknown model_key={model_key!r}. Use {RETRIEVAL!r} or {BLIP1!r}."
            )
        if self._active is not None and self._active != model_key:
            logger.info(
                "[DpuExclusiveRunner] Releasing DPU runner %s → loading %s",
                self._active,
                model_key,
            )
            self._runners.pop(self._active, None)

        if model_key not in self._runners:
            path = self._paths[model_key]
            logger.info("[DpuExclusiveRunner] Loading %s from %s", model_key, path)
            self._runners[model_key] = self._load_runner(path)

        self._active = model_key
        return self._runners[model_key]

    def run(self, model_key: str, frames_int8: np.ndarray) -> np.ndarray:
        """DPU inference for *model_key*; returns dequantised float32 tensor."""
        runner = self.activate(model_key)
        return self._dpu_infer(runner, frames_int8)

    def _dpu_infer(self, runner, frames_int8: np.ndarray) -> np.ndarray:
        input_tensors = runner.get_input_tensors()
        output_tensors = runner.get_output_tensors()
        n = len(frames_int8)

        inputs = [np.empty(t.dims, dtype=np.int8) for t in input_tensors]
        outputs = [np.empty(t.dims, dtype=np.int8) for t in output_tensors]
        inputs[0][:n] = frames_int8

        job_id = runner.execute_async(inputs, outputs)
        runner.wait(job_id)

        scale = output_tensors[0].get_attr("fix_point")
        return outputs[0][:n].astype(np.float32) * (2.0 ** (-scale))

    def _load_runner(self, xmodel_path: str):
        graph = self._xir.Graph.deserialize(xmodel_path)
        if self._get_dpu_subgraph is None:
            raise RuntimeError("get_dpu_subgraph callback is required")
        subgraph = self._get_dpu_subgraph(graph)
        self._xir_graphs.append(graph)
        return self._vart.Runner.create_runner(subgraph, "run")
