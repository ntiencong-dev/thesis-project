#!/usr/bin/env python3
"""
Kria KV260 benchmark for NLVS thesis (KV260-only evaluation).

Compares pipeline latency/memory across thesis configs and optional raw DPU
vision throughput (CLIP RN50 trunk vs BLIP-1 ViT).

Examples (run on KV260 from NLVS repo root):
  python benchmark_kria.py --config config/kria_blip1.yaml
  python benchmark_kria.py --compare thesis -o results/kria_compare.json
  python benchmark_kria.py --mode vision --compare-vision -o results/kria_vision_dpu.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

MOCK_QUERIES = [
    "a person walking near the entrance",
    "security camera footage of an empty corridor",
    "a man carrying a bag",
    "red car driving past the gate",
]

THESIS_PRESETS: dict[str, list[tuple[str, str]]] = {
    "thesis": [
        ("baseline_blip1", "config/kria_blip1.yaml"),
        ("clip_rn50", "config/kria_clip_rn50.yaml"),
        ("hybrid_solution_b", "config/kria_clip_blip1.yaml"),
    ],
}

DEFAULT_RN50_XMODEL = "quantized/rn50/CLIPVisualDPUWrapper_int.xmodel"
DEFAULT_BLIP1_XMODEL = "quantized/blip1/BlipVisionModel_int.xmodel"
DEFAULT_RN50_REF = "exported_models/clip_visual_fp32_ref_rn50.npy"


# ---------------------------------------------------------------------------
# Repo / environment helpers
# ---------------------------------------------------------------------------

def find_repo_root(start: Path | None = None) -> Path:
    """Walk upward until src/engines/factory.py is found."""
    cur = (start or Path(__file__).resolve()).parent
    for _ in range(6):
        if (cur / "src" / "engines" / "factory.py").is_file():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return Path(__file__).resolve().parent


def setup_import_path(repo_root: Path) -> None:
    root = str(repo_root)
    if root not in sys.path:
        sys.path.insert(0, root)


def peak_rss_mb() -> float | None:
    """Resident set size in MB (Linux/Kria)."""
    status = Path("/proc/self/status")
    if not status.is_file():
        return None
    for line in status.read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return None


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_mock_frames(num_frames: int, h: int = 224, w: int = 224) -> list[np.ndarray]:
    rng = np.random.default_rng(42)
    return [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(num_frames)]


def timed_call(fn, *args, **kwargs) -> tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Config profiling
# ---------------------------------------------------------------------------

@dataclass
class PipelineProfile:
    name: str
    config_path: str
    engine_type: str
    clip_backend: str  # rn50 | vit | blip1 | unknown
    embed_dim: int
    frame_size: int
    macro_pool: bool
    has_itm: bool
    vision_label: str


def profile_config(config: dict[str, Any], name: str, config_path: str) -> PipelineProfile:
    eng = config.get("engine", {})
    engine_type = str(eng.get("type", "kria"))
    clip_backend = str(eng.get("clip_backend", "")).lower()
    embed_dim = int(eng.get("embed_dim", config.get("qdrant", {}).get("vector_dim", 0) or 0))

    xmodel = str(eng.get("xmodel_path", ""))
    blip1_xmodel = str(eng.get("blip1_xmodel_path", ""))

    if engine_type == "blip1" or "blip1" in xmodel.lower() and clip_backend != "rn50":
        clip_backend = clip_backend or "blip1"
        frame_size = int(eng.get("image_size", 384))
        vision_label = "BLIP-1 ViT-B/16 (DPU fragmented)"
        if embed_dim == 0:
            embed_dim = 256
    elif clip_backend == "rn50" or "rn50" in xmodel.lower():
        clip_backend = "rn50"
        frame_size = int(eng.get("image_size", 224))
        vision_label = "CLIP RN50 hybrid (DPU trunk + CPU attnpool)"
        if embed_dim == 0:
            embed_dim = 1024
    else:
        clip_backend = clip_backend or "vit"
        frame_size = int(eng.get("image_size", 224))
        vision_label = "CLIP ViT (legacy)"
        if embed_dim == 0:
            embed_dim = 512

    search = config.get("search", {})
    has_itm = str(search.get("stage2_reranker", "")).lower() == "itm"
    if not has_itm:
        has_itm = bool(search.get("use_itm_reranker"))
    if engine_type == "blip1":
        has_itm = True
    if blip1_xmodel:
        has_itm = True

    return PipelineProfile(
        name=name,
        config_path=config_path,
        engine_type=engine_type,
        clip_backend=clip_backend,
        embed_dim=embed_dim,
        frame_size=frame_size,
        macro_pool=bool(eng.get("macro_pool", False)),
        has_itm=has_itm,
        vision_label=vision_label,
    )


# ---------------------------------------------------------------------------
# Pipeline benchmark (KriaEngine via factory)
# ---------------------------------------------------------------------------

@dataclass
class StageTimings:
    engine_load_ms: float = 0.0
    vision_warmup_ms: float = 0.0
    vision_total_ms: float = 0.0
    vision_ms_per_frame: float = 0.0
    text_warmup_ms: float = 0.0
    text_total_ms: float = 0.0
    text_ms_per_query: float = 0.0
    itm_warmup_ms: float = 0.0
    itm_total_ms: float = 0.0
    itm_ms_per_candidate: float = 0.0
    e2e_simulated_ms: float = 0.0
    peak_rss_mb: float | None = None


@dataclass
class BenchmarkResult:
    profile: PipelineProfile
    timings: StageTimings
    num_frames: int
    num_queries: int
    num_candidates: int
    frames_per_candidate: int
    platform: str
    cosine_vs_ref: float | None = None
    ref_path: str | None = None
    notes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": asdict(self.profile),
            "timings": asdict(self.timings),
            "num_frames": self.num_frames,
            "num_queries": self.num_queries,
            "num_candidates": self.num_candidates,
            "frames_per_candidate": self.frames_per_candidate,
            "platform": self.platform,
            "cosine_vs_ref": self.cosine_vs_ref,
            "ref_path": self.ref_path,
            "notes": self.notes,
            "errors": self.errors,
        }


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def validate_cosine_vs_ref(
    engine: Any,
    ref_path: Path,
    frame_size: int,
    notes: list[str],
) -> tuple[float | None, str | None]:
    if not ref_path.is_file():
        notes.append(f"Reference embeddings not found: {ref_path}")
        return None, None
    try:
        ref = np.load(ref_path)
        if ref.ndim == 1:
            ref_vec = ref
        else:
            ref_vec = ref[0]
        frame = generate_mock_frames(1, h=frame_size, w=frame_size)
        out, _ = timed_call(engine.encode_frames, frame)
        emb = np.asarray(out)[0]
        return _cosine(emb, ref_vec), str(ref_path)
    except Exception as exc:  # noqa: BLE001 — benchmark should continue
        notes.append(f"Cosine validation skipped: {exc}")
        return None, str(ref_path)


def benchmark_pipeline(
    config_path: Path,
    *,
    preset_name: str,
    num_frames: int,
    num_queries: int,
    num_candidates: int,
    frames_per_candidate: int,
    warmup: int,
    ref_path: Path | None,
) -> BenchmarkResult:
    config = load_yaml(config_path)
    profile = profile_config(config, preset_name, str(config_path))
    timings = StageTimings()
    notes: list[str] = []
    errors: list[str] = []

    repo_root = find_repo_root()
    setup_import_path(repo_root)

    try:
        from src.engines.factory import create_engine
    except ImportError as exc:
        errors.append(f"Cannot import create_engine: {exc}")
        return BenchmarkResult(
            profile=profile,
            timings=timings,
            num_frames=num_frames,
            num_queries=num_queries,
            num_candidates=num_candidates,
            frames_per_candidate=frames_per_candidate,
            platform=platform.platform(),
            notes=notes,
            errors=errors,
        )

    engine, timings.engine_load_ms = timed_call(create_engine, config)
    timings.peak_rss_mb = peak_rss_mb()

    frames = generate_mock_frames(num_frames, h=profile.frame_size, w=profile.frame_size)
    queries = (MOCK_QUERIES * ((num_queries + len(MOCK_QUERIES) - 1) // len(MOCK_QUERIES)))[:num_queries]

    for _ in range(warmup):
        _, timings.vision_warmup_ms = timed_call(engine.encode_frames, frames[:1])

    _, timings.vision_total_ms = timed_call(engine.encode_frames, frames)
    timings.vision_ms_per_frame = timings.vision_total_ms / max(num_frames, 1)

    for _ in range(warmup):
        _, timings.text_warmup_ms = timed_call(engine.encode_text, [queries[0]])

    _, timings.text_total_ms = timed_call(engine.encode_text, queries)
    timings.text_ms_per_query = timings.text_total_ms / max(len(queries), 1)

    itm_ms = 0.0
    if profile.has_itm and hasattr(engine, "score_itm"):
        itm_frames = generate_mock_frames(frames_per_candidate, h=384, w=384)
        for _ in range(warmup):
            _, timings.itm_warmup_ms = timed_call(engine.score_itm, itm_frames, queries[0])

        t0 = time.perf_counter()
        for _ in range(num_candidates):
            engine.score_itm(itm_frames, queries[0])
        itm_ms = (time.perf_counter() - t0) * 1000.0
        timings.itm_total_ms = itm_ms
        timings.itm_ms_per_candidate = itm_ms / max(num_candidates, 1)
    elif profile.has_itm:
        notes.append("ITM enabled in config but engine lacks score_itm()")

    # Simulated end-to-end query (stage-1 text + stage-2 ITM on top-K; Qdrant excluded)
    timings.e2e_simulated_ms = (
        timings.text_ms_per_query
        + timings.itm_ms_per_candidate * num_candidates
    )
    if profile.clip_backend == "rn50" and profile.has_itm:
        notes.append(
            "Hybrid e2e: CLIP RN50 stage-1 Qdrant search not timed; "
            "ITM uses BLIP-1 ViT frames @ 384px"
        )

    cosine = None
    ref_used = None
    if ref_path and profile.clip_backend == "rn50":
        cosine, ref_used = validate_cosine_vs_ref(engine, ref_path, profile.frame_size, notes)

    timings.peak_rss_mb = peak_rss_mb()
    return BenchmarkResult(
        profile=profile,
        timings=timings,
        num_frames=num_frames,
        num_queries=num_queries,
        num_candidates=num_candidates,
        frames_per_candidate=frames_per_candidate,
        platform=platform.platform(),
        cosine_vs_ref=cosine,
        ref_path=ref_used,
        notes=notes,
        errors=errors,
    )


# ---------------------------------------------------------------------------
# DPU vision-only benchmark (RN50 trunk vs BLIP-1 ViT)
# ---------------------------------------------------------------------------

@dataclass
class VisionDpuResult:
    label: str
    xmodel_path: str
    frame_size: int
    num_frames: int
    load_ms: float
    warmup_ms: float
    total_ms: float
    ms_per_frame: float
    fps: float
    dpu_subgraphs: int | None = None
    output_shape: list[int] | None = None
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clip_preprocess_bgr(frame_bgr: np.ndarray, size: int) -> np.ndarray:
    """CLIP-style resize + normalize for a single BGR uint8 frame → NHWC float."""
    import cv2

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    x = rgb.astype(np.float32) / 255.0
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    return ((x - mean) / std)[np.newaxis, ...]


def benchmark_dpu_vision(
    label: str,
    xmodel_path: Path,
    frame_size: int,
    num_frames: int,
    warmup: int,
) -> VisionDpuResult:
    errors: list[str] = []
    if not xmodel_path.is_file():
        return VisionDpuResult(
            label=label,
            xmodel_path=str(xmodel_path),
            frame_size=frame_size,
            num_frames=num_frames,
            load_ms=0.0,
            warmup_ms=0.0,
            total_ms=0.0,
            ms_per_frame=0.0,
            fps=0.0,
            errors=[f"xmodel not found: {xmodel_path}"],
        )

    try:
        import xir
        import vart
    except ImportError as exc:
        return VisionDpuResult(
            label=label,
            xmodel_path=str(xmodel_path),
            frame_size=frame_size,
            num_frames=num_frames,
            load_ms=0.0,
            warmup_ms=0.0,
            total_ms=0.0,
            ms_per_frame=0.0,
            fps=0.0,
            errors=[f"VART/xir not available: {exc}"],
        )

    t0 = time.perf_counter()
    graph = xir.Graph.deserialize(str(xmodel_path))
    root = graph.get_root_subgraph()
    children = root.get_children()
    dpu_subs = [
        s for s in children
        if s.has_attr("device") and s.get_attr("device").upper() == "DPU"
    ]
    runner = vart.Runner.create_runner(dpu_subs[0], "run")
    load_ms = (time.perf_counter() - t0) * 1000.0

    in_tensor = runner.get_input_tensors()[0]
    out_tensor = runner.get_output_tensors()[0]
    in_shape = tuple(in_tensor.dims)
    out_shape = tuple(out_tensor.dims)
    fix_point = in_tensor.get_attr("fix_point")
    in_scale = 2 ** fix_point

    frames = generate_mock_frames(num_frames, h=frame_size, w=frame_size)

    def _run_one(frame_bgr: np.ndarray) -> None:
        inp = _clip_preprocess_bgr(frame_bgr, frame_size)
        if inp.shape != in_shape:
            # Some graphs expect NCHW
            if len(in_shape) == 4 and in_shape[1] == 3:
                inp = np.transpose(inp, (0, 3, 1, 2))
        inp_q = (inp * in_scale).astype(np.int8)
        out_q = np.empty(out_shape, dtype=np.int8, order="C")
        job = runner.execute_async([inp_q], [out_q])
        runner.wait(job)

    for _ in range(warmup):
        t_w0 = time.perf_counter()
        _run_one(frames[0])
        warmup_ms = (time.perf_counter() - t_w0) * 1000.0

    t0 = time.perf_counter()
    for fr in frames:
        _run_one(fr)
    total_ms = (time.perf_counter() - t0) * 1000.0

    return VisionDpuResult(
        label=label,
        xmodel_path=str(xmodel_path),
        frame_size=frame_size,
        num_frames=num_frames,
        load_ms=load_ms,
        warmup_ms=warmup_ms,
        total_ms=total_ms,
        ms_per_frame=total_ms / max(num_frames, 1),
        fps=num_frames / (total_ms / 1000.0) if total_ms > 0 else 0.0,
        dpu_subgraphs=len(dpu_subs),
        output_shape=list(out_shape),
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_pipeline_result(result: BenchmarkResult) -> None:
    p = result.profile
    t = result.timings
    print("=" * 72)
    print(f"  Config     : {p.config_path} ({p.name})")
    print(f"  Vision     : {p.vision_label}")
    print(f"  embed_dim  : {p.embed_dim}  |  frame_size: {p.frame_size}px  |  MACRO: {p.macro_pool}")
    print("-" * 72)
    print(f"  Engine load          : {t.engine_load_ms:8.1f} ms")
    print(f"  Vision encode        : {t.vision_ms_per_frame:8.2f} ms/frame  ({result.num_frames} frames)")
    print(f"  Text encode          : {t.text_ms_per_query:8.2f} ms/query  ({result.num_queries} queries)")
    if p.has_itm:
        print(f"  ITM rerank           : {t.itm_ms_per_candidate:8.2f} ms/candidate  ({result.num_candidates} cands)")
        print(f"  E2E simulated*       : {t.e2e_simulated_ms:8.1f} ms/query")
        print("    * text + ITM×candidates; excludes Qdrant search")
    if t.peak_rss_mb is not None:
        print(f"  Peak RSS             : {t.peak_rss_mb:8.1f} MB")
    if result.cosine_vs_ref is not None:
        print(f"  Cosine vs FP32 ref   : {result.cosine_vs_ref:.4f}")
    for note in result.notes:
        print(f"  NOTE: {note}")
    for err in result.errors:
        print(f"  ERROR: {err}")
    print("=" * 72)


def print_vision_comparison(results: list[VisionDpuResult]) -> None:
    print("\n" + "=" * 72)
    print("  DPU VISION ENCODER COMPARISON (DPU subgraph only — not full hybrid pipeline)")
    print("=" * 72)
    print(f"  {'Label':<28} {'ms/frame':>10} {'FPS':>8} {'subgraphs':>10} {'output shape':>18}")
    print("-" * 72)
    for r in results:
        sg = str(r.dpu_subgraphs) if r.dpu_subgraphs is not None else "n/a"
        shape = str(r.output_shape) if r.output_shape else "n/a"
        print(f"  {r.label:<28} {r.ms_per_frame:10.2f} {r.fps:8.2f} {sg:>10} {shape:>18}")
        for err in r.errors:
            print(f"    ERROR: {err}")
    print("=" * 72)
    if len(results) == 2 and all(r.ms_per_frame > 0 for r in results):
        ratio = results[0].ms_per_frame / results[1].ms_per_frame
        faster = results[0].label if results[0].ms_per_frame < results[1].ms_per_frame else results[1].label
        print(f"  Faster DPU vision: {faster}")
        print(f"  ms/frame ratio (RN50/BLIP-1): {ratio:.2f}x")


def print_thesis_comparison(results: list[BenchmarkResult]) -> None:
    ok = [r for r in results if not r.errors]
    print("\n" + "=" * 72)
    print("  THESIS PIPELINE COMPARISON (KV260)")
    print("=" * 72)
    print(
        f"  {'Name':<22} {'vision ms/f':>11} {'text ms/q':>10} "
        f"{'ITM ms/c':>10} {'e2e ms/q':>10} {'RSS MB':>8}"
    )
    print("-" * 72)
    for r in results:
        t = r.timings
        rss = f"{t.peak_rss_mb:.0f}" if t.peak_rss_mb is not None else "n/a"
        itm = f"{t.itm_ms_per_candidate:.1f}" if r.profile.has_itm else "—"
        e2e = f"{t.e2e_simulated_ms:.0f}" if r.profile.has_itm else f"{t.text_ms_per_query:.0f}"
        err = " [ERR]" if r.errors else ""
        print(
            f"  {r.profile.name:<22} {t.vision_ms_per_frame:11.2f} {t.text_ms_per_query:10.2f} "
            f"{itm:>10} {e2e:>10} {rss:>8}{err}"
        )
    print("=" * 72)
    if len(ok) >= 2:
        print("  Use these MEASURED values in thesis tables (replace prior estimates).")


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nResults saved to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kria KV260 benchmark — thesis pipeline + DPU vision comparison",
    )
    parser.add_argument(
        "--mode",
        choices=("pipeline", "vision", "both"),
        default="pipeline",
        help="pipeline=full engine; vision=DPU xmodel only; both=run sequentially",
    )
    parser.add_argument("--config", type=str, default="", help="Single config YAML path")
    parser.add_argument(
        "--compare",
        choices=tuple(THESIS_PRESETS.keys()),
        default="",
        help="Run preset config suite (e.g. thesis)",
    )
    parser.add_argument("--num-frames", type=int, default=100, help="Frames for vision benchmark")
    parser.add_argument("--num-queries", type=int, default=4, help="Text queries to average")
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=50,
        help="ITM candidates per simulated query (thesis default top-50)",
    )
    parser.add_argument(
        "--frames-per-candidate",
        type=int,
        default=5,
        help="Frames scored per ITM candidate",
    )
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations per stage")
    parser.add_argument(
        "--rn50-xmodel",
        type=str,
        default=DEFAULT_RN50_XMODEL,
        help="RN50 DPU trunk xmodel (vision mode)",
    )
    parser.add_argument(
        "--blip1-xmodel",
        type=str,
        default=DEFAULT_BLIP1_XMODEL,
        help="BLIP-1 ViT xmodel (vision mode)",
    )
    parser.add_argument(
        "--ref-embeddings",
        type=str,
        default=DEFAULT_RN50_REF,
        help="FP32 RN50 reference for cosine check",
    )
    parser.add_argument(
        "--compare-vision",
        action="store_true",
        help="In vision/both mode: benchmark RN50 trunk vs BLIP-1 ViT xmodels",
    )
    parser.add_argument("-o", "--output", type=str, default="", help="JSON output path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = find_repo_root()
    setup_import_path(repo_root)

    print("=" * 72)
    print("  NLVS Kria KV260 Benchmark")
    print("=" * 72)
    print(f"  Repo root  : {repo_root}")
    print(f"  Platform   : {platform.platform()}")
    print(f"  Mode       : {args.mode}")

    payload: dict[str, Any] = {
        "platform": platform.platform(),
        "repo_root": str(repo_root),
        "mode": args.mode,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    if args.mode in ("pipeline", "both"):
        pipeline_results: list[BenchmarkResult] = []
        ref_path = Path(args.ref_embeddings)
        if not ref_path.is_absolute():
            ref_path = repo_root / ref_path

        if args.compare:
            for name, rel_cfg in THESIS_PRESETS[args.compare]:
                cfg_path = repo_root / rel_cfg
                print(f"\n>>> Pipeline benchmark: {name} ({cfg_path})")
                if not cfg_path.is_file():
                    print(f"    SKIP — config not found")
                    pipeline_results.append(
                        BenchmarkResult(
                            profile=PipelineProfile(
                                name=name,
                                config_path=str(cfg_path),
                                engine_type="",
                                clip_backend="unknown",
                                embed_dim=0,
                                frame_size=0,
                                macro_pool=False,
                                has_itm=False,
                                vision_label="missing config",
                            ),
                            timings=StageTimings(),
                            num_frames=args.num_frames,
                            num_queries=args.num_queries,
                            num_candidates=args.num_candidates,
                            frames_per_candidate=args.frames_per_candidate,
                            platform=platform.platform(),
                            errors=[f"Config not found: {cfg_path}"],
                        )
                    )
                    continue
                result = benchmark_pipeline(
                    cfg_path,
                    preset_name=name,
                    num_frames=args.num_frames,
                    num_queries=args.num_queries,
                    num_candidates=args.num_candidates,
                    frames_per_candidate=args.frames_per_candidate,
                    warmup=args.warmup,
                    ref_path=ref_path,
                )
                pipeline_results.append(result)
                print_pipeline_result(result)

            if len(pipeline_results) > 1:
                print_thesis_comparison(pipeline_results)
            payload["pipeline"] = [r.to_dict() for r in pipeline_results]

        elif args.config:
            cfg_path = Path(args.config)
            if not cfg_path.is_absolute():
                cfg_path = repo_root / cfg_path
            result = benchmark_pipeline(
                cfg_path,
                preset_name=cfg_path.stem,
                num_frames=args.num_frames,
                num_queries=args.num_queries,
                num_candidates=args.num_candidates,
                frames_per_candidate=args.frames_per_candidate,
                warmup=args.warmup,
                ref_path=ref_path,
            )
            print_pipeline_result(result)
            payload["pipeline"] = [result.to_dict()]
        else:
            print("\n[!] pipeline mode needs --config or --compare thesis")

    if args.mode in ("vision", "both") or args.compare_vision:
        vision_results = [
            benchmark_dpu_vision(
                "CLIP RN50 DPU trunk",
                repo_root / args.rn50_xmodel,
                frame_size=224,
                num_frames=args.num_frames,
                warmup=args.warmup,
            ),
            benchmark_dpu_vision(
                "BLIP-1 ViT-B/16 DPU",
                repo_root / args.blip1_xmodel,
                frame_size=384,
                num_frames=args.num_frames,
                warmup=args.warmup,
            ),
        ]
        print_vision_comparison(vision_results)
        payload["vision_dpu"] = [r.to_dict() for r in vision_results]
        payload["vision_dpu_note"] = (
            "RN50 row is DPU trunk only; full hybrid adds CPU AttentionPool (~1–4 ms). "
            "BLIP-1 row is DPU ViT subgraph; ITM cross-attention runs on ARM separately."
        )

    if args.output:
        out = Path(args.output)
        if not out.is_absolute():
            out = repo_root / out
        save_json(out, payload)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
