#!/usr/bin/env python3
"""
app.py — Streamlit demo for NLVS on KV260 (RN50 + optional FILIP/ITM stage-2).

Usage (on board):
    source kv260/board/setup_env.sh
    CONFIG=config/kria_filip_rn50.yaml streamlit run app.py \\
        --server.address 0.0.0.0 --server.port 8501

Or:
    bash kv260/board/run_streamlit.sh filip
"""

from __future__ import annotations

import datetime
import os
import tempfile
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import streamlit as st
import yaml

from src.config_loader import normalize_config, resolve_stage2_reranker
from src.ingest_p3 import describe_ingest

_DEFAULT_CONFIG = os.environ.get("CONFIG", "config/kria_filip_rn50.yaml")
_ROOT = Path(__file__).resolve().parent


def _get_searcher_types():
    from src.searcher import NLVideoSearcher, SearchResult, _normalize_query

    return NLVideoSearcher, SearchResult, _normalize_query


def _fmt_wall(ts: float) -> str:
    if ts <= 0:
        return ""
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _thumbnail(video_path: str, t_sec: float, w: int = 320, h: int = 180) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        return cv2.cvtColor(cv2.resize(frame, (w, h)), cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


@st.cache_resource
def _load_searcher(config_path: str):
    """
    One NLVideoSearcher per config: shared index + search engine (KriaEngine + Qdrant + reranker).
    Warmup runs once here so Streamlit startup loads both paths before any tab action.
    """
    NLVideoSearcher, _, _ = _get_searcher_types()
    t0 = time.perf_counter()
    s = NLVideoSearcher.from_config(config_path)
    init_ms = (time.perf_counter() - t0) * 1000
    warm = s.warmup()
    warm["_init_ms"] = round(init_ms, 1)
    s._warmup_stats = warm  # noqa: SLF001 — UI readout only
    return s


def _config_summary(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = normalize_config(yaml.safe_load(f))
    search = cfg.get("search", {})
    eng = cfg.get("engine", {})
    idx = cfg.get("index", {})
    return {
        "path": path,
        "stage2": resolve_stage2_reranker(search),
        "ingest": describe_ingest(cfg),
        "video_backend": cfg.get("pipeline", {}).get("video_backend", "opencv"),
        "collection": idx.get("qdrant_collection", "?"),
        "embed_dim": idx.get("embed_dim", eng.get("embed_dim", "?")),
        "template": search.get("template_strategy", "full"),
        "retrieval_k": search.get("retrieval_top_k", search.get("top_k", 5)),
        "final_k": search.get("final_k", search.get("top_k", 5)),
        "filip_n_frames": search.get("filip_n_frames", 5),
    }


st.set_page_config(
    page_title="NLVS KV260",
    page_icon="📹",
    layout="wide",
)

config_path = st.sidebar.text_input("Config YAML", value=_DEFAULT_CONFIG)
if not os.path.isfile(config_path):
    st.error(f"Config not found: {config_path}")
    st.stop()

meta = _config_summary(config_path)
st.sidebar.markdown(
    f"**Profile**  \n"
    f"- stage-2: `{meta['stage2']}`  \n"
    f"- ingest: `{meta['ingest']}`  \n"
    f"- Qdrant: `{meta['collection']}`  \n"
    f"- embed: {meta['embed_dim']}d  \n"
    f"- templates: `{meta['template']}`  \n"
    f"- retrieval_top_k: {meta['retrieval_k']}"
)

top_k = st.sidebar.number_input("Top-K", 1, 20, int(meta.get("final_k", 5)))
score_threshold = st.sidebar.slider("Min score", 0.0, 0.6, 0.10, 0.01)
use_templates = st.sidebar.toggle("CLIP templates", value=True)
auto_rerank = meta["stage2"] in ("filip", "itm")
use_reranker = st.sidebar.toggle(
    "Stage-2 reranker",
    value=auto_rerank,
    help=f"Config stage2_reranker={meta['stage2']}",
)

if st.sidebar.button("🔄 Reconnect Qdrant"):
    _load_searcher.clear()
    st.rerun()

# Eager bootstrap: load shared index+search engine at startup (not on first button click).
with st.spinner("Loading NLVS engine (DPU + text + reranker)…"):
    try:
        searcher = _load_searcher(config_path)
        _warm = getattr(searcher, "_warmup_stats", {})
        _rer = type(searcher._reranker).__name__ if searcher._reranker else "None"
        _n_vec = 0
        if searcher._qdrant_client:
            _n_vec = (
                searcher._qdrant_client.get_collection(searcher._qdrant_collection).points_count
                or 0
            )
        st.sidebar.success(
            f"Engine ready · reranker `{_rer}` · `{_n_vec}` vectors\n\n"
            f"init {_warm.get('_init_ms', '?')} ms · "
            f"index warm {_warm.get('index_warmup_ms', '?')} ms · "
            f"search warm {_warm.get('search_warmup_ms', '?')} ms"
        )
    except Exception as exc:
        st.sidebar.error(f"Engine load failed: {exc}")
        st.error(f"Cannot start NLVS: {exc}")
        st.stop()

st.title("📹 NLVS — KV260 Search Demo")
st.caption(
    f"Config: `{config_path}` · stage-2: **{meta['stage2']}** · "
    f"ingest: `{meta['ingest']}` · collection: `{meta['collection']}`"
)

tab_index, tab_search = st.tabs(["📁 Index", "🔍 Search"])

with tab_index:
    st.subheader("Index video")
    if meta.get("video_backend") in ("gstreamer_vcu", "gstreamer_vvas"):
        st.info(
            "VCU/GStreamer ingest — indexing ~1–2 min for a 2 min clip (OMX sparse). "
            "Watch terminal logs for segment progress."
        )
    col_a, col_b = st.columns(2)
    with col_a:
        video_path = st.text_input(
            "Video path on board",
            value="/home/petalinux/Prototype/segments/indoor_03.mp4",
            help="Absolute path to .mp4 on KV260",
        )
        index_path_btn = st.button("Index file", type="primary", use_container_width=True)
    with col_b:
        uploaded = st.file_uploader("Or upload", type=["mp4", "avi", "mov", "mkv"])
        index_upload_btn = st.button("Index upload", use_container_width=True)

    if index_path_btn and video_path:
        if not os.path.isfile(video_path):
            st.error(f"File not found: {video_path}")
        else:
            with st.spinner("Indexing…"):
                t0 = time.perf_counter()
                n = searcher.index_video(video_path)
                elapsed = time.perf_counter() - t0
            st.success(f"Indexed **{n}** segments in {elapsed:.1f}s from `{video_path}`")

    if index_upload_btn and uploaded:
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        with st.spinner(f"Indexing {uploaded.name}…"):
            t0 = time.perf_counter()
            n = searcher.index_video(tmp_path)
            elapsed = time.perf_counter() - t0
        os.unlink(tmp_path)
        st.success(f"Indexed **{n}** segments in {elapsed:.1f}s")

    try:
        if searcher._qdrant_client:
            cnt = searcher._qdrant_client.get_collection(searcher._qdrant_collection).points_count
            reranker = type(searcher._reranker).__name__ if searcher._reranker else "None"
            st.info(f"**{cnt}** vectors in `{searcher._qdrant_collection}` · reranker: `{reranker}`")
    except Exception as exc:
        st.warning(f"Qdrant: {exc}")

with tab_search:
    try:
        n_vec = 0
        if searcher._qdrant_client:
            n_vec = searcher._qdrant_client.get_collection(searcher._qdrant_collection).points_count or 0
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    if n_vec == 0:
        st.warning("Index empty — index a video in the **Index** tab first.")
    else:
        st.success(f"**{n_vec}** vectors ready · reranker: `{type(searcher._reranker).__name__ if searcher._reranker else 'None'}`")

    query = st.text_input(
        "Query",
        placeholder="a person walking in the hallway",
        disabled=n_vec == 0,
    )
    search_btn = st.button("🔍 Search", type="primary", disabled=n_vec == 0 or not query)

    if search_btn and query:
        _, _, _normalize_query = _get_searcher_types()
        cleaned = _normalize_query(query)
        if cleaned.lower() != query.strip().lower():
            st.caption(f'Normalised: "{query}" → "{cleaned}"')
        with st.spinner("Searching…"):
            t0 = time.perf_counter()
            results = searcher.search(
                query,
                top_k=int(top_k),
                score_threshold=score_threshold,
                use_templates=use_templates,
                use_reranker=use_reranker,
            )
            elapsed = time.perf_counter() - t0
        st.session_state["results"] = results
        st.session_state["elapsed"] = elapsed
        st.session_state["last_query"] = query

    if "results" in st.session_state:
        results = st.session_state["results"]
        elapsed = st.session_state["elapsed"]
        if not results:
            st.info("No results above threshold.")
        else:
            st.write(f"**{len(results)}** results — **{elapsed*1000:.0f} ms** (warm)")
            for res in results:
                c1, c2 = st.columns([1, 3])
                mid = (res.start_time + res.end_time) / 2.0
                with c1:
                    if os.path.isfile(res.video_path):
                        thumb = _thumbnail(res.video_path, mid)
                        if thumb is not None:
                            st.image(thumb, use_container_width=True)
                with c2:
                    st.progress(min(res.score / 0.6, 1.0), text=f"Score {res.score:.4f}")
                    wall = _fmt_wall(res.absolute_start)
                    st.markdown(
                        f"**#{res.rank}** · `{res.cam_id}` · "
                        f"`{res.start_time:.1f}s`–`{res.end_time:.1f}s`"
                        + (f" · {wall}" if wall else "")
                    )
                    st.caption(res.video_path)
                st.divider()
