"""
Landsense4u Multi-Spectral Landslide Segmentation Workbench (Streamlit Entry Point)
Sidebar-free, presenter-ready Dual-Theme (Dark Editorial / Light White Studio) app.

Run locally:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

_FAVICON_PATH = Path(__file__).resolve().parent / "assets" / "favicon.png"

st.set_page_config(
    page_title="Landsense4u | Segmentasi Longsor Multi-Spektral Citra Satelit",
    page_icon=str(_FAVICON_PATH) if _FAVICON_PATH.exists() else ":material/landscape:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from app.ui.benchmark_view import render_benchmark_page
from app.ui.footer import render_author_footer
from app.ui.landing_page import render_landing_page
from app.ui.live_lab import render_live_lab
from app.ui.loading_screen import render_page_transition, render_splash_once
from app.ui.model_explorer import render_architecture_lab, render_model_explorer
from app.ui.navbar import render_navbar, sync_selected_model
from app.ui.registry import RECORD_BY_EXP, VERIFIED_BENCHMARK_RECORDS
from app.ui.runtime_io import resolve_project_checkpoints

# 1. Initialize clean canonical session state (100% sidebar-free)
all_exp_keys = [r["Experiment"] for r in VERIFIED_BENCHMARK_RECORDS]
if "theme" not in st.session_state or st.session_state["theme"] not in ("dark", "light"):
    st.session_state["theme"] = "dark"
if "page" not in st.session_state:
    st.session_state["page"] = "Home"
if "selected_exp_key" not in st.session_state or st.session_state["selected_exp_key"] not in RECORD_BY_EXP:
    sync_selected_model(all_exp_keys[0])

st.session_state.setdefault("live_tta_mode", "d4_4x")
st.session_state.setdefault("live_min_px", 4)

active_theme = st.session_state["theme"]
active_page = st.session_state["page"]
selected_exp_key = st.session_state["selected_exp_key"]

# 2. Inject base dark stylesheet + dynamic Light Mode ("White Studio") overrides
CSS_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"
LIGHT_CSS_PATH = Path(__file__).resolve().parent / "assets" / "light_overrides.css"
if CSS_PATH.exists():
    st.html(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>")
if active_theme == "light" and LIGHT_CSS_PATH.exists():
    st.html(f"<style>{LIGHT_CSS_PATH.read_text(encoding='utf-8')}</style>")

# 3. Initial 1x-per-session splash overlay + smooth page-transition veil
render_splash_once()
render_page_transition()

# 4. Resolve local checkpoints without eager PyTorch loading (Live Lab loads lazily on demand)
checkpoint_map = resolve_project_checkpoints()

# 5. Top Floating Pill Navbar + Tactile Dark/Light Theme Switch
render_navbar(cached_count=len(checkpoint_map), theme=active_theme)

# 6. Page Routing (all controls are directly inline on-canvas)
if active_page == "Home":
    render_landing_page()
elif active_page == "Benchmark":
    render_benchmark_page()
elif active_page == "Model Explorer":
    render_model_explorer(selected_exp_key, checkpoint_map)
elif active_page == "Architecture Lab":
    render_architecture_lab(selected_exp_key)
else:
    render_live_lab(
        selected_exp_key=selected_exp_key,
        checkpoint_map=checkpoint_map,
    )

# 7. Author Credits Footer (ITERA Teknik Geofisika)
render_author_footer()
