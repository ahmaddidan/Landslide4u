"""Initial 1x-per-session splash overlay & smooth page-transition veil (non-blocking, reduced-motion safe)."""
from __future__ import annotations

import streamlit as st

from app.ui.runtime_io import load_asset_data_uri

PAGE_TRANSITION_LABELS = {
    "Home": "RETURNING TO LANDSENSE4U PORTAL",
    "Benchmark": "OPENING 27-RUN BENCHMARK & STATISTICAL LAB",
    "Model Explorer": "LOADING MODEL EXPLORER & ARCHITECTURE SPECS",
    "Architecture Lab": "INITIALIZING INTERACTIVE ARCHITECTURE TREE",
    "Live Lab": "LAUNCHING LIVE SEGMENTATION & HERO COMPARISON LAB",
}


def render_splash_once() -> None:
    """Renders a 1.35s splash overlay exactly once per browser session (always pointer-events: none)."""
    if st.session_state.get("splash_shown", False):
        return
    st.session_state["splash_shown"] = True
    logo_uri = load_asset_data_uri("brand_logo_mark.png")
    core_inner = (
        f'<img class="ls-splash-logo" src="{logo_uri}" alt="Landsense4u Logo" />'
        if logo_uri
        else ""
    )
    st.html(
        f"""
        <div class="ls-splash-overlay" role="status" aria-label="Initializing Landsense4u">
            <div class="ls-splash-core" aria-hidden="true">{core_inner}</div>
            <div class="ls-splash-title">Landsense4u</div>
            <div class="ls-splash-sub">INITIALIZING NEURAL REGISTRY · 9 CONFIGS · 27 VERIFIED RUNS</div>
            <div class="ls-splash-track"><div class="ls-splash-bar"></div></div>
        </div>
        """
    )


def render_page_transition() -> None:
    """Renders a crisp 0.72s non-blocking transition veil whenever switching between pages."""
    target = st.session_state.pop("pending_transition", None)
    if not target:
        return
    seq = st.session_state.get("transition_seq", 0)
    sub = PAGE_TRANSITION_LABELS.get(target, f"OPENING {target.upper()}")
    st.html(
        f"""
        <div class="ls-transition-veil" data-seq="{seq}" role="status" aria-live="polite">
            <div class="ls-trans-badge">
                <span class="ls-trans-dot" aria-hidden="true"></span>
                <span>{sub}</span>
            </div>
            <div class="ls-trans-track"><div class="ls-trans-bar"></div></div>
        </div>
        """
    )
