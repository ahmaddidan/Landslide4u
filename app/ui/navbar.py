"""Top floating pill navigation bar for Landsense4u with tactile Dark/Light toggle."""
from __future__ import annotations

import streamlit as st

from app.ui.runtime_io import load_asset_data_uri

NAV_ITEMS = [
    ("Home", "Home"),
    ("Benchmark", "Benchmark"),
    ("Model Explorer", "Models"),
    ("Architecture Lab", "Architecture"),
    ("Live Lab", "Live Lab"),
]


def sync_selected_model(exp_key: str) -> None:
    """Keep canonical active experiment key in sync across Models, Architecture, and Live Lab."""
    st.session_state["selected_exp_key"] = exp_key
    st.session_state["live_single_engine"] = exp_key


def toggle_theme() -> None:
    """Switch cleanly between Dark Editorial and Light White Studio themes."""
    curr = st.session_state.get("theme", "dark")
    st.session_state["theme"] = "light" if curr == "dark" else "dark"


def navigate_to(page_id: str, exp_key: str | None = None, wb_mode: str | None = None) -> None:
    prev_page = st.session_state.get("page", "Home")
    st.session_state["page"] = page_id
    if page_id != prev_page:
        st.session_state["pending_transition"] = page_id
        st.session_state["transition_seq"] = int(st.session_state.get("transition_seq", 0)) + 1
    if exp_key is not None:
        sync_selected_model(exp_key)
    if wb_mode is not None:
        st.session_state["wb_mode_sel"] = wb_mode


def render_navbar(cached_count: int, theme: str = "dark") -> None:
    current = st.session_state.get("page", "Home")
    is_light = theme == "light"

    c_brand, c_pill, c_theme, c_cta = st.columns([1.22, 3.38, 0.48, 1.12], gap="small", vertical_alignment="center")

    with c_brand:
        logo_uri = load_asset_data_uri("brand_logo_mark.png")
        logo_el = (
            f'<img class="ls-brand-logo" src="{logo_uri}" alt="Landsense4u Logo" />'
            if logo_uri
            else '<span class="ls-brand-mark" aria-hidden="true"></span>'
        )
        st.html(
            f"""
            <div class="ls-nav-brand">
                {logo_el}
                <span class="ls-nav-wordmark">Landsense4u</span>
                <span class="ls-nav-tag">{cached_count}/9 Cached</span>
            </div>
            """
        )

    with c_pill:
        with st.container(key="nav_pill_group"):
            cols = st.columns(len(NAV_ITEMS), gap="small")
            for col, (pid, lbl) in zip(cols, NAV_ITEMS):
                with col:
                    is_active = current == pid
                    st.button(
                        lbl,
                        key=f"nav_btn_{pid.lower().replace(' ', '_')}",
                        type="primary" if is_active else "secondary",
                        width="stretch",
                        on_click=navigate_to,
                        args=(pid,),
                    )

    with c_theme:
        st.button(
            "Switch to Dark Mode" if is_light else "Switch to Light Mode",
            key="theme_toggle_btn",
            on_click=toggle_theme,
            help="Beralih ke Dark Mode" if is_light else "Beralih ke Light (White) Mode",
        )

    with c_cta:
        if current == "Live Lab":
            st.button(
                "View Benchmark",
                key="nav_cta",
                width="stretch",
                on_click=navigate_to,
                args=("Benchmark",),
            )
        else:
            st.button(
                "Open Live Lab",
                key="nav_cta",
                width="stretch",
                on_click=navigate_to,
                args=("Live Lab",),
            )
