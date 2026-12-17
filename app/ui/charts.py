"""Shared Dual-Theme (Obsidian Geo-AI Dark & Scientific Paper Light) Plotly, Matplotlib & DataFrame helpers."""
from __future__ import annotations

import logging
import math

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

# Colorblind-safe 4-Model Family Categorical Palette (U-Net, ResU-Net, SegFormer, SSL4EO-S12 + Ensemble)
CHART_PALETTE = ["#38BDF8", "#A78BFA", "#FB923C", "#34D399", "#F43F5E", "#FBBF24"]

FAMILY_COLORS_DARK = {
    "U-Net": "#38BDF8",       # Sky Blue
    "ResU-Net": "#A78BFA",    # Soft Violet
    "SegFormer": "#FB923C",   # Warm Orange
    "SSL4EO-S12": "#34D399",  # Emerald Mint
    "Ensemble": "#00E5FF",    # Electric Cyan
}
FAMILY_COLORS_LIGHT = {
    "U-Net": "#0284C7",       # Ocean Blue
    "ResU-Net": "#6D28D9",    # Deep Violet
    "SegFormer": "#EA580C",   # Burnt Orange
    "SSL4EO-S12": "#059669",  # Deep Emerald
    "Ensemble": "#0F766E",    # Deep Teal
}


def model_family_from_code(code: str) -> str:
    """Maps experiment code (E1..E7, A1, A2, ENS) to its 4-family categorical palette group."""
    c = str(code).upper().strip()
    if c == "ENS":
        return "Ensemble"
    if c == "E1":
        return "U-Net"
    if c in ("E2", "E5", "A1", "A2"):
        return "ResU-Net"
    if c in ("E3", "E6"):
        return "SegFormer"
    return "SSL4EO-S12"


def family_color(code_or_family: str, is_light: bool | None = None) -> str:
    """Returns the balanced categorical hex color for a model code or family name."""
    light = (get_theme() == "light") if is_light is None else is_light
    pal = FAMILY_COLORS_LIGHT if light else FAMILY_COLORS_DARK
    if code_or_family in pal:
        return pal[code_or_family]
    return pal[model_family_from_code(code_or_family)]


def get_theme() -> str:
    """Returns active UI theme ('dark' or 'light')."""
    t = st.session_state.get("theme", "dark")
    return "light" if t == "light" else "dark"


def themed_dataframe(df: pd.DataFrame, **kwargs) -> None:
    """Renders st.dataframe cleanly in both Obsidian Geo-AI Dark and Scientific Paper Light modes."""
    if get_theme() == "light":
        try:
            styled = df.style.set_properties(
                **{"background-color": "#FFFFFF", "color": "#0F172A", "border-color": "#E2E8F0"}
            )
            st.dataframe(styled, **kwargs)
            return
        except Exception as exc:
            logger.debug("Light-mode Styler fallback triggered: %s", exc)
    st.dataframe(df, **kwargs)


def render_dark_image_figure(
    img_arr,
    title: str,
    cmap=None,
    vmin=None,
    vmax=None,
    colorbar: bool = False,
    figsize=(4.4, 4.4),
) -> None:
    """Renders a Matplotlib image figure styled dynamically for Obsidian Geo-AI Dark or Scientific Paper Light."""
    is_light = get_theme() == "light"
    bg_hex = "#FFFFFF" if is_light else "#131926"
    title_hex = "#0F172A" if is_light else "#F1F5F9"
    tick_hex = "#475569" if is_light else "#94A3B8"
    edge_hex = "#CBD5E1" if is_light else "#263147"

    fig, ax = plt.subplots(figsize=figsize, facecolor=bg_hex)
    ax.set_facecolor(bg_hex)
    im = ax.imshow(img_arr, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9.6, fontweight="bold", color=title_hex, pad=7)
    ax.axis("off")
    if colorbar:
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=8, colors=tick_hex)
        cb.outline.set_edgecolor(edge_hex)
    plt.tight_layout(pad=0.55)
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def dark_plotly_layout(fig: go.Figure, title: str = "", height: int = 380, legend_top: bool = True) -> go.Figure:
    """Applies cohesive transparent Obsidian Geo-AI Dark or Scientific Paper Light styling to Plotly figures."""
    is_light = get_theme() == "light"
    tpl = "plotly_white" if is_light else "plotly_dark"
    ink = "#0F172A" if is_light else "#E2E8F0"
    title_ink = "#0F172A" if is_light else "#F1F5F9"
    muted_ink = "#475569" if is_light else "#94A3B8"
    leg_ink = "#334155" if is_light else "#CBD5E1"
    grid_c = "rgba(203,213,225,0.75)" if is_light else "rgba(38,49,71,0.72)"
    zero_c = "#CBD5E1" if is_light else "#364563"
    line_c = "#CBD5E1" if is_light else "#263147"
    hov_bg = "#FFFFFF" if is_light else "#1B2335"
    hov_bd = "#CBD5E1" if is_light else "#364563"

    leg = (
        dict(orientation="h", yanchor="bottom", y=1.03, xanchor="center", x=0.5, font=dict(size=11, color=leg_ink))
        if legend_top
        else dict(font=dict(size=11, color=leg_ink))
    )
    fig.update_layout(
        template=tpl,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        font=dict(family="Inter, sans-serif", color=ink, size=12),
        title=dict(text=title, font=dict(family="Space Grotesk, sans-serif", size=14.5, color=title_ink), x=0.01, y=0.97)
        if title
        else None,
        margin=dict(l=46, r=20, t=58 if title else 30, b=44),
        legend=leg,
        hoverlabel=dict(bgcolor=hov_bg, bordercolor=hov_bd, font=dict(family="JetBrains Mono, monospace", size=11.5, color=title_ink)),
    )
    fig.update_xaxes(
        gridcolor=grid_c,
        zerolinecolor=zero_c,
        linecolor=line_c,
        tickfont=dict(color=muted_ink),
        title_font=dict(color=muted_ink, size=11.5),
    )
    fig.update_yaxes(
        gridcolor=grid_c,
        zerolinecolor=zero_c,
        linecolor=line_c,
        tickfont=dict(color=muted_ink),
        title_font=dict(color=muted_ink, size=11.5),
    )
    return fig


def plotly_confusion_matrix(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    title: str,
    unit: str = "px",
    height: int = 350,
    verbose_axes: bool = False,
) -> go.Figure:
    """Unified Dual-Theme log-scaled interactive Plotly Confusion Matrix across all pages."""
    is_light = get_theme() == "light"
    z = [[tn, fp], [fn, tp]]
    total = max(1, tn + fp + fn + tp)
    labels = [
        [f"TN: {tn:,}<br>({tn/total*100:.2f}%)", f"FP: {fp:,}<br>({fp/total*100:.2f}%)"],
        [f"FN: {fn:,}<br>({fn/total*100:.2f}%)", f"TP: {tp:,}<br>({tp/total*100:.2f}%)"],
    ]
    z_vis = [[math.log1p(v) for v in row] for row in z]
    cscale = (
        [[0.0, "#1E293B"], [0.45, "#5B21B6"], [0.78, "#7C3AED"], [1.0, "#EA580C"]]
        if is_light
        else [[0.0, "#131926"], [0.45, "#4C1D95"], [0.78, "#8B5CF6"], [1.0, "#FB855B"]]
    )
    x_lbls = ["Pred: Background (0)", "Pred: Landslide (1)"] if verbose_axes else ["Pred: Background", "Pred: Landslide"]
    y_lbls = ["True: Background (0)", "True: Landslide (1)"] if verbose_axes else ["True: Background", "True: Landslide"]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vis,
            x=x_lbls,
            y=y_lbls,
            text=labels,
            texttemplate="%{text}",
            textfont=dict(family="JetBrains Mono, monospace", size=11.5, color="#FFFFFF"),
            colorscale=cscale,
            showscale=False,
            customdata=z,
            hovertemplate="%{y}<br>%{x}<br>Count: %{customdata:,} " + unit + "<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return dark_plotly_layout(fig, title=title, height=height, legend_top=False)


def build_agreement_map(rgb_vis: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray) -> tuple[np.ndarray, dict]:
    """Overlays colorblind-safe pixel agreement between Model A & Model B (Cyan=Both, Violet=Only A, Amber=Only B)."""
    ba = mask_a >= 0.5
    bb = mask_b >= 0.5
    both = ba & bb
    only_a = ba & (~bb)
    only_b = (~ba) & bb

    out = rgb_vis.astype(np.float32).copy()
    if out.max() > 1.5:
        out = out / 255.0
    out = np.clip(out * 0.70, 0.0, 1.0)

    def _blend(mask: np.ndarray, rgb_col: tuple[float, float, float], alpha: float = 0.78) -> None:
        if mask.any():
            for ch in range(3):
                out[:, :, ch] = np.where(mask, (1.0 - alpha) * out[:, :, ch] + alpha * rgb_col[ch], out[:, :, ch])

    _blend(both, (0.00, 0.90, 1.00), 0.78)     # Electric Cyan #00E5FF
    _blend(only_a, (0.65, 0.55, 0.98), 0.82)   # Soft Violet #A78BFA
    _blend(only_b, (0.98, 0.57, 0.24), 0.82)   # Warm Orange #FB923C

    union = int((ba | bb).sum())
    both_px = int(both.sum())
    counts = {
        "both": both_px,
        "only_a": int(only_a.sum()),
        "only_b": int(only_b.sum()),
        "agreement_iou": (both_px / union) if union > 0 else 1.0,
    }
    return np.clip(out, 0.0, 1.0), counts
