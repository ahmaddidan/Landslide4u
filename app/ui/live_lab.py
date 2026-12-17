"""Live Lab: All-9 + Ensemble Hero Comparisons, Multi-Patch Gallery, Single/Ensemble Live & Head-to-Head."""
from __future__ import annotations

import glob
import io
import os

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from app.ui.charts import (
    build_agreement_map,
    dark_plotly_layout,
    family_color,
    get_theme,
    plotly_confusion_matrix,
    render_dark_image_figure,
    themed_dataframe,
)
from app.ui.navbar import sync_selected_model
from app.ui.registry import (
    ALL9_CANONICAL_ORDER,
    RECORD_BY_EXP,
    RESEARCH_GROUPS,
    RESEARCH_GROUP_TERRAIN_OPTS,
    SAMPLE_LABELS,
    SAMPLE_ORDER,
    SHOWCASE_HERO_PATCHES,
    VERIFIED_BENCHMARK_RECORDS,
    compute_macro_and_acc,
)
from app.ui.runtime_io import (
    ENSEMBLE_THRESHOLD_TOP3,
    apply_threshold_and_morph,
    build_plain_interpretation,
    compute_ensemble_prob_map_cached,
    compute_patch_signature,
    compute_single_prob_map_cached,
    ensure_model_checkpoint,
    fetch_hf_checkpoint_once,
    has_local_dataset,
    load_hero_metrics_summary,
    project_path,
    read_h5_image_and_mask,
    run_sequential_hero_figure,
)
from src.analysis import (
    build_rgb_overlay,
    build_spatial_error_map,
    get_false_color_composite,
    get_rgb_composite,
    plot_spatial_error_panel,
)
from src.dataset import compute_spectral_indices, resolve_split_path
from src.inference import remove_small_components
from src.metrics import calculate_patch_metrics

_MODEL_ORDER_WITH_ENS = ALL9_CANONICAL_ORDER + ["ensemble_top3"]
_RANKED_ENGINES_WITH_ENS = [r["Experiment"] for r in VERIFIED_BENCHMARK_RECORDS] + ["ensemble_top3"]


def _engine_dropdown_label(key: str) -> str:
    if key == "ensemble_top3":
        return "ENS: Soft-Voting Top-3 (F1 0.6896 · 0.45 E3 + 0.30 E6 + 0.25 E5)"
    return RECORD_BY_EXP[key]["Label"]


def _list_builtin_samples() -> list[str]:
    img_dir = project_path("samples", "img")
    if not os.path.exists(img_dir):
        return []
    files = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(img_dir, "*.h5")))]
    return sorted(files, key=lambda fn: (SAMPLE_ORDER.index(fn) if fn in SAMPLE_ORDER else len(SAMPLE_ORDER), fn))


def _render_patch_dropdown(key_prefix: str) -> str:
    """Compact inline Satellite Patch (.h5) dropdown (6 built-in samples + Upload .h5 + optional local data/)."""
    basenames = _list_builtin_samples()
    opts = list(basenames) + ["__upload__"]
    if has_local_dataset():
        opts.append("__local_data__")

    default_choice = basenames[0] if basenames else "__upload__"
    cur = st.session_state.get("live_patch_choice", default_choice)
    if cur not in opts:
        cur = default_choice
        st.session_state["live_patch_choice"] = cur

    w_key = f"{key_prefix}_patch_sel_{cur}"

    def _on_patch_change(k: str) -> None:
        val = st.session_state.get(k)
        if val in opts:
            st.session_state["live_patch_choice"] = val

    def _fmt_patch(val: str) -> str:
        if val == "__upload__":
            return "Upload Custom Patch (.h5)..."
        if val == "__local_data__":
            return "Dataset Lokal (data/)..."
        return SAMPLE_LABELS.get(val, val)

    return st.selectbox(
        "Patch Satelit (.h5):",
        options=opts,
        index=opts.index(cur),
        format_func=_fmt_patch,
        key=w_key,
        on_change=_on_patch_change,
        args=(w_key,),
    )


def _resolve_selected_patch(chosen: str, key_prefix: str) -> tuple[np.ndarray | None, np.ndarray | None, str, str]:
    """Resolves chosen patch, rendering full-width file uploaders or local split picker cleanly below the control bar."""
    if chosen == "__upload__":
        u1, u2 = st.columns(2, gap="medium")
        up_img = u1.file_uploader("Unggah Patch Citra (image_*.h5 · 14ch)", type=["h5"], key=f"{key_prefix}_up_img")
        up_mask = u2.file_uploader("Unggah Ground Truth Mask (mask_*.h5, opsional)", type=["h5"], key=f"{key_prefix}_up_mask")
        if up_img is not None:
            try:
                raw_img, gt_mask = read_h5_image_and_mask(up_img, up_mask)
                return raw_img, gt_mask, f"Upload: {up_img.name}", up_img.name
            except Exception as exc:
                st.error(f"Gagal membaca file .h5: {exc}")
                return None, None, "File tidak valid", "Error HDF5"
        return None, None, "Belum diunggah", "Upload .h5"

    if chosen == "__local_data__":
        lc1, lc2 = st.columns([1.0, 2.2], gap="medium")
        split_opt = lc1.selectbox("Split Dataset:", ["TestData", "ValidData", "TrainData"], key=f"{key_prefix}_local_split")
        split_dir = resolve_split_path(project_path("data"), split_opt)
        img_dir = os.path.join(split_dir, "img")
        mask_dir = os.path.join(split_dir, "mask")
        img_files = sorted(glob.glob(os.path.join(img_dir, "*.h5"))) if os.path.exists(img_dir) else []
        if not img_files:
            st.info(f"Tidak ditemukan file .h5 pada {img_dir}.")
            return None, None, "Tidak ada file", "Kosong"
        picked = lc2.selectbox("File Patch:", [os.path.basename(p) for p in img_files], key=f"{key_prefix}_local_file")
        img_p = os.path.join(img_dir, picked)
        mask_p = os.path.join(mask_dir, picked.replace("image_", "mask_"))
        raw_img, gt_mask = read_h5_image_and_mask(img_p, mask_p if os.path.exists(mask_p) else None)
        return raw_img, gt_mask, f"{split_opt}/{picked}", f"{split_opt}: {picked}"

    img_p = project_path("samples", "img", chosen)
    mask_p = project_path("samples", "mask", chosen.replace("image_", "mask_"))
    raw_img, gt_mask = read_h5_image_and_mask(img_p, mask_p if os.path.exists(mask_p) else None)
    return raw_img, gt_mask, f"samples/{chosen}", SAMPLE_LABELS.get(chosen, chosen)


def _render_controls_popover(
    key_prefix: str,
    rec_info: dict | None = None,
    checkpoint_path: str = "",
) -> tuple[str, int]:
    """Compact inline popover for TTA, Noise Filter, and optional Model Spec Sheet (replaces hidden sidebar)."""
    tta_cur = st.session_state.get("live_tta_mode", "d4_4x")
    min_px_cur = int(st.session_state.get("live_min_px", 4))
    morph_lbl = f">={min_px_cur}px" if min_px_cur > 1 else "OFF"

    def _sync_tta(k: str) -> None:
        v = st.session_state.get(k)
        if v in ("none", "d4_4x", "d4_8x"):
            st.session_state["live_tta_mode"] = v

    def _sync_min_px(k: str) -> None:
        st.session_state["live_min_px"] = int(st.session_state.get(k, 4))

    with st.popover(f"Settings · {tta_cur} · {morph_lbl}", width="stretch"):
        st.markdown("**Inference & Post-Processing**")
        tta_k = f"{key_prefix}_tta_{tta_cur}"
        st.segmented_control(
            "Test-Time Augmentation (TTA):",
            options=["none", "d4_4x", "d4_8x"],
            default=tta_cur,
            key=tta_k,
            on_change=_sync_tta,
            args=(tta_k,),
            help="Rata-rata probabilitas flip & rotasi dihedral 90 derajat (benchmark penuh menggunakan d4_8x).",
        )
        m_k = f"{key_prefix}_minpx_{min_px_cur}"
        st.slider(
            "Noise Filter (Min Pixels):",
            min_value=0, max_value=25, value=min_px_cur, step=1,
            key=m_k,
            on_change=_sync_min_px,
            args=(m_k,),
            help="Menghapus klaster prediksi terisolasi < N piksel (4 px = 400 m2 pada resolusi 10m).",
        )
        if rec_info is not None:
            m_f1, p_acc = compute_macro_and_acc(rec_info)
            w_name = os.path.basename(checkpoint_path) if checkpoint_path else f"On-demand HF (s{rec_info['BestSeed']})"
            st.html(
                f"""
                <div class="ls-side-spec" style="margin-top:8px;">
                    <strong>TYPE</strong> {rec_info['Type']}<br/>
                    <strong>BANDS</strong> {rec_info['Band Mode']} · <strong>BEST</strong> s{rec_info['BestSeed']}<br/>
                    <strong>PARAMS</strong> {rec_info['Params (M)']:.2f}M ({rec_info['SizeMB']:.1f} MiB)<br/>
                    <strong>MEAN F1</strong> {rec_info['MeanF1']:.4f} +/- {rec_info['StdF1']:.4f}<br/>
                    <strong>BEST F1</strong> {rec_info['Test F1']:.4f} · <strong>IoU</strong> {rec_info['Test IoU']:.4f}<br/>
                    <strong>MACRO</strong> {m_f1:.4f} · <strong>ACC</strong> {p_acc:.2f}%
                    <hr class="ls-side-divider"/>
                    <strong>ARCH</strong> {rec_info['Arch']}<br/>
                    <strong>BOTTLENECK</strong> {rec_info['Bottleneck']}<br/>
                    <strong>LOSS</strong> {rec_info['Loss']}<br/>
                    <strong>FILE</strong> <span class="ls-file-val">{w_name}</span>
                </div>
                """
            )
        else:
            st.caption("Ensemble: 0.45 E3 (14ch) + 0.30 E6 (17ch) + 0.25 E5 (17ch) · ValidData-locked t*=0.40 · Test F1 0.6896.")

    return st.session_state.get("live_tta_mode", "d4_4x"), int(st.session_state.get("live_min_px", 4))


def _meta_for_key(key: str) -> tuple[str, str, str, str]:
    """Returns (Code, Model, Bands, Paradigm) for any experiment key or ensemble_top3."""
    if key == "ensemble_top3":
        return "ENS", "Soft-Voting Top-3", "mixed", "Ensemble"
    rec = RECORD_BY_EXP[key]
    return rec["Code"], rec["Model"], rec["Band Mode"].split()[0], rec["Type"]


def _render_patch_comparison_charts(df_pm: pd.DataFrame, patch_title: str, key_prefix: str) -> None:
    """Interactive Dual-Theme Plotly charts comparing all models (+ Ensemble) on a single patch."""
    if df_pm.empty or "Patch F1" not in df_pm.columns:
        return
    is_light = get_theme() == "light"
    ink = "#0F172A" if is_light else "#F1F5F9"
    c_f1 = "#6D28D9" if is_light else "#A78BFA"
    c_iou = "#EA580C" if is_light else "#FB923C"
    c_prec = "#0284C7" if is_light else "#38BDF8"
    c_rec = "#059669" if is_light else "#34D399"
    c_tp = "#0284C7" if is_light else "#00E5FF"
    c_fp = "#D97706" if is_light else "#FFB703"
    c_fn = "#E11D48" if is_light else "#FF2A6D"
    c_gt = "#059669" if is_light else "#34D399"

    chart_opts = ["F1 / IoU / Prec / Rec", "Area (Ha) vs GT"]
    if {"TP", "FP", "FN"}.issubset(df_pm.columns):
        chart_opts.append("Pixel Error (TP / FP / FN)")

    ch_tab = st.segmented_control(
        "Patch Comparison Chart:",
        options=chart_opts,
        default=chart_opts[0],
        key=f"{key_prefix}_chart_tab",
        label_visibility="collapsed",
    ) or chart_opts[0]

    df_sorted = df_pm.sort_values("Patch F1", ascending=False).reset_index(drop=True)
    x_codes = df_sorted["Code"].tolist()

    if ch_tab == "F1 / IoU / Prec / Rec":
        fig = go.Figure()
        for col_m, lbl_m, hex_c in [
            ("Patch F1", "F1-Score", c_f1),
            ("IoU", "IoU", c_iou),
            ("Prec", "Precision", c_prec),
            ("Recall", "Recall", c_rec),
        ]:
            if col_m in df_sorted.columns:
                fig.add_trace(
                    go.Bar(
                        name=lbl_m,
                        x=x_codes,
                        y=df_sorted[col_m],
                        marker_color=hex_c,
                        text=[f"{v:.2f}" for v in df_sorted[col_m]],
                        textposition="outside",
                        textfont=dict(family="JetBrains Mono, monospace", size=8.5, color=ink),
                        customdata=df_sorted[["Model", "Bands"]].values,
                        hovertemplate=(
                            f"<b>%{{x}}: %{{customdata[0]}}</b> (%{{customdata[1]}})<br>"
                            f"{lbl_m}: %{{y:.4f}}<extra></extra>"
                        ),
                    )
                )
        fig.update_layout(barmode="group", bargap=0.22, bargroupgap=0.06)
        fig.update_yaxes(range=[0.0, 1.12], title_text="Score")
        dark_plotly_layout(fig, title=f"Perbandingan Metrik Semua Model: {patch_title}", height=365)
        st.plotly_chart(fig, width="stretch")
    elif ch_tab == "Area (Ha) vs GT":
        gt_ha = float(df_sorted["GT (Ha)"].iloc[0]) if "GT (Ha)" in df_sorted.columns else None
        bar_cols = [family_color(c, is_light) for c in x_codes]
        fig = go.Figure(
            go.Bar(
                x=x_codes,
                y=df_sorted["Pred (Ha)"],
                marker_color=bar_cols,
                text=[f"{v:.2f}" for v in df_sorted["Pred (Ha)"]],
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=10, color=ink),
                customdata=df_sorted[["Model", "Patch F1"]].values,
                hovertemplate=(
                    "<b>%{x}: %{customdata[0]}</b><br>"
                    "Predicted Area: %{y:.2f} Ha<br>Patch F1: %{customdata[1]:.4f}<extra></extra>"
                ),
            )
        )
        max_y = max(float(df_sorted["Pred (Ha)"].max()), gt_ha or 0.0)
        if gt_ha is not None:
            fig.add_hline(y=gt_ha, line_dash="dash", line_color=c_gt, line_width=2.0)
            fig.add_annotation(
                x=0.99, xref="paper", y=gt_ha, yref="y",
                text=f"Ground Truth: {gt_ha:.2f} Ha", showarrow=False, yshift=11, xanchor="right",
                font=dict(family="JetBrains Mono, monospace", size=10.5, color=c_gt),
            )
        fig.update_yaxes(range=[0.0, max(1.0, max_y * 1.24)], title_text="Luas Longsor (Hektar)")
        dark_plotly_layout(fig, title=f"Estimasi Luas Prediksi vs Ground Truth (Ha): {patch_title}", height=360, legend_top=False)
        st.plotly_chart(fig, width="stretch")
    else:
        fig = go.Figure()
        for col_e, lbl_e, hex_c in [
            ("TP", "True Positive (Tepat)", c_tp),
            ("FP", "False Positive (Alarm Palsu)", c_fp),
            ("FN", "False Negative (Terlewat)", c_fn),
        ]:
            fig.add_trace(
                go.Bar(
                    name=lbl_e, x=x_codes, y=df_sorted[col_e], marker_color=hex_c,
                    customdata=df_sorted[["Model", "Patch F1"]].values,
                    hovertemplate=(
                        f"<b>%{{x}}: %{{customdata[0]}}</b><br>{lbl_e}: %{{y:,}} px<br>"
                        "Patch F1: %{customdata[1]:.4f}<extra></extra>"
                    ),
                )
            )
        fig.update_layout(barmode="stack", bargap=0.28)
        fig.update_yaxes(title_text="Jumlah Piksel (10m x 10m)")
        dark_plotly_layout(fig, title=f"Komposisi Piksel TP / FP / FN per Model: {patch_title}", height=365)
        st.plotly_chart(fig, width="stretch")


def _render_threshold_sensitivity_chart(
    prob_map: np.ndarray, gt_mask: np.ndarray, active_thr: float, locked_thr: float, min_px: int, code: str
) -> None:
    """Instant live Threshold Sensitivity curve (t = 0.10..0.90) computed directly from prob_map."""
    is_light = get_theme() == "light"
    c_f1 = "#6D28D9" if is_light else "#A78BFA"
    c_iou = "#EA580C" if is_light else "#FF8A65"
    c_p = "#0284C7" if is_light else "#38BDF8"
    c_r = "#047857" if is_light else "#34D399"
    c_act = "#BE123C" if is_light else "#FB7185"
    c_lck = "#334155" if is_light else "#E2E2EC"

    thrs = [round(x, 2) for x in np.arange(0.10, 0.91, 0.05)]
    f1s, ious, precs, recs = [], [], [], []
    for t in thrs:
        pmask = (prob_map >= t).astype(np.float32)
        if min_px > 1:
            pmask = remove_small_components(pmask, min_pixels=min_px)
        pm = calculate_patch_metrics(pmask, gt_mask)
        f1s.append(pm["f1"])
        ious.append(pm["iou"])
        precs.append(pm["precision"])
        recs.append(pm["recall"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=thrs, y=f1s, mode="lines+markers", name="F1-Score", line=dict(color=c_f1, width=2.6), marker=dict(size=6)))
    fig.add_trace(go.Scatter(x=thrs, y=ious, mode="lines+markers", name="IoU", line=dict(color=c_iou, width=2.2), marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=thrs, y=precs, mode="lines", name="Precision", line=dict(color=c_p, width=1.8, dash="dot")))
    fig.add_trace(go.Scatter(x=thrs, y=recs, mode="lines", name="Recall", line=dict(color=c_r, width=1.8, dash="dash")))

    fig.add_vline(x=locked_thr, line_dash="dot", line_color=c_lck, line_width=1.5)
    fig.add_annotation(x=locked_thr, y=1.05, yref="paper", text=f"Locked t*={locked_thr:.2f}", showarrow=False, font=dict(family="JetBrains Mono, monospace", size=10, color=c_lck))
    if abs(active_thr - locked_thr) >= 0.01:
        fig.add_vline(x=active_thr, line_dash="solid", line_color=c_act, line_width=1.8)
        fig.add_annotation(x=active_thr, y=0.96, yref="paper", text=f"Active t={active_thr:.2f}", showarrow=False, font=dict(family="JetBrains Mono, monospace", size=10, color=c_act))

    fig.update_xaxes(title_text="Confidence Threshold", dtick=0.10, range=[0.08, 0.92])
    fig.update_yaxes(title_text="Score", range=[0.0, 1.06])
    dark_plotly_layout(fig, title=f"{code}: Live Threshold Sensitivity Curve pada Patch Aktif", height=325)
    st.plotly_chart(fig, width="stretch")


def _render_hero_and_charts_mode(
    hero_meta: dict,
    available_exp_keys: list[str],
    checkpoint_map: dict[str, str],
) -> None:
    """Mode 1: All-9 + Top-3 Ensemble Hero Showcase, interactive Plotly charts & 3-Terrain Research Groups."""
    sub_m = st.segmented_control(
        "Comparison View:",
        options=["All-9 + Ensemble Hero (2x6)", "Research Groups (3 Terrains)"],
        default="All-9 + Ensemble Hero (2x6)",
        key="hero_sub_mode",
        label_visibility="collapsed",
    ) or "All-9 + Ensemble Hero (2x6)"

    if sub_m == "All-9 + Ensemble Hero (2x6)":
        colab_hero = project_path("assets", "comparisons", "hero_9model_colab_d4_8x.png")
        opts = list(SHOWCASE_HERO_PATCHES)
        if os.path.exists(colab_hero):
            opts.append(("colab_9model", "TestData #799: Semua-9 Best-Seed (Kasus Lereng Berawan, TTA=d4_8x)"))

        c_sel, c_btn = st.columns([2.5, 1.0], vertical_alignment="bottom")
        with c_sel:
            slug = st.selectbox(
                "Pilih Patch Hero Showcase (Instan · 0 RAM Ekstra):",
                [s for s, _ in opts],
                format_func=lambda s: dict(opts)[s],
                key="wb_hero_slug",
            )
        png_path = colab_hero if slug == "colab_9model" else project_path("assets", "comparisons", f"hero_all9_{slug}.png")

        if os.path.exists(png_path):
            with open(png_path, "rb") as fimg:
                png_bytes = fimg.read()
            with c_btn:
                st.download_button("Unduh Hero PNG (2x6)", data=png_bytes, file_name=os.path.basename(png_path), mime="image/png", width="stretch")

            df_pm = pd.DataFrame()
            if slug in hero_meta:
                m_dict = hero_meta[slug]["models"]
                rows = []
                for ek in _MODEL_ORDER_WITH_ENS:
                    if ek in m_dict:
                        code, mdl, bnd, _ = _meta_for_key(ek)
                        mm = m_dict[ek]
                        row_d = {
                            "Code": code, "Model": mdl, "Bands": bnd, "t*": mm["threshold"],
                            "Patch F1": mm["f1"], "Macro F1": mm["macro_f1"], "IoU": mm["iou"],
                            "Prec": mm["precision"], "Recall": mm["recall"],
                            "Pred (Ha)": mm["pred_area_ha"], "GT (Ha)": mm["gt_area_ha"],
                        }
                        if "tp" in mm:
                            row_d["TP"], row_d["FP"], row_d["FN"] = mm["tp"], mm["fp"], mm["fn"]
                        rows.append(row_d)
                df_pm = pd.DataFrame(rows).sort_values("Patch F1", ascending=False).reset_index(drop=True)

                if not df_pm.empty:
                    top_r = df_pm.iloc[0]
                    ens_rows = df_pm[df_pm["Code"] == "ENS"]
                    ens_str = f"{ens_rows.iloc[0]['Patch F1']:.4f}" if not ens_rows.empty else "N/A"
                    st.html(
                        f"""
                        <div class="ls-kpi-grid">
                            <div class="ls-kpi-card featured">
                                <div class="ls-kpi-label">Top Model on Patch</div>
                                <div class="ls-kpi-val violet">{top_r['Code']}: {top_r['Patch F1']:.4f}</div>
                                <div class="ls-kpi-sub">{top_r['Model']} ({top_r['Bands']}) · IoU {top_r['IoU']:.4f}</div>
                            </div>
                            <div class="ls-kpi-card">
                                <div class="ls-kpi-label">Top-3 Soft-Voting Ensemble</div>
                                <div class="ls-kpi-val peach">{ens_str}</div>
                                <div class="ls-kpi-sub">0.45 E3 + 0.30 E6 + 0.25 E5 · t*=0.40</div>
                            </div>
                            <div class="ls-kpi-card">
                                <div class="ls-kpi-label">Mean All-9 Patch F1</div>
                                <div class="ls-kpi-val emerald">{df_pm[df_pm['Code'] != 'ENS']['Patch F1'].mean():.4f}</div>
                                <div class="ls-kpi-sub">Rentang {df_pm['Patch F1'].min():.4f} - {df_pm['Patch F1'].max():.4f}</div>
                            </div>
                            <div class="ls-kpi-card">
                                <div class="ls-kpi-label">Ground Truth Area</div>
                                <div class="ls-kpi-val">{top_r['GT (Ha)']:.2f} Ha</div>
                                <div class="ls-kpi-sub">Prediksi Top: {top_r['Pred (Ha)']:.2f} Ha ({top_r['Pred (Ha)'] - top_r['GT (Ha)']:+.2f} Ha)</div>
                            </div>
                        </div>
                        """
                    )

            with st.container(border=True):
                st.image(png_bytes, width="stretch")

            if not df_pm.empty:
                with st.container(border=True):
                    _render_patch_comparison_charts(df_pm, dict(opts)[slug].split(":")[0], key_prefix=f"hero_{slug}")
                st.html(
                    """
                    <div class="ls-section-head">
                        <h2>Per-Patch Quantitative Ranking (All 9 + Top-3 Ensemble)</h2>
                        <span>Diurutkan berdasarkan Patch F1 (TTA d4_8x, Morph >=4px, ValidData-locked t*)</span>
                    </div>
                    """
                )
                themed_dataframe(df_pm, width="stretch", hide_index=True)

        with st.expander("Generate Live All-9 + Ensemble Hero pada Patch Custom / Bawaan", expanded=False):
            st.caption(
                f"Menjalankan evaluasi berurutan pada seluruh checkpoint lokal ({len(available_exp_keys)}/9 tersedia) "
                "beserta Soft-Voting Top-3 Ensemble dengan pembersihan memori setelah tiap model."
            )
            hc1, hc2 = st.columns([2.2, 1.0], vertical_alignment="bottom")
            with hc1:
                hero_patch_choice = _render_patch_dropdown("hero_live")
            with hc2:
                tta_mode, min_component_pixels = _render_controls_popover("hero_live")
            raw_img, gt_mask, _, sample_short = _resolve_selected_patch(hero_patch_choice, "hero_live")
            if raw_img is None:
                st.info("Pilih sampel bawaan atau unggah file `.h5` terlebih dahulu.")
            elif len(available_exp_keys) < 2:
                st.info("Sinkronisasi minimal 2 checkpoint untuk menjalankan perbandingan multi-model langsung.")
            elif st.button(f"Run Live All-{len(available_exp_keys)} + Ensemble Hero", key="btn_live_all9_wb", type="primary"):
                l_png, l_df = run_sequential_hero_figure(
                    exp_keys=ALL9_CANONICAL_ORDER, ckpt_map=checkpoint_map, raw_img=raw_img, gt_mask=gt_mask,
                    title=f"All-{len(available_exp_keys)} + Ensemble Live: {sample_short} (TTA={tta_mode}, Morph>={min_component_pixels}px)",
                    tta_mode=tta_mode, min_pixels=min_component_pixels, max_cols=6 if len(available_exp_keys) >= 9 else 5,
                )
                with st.container(border=True):
                    st.image(l_png, width="stretch")
                st.download_button("Unduh Hero PNG Langsung", data=l_png, file_name="landsense4u_live_hero.png", mime="image/png")
                if not l_df.empty and "Patch F1" in l_df.columns:
                    with st.container(border=True):
                        _render_patch_comparison_charts(l_df, sample_short, key_prefix="live_custom_hero")
                themed_dataframe(l_df, width="stretch", hide_index=True)
    else:
        g_col, t_col, g_btn = st.columns([1.8, 1.4, 0.9], vertical_alignment="bottom")
        with g_col:
            grp_key = st.selectbox(
                "Grup Eksperimen Terkontrol:", list(RESEARCH_GROUPS.keys()),
                format_func=lambda k: RESEARCH_GROUPS[k]["label"], key="wb_grp_sel",
            )
        with t_col:
            terr_short = st.selectbox(
                "Tingkat Kesulitan Medan:", [k for k, _ in RESEARCH_GROUP_TERRAIN_OPTS],
                format_func=lambda k: dict(RESEARCH_GROUP_TERRAIN_OPTS)[k], key="wb_grp_terr",
            )
        grp_info = RESEARCH_GROUPS[grp_key]
        st.html(f'<div class="ls-takeaway-box"><strong>Temuan Ilmiah:</strong> {grp_info["takeaway"]}</div>')
        grp_file = project_path("assets", "comparisons", f"hero_group_{grp_key}_{terr_short}.png")
        if not os.path.exists(grp_file):
            grp_file = project_path(*grp_info["file"].split("/"))
        if os.path.exists(grp_file):
            with open(grp_file, "rb") as fg:
                g_bytes = fg.read()
            with g_btn:
                st.download_button("Unduh PNG", data=g_bytes, file_name=os.path.basename(grp_file), mime="image/png", width="stretch")
            with st.container(border=True):
                st.image(g_bytes, caption=f"{grp_info['label']} · {dict(RESEARCH_GROUP_TERRAIN_OPTS)[terr_short]} (TTA=d4_8x)", width="stretch")

        terr_to_slug = {"test636": "test_636_best", "test165": "test_165_large", "valid4": "valid_4_hard"}
        t_slug = terr_to_slug.get(terr_short, "test_636_best")
        if t_slug in hero_meta:
            m_dict = hero_meta[t_slug]["models"]
            g_rows = []
            for ek in grp_info["keys"]:
                if ek in m_dict:
                    code, mdl, bnd, _ = _meta_for_key(ek)
                    mm = m_dict[ek]
                    r_d = {
                        "Code": code, "Model": mdl, "Bands": bnd, "t*": mm["threshold"],
                        "Patch F1": mm["f1"], "IoU": mm["iou"], "Prec": mm["precision"], "Recall": mm["recall"],
                        "Pred (Ha)": mm["pred_area_ha"], "GT (Ha)": mm["gt_area_ha"],
                    }
                    if "tp" in mm:
                        r_d["TP"], r_d["FP"], r_d["FN"] = mm["tp"], mm["fp"], mm["fn"]
                    g_rows.append(r_d)
            if g_rows:
                with st.container(border=True):
                    _render_patch_comparison_charts(
                        pd.DataFrame(g_rows),
                        f"{grp_info['label'].split('(')[0].strip()} ({terr_short})",
                        key_prefix=f"grp_{grp_key}_{terr_short}",
                    )


def _render_multipatch_gallery_mode(hero_meta: dict) -> None:
    """Mode 2: Cross-Patch Consistency Heatmap, 6-Patch Mean F1 vs Area MAE, and 2-Column Hero Gallery."""
    is_light = get_theme() == "light"
    ink = "#0F1117" if is_light else "#F5F5F7"
    c_violet = "#6D28D9" if is_light else "#A78BFA"
    c_peach = "#EA580C" if is_light else "#FF8A65"
    c_em = "#047857" if is_light else "#34D399"

    st.html(
        """
        <div class="ls-section-head">
            <h2>Cross-Patch Performance Matrix (All 9 Models + Top-3 Ensemble x 6 Terrains)</h2>
            <span>Membandingkan konsistensi setiap model pada 6 patch uji nyata dari mudah hingga sangat sulit</span>
        </div>
        """
    )
    patch_slugs = [s for s, _ in SHOWCASE_HERO_PATCHES if s in hero_meta]
    patch_short_lbls = [lbl.split(":")[0] for s, lbl in SHOWCASE_HERO_PATCHES if s in hero_meta]
    if patch_slugs:
        z_mat, y_codes, mean_rows = [], [], []
        for ek in _MODEL_ORDER_WITH_ENS:
            code, mdl, bnd, paradigm = _meta_for_key(ek)
            vals_f1, vals_err = [], []
            for ps in patch_slugs:
                mm = hero_meta[ps]["models"].get(ek)
                if mm:
                    vals_f1.append(mm["f1"])
                    vals_err.append(abs(mm["pred_area_ha"] - mm["gt_area_ha"]))
            if len(vals_f1) == len(patch_slugs):
                y_codes.append(f"{code} · {bnd}")
                z_mat.append(vals_f1)
                mean_rows.append({
                    "Code": code, "Model": mdl, "Bands": bnd, "Paradigm": paradigm,
                    "Mean 6-Patch F1": round(float(np.mean(vals_f1)), 4),
                    "Min F1 (Hardest)": round(float(np.min(vals_f1)), 4),
                    "Max F1 (Best)": round(float(np.max(vals_f1)), 4),
                    "Area MAE (Ha)": round(float(np.mean(vals_err)), 2),
                })

        mc1, mc2 = st.columns([1.25, 1.0], gap="medium")
        with mc1:
            with st.container(border=True):
                cscale = (
                    [[0.0, "#1E293B"], [0.45, "#5B21B6"], [0.78, "#7C3AED"], [1.0, "#EA580C"]]
                    if is_light
                    else [[0.0, "#161426"], [0.45, "#5B21B6"], [0.78, "#A78BFA"], [1.0, "#FF8A65"]]
                )
                fig_hm = go.Figure(
                    data=go.Heatmap(
                        z=z_mat, x=patch_short_lbls, y=y_codes,
                        text=[[f"{v:.3f}" for v in row] for row in z_mat], texttemplate="%{text}",
                        textfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#FFFFFF"),
                        colorscale=cscale,
                        hovertemplate="<b>%{y}</b><br>%{x}<br>Patch F1: %{z:.4f}<extra></extra>",
                    )
                )
                fig_hm.update_yaxes(autorange="reversed")
                dark_plotly_layout(fig_hm, title="Cross-Patch Landslide F1 Heatmap (6 Real Patches)", height=410, legend_top=False)
                st.plotly_chart(fig_hm, width="stretch")

        with mc2:
            with st.container(border=True):
                df_agg = pd.DataFrame(mean_rows).sort_values("Mean 6-Patch F1", ascending=True)
                b_cols = [family_color(c, is_light) for c in df_agg["Code"]]
                fig_ag = go.Figure(
                    go.Bar(
                        y=df_agg["Code"], x=df_agg["Mean 6-Patch F1"], orientation="h", marker_color=b_cols,
                        text=[f"{v:.4f} (MAE {e:.2f} Ha)" for v, e in zip(df_agg["Mean 6-Patch F1"], df_agg["Area MAE (Ha)"])],
                        textposition="outside", textfont=dict(family="JetBrains Mono, monospace", size=9.5, color=ink),
                        customdata=df_agg[["Model", "Min F1 (Hardest)", "Max F1 (Best)"]].values,
                        hovertemplate="<b>%{y}: %{customdata[0]}</b><br>6-Patch Mean F1: %{x:.4f}<br>Range: %{customdata[1]:.4f} - %{customdata[2]:.4f}<extra></extra>",
                    )
                )
                fig_ag.update_xaxes(range=[0.0, 1.08], title_text="Mean F1 Across 6 Showcase Patches")
                dark_plotly_layout(fig_ag, title="6-Patch Mean F1 (Cyan=Ens · Orange=SegF · Green=SSL4EO · Violet=ResU · Blue=U-Net)", height=410, legend_top=False)
                st.plotly_chart(fig_ag, width="stretch")

    st.html(
        """
        <div class="ls-section-head">
            <h2>Full Hero Visual Comparison Gallery (All 6 Real Patches + Cloudy #799)</h2>
            <span>Setiap foto menampilkan 12 panel sejajar: RGB · Ground Truth · E1..E7 · A1 · A2 · Top-3 Ensemble</span>
        </div>
        """
    )
    gallery_items = list(SHOWCASE_HERO_PATCHES)
    colab_hero = project_path("assets", "comparisons", "hero_9model_colab_d4_8x.png")
    if os.path.exists(colab_hero):
        gallery_items.append(("colab_9model", "TestData #799: Kasus Lereng Berawan (Colab 9-Model, TTA=d4_8x)"))

    for i in range(0, len(gallery_items), 2):
        pair = gallery_items[i : i + 2]
        gcols = st.columns(2, gap="medium")
        for col_g, (slug, lbl) in zip(gcols, pair):
            img_p = colab_hero if slug == "colab_9model" else project_path("assets", "comparisons", f"hero_all9_{slug}.png")
            if not os.path.exists(img_p):
                continue
            with col_g:
                with st.container(border=True):
                    badge_txt = ""
                    if slug in hero_meta:
                        m_d = hero_meta[slug]["models"]
                        best_k = max(m_d.keys(), key=lambda k: m_d[k]["f1"])
                        b_code, _, _, _ = _meta_for_key(best_k)
                        ens_f1 = m_d.get("ensemble_top3", {}).get("f1")
                        ens_s = f" · ENS {ens_f1:.4f}" if ens_f1 is not None else ""
                        badge_txt = f"Top: {b_code} ({m_d[best_k]['f1']:.4f}){ens_s}"
                    st.html(
                        f"""
                        <div class="ls-card-head" style="flex-direction:column;align-items:flex-start;gap:3px;margin-bottom:8px;padding-bottom:7px;min-height:44px;">
                            <div class="ls-card-title" style="font-size:13.5px;">{lbl}</div>
                            <div class="ls-card-meta">{badge_txt}</div>
                        </div>
                        """
                    )
                    with open(img_p, "rb") as fimg:
                        b_png = fimg.read()
                    st.image(b_png, width="stretch")
                    st.download_button(
                        f"Unduh PNG · {lbl.split(':')[0]}", data=b_png, file_name=os.path.basename(img_p),
                        mime="image/png", width="stretch", key=f"gal_dl_{slug}",
                    )


def _render_single_model_live_mode(selected_exp_key: str, checkpoint_map: dict[str, str]) -> None:
    """Mode 3: Sidebar-free Single-Model OR Soft-Voting Top-3 Ensemble live diagnostics with instant prob_map cache."""
    cur_engine = st.session_state.get("live_single_engine", selected_exp_key)
    if cur_engine not in _RANKED_ENGINES_WITH_ENS:
        cur_engine = selected_exp_key
        st.session_state["live_single_engine"] = cur_engine

    use_ensemble = cur_engine == "ensemble_top3"
    rec_for_spec = None if use_ensemble else RECORD_BY_EXP[cur_engine]
    cp_for_spec = "" if use_ensemble else checkpoint_map.get(cur_engine, "")

    # Inline Demo Control Bar (Model + Patch + Controls/Spec Popover + Instant Cached Threshold Slider)
    with st.container(border=True):
        c_mdl, c_pat, c_cfg = st.columns([2.15, 1.85, 1.05], gap="small", vertical_alignment="bottom")
        with c_mdl:
            eng_wkey = f"single_engine_sel_{cur_engine}"

            def _on_engine_change(wk: str) -> None:
                val = st.session_state.get(wk)
                if val in _RANKED_ENGINES_WITH_ENS:
                    st.session_state["live_single_engine"] = val
                    if val in RECORD_BY_EXP:
                        st.session_state["selected_exp_key"] = val

            st.selectbox(
                "Pilih Model Terlatih / Ensemble:",
                options=_RANKED_ENGINES_WITH_ENS,
                index=_RANKED_ENGINES_WITH_ENS.index(cur_engine),
                format_func=_engine_dropdown_label,
                key=eng_wkey,
                on_change=_on_engine_change,
                args=(eng_wkey,),
            )
        with c_pat:
            single_patch_choice = _render_patch_dropdown("single")
        with c_cfg:
            tta_mode, min_component_pixels = _render_controls_popover("single", rec_info=rec_for_spec, checkpoint_path=cp_for_spec)

        raw_img, gt_mask, sample_name, sample_short = _resolve_selected_patch(single_patch_choice, "single")

        default_thr = ENSEMBLE_THRESHOLD_TOP3 if use_ensemble else float(rec_for_spec["Threshold"])
        thr_key = f"live_thr_{cur_engine}"
        if thr_key not in st.session_state:
            st.session_state[thr_key] = min(0.90, max(0.10, round(default_thr, 2)))

        def _reset_thr(tk: str, target: float) -> None:
            st.session_state[tk] = min(0.90, max(0.10, round(target, 2)))

        t_col, r_col = st.columns([3.8, 1.1], gap="small", vertical_alignment="bottom")
        with t_col:
            eff_thr = st.slider(
                f"Confidence Threshold (Instant Cache · Locked t* = {default_thr:.2f}):",
                min_value=0.10, max_value=0.90, step=0.05, key=thr_key,
            )
        with r_col:
            st.button(
                f"Reset t* ({default_thr:.2f})",
                key=f"btn_reset_thr_{cur_engine}",
                width="stretch",
                on_click=_reset_thr,
                args=(thr_key, default_thr),
            )

        if use_ensemble:
            spec_line = "<strong>ENSEMBLE</strong> 0.45 E3 (14ch) + 0.30 E6 (17ch) + 0.25 E5 (17ch) · <strong>TEST F1</strong> 0.6896 · <strong>CACHE</strong> Instant Threshold &amp; Tab Switch"
        else:
            spec_line = (
                f"<strong>{rec_for_spec['Type']}</strong> · {rec_for_spec['Band Mode']} · "
                f"<strong>PARAMS</strong> {rec_for_spec['Params (M)']:.2f}M · <strong>BEST</strong> s{rec_for_spec['BestSeed']} · "
                f"<strong>BOTTLENECK</strong> {rec_for_spec['Bottleneck']} · <strong>LOSS</strong> {rec_for_spec['Loss']}"
            )
        st.html(f'<div class="ls-inline-spec">{spec_line}</div>')

    if raw_img is None:
        st.info("Pilih salah satu dari 6 sampel bawaan Landslide4Sense atau unggah file `.h5` 14-channel pada panel kontrol di atas.")
        return

    patch_sig = compute_patch_signature(raw_img)
    if use_ensemble:
        active_code = "ENS"
        active_model_name = "Soft-Voting Top-3 (E3+E6+E5)"
        active_band_mode = "mixed (14+17ch)"
        locked_thr = ENSEMBLE_THRESHOLD_TOP3
        with st.spinner(f"Menjalankan Soft-Voting Top-3 Ensemble (E3 + E6 + E5 · TTA={tta_mode})..."):
            prob_map, _, ens_err = compute_ensemble_prob_map_cached(patch_sig=patch_sig, _raw_img=raw_img, tta_mode=tta_mode)
        if ens_err or prob_map is None:
            st.warning(ens_err or "Gagal menjalankan Soft-Voting Ensemble.")
            return
    else:
        active_code = rec_for_spec["Code"]
        active_model_name = rec_for_spec["Model"]
        active_band_mode = rec_for_spec["Band Mode"]
        checkpoint_path, sync_err = ensure_model_checkpoint(cur_engine)
        if not checkpoint_path:
            st.warning(
                f"Checkpoint untuk **{rec_for_spec['Code']} ({rec_for_spec['Model']})** belum tersimpan lokal. "
                f"{sync_err or 'Periksa koneksi Hugging Face atau secret HF_TOKEN.'}"
            )
            if st.button("Coba Unduh Ulang Checkpoint", key="live_retry_hf"):
                fetch_hf_checkpoint_once.clear()
                st.rerun()
            return
        with st.spinner(f"Menjalankan segmentasi live {rec_for_spec['Code']} (TTA={tta_mode})..."):
            prob_map, locked_thr, _ = compute_single_prob_map_cached(
                exp_key=cur_engine, checkpoint_path=checkpoint_path, patch_sig=patch_sig, _raw_img=raw_img, tta_mode=tta_mode
            )

    res = apply_threshold_and_morph(prob_map, threshold=eff_thr, min_component_pixels=min_component_pixels)
    pred_mask = res["pred_mask"]
    area_info = res["area_info"]

    rgb_vis = get_rgb_composite(raw_img)
    fc_vis = get_false_color_composite(raw_img)
    spec_idx = compute_spectral_indices(raw_img)
    ndvi_map, bsi_map = spec_idx[:, :, 0], spec_idx[:, :, 2]
    slope_map = raw_img[:, :, 12] if raw_img.shape[-1] >= 14 else np.zeros((128, 128))
    dem_map = raw_img[:, :, 13] if raw_img.shape[-1] >= 14 else np.zeros((128, 128))

    stage_col, rail_col = st.columns([1.85, 1.0], gap="medium")
    with stage_col:
        with st.container(border=True):
            view_options = (
                ["4-Panel", "Error Map", "Overlay", "Heatmap", "Bands", "Matrix", "Threshold Curve"]
                if gt_mask is not None
                else ["2-Panel", "Overlay", "Heatmap", "Bands"]
            )
            active_view = st.segmented_control(
                "Inspection View:", options=view_options, default=view_options[0],
                key="infer_view_mode", label_visibility="collapsed",
            ) or view_options[0]

            if active_view == "4-Panel" and gt_mask is not None:
                r1c1, r1c2 = st.columns(2)
                with r1c1:
                    render_dark_image_figure(build_rgb_overlay(rgb_vis, pred_mask), f"{active_code}: RGB + Overlay (Th={eff_thr:.2f})")
                with r1c2:
                    err_map = build_spatial_error_map(rgb_vis, gt_mask, pred_mask)
                    pm_vis = calculate_patch_metrics(pred_mask, gt_mask)
                    is_l = get_theme() == "light"
                    e_bg = "#FFFFFF" if is_l else "#131926"
                    e_ink = "#0F172A" if is_l else "#F1F5F9"
                    e_leg_bg = "#FFFFFF" if is_l else "#0B0F17"
                    e_leg_bd = "#CBD5E1" if is_l else "#263147"
                    fig_e, ax_e = plt.subplots(figsize=(4.4, 4.4), facecolor=e_bg)
                    ax_e.set_facecolor(e_bg)
                    ax_e.imshow(err_map)
                    ax_e.set_title("Spatial Error Map (TP / FP / FN)", fontsize=9.6, fontweight="bold", color=e_ink, pad=7)
                    handles = [
                        mpatches.Patch(color=(0.00, 0.90, 1.00), label=f"TP ({pm_vis['tp']:,})"),
                        mpatches.Patch(color=(1.00, 0.72, 0.01), label=f"FP ({pm_vis['fp']:,})"),
                        mpatches.Patch(color=(1.00, 0.16, 0.43), label=f"FN ({pm_vis['fn']:,})"),
                    ]
                    leg = ax_e.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.92, facecolor=e_leg_bg, edgecolor=e_leg_bd)
                    for txt in leg.get_texts():
                        txt.set_color(e_ink)
                    ax_e.axis("off")
                    plt.tight_layout(pad=0.55)
                    st.pyplot(fig_e, width="stretch")
                    plt.close(fig_e)
                r2c1, r2c2 = st.columns(2)
                with r2c1:
                    render_dark_image_figure(prob_map, "Probability Heatmap [0-1]", cmap="inferno", vmin=0, vmax=1, colorbar=True)
                with r2c2:
                    render_dark_image_figure(gt_mask, "Ground Truth Mask", cmap="gray", vmin=0, vmax=1)
            elif active_view == "2-Panel":
                r1c1, r1c2 = st.columns(2)
                with r1c1:
                    render_dark_image_figure(build_rgb_overlay(rgb_vis, pred_mask), f"{active_code}: RGB + Overlay (Th={eff_thr:.2f})")
                with r1c2:
                    render_dark_image_figure(prob_map, "Probability Heatmap [0-1]", cmap="inferno", vmin=0, vmax=1, colorbar=True)
            elif active_view == "Bands":
                b1, b2, b3 = st.columns(3)
                with b1:
                    render_dark_image_figure(rgb_vis, "True Color RGB (B4-B3-B2)")
                with b2:
                    render_dark_image_figure(fc_vis, "False Color NIR-R-G (B8-B4-B3)")
                with b3:
                    render_dark_image_figure(ndvi_map, "NDVI (Vegetation Loss)", cmap="RdYlGn", vmin=-0.5, vmax=0.8, colorbar=True)
                b4, b5, b6 = st.columns(3)
                with b4:
                    render_dark_image_figure(bsi_map, "BSI (Bare Soil / Scar)", cmap="YlOrBr", vmin=-0.5, vmax=0.6, colorbar=True)
                with b5:
                    render_dark_image_figure(slope_map, "ALOS PALSAR Slope (Magma)", cmap="magma", colorbar=True)
                with b6:
                    render_dark_image_figure(dem_map, "ALOS PALSAR DEM (Cividis)", cmap="cividis", colorbar=True)
            elif active_view == "Error Map" and gt_mask is not None:
                render_dark_image_figure(build_spatial_error_map(rgb_vis, gt_mask, pred_mask), f"{active_code}: Spatial Error Map (TP / FP / FN)", figsize=(5.8, 5.8))
            elif active_view == "Matrix" and gt_mask is not None:
                pm_cm = calculate_patch_metrics(pred_mask, gt_mask)
                fig_cm = plotly_confusion_matrix(
                    tn=pm_cm["tn"], fp=pm_cm["fp"], fn=pm_cm["fn"], tp=pm_cm["tp"],
                    title=f"{active_code}: Patch Pixel Confusion Matrix (Th={eff_thr:.2f}, F1={pm_cm['f1']:.4f})",
                    unit="px", height=370, verbose_axes=True,
                )
                st.plotly_chart(fig_cm, width="stretch")
            elif active_view == "Threshold Curve" and gt_mask is not None:
                _render_threshold_sensitivity_chart(prob_map, gt_mask, eff_thr, locked_thr, min_component_pixels, active_code)
            elif active_view == "Overlay":
                render_dark_image_figure(build_rgb_overlay(rgb_vis, pred_mask), f"{active_code}: RGB + Overlay (Th={eff_thr:.2f})", figsize=(5.8, 5.8))
            else:
                render_dark_image_figure(prob_map, "Probability Heatmap [0-1]", cmap="inferno", vmin=0, vmax=1, colorbar=True, figsize=(5.8, 5.8))

            if gt_mask is not None and active_view not in ("Matrix", "Threshold Curve", "Bands"):
                st.html(
                    """
                    <div class="ls-legend-strip">
                        <strong>Legenda Error (Colorblind-Safe):</strong>
                        <span><span class="ls-swatch" style="background:#00E5FF;"></span>True Positive (Tepat)</span>
                        <span><span class="ls-swatch" style="background:#FFB703;"></span>False Positive (Alarm Palsu)</span>
                        <span><span class="ls-swatch" style="background:#FF2A6D;"></span>False Negative (Terlewat)</span>
                    </div>
                    """
                )

    with rail_col:
        if gt_mask is not None:
            pm = calculate_patch_metrics(pred_mask, gt_mask)
            extent_label, plain_text = build_plain_interpretation(area_info, pm)
            area_delta = area_info["area_hectares"] - pm["gt_area_ha"]
            delta_sign = "+" if area_delta >= 0 else ""
            st.html(
                f"""
                <div class="ls-card">
                    <div class="ls-card-head">
                        <div class="ls-card-title">Patch Diagnostic Summary ({active_code})</div>
                        <div class="ls-card-meta">128x128 (10m/px)</div>
                    </div>
                    <div class="ls-hero-metric-pair">
                        <div>
                            <div class="ls-kpi-label">Landslide F1</div>
                            <div class="ls-kpi-val peach">{pm['f1']:.4f}</div>
                            <div class="ls-kpi-sub">Threshold {eff_thr:.2f}</div>
                        </div>
                        <div>
                            <div class="ls-kpi-label">IoU (Jaccard)</div>
                            <div class="ls-kpi-val violet">{pm['iou']:.4f}</div>
                            <div class="ls-kpi-sub">Overlap spasial</div>
                        </div>
                    </div>
                    <div class="ls-stat-list">
                        <div class="ls-stat-row"><span class="k">Macro F1 (2-Class)</span><span class="v">{pm['macro_f1']:.4f}</span></div>
                        <div class="ls-stat-row"><span class="k">Pixel Accuracy</span><span class="v">{pm['accuracy']*100:.2f}%</span></div>
                        <div class="ls-stat-row"><span class="k">Prec / Recall</span><span class="v">{pm['precision']:.4f} / {pm['recall']:.4f}</span></div>
                        <div class="ls-stat-row"><span class="k">TP / FP / FN</span><span class="v">{pm['tp']:,} / {pm['fp']:,} / {pm['fn']:,}</span></div>
                        <div class="ls-stat-row"><span class="k">Luas Prediksi</span><span class="v">{area_info['area_hectares']:.2f} Ha ({area_info['area_m2']:,.0f} m²)</span></div>
                        <div class="ls-stat-row"><span class="k">Luas Ground Truth</span><span class="v">{pm['gt_area_ha']:.2f} Ha ({pm['gt_pixel_pct']:.2f}%)</span></div>
                        <div class="ls-stat-row"><span class="k">Selisih Luas</span><span class="v">{delta_sign}{area_delta:.2f} Ha</span></div>
                    </div>
                </div>
                <div class="ls-card">
                    <div class="ls-card-head">
                        <div class="ls-card-title">Interpretasi Diagnostik</div>
                        <div class="ls-card-meta">{extent_label}</div>
                    </div>
                    <p style="font-size:12.5px;color:var(--ls-ink-body);margin:0;line-height:1.55;">{plain_text}</p>
                </div>
                """
            )
        else:
            extent_label, plain_text = build_plain_interpretation(area_info, None)
            st.html(
                f"""
                <div class="ls-card">
                    <div class="ls-card-head">
                        <div class="ls-card-title">Estimasi Luas Longsor ({active_code})</div>
                        <div class="ls-card-meta">128x128 (10m/px)</div>
                    </div>
                    <div class="ls-hero-metric-pair">
                        <div>
                            <div class="ls-kpi-label">Estimasi Luas</div>
                            <div class="ls-kpi-val peach">{area_info['area_hectares']:.2f} Ha</div>
                            <div class="ls-kpi-sub">{area_info['area_m2']:,.0f} m²</div>
                        </div>
                        <div>
                            <div class="ls-kpi-label">Cakupan</div>
                            <div class="ls-kpi-val violet">{area_info['area_pct']:.2f}%</div>
                            <div class="ls-kpi-sub">{area_info['landslide_pixels']:,} / 16,384 px</div>
                        </div>
                    </div>
                    <div class="ls-stat-list">
                        <div class="ls-stat-row"><span class="k">Kategori Skala</span><span class="v">{extent_label}</span></div>
                        <div class="ls-stat-row"><span class="k">Ground Truth Mask</span><span class="v">Tidak diunggah</span></div>
                    </div>
                </div>
                <div class="ls-card">
                    <div class="ls-card-head">
                        <div class="ls-card-title">Interpretasi Diagnostik</div>
                        <div class="ls-card-meta">Prediction Only</div>
                    </div>
                    <p style="font-size:12.5px;color:var(--ls-ink-body);margin:0;line-height:1.55;">{plain_text}</p>
                </div>
                """
            )

        buf_png = io.BytesIO()
        fig_exp = plot_spatial_error_panel(
            raw_img_14ch=raw_img, gt_mask=gt_mask, prob_map=prob_map, pred_mask=pred_mask,
            title=f"{sample_short} | {active_code}: {active_model_name} ({active_band_mode}) | TTA={tta_mode} | Th={eff_thr:.2f}",
            threshold=eff_thr,
        )
        fig_exp.savefig(buf_png, format="png", dpi=200, bbox_inches="tight")
        plt.close(fig_exp)
        safe_stem = sample_name.replace("/", "_").replace(":", "").replace(" ", "_").replace(".h5", "")
        st.download_button(
            label="Unduh PNG Diagnostik 5-Panel", data=buf_png.getvalue(),
            file_name=f"landsense4u_{active_code.lower()}_{safe_stem}.png", mime="image/png", width="stretch",
        )


def _render_head_to_head_mode(selected_exp_key: str) -> None:
    """Mode 4: Sidebar-free Live 2-Model Duel (including Ensemble) with 4 1-Click Demo Presets & cached prob_maps."""
    if st.session_state.get("h2h_model_a") not in _RANKED_ENGINES_WITH_ENS:
        st.session_state["h2h_model_a"] = selected_exp_key
    if st.session_state.get("h2h_model_b") not in _RANKED_ENGINES_WITH_ENS:
        st.session_state["h2h_model_b"] = "e1_unet" if selected_exp_key != "e1_unet" else "e2_resunet"

    def _apply_preset(ma: str, mb: str) -> None:
        st.session_state["h2h_model_a"] = ma
        st.session_state["h2h_model_b"] = mb

    # 1-Click Presentation Demo Presets
    st.html('<div class="ls-preset-kicker">1-CLICK DEMO PRESETS (LANGSUNG BANDINGKAN TEMUAN UTAMA)</div>')
    pr1, pr2, pr3, pr4 = st.columns(4, gap="small")
    pr1.button("Juara vs Baseline (E3 vs E1)", key="pre_e3_e1", width="stretch", on_click=_apply_preset, args=("e3_smp_segformer_mitb2", "e1_unet"))
    pr2.button("Bukti DEM+Slope (E2 vs A1)", key="pre_e2_a1", width="stretch", on_click=_apply_preset, args=("e2_resunet", "a1_resunet_12ch"))
    pr3.button("Efek Spectral17 (E7 vs E4)", key="pre_e7_e4", width="stretch", on_click=_apply_preset, args=("e7_torchgeo_ssl4eo_spectral17", "e4_torchgeo_ssl4eo_unet"))
    pr4.button("Single vs Ensemble (E3 vs ENS)", key="pre_e3_ens", width="stretch", on_click=_apply_preset, args=("e3_smp_segformer_mitb2", "ensemble_top3"))

    ek_a = st.session_state["h2h_model_a"]
    ek_b = st.session_state["h2h_model_b"]

    def _sync_h2h(slot_key: str, widget_key: str) -> None:
        v = st.session_state.get(widget_key)
        if v in _RANKED_ENGINES_WITH_ENS:
            st.session_state[slot_key] = v

    with st.container(border=True):
        cc1, cc2, cc3, cc4 = st.columns([1.6, 1.6, 1.45, 0.95], gap="small", vertical_alignment="bottom")
        with cc1:
            ka = f"h2h_sel_a_{ek_a}"
            st.selectbox(
                "Model A:", _RANKED_ENGINES_WITH_ENS, index=_RANKED_ENGINES_WITH_ENS.index(ek_a),
                format_func=_engine_dropdown_label, key=ka, on_change=_sync_h2h, args=("h2h_model_a", ka),
            )
        with cc2:
            kb = f"h2h_sel_b_{ek_b}"
            st.selectbox(
                "Model B:", _RANKED_ENGINES_WITH_ENS, index=_RANKED_ENGINES_WITH_ENS.index(ek_b),
                format_func=_engine_dropdown_label, key=kb, on_change=_sync_h2h, args=("h2h_model_b", kb),
            )
        with cc3:
            h2h_patch_choice = _render_patch_dropdown("h2h")
        with cc4:
            tta_mode, min_component_pixels = _render_controls_popover("h2h")
        raw_img, gt_mask, _, _ = _resolve_selected_patch(h2h_patch_choice, "h2h")

    if raw_img is None:
        st.info("Pilih sampel bawaan atau unggah patch `.h5` pada panel kontrol di atas untuk menjalankan duel Head-to-Head.")
        return

    if ek_a == ek_b:
        st.info("Model A dan Model B identik. Pilih model berbeda di kolom Model B atau klik salah satu Demo Preset di atas.")

    patch_sig = compute_patch_signature(raw_img)
    rgb_vis = get_rgb_composite(raw_img)
    results_pair = {}

    with st.spinner("Menjalankan duel Head-to-Head (dengan cache prob_map)..."):
        for ek, slot in [(ek_a, "A"), (ek_b, "B")]:
            if ek == "ensemble_top3":
                p_map, _, ens_err = compute_ensemble_prob_map_cached(patch_sig=patch_sig, _raw_img=raw_img, tta_mode=tta_mode)
                if ens_err or p_map is None:
                    st.warning(ens_err or "Gagal memuat Soft-Voting Ensemble.")
                    return
                rec_i = {"Code": "ENS", "Model": "Soft-Voting Top-3", "Band Mode": "mixed (14+17ch)"}
                thr_u = ENSEMBLE_THRESHOLD_TOP3
            else:
                cp_i, err_i = ensure_model_checkpoint(ek)
                if not cp_i:
                    st.warning(f"Gagal memuat checkpoint `{ek}`: {err_i or ''}")
                    return
                p_map, thr_u, _ = compute_single_prob_map_cached(
                    exp_key=ek, checkpoint_path=cp_i, patch_sig=patch_sig, _raw_img=raw_img, tta_mode=tta_mode
                )
                rec_i = RECORD_BY_EXP[ek]
            r_out = apply_threshold_and_morph(p_map, threshold=thr_u, min_component_pixels=min_component_pixels)
            pm_i = calculate_patch_metrics(r_out["pred_mask"], gt_mask) if gt_mask is not None else None
            results_pair[slot] = (rec_i, thr_u, r_out, pm_i)

    rec_a, thr_a, out_a, pm_a = results_pair["A"]
    rec_b, thr_b, out_b, pm_b = results_pair["B"]

    if gt_mask is not None:
        d1, d2, d3, d4 = st.columns(4)
        d1.metric(f"{rec_a['Code']} F1 vs {rec_b['Code']}", f"{pm_a['f1']:.4f}", f"{pm_a['f1']-pm_b['f1']:+.4f}")
        d2.metric(f"{rec_a['Code']} IoU vs {rec_b['Code']}", f"{pm_a['iou']:.4f}", f"{pm_a['iou']-pm_b['iou']:+.4f}")
        d3.metric("False Alarms (FP)", f"{pm_a['fp']:,}", f"{pm_a['fp']-pm_b['fp']:+,} px", delta_color="inverse")
        d4.metric("Missed Landslide (FN)", f"{pm_a['fn']:,}", f"{pm_a['fn']-pm_b['fn']:+,} px", delta_color="inverse")

    agree_img, agree_counts = build_agreement_map(rgb_vis, out_a["pred_mask"], out_b["pred_mask"])
    ag1, ag2 = st.columns([1.0, 1.3], gap="medium")
    with ag1:
        with st.container(border=True):
            render_dark_image_figure(agree_img, f"Pixel Agreement Map (Overlap IoU: {agree_counts['agreement_iou']*100:.1f}%)", figsize=(4.6, 4.6))
            st.html(
                f"""
                <div class="ls-legend-strip">
                    <span><span class="ls-swatch" style="background:#00E5FF;"></span>Both ({agree_counts['both']:,} px)</span>
                    <span><span class="ls-swatch" style="background:#A78BFA;"></span>Only {rec_a['Code']} ({agree_counts['only_a']:,} px)</span>
                    <span><span class="ls-swatch" style="background:#FB923C;"></span>Only {rec_b['Code']} ({agree_counts['only_b']:,} px)</span>
                </div>
                """
            )
    with ag2:
        with st.container(border=True):
            if gt_mask is not None:
                is_light = get_theme() == "light"
                ink = "#0F1117" if is_light else "#E8E8F2"
                m_names = ["F1-Score", "Macro F1", "IoU", "Precision", "Recall"]
                vals_a = [pm_a["f1"], pm_a["macro_f1"], pm_a["iou"], pm_a["precision"], pm_a["recall"]]
                vals_b = [pm_b["f1"], pm_b["macro_f1"], pm_b["iou"], pm_b["precision"], pm_b["recall"]]
                fig_h = go.Figure()
                fig_h.add_trace(
                    go.Bar(
                        name=f"Model A: {rec_a['Code']} ({rec_a['Band Mode'].split()[0]})", x=m_names, y=vals_a,
                        marker_color="#6D28D9" if is_light else "#A78BFA", text=[f"{v:.3f}" for v in vals_a],
                        textposition="outside", textfont=dict(family="JetBrains Mono, monospace", size=10, color=ink),
                    )
                )
                fig_h.add_trace(
                    go.Bar(
                        name=f"Model B: {rec_b['Code']} ({rec_b['Band Mode'].split()[0]})", x=m_names, y=vals_b,
                        marker_color="#EA580C" if is_light else "#FF8A65", text=[f"{v:.3f}" for v in vals_b],
                        textposition="outside", textfont=dict(family="JetBrains Mono, monospace", size=10, color=ink),
                    )
                )
                fig_h.update_layout(barmode="group", bargap=0.28, bargroupgap=0.10)
                fig_h.update_yaxes(range=[0.0, 1.12], title_text="Score")
                dark_plotly_layout(fig_h, title=f"Head-to-Head Metrics: {rec_a['Code']} vs {rec_b['Code']}", height=390)
                st.plotly_chart(fig_h, width="stretch")
            else:
                st.info("Unggah Ground Truth mask untuk melihat grafik perbandingan F1, IoU, Precision, dan Recall.")

    p1, p2 = st.columns(2, gap="medium")
    for col_panel, slot in [(p1, "A"), (p2, "B")]:
        rec_i, thr_u, r_out, pm_i = results_pair[slot]
        with col_panel:
            with st.container(border=True):
                st.markdown(f"**Model {slot}: {rec_i['Code']} ({rec_i['Model']})** · `{rec_i['Band Mode']}` · `t*={thr_u:.2f}`")
                if pm_i is not None:
                    st.caption(
                        f"F1: {pm_i['f1']:.4f} | Macro F1: {pm_i['macro_f1']:.4f} | IoU: {pm_i['iou']:.4f} | "
                        f"P: {pm_i['precision']:.4f} | R: {pm_i['recall']:.4f}"
                    )
                    render_dark_image_figure(build_spatial_error_map(rgb_vis, gt_mask, r_out["pred_mask"]), f"{rec_i['Code']}: Spatial Error Map (TP/FP/FN)")
                else:
                    render_dark_image_figure(build_rgb_overlay(rgb_vis, r_out["pred_mask"]), f"{rec_i['Code']}: Overlay ({r_out['area_info']['area_hectares']:.2f} Ha)")
                render_dark_image_figure(r_out["prob_map"], f"{rec_i['Code']}: Probability Heatmap [0-1]", cmap="inferno", vmin=0, vmax=1, colorbar=True)


def render_live_lab(
    *,
    selected_exp_key: str,
    checkpoint_map: dict[str, str],
) -> None:
    """Compact sidebar-free Live Lab coordinator delegating cleanly to 4 interactive demo modes."""
    available_exp_keys = list(checkpoint_map.keys())
    device_label = "CUDA" if torch.cuda.is_available() else "CPU"

    st.html(
        f"""
        <div class="ls-page-header" style="margin-bottom:10px;padding-bottom:10px;">
            <div>
                <h1 class="ls-page-title">Live Segmentation &amp; Multi-Model Comparison Lab</h1>
                <p class="ls-page-desc">
                    Pilih model, patch satelit, TTA, dan threshold langsung di layar utama secara instan (prob_map ter-cache).
                </p>
            </div>
            <div class="ls-status-chip">
                <span class="{'ls-dot-ok' if len(available_exp_keys) > 0 else 'ls-dot-warn'}"></span>
                <span>{len(available_exp_keys)}/9 Cached · {device_label}</span>
            </div>
        </div>
        """
    )

    wb_modes = ["All-9 Hero & Charts", "Multi-Patch Gallery", "Single-Model Live", "Head-to-Head (2 Models)"]
    if st.session_state.get("wb_mode_sel") not in wb_modes:
        st.session_state["wb_mode_sel"] = wb_modes[0]

    wb_mode = st.segmented_control("Live Lab Mode:", options=wb_modes, key="wb_mode_sel", label_visibility="collapsed") or wb_modes[0]
    hero_meta = load_hero_metrics_summary()

    if wb_mode == "All-9 Hero & Charts":
        _render_hero_and_charts_mode(hero_meta, available_exp_keys, checkpoint_map)
    elif wb_mode == "Multi-Patch Gallery":
        _render_multipatch_gallery_mode(hero_meta)
    elif wb_mode == "Single-Model Live":
        _render_single_model_live_mode(selected_exp_key, checkpoint_map)
    else:
        _render_head_to_head_mode(selected_exp_key)
