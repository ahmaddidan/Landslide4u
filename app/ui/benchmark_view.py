"""Cross-Model 27-Run Benchmark, Plotly Dark Trade-offs, Ensemble, Wilcoxon & Methodology."""
from __future__ import annotations

import json
import logging
import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui.charts import (
    dark_plotly_layout,
    family_color,
    get_theme,
    model_family_from_code,
    plotly_confusion_matrix,
    themed_dataframe,
)
from app.ui.navbar import navigate_to
from app.ui.registry import (
    ALL_27_RUN_RECORDS,
    RECORD_BY_EXP,
    TOP9_SINGLE_RUN_RECORDS,
    VERIFIED_BENCHMARK_RECORDS,
    VERIFIED_ENSEMBLE_RECORD,
    VERIFIED_WILCOXON_RECORDS,
    compute_macro_and_acc,
    project_path,
)

logger = logging.getLogger(__name__)


def _render_podium_and_champions() -> None:
    """Renders Top-3 Overall Podium + 4 Category Champions on Benchmark page."""
    st.html(
        """
        <div class="ls-section-head">
            <h2>Best Models Ranking · Top 3 Overall &amp; Category Champions</h2>
            <span>Peringkat resmi berdasarkan 3-Seed Mean TestData F1 (800 patch buta, TTA d4_8x)</span>
        </div>
        """
    )
    podium_specs = [
        (
            "rank-1", "gold", "#1 Best Overall", "Transfer Learning · 14ch",
            "e3_smp_segformer_mitb2", "E3: SMP SegFormer MiT-B2",
            "0.6637", "+/- 0.0208 · Peak s42: 0.6877 · IoU 0.5240",
            "Juara umum 3-seed dan single-run terbaik. Mix Vision Transformer menangkap konteks lereng global paling presisi.",
        ),
        (
            "rank-2", "silver", "#2 Runner-Up", "Transfer Learning · 17ch",
            "e6_smp_segformer_mitb2_spectral17", "E6: SegFormer MiT-B2 + Spectral17",
            "0.6554", "+/- 0.0155 · Peak s42: 0.6682 · Patch F1 0.8807",
            "Menambahkan NDVI/NDWI/BSI pada MiT-B2; menurunkan variansi antar-seed (std 0.0155) dan menaikkan Patch Det F1.",
        ),
        (
            "rank-3", "bronze", "#3 · #1 Scratch", "Scratch · Pareto Winner",
            "e2_resunet", "E2: ResU-Net (all14)",
            "0.6522", "+/- 0.0160 · Peak s2024: 0.6672 · 6.92 ms/p",
            "Juara From Scratch & titik Pareto: 4.05x lebih cepat dari E3 (8.12M) dengan Mean Recall tertinggi (0.6872).",
        ),
    ]
    p_cols = st.columns(3, gap="medium")
    for col_p, (rc, bc, badge, tag, ek, title, score, meta, note) in zip(p_cols, podium_specs):
        with col_p:
            st.html(
                f"""
                <div class="ls-podium-card {rc}">
                    <div class="ls-podium-top">
                        <span class="ls-rank-badge {bc}">{badge}</span>
                        <span class="ls-podium-tag">{tag}</span>
                    </div>
                    <div class="ls-podium-name">{title}</div>
                    <div class="ls-podium-score">{score}</div>
                    <div class="ls-podium-meta">{meta}</div>
                    <p class="ls-podium-note">{note}</p>
                </div>
                """
            )
            st.button(
                f"Inspect {RECORD_BY_EXP[ek]['Code']} Details",
                key=f"podium_open_{ek}",
                width="stretch",
                on_click=navigate_to,
                args=("Model Explorer", ek),
            )

    st.html(
        """
        <div class="ls-champ-grid">
            <div class="ls-champ-card">
                <div class="ls-champ-cat">Best Overall (Ensemble)</div>
                <div class="ls-champ-win">Soft-Voting Top-3</div>
                <div class="ls-champ-val">F1 0.6896 · IoU 0.5263 · Recall 0.7769</div>
            </div>
            <div class="ls-champ-card">
                <div class="ls-champ-cat">Best Patch Detection &amp; Stability</div>
                <div class="ls-champ-win">E4: SSL4EO ResNet50 (14ch)</div>
                <div class="ls-champ-val">Patch F1 0.8948 · Std +/-0.0044</div>
            </div>
            <div class="ls-champ-card">
                <div class="ls-champ-cat">Best Precision &amp; Patch Acc</div>
                <div class="ls-champ-win">E5: ResU-Net Spectral17</div>
                <div class="ls-champ-val">Mean Prec 0.6682 · Patch Acc 86.25%</div>
            </div>
            <div class="ls-champ-card">
                <div class="ls-champ-cat">Fastest &amp; Lightest Model</div>
                <div class="ls-champ-win">E1: Baseline U-Net (14ch)</div>
                <div class="ls-champ-val">4.24 ms/patch · 7.77M params · 29.7 MiB</div>
            </div>
        </div>
        """
    )


def _render_leaderboards() -> pd.DataFrame:
    """Builds and renders 4 leaderboard views and returns the 3-seed verified summary DataFrame."""
    mean_rows, best_rows = [], []
    for rank, r in enumerate(VERIFIED_BENCHMARK_RECORDS, start=1):
        macro_f1, pix_acc = compute_macro_and_acc(r)
        mean_rows.append({
            "#": rank, "Code": r["Code"], "Model": r["Model"],
            "Type": "TL" if r["Type"] == "Transfer Learning" else "Scratch",
            "Bands": r["Band Mode"].split()[0], "Params": r["Params (M)"], "ms/p": r["MeanLat"],
            "Mean F1": r["MeanF1"], "Std F1": r["StdF1"], "F1 (+/- Std)": f"{r['MeanF1']:.4f} +/- {r['StdF1']:.4f}",
            "Macro F1": r["MeanMacroF1"], "Acc %": r["MeanAcc"], "IoU": r["MeanIoU"],
            "IoU (+/- Std)": f"{r['MeanIoU']:.4f} +/- {r['StdIoU']:.4f}",
            "Prec": r["MeanPrec"], "Recall": r["MeanRec"], "Patch F1": r["MeanPatchF1"],
            "Best Seed": f"s{r['BestSeed']} ({r['Test F1']:.4f})", "Experiment": r["Experiment"],
        })
        best_rows.append({
            "Code": r["Code"], "Model": r["Model"], "Seed": r["BestSeed"], "Bands": r["Band Mode"].split()[0],
            "ms/p": r["Latency (ms)"], "t*": r["Threshold"], "Test F1": r["Test F1"], "Morph F1": r["Morph F1"],
            "Macro F1": macro_f1, "Acc %": pix_acc, "IoU": r["Test IoU"], "Prec": r["Precision"],
            "Recall": r["Recall"], "Patch F1": r["PatchDetF1"],
        })
    df_verified = pd.DataFrame(mean_rows)
    df_best = pd.DataFrame(best_rows).sort_values("Test F1", ascending=False).reset_index(drop=True)
    df_best.insert(0, "#", range(1, len(df_best) + 1))

    tbl_view = st.segmented_control(
        "Leaderboard View:",
        options=["Top 9 Configs (3-Seed Mean)", "Best Seed per Config (9)", "Top 9 Individual Runs", "All 27 Individual Runs"],
        default="Top 9 Configs (3-Seed Mean)",
        key="bench_tbl_mode",
        label_visibility="collapsed",
    ) or "Top 9 Configs (3-Seed Mean)"

    if tbl_view == "Top 9 Configs (3-Seed Mean)":
        st.caption("Agregasi 3-seed terverifikasi (seed 42, 123, 2024 · TTA d4_8x · 800 patch TestData). Klik judul kolom untuk mengurutkan.")
        themed_dataframe(
            df_verified.drop(columns=["Experiment", "Mean F1", "Std F1", "IoU"]),
            width="stretch", hide_index=True,
            column_config={
                "#": st.column_config.NumberColumn("#", format="%d", width="small"),
                "Code": st.column_config.TextColumn("Code", width="small"),
                "Model": st.column_config.TextColumn("Model", width="medium"),
                "Params": st.column_config.NumberColumn("M", format="%.2f", width="small"),
                "ms/p": st.column_config.NumberColumn("ms", format="%.2f", width="small"),
                "Macro F1": st.column_config.NumberColumn("Macro F1", format="%.4f", width="small"),
                "Acc %": st.column_config.NumberColumn("Acc %", format="%.2f%%", width="small"),
                "Prec": st.column_config.NumberColumn("Prec", format="%.4f", width="small"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.4f", width="small"),
                "Patch F1": st.column_config.NumberColumn("Patch F1", format="%.4f", width="small"),
            },
        )
    elif tbl_view == "Best Seed per Config (9)":
        st.caption("Checkpoint tunggal terbaik per konfigurasi (bobot pasti yang dijalankan pada halaman Live Lab).")
        themed_dataframe(df_best, width="stretch", hide_index=True)
    elif tbl_view == "Top 9 Individual Runs":
        st.caption("9 checkpoint .pt individual dengan skor TestData F1 tertinggi dari seluruh 27 trained runs.")
        themed_dataframe(pd.DataFrame(TOP9_SINGLE_RUN_RECORDS), width="stretch", hide_index=True)
    else:
        st.caption("Tabel audit lengkap seluruh 27 individual runs (9 konfigurasi x 3 seed: 42, 123, 2024 · TTA d4_8x).")
        df_all27 = pd.DataFrame(ALL_27_RUN_RECORDS).sort_values("Test F1", ascending=False).reset_index(drop=True)
        df_all27.insert(0, "#", range(1, len(df_all27) + 1))
        themed_dataframe(df_all27, width="stretch", hide_index=True)
    return df_verified


def _render_tradeoff_and_diagnostics(df_verified: pd.DataFrame, palette: dict) -> None:
    """Renders 3-Seed Ranking / Pareto / Ablation Deltas alongside Confusion Matrix / 27-Run Heatmap."""
    is_light = palette["is_light"]
    lbl_ink, err_ink, bar_edge = palette["lbl_ink"], palette["err_ink"], palette["bar_edge"]
    tl_bar, sc_bar, em_line, mk_ring = palette["tl_bar"], palette["sc_bar"], palette["em_line"], palette["mk_ring"]

    bc1, bc2 = st.columns([1.35, 1.0], gap="medium")
    with bc1:
        with st.container(border=True):
            chart_mode = st.segmented_control(
                "Chart View:",
                options=["3-Seed Ranking", "Speed vs F1 Pareto", "Ablation & 17ch Deltas"],
                default="3-Seed Ranking", key="bench_chart_mode", label_visibility="collapsed",
            ) or "3-Seed Ranking"

            if chart_mode == "3-Seed Ranking":
                df_rev = df_verified.iloc[::-1]
                y_labels = [f"{r['Code']} · {r['Bands']}" for _, r in df_rev.iterrows()]
                bar_colors = [family_color(c, is_light) for c in df_rev["Code"]]
                fig = go.Figure()
                fig.add_trace(
                    go.Bar(
                        y=y_labels, x=df_rev["Mean F1"], orientation="h",
                        error_x=dict(type="data", array=df_rev["Std F1"], color=err_ink, thickness=1.5, width=4),
                        marker=dict(color=bar_colors, line=dict(color=bar_edge, width=1)),
                        name="3-Seed Mean F1", hovertemplate="<b>%{y}</b><br>Mean F1: %{x:.4f}<extra></extra>",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        y=y_labels, x=[float(r["Mean F1"]) + float(r["Std F1"]) + 0.0045 for _, r in df_rev.iterrows()],
                        mode="text", text=[f"{r['Mean F1']:.4f} +/- {r['Std F1']:.4f}" for _, r in df_rev.iterrows()],
                        textposition="middle right", textfont=dict(family="JetBrains Mono, monospace", size=10, color=lbl_ink),
                        showlegend=False, hoverinfo="skip",
                    )
                )
                fig.add_vline(x=0.6896, line_dash="dash", line_color=em_line, line_width=1.6)
                fig.add_annotation(
                    x=0.6896, y=1.06, yref="paper", text="Ensemble Top-3: 0.6896", showarrow=False,
                    font=dict(family="JetBrains Mono, monospace", size=10.5, color=em_line), xanchor="center",
                )
                fig.update_xaxes(range=[0.55, 0.775], title_text="TestData Landslide F1-Score (800 patches, TTA d4_8x)")
                dark_plotly_layout(fig, title="Top 9 Configs (Orange=SegFormer · Green=SSL4EO · Violet=ResU-Net · Blue=U-Net)", height=420, legend_top=False)
                fig.update_layout(margin=dict(l=16, r=18, t=58, b=36))
                st.plotly_chart(fig, width="stretch")

            elif chart_mode == "Speed vs F1 Pareto":
                pos_map = {
                    "E1": "top left", "E2": "top left", "A2": "bottom right", "E5": "middle left",
                    "A1": "bottom center", "E7": "bottom right", "E4": "bottom center", "E3": "top center", "E6": "bottom center",
                }
                fig = go.Figure()
                df_fam = df_verified.copy()
                df_fam["Family"] = [model_family_from_code(c) for c in df_fam["Code"]]
                for fam in ["SegFormer", "SSL4EO-S12", "ResU-Net", "U-Net"]:
                    sub = df_fam[df_fam["Family"] == fam]
                    if sub.empty:
                        continue
                    fig.add_trace(
                        go.Scatter(
                            x=sub["ms/p"], y=sub["Mean F1"], mode="markers+text",
                            name=fam,
                            text=sub["Code"], textposition=[pos_map.get(c, "top center") for c in sub["Code"]],
                            textfont=dict(family="JetBrains Mono, monospace", size=11, color=lbl_ink),
                            marker=dict(size=[max(14, p * 1.15) for p in sub["Params"]], color=family_color(fam, is_light), opacity=0.92, line=dict(color=mk_ring, width=1.2)),
                            customdata=sub[["Model", "Bands", "Params", "Patch F1"]].values,
                            hovertemplate="<b>%{text}: %{customdata[0]}</b><br>Bands: %{customdata[1]} | Params: %{customdata[2]:.2f}M<br>Latency: %{x:.2f} ms/patch | Mean F1: %{y:.4f}<br>Patch Det F1: %{customdata[3]:.4f}<extra></extra>",
                        )
                    )
                pareto = df_verified[df_verified["Code"].isin(["E1", "E2", "E3"])].sort_values("ms/p")
                fig.add_trace(go.Scatter(x=pareto["ms/p"], y=pareto["Mean F1"], mode="lines", name="Pareto Frontier (E1->E2->E3)", line=dict(color=em_line, dash="dot", width=1.6)))
                fig.update_xaxes(range=[0, 36], title_text="GPU Latency (ms/patch, lower is faster)")
                fig.update_yaxes(range=[0.60, 0.678], title_text="3-Seed Mean Test F1")
                dark_plotly_layout(fig, title="Speed vs F1 Pareto Frontier (Bubble size = Params M)", height=410)
                st.plotly_chart(fig, width="stretch")

            else:
                deltas = [
                    ("E4 -> E7 (SSL4EO +17ch)", +0.0148), ("E3 -> E6 (SegFormer +17ch)", -0.0083),
                    ("E2 -> E5 (ResU-Net +17ch)", -0.0095), ("E2 -> A2 (No Dice)", -0.0014), ("E2 -> A1 (No DEM/Slope)", -0.0401),
                ]
                fig = go.Figure(
                    go.Bar(
                        x=[d[0] for d in deltas], y=[d[1] for d in deltas],
                        marker_color=[em_line if d[1] > 0 else (tl_bar if d[1] < -0.02 else ("#BE123C" if is_light else "#FB7185")) for d in deltas],
                        text=[f"{d[1]:+.4f}" for d in deltas], textposition="outside",
                        textfont=dict(family="JetBrains Mono, monospace", size=11, color=lbl_ink),
                    )
                )
                fig.add_hline(y=0.0, line_color="#64748B", line_width=1)
                fig.update_yaxes(range=[-0.052, 0.028], title_text="Delta Mean Test F1 (3 seeds)")
                dark_plotly_layout(fig, title="Controlled Factor Effects: Spectral17 & Ablation Study", height=410, legend_top=False)
                st.plotly_chart(fig, width="stretch")

    with bc2:
        with st.container(border=True):
            right_mode = st.segmented_control(
                "Diagnostic View:", options=["Confusion Matrix", "27-Run Seed Heatmap"],
                default="Confusion Matrix", key="bench_right_mode", label_visibility="collapsed",
            ) or "Confusion Matrix"

            if right_mode == "Confusion Matrix":
                sel_cm = st.selectbox(
                    "Pilih Model Best-Seed:", [r["Experiment"] for r in VERIFIED_BENCHMARK_RECORDS], index=0,
                    format_func=lambda k: f"{RECORD_BY_EXP[k]['Label']} [s{RECORD_BY_EXP[k]['BestSeed']}]", key="bench_cm_model",
                )
                cm_lvl = st.segmented_control(
                    "Level Evaluasi:", options=["Pixel (13.1M px)", "Patch (800p)"],
                    default="Pixel (13.1M px)", key="bench_cm_lvl", label_visibility="collapsed",
                ) or "Pixel (13.1M px)"
                rec = RECORD_BY_EXP[sel_cm]
                if cm_lvl == "Pixel (13.1M px)":
                    fig_cm = plotly_confusion_matrix(rec["TN"], rec["FP"], rec["FN"], rec["TP"], title=f"{rec['Code']} s{rec['BestSeed']}: Pixel Matrix (F1 {rec['Test F1']:.4f})", unit="px")
                else:
                    vp = rec["PatchCM"]
                    fig_cm = plotly_confusion_matrix(vp["tn"], vp["fp"], vp["fn"], vp["tp"], title=f"{rec['Code']} s{vp['seed']}: Patch Matrix (F1 {vp['f1']:.4f})", unit="patch")
                st.plotly_chart(fig_cm, width="stretch")
            else:
                df27 = pd.DataFrame(ALL_27_RUN_RECORDS)
                piv = df27.pivot(index="Code", columns="Seed", values="Test F1").reindex([RECORD_BY_EXP[k]["Code"] for k in [r["Experiment"] for r in VERIFIED_BENCHMARK_RECORDS]])
                fig_hm = go.Figure(
                    data=go.Heatmap(
                        z=piv.values, x=[f"Seed {c}" for c in piv.columns], y=list(piv.index),
                        text=[[f"{v:.4f}" for v in row] for row in piv.values], texttemplate="%{text}",
                        textfont=dict(family="JetBrains Mono, monospace", size=11, color="#FFFFFF"),
                        colorscale=(
                            [[0.0, "#1E293B"], [0.45, "#5B21B6"], [0.80, "#7C3AED"], [1.0, "#EA580C"]]
                            if is_light
                            else [[0.0, "#1A162B"], [0.45, "#6D28D9"], [0.80, "#A78BFA"], [1.0, "#FF8A65"]]
                        ),
                        hovertemplate="Konfig %{y} · %{x}<br>Test F1: %{z:.4f}<extra></extra>",
                    )
                )
                fig_hm.update_yaxes(autorange="reversed")
                dark_plotly_layout(fig_hm, title="Matriks Test F1 Lintas Seed (27 Run Individual)", height=390, legend_top=False)
                st.plotly_chart(fig_hm, width="stretch")


def _render_ensemble_and_wilcoxon(palette: dict) -> None:
    """Renders Soft-Voting Top-3 Ensemble metrics, Paired Wilcoxon 5-column table, and Methodology."""
    lbl_ink, tl_bar, em_line = palette["lbl_ink"], palette["tl_bar"], palette["em_line"]
    st.html(
        """
        <div class="ls-section-head">
            <h2>Soft-Voting Ensemble (Top-3 Mixed-Channel)</h2>
            <span>0.45 E3 s42 (14ch) + 0.30 E6 s42 (17ch) + 0.25 E5 s42 (17ch) · TTA d4_8x · t* terkunci = 0.40</span>
        </div>
        """
    )
    ens_show = VERIFIED_ENSEMBLE_RECORD
    ens_json = project_path("outputs", "ensemble_top3", "ensemble_report.json")
    if os.path.exists(ens_json):
        try:
            with open(ens_json, "r", encoding="utf-8") as fe:
                ed = json.load(fe)
            em = ed.get("test_tta_tuned")
            emm = ed.get("test_tta_morph") or em
            ep = ed.get("test_patch_detection")
            if em:
                ens_show = {
                    **VERIFIED_ENSEMBLE_RECORD,
                    "test_f1": em["f1"], "test_morph_f1": emm["f1"], "macro_f1": em["macro_f1"],
                    "pixel_acc_pct": em["accuracy"] * 100.0, "iou": em["iou"], "recall": em["recall"],
                    "patch_f1": ep["f1"] if ep else VERIFIED_ENSEMBLE_RECORD["patch_f1"],
                    "patch_acc_pct": ep["accuracy"] * 100.0 if ep else VERIFIED_ENSEMBLE_RECORD["patch_acc_pct"],
                }
        except Exception as exc:
            logger.debug("Using built-in VERIFIED_ENSEMBLE_RECORD (%s)", exc)

    ec1, ec2, ec3, ec4, ec5 = st.columns(5)
    ec1.metric("Landslide F1 (TTA)", f"{ens_show['test_f1']:.4f}", f"{ens_show['test_f1']-0.6877:+.4f} vs E3 s42")
    ec2.metric("F1 + Morph (>=4px)", f"{ens_show['test_morph_f1']:.4f}", f"{ens_show['test_morph_f1']-0.6637:+.4f} vs E3 Mean")
    ec3.metric("Macro F1 / Acc", f"{ens_show['macro_f1']:.4f}", f"{ens_show['pixel_acc_pct']:.2f}% px")
    ec4.metric("IoU / Recall", f"{ens_show['iou']:.4f}", f"Recall {ens_show['recall']:.4f}")
    ec5.metric("Patch Det (800p)", f"{ens_show['patch_f1']:.4f}", f"Acc {ens_show['patch_acc_pct']:.2f}%")

    st.html(
        """
        <div class="ls-section-head">
            <h2>Uji Signifikansi Paired Wilcoxon Signed-Rank (N = 536 Patch Positif)</h2>
            <span>Membandingkan distribusi F1 per-patch terhadap E3 (SegFormer 14ch, s42) · seluruh 8 pasangan p &lt; 0.05</span>
        </div>
        """
    )
    wc1, wc2 = st.columns([1.28, 1.0], gap="medium")
    with wc1:
        w_rows = []
        for row in VERIFIED_WILCOXON_RECORDS:
            d_val = float(row["Delta Mean Patch F1"])
            d_cls = "pos" if d_val > 0 else "neg"
            w_rows.append(
                f"<tr><td>{row['Compared Model']}</td><td class='num'>{row['Positive Patches (N)']}</td>"
                f"<td class='num {d_cls}'>{d_val:+.4f}</td><td class='num'>{row['Wilcoxon p-value']:.6f}</td>"
                f"<td class='sig'><span class='ls-sig-pill'>{row['Significant (p<0.05)']}</span></td></tr>"
            )
        st.html(
            f"""
            <div class="ls-table-wrap">
                <table class="ls-data-table" aria-label="Paired Wilcoxon Signed-Rank Significance Table vs E3 s42">
                    <thead><tr><th>Compared Model (vs E3 s42)</th><th class="num">N</th><th class="num">Delta Patch F1</th><th class="num">p-value</th><th class="sig">Sig. (p&lt;0.05)</th></tr></thead>
                    <tbody>{''.join(w_rows)}</tbody>
                </table>
            </div>
            """
        )
    with wc2:
        df_w = pd.DataFrame(VERIFIED_WILCOXON_RECORDS).sort_values("Delta Mean Patch F1")
        fig_w = go.Figure(
            go.Bar(
                y=df_w["Code"], x=df_w["Delta Mean Patch F1"], orientation="h",
                marker_color=[em_line if v > 0 else tl_bar for v in df_w["Delta Mean Patch F1"]],
                text=[f"{v:+.4f}" for v in df_w["Delta Mean Patch F1"]], textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=10.5, color=lbl_ink),
            )
        )
        fig_w.add_vline(x=0.0, line_color="#64748B", line_width=1)
        fig_w.update_xaxes(range=[-0.058, 0.072], title_text="Delta Mean Patch F1 (E3 s42 - Pembanding)")
        dark_plotly_layout(fig_w, title="Delta F1 Per-Patch Wilcoxon vs E3 s42", height=320, legend_top=False)
        st.plotly_chart(fig_w, width="stretch")

    st.html(
        """
        <div class="ls-takeaway-box">
            <strong>Perbedaan Micro Pixel F1 vs Macro Per-Patch F1:</strong> Global Micro Pixel F1 memberi bobot setara pada setiap piksel longsor
            di seluruh 13.11M piksel uji (di mana <strong>E3 s42 unggul di 0.6877</strong> karena batas tajam pada longsor menengah-besar).
            Sementara Paired Wilcoxon memberi bobot setara pada setiap patch positif (N = 536), di mana skip resolusi penuh CNN dan SSL4EO
            lebih banyak menangkap longsor berukuran sangat kecil dibanding threshold ketat E3 (t* = 0.70).
        </div>
        """
    )

    with st.expander("Metodologi, Kerangka Perbandingan 4-Tier & Referensi Akademik", expanded=False):
        fw_df = pd.DataFrame([
            {"Tier": "1. Arsitektur (14ch)", "Model": "E1 vs E2 vs E3 vs E4", "Pertanyaan Riset": "Backbone mana (Scratch CNN vs ImageNet ViT vs Geospatial SSL) yang paling optimal pada input 14ch?"},
            {"Tier": "2. Spectral Indices", "Model": "E2/E5, E3/E6, E4/E7", "Pertanyaan Riset": "Apakah NDVI, NDWI, dan BSI (17ch) meningkatkan pixel F1, Precision, atau Patch Detection?"},
            {"Tier": "3. Ablation Study", "Model": "E2 vs A1, E2 vs A2", "Pertanyaan Riset": "Seberapa besar kontribusi ALOS PALSAR DEM/Slope (-0.0401) dan Batch Dice Loss (+0.0499 Recall)?"},
            {"Tier": "4. Kualitatif & Komputasi", "Model": "Semua 9 model + Ensemble", "Pertanyaan Riset": "Di mana TP/FP/FN terjadi secara visual (#636, #165, #3, #6, #4, #788, #799) dan bagaimana trade-off kecepatannya?"},
        ])
        themed_dataframe(fw_df, width="stretch", hide_index=True)
        st.markdown(
            """
            - **Landslide4Sense Dataset (IEEE TGRS 2022):** Ghorbanzadeh et al., *Landslide4Sense: Reference Benchmark Data and Deep Learning Models for Landslide Detection*, Vol. 60 ([Zenodo](https://zenodo.org/records/10463239)).
            - **U-Net (MICCAI 2015):** Ronneberger et al. | **ResU-Net (IEEE GRSL 2018):** Zhang et al.
            - **SegFormer MiT-B2 (NeurIPS 2021):** Xie et al. ([arXiv:2105.15203](https://arxiv.org/abs/2105.15203)).
            - **SSL4EO-S12 MoCo v2 (IEEE GRSM 2023):** Wang et al. ([arXiv:2211.07044](https://arxiv.org/abs/2211.07044)).
            """
        )


def render_benchmark_page() -> None:
    """Top-level Benchmark page delegating to 4 focused analytical sections."""
    st.html(
        """
        <div class="ls-page-header">
            <div>
                <h1 class="ls-page-title">TestData Benchmark &amp; Statistical Significance</h1>
                <p class="ls-page-desc">
                    Evaluasi blind bebas kebocoran data pada 800 patch TestData (13.107.200 piksel, rasio kelas 52:1)
                    untuk 9 konfigurasi x 3 seed (27 trained runs, TTA d4_8x, ValidData-locked threshold t*).
                </p>
            </div>
            <div class="ls-status-chip">
                <span class="ls-dot-ok"></span>
                <span>27 Runs · TTA d4_8x · 800 Blind Patches</span>
            </div>
        </div>
        <div class="ls-kpi-grid">
            <div class="ls-kpi-card featured">
                <div class="ls-kpi-label">Top Single Model (E3)</div>
                <div class="ls-kpi-val violet">0.6637</div>
                <div class="ls-kpi-sub">+/- 0.0208 (3 seeds) · Peak s42: 0.6877</div>
            </div>
            <div class="ls-kpi-card">
                <div class="ls-kpi-label">Soft-Voting Ensemble (Top-3)</div>
                <div class="ls-kpi-val peach">0.6896</div>
                <div class="ls-kpi-sub">Morph >=4px (raw 0.6893) · Recall 0.7769</div>
            </div>
            <div class="ls-kpi-card">
                <div class="ls-kpi-label">Top Patch Detection (E4)</div>
                <div class="ls-kpi-val emerald">0.8948</div>
                <div class="ls-kpi-sub">3-seed mean · Peak run E7 s2024: 0.9012</div>
            </div>
            <div class="ls-kpi-card">
                <div class="ls-kpi-label">Topography Ablation (A1)</div>
                <div class="ls-kpi-val">-0.0401</div>
                <div class="ls-kpi-sub">Mean F1 drop vs E2 · Patch Det -0.0623</div>
            </div>
        </div>
        """
    )

    _render_podium_and_champions()
    df_verified = _render_leaderboards()

    is_light = get_theme() == "light"
    palette = {
        "is_light": is_light,
        "lbl_ink": "#0F172A" if is_light else "#F1F5F9",
        "err_ink": "#334155" if is_light else "#CBD5E1",
        "bar_edge": "#FFFFFF" if is_light else "#1B2335",
        "tl_bar": "#EA580C" if is_light else "#FB923C",
        "sc_bar": "#6D28D9" if is_light else "#A78BFA",
        "em_line": "#059669" if is_light else "#34D399",
        "mk_ring": "#0F172A" if is_light else "#F1F5F9",
    }
    _render_tradeoff_and_diagnostics(df_verified, palette)
    _render_ensemble_and_wilcoxon(palette)
