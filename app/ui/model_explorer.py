"""Per-Model Explorer & dedicated Architecture Lab views with Plotly Dark analytics."""
from __future__ import annotations

import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui.architecture_tree import render_architecture_tree
from app.ui.charts import dark_plotly_layout, get_theme, plotly_confusion_matrix, themed_dataframe
from app.ui.navbar import navigate_to, sync_selected_model
from app.ui.registry import (
    ALL9_CANONICAL_ORDER,
    RECORD_BY_EXP,
    SHOWCASE_HERO_PATCHES,
    VERIFIED_BENCHMARK_RECORDS,
    compute_macro_and_acc,
    get_runs_for_experiment,
    load_hero_metrics_summary,
    project_path,
)


def render_model_explorer(selected_exp_key: str, checkpoint_map: dict[str, str]) -> None:
    rec = RECORD_BY_EXP[selected_exp_key]
    macro_f1, pix_acc = compute_macro_and_acc(rec)
    is_cached = selected_exp_key in checkpoint_map
    status_dot = "ls-dot-ok" if is_cached else "ls-dot-warn"
    status_txt = f"Tersimpan lokal (s{rec['BestSeed']})" if is_cached else f"Sinkronisasi HF on-demand (s{rec['BestSeed']})"

    # Top quick-switcher pills for all 9 models (keyed by active model so display never lags)
    code_by_exp = {r["Experiment"]: f"{r['Code']} · {r['Band Mode'].split()[0]}" for r in VERIFIED_BENCHMARK_RECORDS}
    pill_key = f"explorer_pill_{selected_exp_key}"

    def _on_explorer_pill_change(wk: str) -> None:
        val = st.session_state.get(wk)
        if val in RECORD_BY_EXP:
            sync_selected_model(val)

    st.segmented_control(
        "Pindah cepat model terlatih:",
        options=[r["Experiment"] for r in VERIFIED_BENCHMARK_RECORDS],
        default=selected_exp_key,
        format_func=lambda ek: code_by_exp[ek],
        key=pill_key,
        on_change=_on_explorer_pill_change,
        args=(pill_key,),
        label_visibility="collapsed",
    )

    h_left, h_right = st.columns([3.2, 1.1], vertical_alignment="bottom")
    with h_left:
        st.html(
            f"""
            <div class="ls-page-header" style="margin-bottom:10px; border-bottom:none; padding-bottom:4px;">
                <div>
                    <h1 class="ls-page-title">{rec['Code']}: {rec['Model']}</h1>
                    <p class="ls-page-desc">{rec['Summary']}</p>
                </div>
                <div class="ls-status-chip">
                    <span class="{status_dot}"></span>
                    <span>{status_txt} · {rec['Type']}</span>
                </div>
            </div>
            """
        )
    with h_right:
        st.button(
            f"Test {rec['Code']} in Live Lab",
            key="explorer_go_infer",
            type="primary",
            width="stretch",
            on_click=navigate_to,
            args=("Live Lab", selected_exp_key, "Single-Model Live"),
        )

    # 4 Main KPI Cards (English technical labels)
    st.html(
        f"""
        <div class="ls-kpi-grid">
            <div class="ls-kpi-card featured">
                <div class="ls-kpi-label">3-Seed Mean Test F1</div>
                <div class="ls-kpi-val violet">{rec['MeanF1']:.4f}</div>
                <div class="ls-kpi-sub">+/- {rec['StdF1']:.4f} · Peak s{rec['BestSeed']}: {rec['Test F1']:.4f}</div>
            </div>
            <div class="ls-kpi-card">
                <div class="ls-kpi-label">Mean IoU / Macro F1</div>
                <div class="ls-kpi-val peach">{rec['MeanIoU']:.4f}</div>
                <div class="ls-kpi-sub">Macro F1: {rec['MeanMacroF1']:.4f} · Acc: {rec['MeanAcc']:.2f}%</div>
            </div>
            <div class="ls-kpi-card">
                <div class="ls-kpi-label">Parameters &amp; Weight Size</div>
                <div class="ls-kpi-val">{rec['Params (M)']:.2f}M</div>
                <div class="ls-kpi-sub">{rec['ExactParams']:,} exact · {rec['SizeMB']:.2f} MiB (.pt)</div>
            </div>
            <div class="ls-kpi-card">
                <div class="ls-kpi-label">GPU Latency / Patch Det F1</div>
                <div class="ls-kpi-val emerald">{rec['MeanLat']:.2f} ms</div>
                <div class="ls-kpi-sub">Patch Det F1 (800p): {rec['MeanPatchF1']:.4f} · t*={rec['Threshold']:.2f}</div>
            </div>
        </div>
        """
    )

    tab_ov, tab_tree, tab_charts, tab_gal = st.tabs([
        "Overview & Hyperparameters",
        "Architecture Tree",
        "Charts & Evaluation",
        "Visual Results Gallery",
    ])

    # ---- TAB 1: OVERVIEW & HYPERPARAMETERS ----
    with tab_ov:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.html(
                f"""
                <div class="ls-card">
                    <div class="ls-card-head">
                        <div class="ls-card-title">Architecture Blueprint</div>
                        <div class="ls-card-meta">{rec['Family']}</div>
                    </div>
                    <div class="ls-stat-list">
                        <div class="ls-stat-row"><span class="k">Architecture</span><span class="v">{rec['Arch']}</span></div>
                        <div class="ls-stat-row"><span class="k">Input Band Mode</span><span class="v">{rec['Band Mode']}</span></div>
                        <div class="ls-stat-row"><span class="k">Encoder Stages</span><span class="v">{rec['Encoder']}</span></div>
                        <div class="ls-stat-row"><span class="k">Bottleneck</span><span class="v">{rec['Bottleneck']}</span></div>
                        <div class="ls-stat-row"><span class="k">Decoder &amp; Head</span><span class="v">{rec['Decoder']}</span></div>
                        <div class="ls-stat-row"><span class="k">Pretraining</span><span class="v">{rec['Pretrain']}</span></div>
                    </div>
                </div>
                """
            )
        with c2:
            st.html(
                f"""
                <div class="ls-card">
                    <div class="ls-card-head">
                        <div class="ls-card-title">Training Protocol &amp; Calibration</div>
                        <div class="ls-card-meta">configs/{rec['Experiment']}.yaml</div>
                    </div>
                    <div class="ls-stat-list">
                        <div class="ls-stat-row"><span class="k">Loss Function</span><span class="v">{rec['Loss']}</span></div>
                        <div class="ls-stat-row"><span class="k">Epochs &amp; Optimizer</span><span class="v">{rec['Epochs']} ep · AdamW (wd=1e-4, bs=16)</span></div>
                        <div class="ls-stat-row"><span class="k">Learning Rate</span><span class="v">Dec {rec['BaseLR']} · Enc {rec['EncMult']}</span></div>
                        <div class="ls-stat-row"><span class="k">LR Schedule</span><span class="v">Warmup {rec['Warmup']} ep -> Cosine (min 5e-6)</span></div>
                        <div class="ls-stat-row"><span class="k">Precision &amp; Clip</span><span class="v">AMP fp16 · grad_clip 1.0 · p0.5-p99.5</span></div>
                        <div class="ls-stat-row"><span class="k">Best Seed Peak</span><span class="v">s{rec['BestSeed']} (ep {rec['BestEpoch']}) · locked t*={rec['Threshold']:.2f}</span></div>
                    </div>
                </div>
                """
            )

        st.html(
            """
            <div class="ls-section-head">
                <h2>Audit Individual 3-Seed (Seed 42, 123, 2024)</h2>
                <span>TestData 800 patch · TTA d4_8x · threshold terkunci ValidData t*</span>
            </div>
            """
        )
        df_seeds = get_runs_for_experiment(selected_exp_key)
        themed_dataframe(
            df_seeds.drop(columns=["Experiment", "Code"]),
            width="stretch",
            hide_index=True,
            column_config={
                "Seed": st.column_config.NumberColumn("Seed", format="%d"),
                "Ch": st.column_config.NumberColumn("Channels", format="%d"),
                "t*": st.column_config.NumberColumn("Locked t*", format="%.2f"),
                "Val NoTTA": st.column_config.NumberColumn("Val No-TTA", format="%.4f"),
                "Val TTA": st.column_config.NumberColumn("Val TTA", format="%.4f"),
                "Test F1": st.column_config.NumberColumn("Test F1", format="%.4f"),
                "Macro F1": st.column_config.NumberColumn("Macro F1", format="%.4f"),
                "Acc %": st.column_config.NumberColumn("Pixel Acc", format="%.2f%%"),
                "IoU": st.column_config.NumberColumn("Test IoU", format="%.4f"),
                "Prec": st.column_config.NumberColumn("Precision", format="%.4f"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "Patch F1": st.column_config.NumberColumn("Patch Det F1", format="%.4f"),
                "ms/p": st.column_config.NumberColumn("Latency (ms)", format="%.2f"),
            },
        )

    # ---- TAB 2: INTERACTIVE ARCHITECTURE TREE ----
    with tab_tree:
        st.caption(
            "Klik kartu tahap di tengah atau node layer di kanan untuk melihat dimensi tensor PyTorch eksak, "
            "proporsi parameter, normalisasi, dan peran desain. Seret untuk menggeser atau gunakan +/- untuk zoom."
        )
        render_architecture_tree(selected_exp_key, key_suffix="explorer", show_table=True)

    # ---- TAB 3: PLOTLY CHARTS & EVALUATION ----
    with tab_charts:
        is_light = get_theme() == "light"
        bar_txt_ink = "#1F2430" if is_light else "#D8D8E6"
        ch1, ch2 = st.columns([1.25, 1.0], gap="medium")
        with ch1:
            df_seeds = get_runs_for_experiment(selected_exp_key)
            metrics_list = ["Val TTA", "Test F1", "IoU", "Prec", "Recall", "Patch F1"]
            seed_colors = {42: "#7C3AED" if is_light else "#A78BFA", 123: "#EA580C" if is_light else "#FF8A65", 2024: "#0284C7" if is_light else "#38BDF8"}
            fig_m = go.Figure()
            for _, row in df_seeds.iterrows():
                sd = int(row["Seed"])
                fig_m.add_trace(
                    go.Bar(
                        name=f"Seed {sd} (t*={row['t*']:.2f})",
                        x=metrics_list,
                        y=[row[m] for m in metrics_list],
                        marker_color=seed_colors.get(sd, "#34D399"),
                        text=[f"{row[m]:.2f}" for m in metrics_list],
                        textposition="outside",
                        textfont=dict(family="JetBrains Mono, monospace", size=9, color=bar_txt_ink),
                        hovertemplate=f"<b>Seed {sd}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>",
                    )
                )
            fig_m.update_layout(barmode="group", bargap=0.26, bargroupgap=0.08)
            fig_m.update_yaxes(range=[0.0, 1.04], title_text="Skor")
            dark_plotly_layout(fig_m, title=f"{rec['Code']}: Konsistensi Metrik 3-Seed (TTA d4_8x)", height=380)
            st.plotly_chart(fig_m, width="stretch")

        with ch2:
            cm_mode = st.segmented_control(
                "Level Confusion Matrix:",
                options=["Pixel-Level (13.1M px)", "Patch-Level (800p)"],
                default="Pixel-Level (13.1M px)",
                key=f"exp_cm_mode_{selected_exp_key}",
                label_visibility="collapsed",
            ) or "Pixel-Level (13.1M px)"
            if cm_mode == "Pixel-Level (13.1M px)":
                fig_cm = plotly_confusion_matrix(
                    rec["TN"], rec["FP"], rec["FN"], rec["TP"],
                    title=f"{rec['Code']} s{rec['BestSeed']}: Pixel Confusion Matrix (F1 {rec['Test F1']:.4f})",
                    unit="px", height=340, verbose_axes=True,
                )
            else:
                vp = rec["PatchCM"]
                fig_cm = plotly_confusion_matrix(
                    vp["tn"], vp["fp"], vp["fn"], vp["tp"],
                    title=f"{rec['Code']} s{vp['seed']}: Patch Matrix (F1 {vp['f1']:.4f}, Acc {vp['acc']:.2f}%)",
                    unit="patch", height=340, verbose_axes=True,
                )
            st.plotly_chart(fig_cm, width="stretch")

        # Showcase per-patch performance chart from hero_metrics_summary.json
        hero_meta = load_hero_metrics_summary()
        patch_rows = []
        for slug, lbl in SHOWCASE_HERO_PATCHES:
            mm = hero_meta.get(slug, {}).get("models", {}).get(selected_exp_key)
            if mm:
                patch_rows.append({
                    "Patch": lbl.split(":")[0],
                    "F1": mm["f1"],
                    "IoU": mm["iou"],
                    "Precision": mm["precision"],
                    "Recall": mm["recall"],
                })
        if patch_rows:
            df_pp = pd.DataFrame(patch_rows)
            fig_pp = go.Figure()
            for col_name, hex_c in [
                ("F1", "#7C3AED" if is_light else "#A78BFA"),
                ("IoU", "#EA580C" if is_light else "#FF8A65"),
                ("Precision", "#0284C7" if is_light else "#38BDF8"),
                ("Recall", "#059669" if is_light else "#34D399"),
            ]:
                fig_pp.add_trace(
                    go.Bar(
                        name=col_name,
                        x=df_pp["Patch"],
                        y=df_pp[col_name],
                        marker_color=hex_c,
                        text=[f"{v:.2f}" for v in df_pp[col_name]],
                        textposition="outside",
                        textfont=dict(family="JetBrains Mono, monospace", size=9.5, color=bar_txt_ink),
                        hovertemplate=f"<b>{col_name}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>",
                    )
                )
            fig_pp.update_layout(barmode="group", bargap=0.24, bargroupgap=0.08)
            fig_pp.update_yaxes(range=[0.0, 1.08], title_text="Skor Per-Patch")
            dark_plotly_layout(fig_pp, title=f"{rec['Code']} s{rec['BestSeed']}: Performa pada {len(patch_rows)} Patch Showcase Berbagai Kesulitan", height=350)
            st.plotly_chart(fig_pp, width="stretch")

        curves_path = project_path("assets", "comparisons", "all_models_learning_curves.png")
        if os.path.exists(curves_path):
            with st.expander("Kurva Training & Validation Learning (27 Run Google Colab)", expanded=False):
                st.image(curves_path, caption="Kurva Training & Validation Loss / F1 yang terekam pada GPU Google Colab T4.", width="stretch")

    # ---- TAB 4: VISUAL RESULTS GALLERY ----
    with tab_gal:
        hero_meta = load_hero_metrics_summary()
        st.caption(
            f"Perbandingan kualitatif Semua-9 model pra-render (TTA=d4_8x, Morph>=4px). Keterangan menyoroti skor eksak {rec['Code']} s{rec['BestSeed']} di tiap patch showcase."
        )
        zoom_slug = st.selectbox(
            "Inspeksi showcase resolusi penuh:",
            [s for s, _ in SHOWCASE_HERO_PATCHES] + ["colab_9model"],
            format_func=lambda s: dict(SHOWCASE_HERO_PATCHES).get(s, "TestData #799: Kasus Kegagalan Lereng Berawan (Semua-9, TTA=d4_8x)"),
            key=f"gal_zoom_{selected_exp_key}",
        )
        zoom_path = (
            project_path("assets", "comparisons", "hero_9model_colab_d4_8x.png")
            if zoom_slug == "colab_9model"
            else project_path("assets", "comparisons", f"hero_all9_{zoom_slug}.png")
        )
        if os.path.exists(zoom_path):
            mm = hero_meta.get(zoom_slug, {}).get("models", {}).get(selected_exp_key)
            if mm:
                st.html(
                    f"""
                    <div class="ls-telemetry-strip">
                        <span><strong>MODEL</strong>{rec['Code']} (s{rec['BestSeed']})</span>
                        <span><strong>PATCH F1</strong>{mm['f1']:.4f}</span>
                        <span><strong>IoU</strong>{mm['iou']:.4f}</span>
                        <span><strong>PREC / REC</strong>{mm['precision']:.4f} / {mm['recall']:.4f}</span>
                        <span><strong>LUAS PREDIKSI</strong>{mm['pred_area_ha']:.2f} Ha</span>
                        <span><strong>LUAS GT</strong>{mm['gt_area_ha']:.2f} Ha</span>
                    </div>
                    """
                )
            with st.container(border=True):
                st.image(zoom_path, width="stretch")
            with open(zoom_path, "rb") as fimg:
                st.download_button(
                    "Unduh Hero PNG Resolusi Tinggi",
                    data=fimg.read(),
                    file_name=os.path.basename(zoom_path),
                    mime="image/png",
                    key=f"dl_gal_{selected_exp_key}_{zoom_slug}",
                )

        # Compact 2-column thumbnail grid across all 6 real showcase cases
        st.html(
            """
            <div class="ls-section-head">
                <h2>Galeri 6 Tingkat Kesulitan Medan (All-9 + Top-3 Ensemble)</h2>
                <span>Bekas Jelas (#636) · Skala Besar (#165) · Menengah (#3 &amp; #6) · Terfragmentasi (#4) · Samar (#788)</span>
            </div>
            """
        )
        g_rows = [SHOWCASE_HERO_PATCHES[i : i + 2] for i in range(0, len(SHOWCASE_HERO_PATCHES), 2)]
        for pair in g_rows:
            gc1, gc2 = st.columns(2, gap="medium")
            for col_g, (slug, lbl) in zip((gc1, gc2), pair):
                img_p = project_path("assets", "comparisons", f"hero_all9_{slug}.png")
                mm = hero_meta.get(slug, {}).get("models", {}).get(selected_exp_key)
                cap = (
                    f"{lbl} | {rec['Code']} F1={mm['f1']:.4f}, IoU={mm['iou']:.4f}, Pred {mm['pred_area_ha']:.2f} Ha"
                    if mm
                    else lbl
                )
                with col_g:
                    if os.path.exists(img_p):
                        with st.container(border=True):
                            st.image(img_p, caption=cap, width="stretch")


def render_architecture_lab(selected_exp_key: str) -> None:
    """Dedicated Architecture Lab page: full interactive node-graph + side-by-side model spec diff."""
    st.html(
        """
        <div class="ls-page-header">
            <div>
                <h1 class="ls-page-title">Neural Architecture Lab</h1>
                <p class="ls-page-desc">
                    Studio interaktif Curved Bezier Layer Tree untuk seluruh 9 eksperimen Landsense4u.
                    Tinjau dimensi tensor eksak, adaptasi channel stem (3->14/17ch SMP &amp; 13->14/17ch SSL4EO skip-B8A), serta trade-off arsitektur.
                </p>
            </div>
            <div class="ls-status-chip">
                <span class="ls-dot-ok"></span>
                <span>4 Families · 9 Verified Graphs</span>
            </div>
        </div>
        """
    )

    all_lab_keys = [r["Experiment"] for r in VERIFIED_BENCHMARK_RECORDS]
    lab_sel_key = f"arch_lab_sel_{selected_exp_key}"

    def _on_arch_lab_select(wk: str) -> None:
        val = st.session_state.get(wk)
        if val in RECORD_BY_EXP:
            sync_selected_model(val)

    c_sel, c_act = st.columns([3.0, 1.0], vertical_alignment="bottom")
    with c_sel:
        lab_key = st.selectbox(
            "Pilih Model untuk Eksplorasi Interactive Layer Tree:",
            all_lab_keys,
            index=all_lab_keys.index(selected_exp_key),
            format_func=lambda k: f"{RECORD_BY_EXP[k]['Label']}  ({RECORD_BY_EXP[k]['Params (M)']:.2f}M · Mean F1 {RECORD_BY_EXP[k]['MeanF1']:.4f})",
            key=lab_sel_key,
            on_change=_on_arch_lab_select,
            args=(lab_sel_key,),
        )
    with c_act:
        st.button(
            f"Open {RECORD_BY_EXP[lab_key]['Code']} in Models",
            key="arch_lab_to_explorer",
            width="stretch",
            on_click=navigate_to,
            args=("Model Explorer", lab_key),
        )

    render_architecture_tree(lab_key, key_suffix="lab", show_table=True)

    # Side-by-side Architecture Diff
    st.html(
        """
        <div class="ls-section-head">
            <h2>Side-by-Side Architecture Diff</h2>
            <span>Bandingkan encoder stages, bottleneck, stem adaptation &amp; 3-seed efficiency</span>
        </div>
        """
    )
    all_keys = [r["Experiment"] for r in VERIFIED_BENCHMARK_RECORDS]
    def_b = all_keys.index("e2_resunet") if lab_key != "e2_resunet" else all_keys.index("e1_unet")
    dc1, dc2 = st.columns(2, gap="medium")
    k_a = dc1.selectbox("Arsitektur A:", all_keys, index=all_keys.index(lab_key), format_func=lambda k: RECORD_BY_EXP[k]["Label"], key=f"diff_a_{lab_key}")
    k_b = dc2.selectbox("Arsitektur B:", all_keys, index=def_b, format_func=lambda k: RECORD_BY_EXP[k]["Label"], key=f"diff_b_{lab_key}")
    if k_a == k_b:
        st.info("Arsitektur A dan B identik. Pilih model berbeda di kolom kanan untuk melihat perbandingan delta.")
    ra, rb = RECORD_BY_EXP[k_a], RECORD_BY_EXP[k_b]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Mean F1 ({ra['Code']} vs {rb['Code']})", f"{ra['MeanF1']:.4f}", f"{ra['MeanF1']-rb['MeanF1']:+.4f}")
    m2.metric("Selisih Parameter", f"{ra['Params (M)']:.2f}M", f"{ra['ExactParams']-rb['ExactParams']:+,} params", delta_color="off")
    m3.metric("GPU Latency", f"{ra['MeanLat']:.2f} ms", f"{ra['MeanLat']-rb['MeanLat']:+.2f} ms", delta_color="inverse")
    m4.metric("Patch Det F1", f"{ra['MeanPatchF1']:.4f}", f"{ra['MeanPatchF1']-rb['MeanPatchF1']:+.4f}")

    diff_df = pd.DataFrame([
        {"Dimensi": "Paradigma", ra["Code"]: ra["Type"], rb["Code"]: rb["Type"]},
        {"Dimensi": "Band Mode", ra["Code"]: ra["Band Mode"], rb["Code"]: rb["Band Mode"]},
        {"Dimensi": "Architecture", ra["Code"]: ra["Arch"], rb["Code"]: rb["Arch"]},
        {"Dimensi": "Encoder", ra["Code"]: ra["Encoder"], rb["Code"]: rb["Encoder"]},
        {"Dimensi": "Bottleneck", ra["Code"]: ra["Bottleneck"], rb["Code"]: rb["Bottleneck"]},
        {"Dimensi": "Decoder", ra["Code"]: ra["Decoder"], rb["Code"]: rb["Decoder"]},
        {"Dimensi": "Pretraining", ra["Code"]: ra["Pretrain"], rb["Code"]: rb["Pretrain"]},
        {"Dimensi": "Loss Function", ra["Code"]: ra["Loss"], rb["Code"]: rb["Loss"]},
        {"Dimensi": "Schedule", ra["Code"]: ra["Schedule"], rb["Code"]: rb["Schedule"]},
        {"Dimensi": "Exact Params", ra["Code"]: f"{ra['ExactParams']:,} ({ra['SizeMB']:.2f} MiB)", rb["Code"]: f"{rb['ExactParams']:,} ({rb['SizeMB']:.2f} MiB)"},
        {"Dimensi": "3-Seed Mean F1", ra["Code"]: f"{ra['MeanF1']:.4f} +/- {ra['StdF1']:.4f}", rb["Code"]: f"{rb['MeanF1']:.4f} +/- {rb['StdF1']:.4f}"},
    ])
    themed_dataframe(diff_df, width="stretch", hide_index=True)

    # Full 9-Model Specification Matrix
    with st.expander("Seluruh 9 Eksperimen: Matriks Lengkap Arsitektur & Konfigurasi", expanded=False):
        rows = [
            {
                "Code": RECORD_BY_EXP[ek]["Code"],
                "Type": RECORD_BY_EXP[ek]["Type"],
                "Bands": RECORD_BY_EXP[ek]["Band Mode"],
                "Architecture": RECORD_BY_EXP[ek]["Arch"],
                "Encoder": RECORD_BY_EXP[ek]["Encoder"],
                "Bottleneck": RECORD_BY_EXP[ek]["Bottleneck"],
                "Decoder": RECORD_BY_EXP[ek]["Decoder"],
                "Loss": RECORD_BY_EXP[ek]["Loss"],
                "Params": f"{RECORD_BY_EXP[ek]['ExactParams']:,}",
            }
            for ek in ALL9_CANONICAL_ORDER
        ]
        themed_dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
