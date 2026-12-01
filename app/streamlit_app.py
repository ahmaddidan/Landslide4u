"""
Landslide4Sense Interactive Web Dashboard (Streamlit — Ready for Hugging Face Spaces).

Directly imports `src/` (zero training-serving skew) and supports:
- All 4 model architectures: U-Net, ResU-Net, SMP U-Net++ (MiT-B2), TorchGeo SSL4EO-S12 ResNet50-UNet
- Multi-band modes (`all14`, `spectral17` with NDVI/NDWI/BSI, `optical12`, `core11`)
- Test-Time Augmentation (TTA: None / 4x / 8x) & interactive Confidence Threshold
- Multi-panel diagnostics: RGB, False Color NIR-R-G, NDVI, BSI, DEM, Slope
- Probability Heatmap, RGB Detection Overlay, & Spatial Error Analysis Map (TP=Green, FP=Red, FN=Yellow)
- Automatic Landslide Area Estimation (m^2 & Hectares)
- Side-by-Side 2-Model Comparison Tab
- Benchmark Leaderboard & Saved Analysis Gallery Tab
- Optional auto-download of checkpoints from Hugging Face Model Hub via `HF_MODEL_REPO` env var
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import glob
import json
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st
import torch

from src.dataset import (
    BAND_MODE_CHANNELS,
    BAND_NAMES_14,
    SPECTRAL_INDEX_NAMES,
    compute_spectral_indices,
    resolve_split_path,
)
from src.models import get_model
from src.inference import load_model_from_checkpoint, predict_single_patch
from src.metrics import calculate_patch_metrics, compute_landslide_area
from src.analysis import (
    get_rgb_composite,
    get_false_color_composite,
    build_rgb_overlay,
    build_spatial_error_map,
)

st.set_page_config(
    page_title="Landslide4Sense AI — Satellite Landslide Segmentation",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean UI refinements
st.markdown(
    """
    <style>
        .hero-title {
            font-size: 2.0rem;
            font-weight: 800;
            color: #0F172A;
            margin-bottom: 0.15rem;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            color: #475569;
            margin-bottom: 1.0rem;
        }
        .badge-pill {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 600;
            margin-right: 6px;
            background-color: #CCFBF1;
            color: #115E59;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_DISPLAY_MAP = {
    "U-Net (Baseline Scratch)": "unet",
    "ResU-Net (Residual Scratch)": "resunet",
    "SMP Transfer Learning (SegFormer MiT-B2)": "smp_segformer_mitb2",
    "SMP Transfer Learning (U-Net++ ResNet34)": "smp_unetpp_resnet34",
    "TorchGeo Transfer Learning (SSL4EO-S12 ResNet50-UNet)": "torchgeo_ssl4eo_unet",
}


def discover_checkpoints() -> list:
    patterns = [
        "outputs/**/best_model.pt",
        "outputs/checkpoints/*.pt",
        "weights/*.pt",
    ]
    found = []
    for pat in patterns:
        found.extend(glob.glob(pat, recursive=True))
    # Deduplicate preserving order
    seen = set()
    unique = []
    for p in sorted(found):
        norm = os.path.normpath(p)
        if norm not in seen:
            seen.add(norm)
            unique.append(norm)
    return unique


def sync_hf_hub_checkpoints():
    """
    Optional: On Hugging Face Spaces, set env var `HF_MODEL_REPO=username/repo`
    to automatically pull `.pt` checkpoints into `weights/` at startup.
    """
    repo_id = os.environ.get("HF_MODEL_REPO", "").strip()
    if not repo_id:
        return
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        os.makedirs("weights", exist_ok=True)
        for fname in api.list_repo_files(repo_id=repo_id, repo_type="model"):
            if fname.endswith(".pt"):
                local_target = os.path.join("weights", os.path.basename(fname))
                if not os.path.exists(local_target):
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=fname,
                        repo_type="model",
                        local_dir="weights",
                    )
    except Exception as e:
        st.sidebar.warning(f"HF Hub sync skipped: {e}")


@st.cache_resource(show_spinner="Memuat model ke memori...")
def load_model_cached(checkpoint_path: str, fallback_arch: str, fallback_band_mode: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint_path and os.path.exists(checkpoint_path):
        model, meta = load_model_from_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device,
            fallback_model_cfg={"name": fallback_arch},
            fallback_band_mode=fallback_band_mode,
        )
        # Fallback to global stats file if checkpoint didn't embed channel_stats
        if meta.get("stats") is None:
            stats_candidates = [
                f"outputs/channel_stats_{meta['band_mode']}.json",
                "outputs/channel_stats.json",
            ]
            for sp in stats_candidates:
                if os.path.exists(sp):
                    with open(sp, "r", encoding="utf-8") as f:
                        meta["stats"] = json.load(f)
                    break
        meta["has_weights"] = True
        return model, device, meta

    # Uninitialized demo fallback
    in_ch = BAND_MODE_CHANNELS[fallback_band_mode]
    model = get_model(
        name=fallback_arch,
        in_channels=in_ch,
        out_channels=1,
        band_mode=fallback_band_mode,
        pretrained=False,
        encoder_weights=None,
    ).to(device)
    model.eval()
    stats = None
    for sp in [f"outputs/channel_stats_{fallback_band_mode}.json", "outputs/channel_stats.json"]:
        if os.path.exists(sp):
            with open(sp, "r", encoding="utf-8") as f:
                stats = json.load(f)
            break
    return model, device, {
        "model_name": fallback_arch,
        "band_mode": fallback_band_mode,
        "in_channels": in_ch,
        "optimal_threshold": 0.5,
        "stats": stats,
        "has_weights": False,
        "best_f1": None,
        "epoch": None,
    }


def read_h5_image_and_mask(img_source, mask_source=None):
    with h5py.File(img_source, "r") as hf:
        key = "img" if "img" in hf else list(hf.keys())[0]
        raw_img = np.array(hf[key], dtype=np.float32)
        inline_mask = np.array(hf["mask"], dtype=np.float32) if "mask" in hf else None

    gt_mask = None
    if mask_source is not None:
        with h5py.File(mask_source, "r") as hf:
            mkey = "mask" if "mask" in hf else list(hf.keys())[0]
            gt_mask = (np.nan_to_num(np.array(hf[mkey], dtype=np.float32), nan=0.0) > 0.5).astype(np.float32)
    elif inline_mask is not None:
        gt_mask = (np.nan_to_num(inline_mask, nan=0.0) > 0.5).astype(np.float32)

    return np.nan_to_num(raw_img, nan=0.0, posinf=0.0, neginf=0.0), gt_mask


def render_image_figure(img_arr, title: str, cmap=None, vmin=None, vmax=None, colorbar: bool = False):
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    im = ax.imshow(img_arr, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.axis("off")
    if colorbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# Sync optional HF Hub models
sync_hf_hub_checkpoints()

# ----------------- SIDEBAR -----------------
st.sidebar.markdown("## ⚙️ Kontrol Model & Data")

available_checkpoints = discover_checkpoints()
chkpt_labels = ["(Demo: Tanpa Checkpoint — Bobot Awal)"] + available_checkpoints

selected_chkpt_label = st.sidebar.selectbox("Pilih Checkpoint Terlatih (.pt):", chkpt_labels, index=1 if available_checkpoints else 0)
checkpoint_path = None if selected_chkpt_label.startswith("(Demo") else selected_chkpt_label

uploaded_chkpt = st.sidebar.file_uploader("Atau unggah checkpoint (.pt):", type=["pt"])
if uploaded_chkpt is not None:
    os.makedirs("weights", exist_ok=True)
    saved_up = os.path.join("weights", uploaded_chkpt.name)
    with open(saved_up, "wb") as f:
        f.write(uploaded_chkpt.getbuffer())
    checkpoint_path = saved_up
    st.sidebar.success(f"Checkpoint dimuat: {uploaded_chkpt.name}")

fallback_arch_label = st.sidebar.selectbox(
    "Arsitektur (jika mode Demo / fallback):",
    list(MODEL_DISPLAY_MAP.keys()),
    index=1,
)
fallback_arch = MODEL_DISPLAY_MAP[fallback_arch_label]

fallback_band_mode = st.sidebar.selectbox(
    "Konfigurasi Kanal (mode Demo / fallback):",
    list(BAND_MODE_CHANNELS.keys()),
    index=0,
    help="all14=14ch asli, spectral17=14ch+NDVI/NDWI/BSI, optical12=tanpa DEM/Slope, core11=tanpa B1/B9/B10",
)

tta_mode = st.sidebar.selectbox(
    "Test-Time Augmentation (TTA):",
    ["d4_4x", "d4_8x", "none"],
    index=0,
    help="d4_4x / d4_8x merata-ratakan prediksi dari flip & rotasi 90 derajat agar hasil lebih stabil.",
)

model, device, model_meta = load_model_cached(checkpoint_path, fallback_arch, fallback_band_mode)
default_thr = float(model_meta.get("optimal_threshold", 0.5) or 0.5)
threshold = st.sidebar.slider("Confidence Threshold:", 0.10, 0.90, value=min(0.90, max(0.10, default_thr)), step=0.05)

st.sidebar.markdown("---")
st.sidebar.markdown("## 📂 Input Citra Satelit (.h5)")
input_mode = st.sidebar.radio("Sumber Patch:", ["Pilih dari Folder data/", "Unggah File .h5"])

raw_img = None
gt_mask = None
sample_name = "N/A"

if input_mode == "Pilih dari Folder data/":
    split_opt = st.sidebar.selectbox("Split Dataset:", ["ValidData", "TrainData", "TestData"])
    split_dir = resolve_split_path("data", split_opt)
    img_dir = os.path.join(split_dir, "img")
    mask_dir = os.path.join(split_dir, "mask")
    if os.path.exists(img_dir):
        img_files = sorted(glob.glob(os.path.join(img_dir, "*.h5")))
        if img_files:
            chosen = st.sidebar.selectbox("Pilih Patch:", [os.path.basename(p) for p in img_files])
            img_p = os.path.join(img_dir, chosen)
            mask_p = os.path.join(mask_dir, chosen.replace("image_", "mask_"))
            raw_img, gt_mask = read_h5_image_and_mask(img_p, mask_p if os.path.exists(mask_p) else None)
            sample_name = f"{split_opt} / {chosen}"
        else:
            st.sidebar.warning(f"Tidak ada file .h5 di {img_dir}.")
    else:
        st.sidebar.info(f"Folder {img_dir} belum tersedia. Gunakan opsi 'Unggah File .h5' di atas.")
else:
    up_img = st.sidebar.file_uploader("Unggah Citra (image_*.h5):", type=["h5"])
    up_mask = st.sidebar.file_uploader("Unggah Ground Truth Mask opsional (mask_*.h5):", type=["h5"])
    if up_img is not None:
        raw_img, gt_mask = read_h5_image_and_mask(up_img, up_mask)
        sample_name = up_img.name

# ----------------- HEADER -----------------
st.markdown('<div class="hero-title">🛰️ Landslide4Sense — Semantic Landslide Detection</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Multi-Channel Sentinel-2 + ALOS PALSAR Segmentation | '
    'U-Net, ResU-Net, SMP Transfer Learning, & TorchGeo SSL4EO-S12</div>',
    unsafe_allow_html=True,
)

badge_status = (
    f"Checkpoint Aktif (Val F1={model_meta['best_f1']:.4f})"
    if model_meta.get("has_weights") and model_meta.get("best_f1") is not None
    else ("Checkpoint Aktif" if model_meta.get("has_weights") else "Mode Demo (Belum Terlatih)")
)
st.markdown(
    f'<span class="badge-pill">Model: {model_meta["model_name"]}</span>'
    f'<span class="badge-pill">Band Mode: {model_meta["band_mode"]} ({model_meta["in_channels"]} ch)</span>'
    f'<span class="badge-pill">TTA: {tta_mode}</span>'
    f'<span class="badge-pill">{badge_status}</span>',
    unsafe_allow_html=True,
)

# ----------------- MAIN TABS -----------------
tab_infer, tab_compare, tab_bench, tab_docs = st.tabs([
    "🔍 Inferensi & Peta Error Spasial",
    "⚖️ Perbandingan 2 Model",
    "🏆 Benchmark & Galeri Analisis",
    "📖 Metodologi & Band Satelit",
])

with tab_infer:
    if raw_img is None:
        st.info("Pilih patch dari sidebar atau unggah file `.h5` (128×128×14) untuk memulai deteksi longsor.")
    else:
        res = predict_single_patch(
            model=model,
            raw_img_14ch=raw_img,
            device=device,
            band_mode=model_meta["band_mode"],
            stats_dict=model_meta.get("stats"),
            threshold=threshold,
            tta_mode=tta_mode,
        )
        prob_map = res["prob_map"]
        pred_mask = res["pred_mask"]
        area_info = res["area_info"]

        rgb_vis = get_rgb_composite(raw_img)
        fc_vis = get_false_color_composite(raw_img)
        spec_idx = compute_spectral_indices(raw_img)
        ndvi_map = spec_idx[:, :, 0]
        bsi_map = spec_idx[:, :, 2]
        slope_map = raw_img[:, :, 12] if raw_img.shape[-1] >= 14 else np.zeros((128, 128))
        dem_map = raw_img[:, :, 13] if raw_img.shape[-1] >= 14 else np.zeros((128, 128))

        # Section 1: KPI Metrics & Area Calculator
        st.markdown(f"#### Ringkasan Deteksi — `{sample_name}`")
        if gt_mask is not None:
            pm = calculate_patch_metrics(pred_mask, gt_mask)
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("F1-Score", f"{pm['f1']:.4f}")
            c2.metric("IoU (Jaccard)", f"{pm['iou']:.4f}")
            c3.metric("Precision", f"{pm['precision']:.4f}")
            c4.metric("Recall", f"{pm['recall']:.4f}")
            c5.metric("Luas Prediksi", f"{area_info['area_hectares']:.2f} Ha", f"{area_info['area_m2']:,.0f} m²")
            c6.metric("Luas Aktual (GT)", f"{pm['gt_area_ha']:.2f} Ha", f"{pm['gt_pixel_pct']:.2f}% piksel")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Piksel Longsor", f"{area_info['landslide_pixels']:,}")
            c2.metric("Persentase Area", f"{area_info['area_pct']:.2f}%")
            c3.metric("Estimasi Luas (m²)", f"{area_info['area_m2']:,.0f} m²")
            c4.metric("Estimasi Luas (Ha)", f"{area_info['area_hectares']:.2f} Ha")

        # Section 2: Segmentation Output, Probability Heatmap & Spatial Error Analysis Map
        st.markdown("#### 1. Hasil Segmentasi, Probability Heatmap, & Peta Analisis Error Spasial (TP / FP / FN)")
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            render_image_figure(prob_map, "Probability Heatmap [0–1]", cmap="inferno", vmin=0, vmax=1, colorbar=True)
        with col_b:
            render_image_figure(build_rgb_overlay(rgb_vis, pred_mask), f"RGB + Deteksi Overlay (Th={threshold:.2f})")
        with col_c:
            if gt_mask is not None:
                render_image_figure(gt_mask, "Ground Truth Mask", cmap="gray", vmin=0, vmax=1)
            else:
                render_image_figure(pred_mask, f"Predicted Binary Mask (Th={threshold:.2f})", cmap="Blues", vmin=0, vmax=1)
        with col_d:
            if gt_mask is not None:
                err_map = build_spatial_error_map(rgb_vis, gt_mask, pred_mask)
                pm = calculate_patch_metrics(pred_mask, gt_mask)
                fig_e, ax_e = plt.subplots(figsize=(4.2, 4.2))
                ax_e.imshow(err_map)
                ax_e.set_title("Spatial Error Map (TP / FP / FN)", fontsize=10.5, fontweight="bold")
                handles = [
                    mpatches.Patch(color=(0.10, 0.92, 0.25), label=f"TP ({pm['tp']:,})"),
                    mpatches.Patch(color=(0.96, 0.15, 0.15), label=f"FP ({pm['fp']:,})"),
                    mpatches.Patch(color=(1.00, 0.86, 0.05), label=f"FN ({pm['fn']:,})"),
                ]
                ax_e.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.88)
                ax_e.axis("off")
                plt.tight_layout()
                st.pyplot(fig_e)
                plt.close(fig_e)
            else:
                st.info("Unggah file `mask_*.h5` untuk menampilkan Peta Error Spasial (TP/FP/FN).")

        # Section 3: Multi-Band Spectral & Topographic Diagnostics
        st.markdown("#### 2. Diagnostik Multi-Kanal Satelit (Optik, Indeks Spektral, & Topografi)")
        s1, s2, s3 = st.columns(3)
        with s1:
            render_image_figure(rgb_vis, "Sentinel-2 True Color RGB (B4-B3-B2)")
        with s2:
            render_image_figure(fc_vis, "False Color NIR-R-G (B8-B4-B3)")
        with s3:
            render_image_figure(ndvi_map, "NDVI (Vegetation Loss)", cmap="RdYlGn", vmin=-0.5, vmax=0.8, colorbar=True)

        s4, s5, s6 = st.columns(3)
        with s4:
            render_image_figure(bsi_map, "BSI (Bare Soil / Scar Index)", cmap="YlOrBr", vmin=-0.5, vmax=0.6, colorbar=True)
        with s5:
            render_image_figure(dem_map, "ALOS PALSAR DEM (Elevation)", cmap="terrain", colorbar=True)
        with s6:
            render_image_figure(slope_map, "ALOS PALSAR Slope", cmap="magma", colorbar=True)

with tab_compare:
    st.markdown("### ⚖️ Perbandingan 2 Model pada Patch yang Sama")
    if raw_img is None:
        st.info("Pilih atau unggah patch `.h5` di sidebar terlebih dahulu.")
    elif len(available_checkpoints) < 2:
        st.info(
            "Simpan minimal 2 file checkpoint `.pt` di folder `outputs/` atau `weights/` "
            "(misal ResU-Net vs SMP U-Net++ MiT-B2 atau TorchGeo SSL4EO) untuk membandingkan langsung."
        )
    else:
        cc1, cc2 = st.columns(2)
        m1_path = cc1.selectbox("Model A:", available_checkpoints, index=0, key="cmp_a")
        m2_path = cc2.selectbox("Model B:", available_checkpoints, index=min(1, len(available_checkpoints) - 1), key="cmp_b")

        rgb_vis = get_rgb_composite(raw_img)
        for col_panel, mp, label in [(cc1, m1_path, "Model A"), (cc2, m2_path, "Model B")]:
            with col_panel:
                m_obj, m_dev, m_meta = load_model_cached(mp, "resunet", "all14")
                thr_use = float(m_meta.get("optimal_threshold", threshold))
                r = predict_single_patch(
                    m_obj, raw_img, m_dev,
                    band_mode=m_meta["band_mode"],
                    stats_dict=m_meta.get("stats"),
                    threshold=thr_use,
                    tta_mode=tta_mode,
                )
                st.markdown(f"**{label}**: `{m_meta['model_name']}` ({m_meta['band_mode']}, Th={thr_use:.2f})")
                if gt_mask is not None:
                    pm = calculate_patch_metrics(r["pred_mask"], gt_mask)
                    st.write(f"F1: **{pm['f1']:.4f}** | IoU: **{pm['iou']:.4f}** | Prec: **{pm['precision']:.4f}** | Rec: **{pm['recall']:.4f}**")
                    render_image_figure(build_spatial_error_map(rgb_vis, gt_mask, r["pred_mask"]), f"{label} — Spatial Error (TP/FP/FN)")
                else:
                    render_image_figure(build_rgb_overlay(rgb_vis, r["pred_mask"]), f"{label} — Overlay ({r['area_info']['area_hectares']:.2f} Ha)")
                render_image_figure(r["prob_map"], f"{label} — Probability Heatmap", cmap="inferno", vmin=0, vmax=1, colorbar=True)

with tab_bench:
    st.markdown("### 🏆 Tabel Perbandingan Benchmark & Galeri Hasil")
    summary_csv = "outputs/benchmark_summary.csv"
    if os.path.exists(summary_csv):
        st.dataframe(pd.read_csv(summary_csv), use_container_width=True)
    else:
        st.info("Belum ada `outputs/benchmark_summary.csv`. Jalankan `src/run_experiments.py` atau `notebooks/Train_Colab.ipynb` untuk menghasilkan tabel benchmark lengkap.")

    cmp_png = "outputs/benchmark_comparison.png"
    if os.path.exists(cmp_png):
        st.image(cmp_png, caption="Benchmark Perbandingan Multi-Model", use_container_width=True)

    hist_csvs = sorted(glob.glob("outputs/**/history.csv", recursive=True))
    if hist_csvs:
        st.markdown("#### 📈 Kurva Progresi Training per Eksperimen")
        sel_hist = st.selectbox("Pilih file history.csv:", hist_csvs)
        df_h = pd.read_csv(sel_hist)
        st.line_chart(df_h.set_index("epoch")[["train_loss", "val_loss", "val_f1", "val_iou"]])

with tab_docs:
    st.markdown("### 📖 Spesifikasi Dataset, Band Spektral, & Arsitektur")
    st.markdown(
        """
        - **Paper Acuan (Scopus Q1)**: Ghorbanzadeh et al. (2022), *Landslide4Sense: Reference Benchmark Data and Deep Learning Models for Landslide Detection*, IEEE TGRS Vol. 60.
        - **4 Keluarga Arsitektur yang Dibandingkan**:
          1. **U-Net (Scratch)**: 4-level `[32, 64, 128, 256]` + bottleneck `512`.
          2. **ResU-Net (Scratch)**: Blok konvolusi diganti *Residual Blocks* (`Conv3×3-BN-ReLU-Conv3×3-BN + 1×1 shortcut`).
          3. **SMP Transfer Learning (`SegFormer` + `MiT-B2`, plus `UnetPlusPlus + ResNet34`)**: Encoder Mix Transformer (*SegFormer*) pretrained dari `segmentation_models_pytorch`.
          4. **TorchGeo Transfer Learning (`ResNet50 SSL4EO-S12` + U-Net)**: Encoder ResNet-50 yang dilatih secara *self-supervised* (MoCo v2) langsung pada jutaan citra **Sentinel-2 multispektral**, dengan pemetaan bobot kanal konvolusi pertama sesuai panjang gelombang Sentinel-2.
        - **Konfigurasi Band & Indeks Spektral**:
          - `all14`: 12 band Sentinel-2 (`B1–B12`) + ALOS PALSAR `Slope` & `DEM`.
          - `spectral17`: `all14` + **NDVI** (hilangnya vegetasi), **NDWI** (pemisahan air), **BSI** (*Bare Soil Index* untuk tanah/batuan terbuka bekas longsor).
          - `core11`: Membuang band atmosfer 60m (`B1, B9, B10`), menyisakan 11 band resolusi 10–20m + topografi.
          - `optical12`: Ablasi tanpa kanal topografi `Slope` & `DEM`.
        - **Evaluasi**: Menggunakan **Test-Time Augmentation (TTA)** + **Threshold Tuning** pada `ValidData` (dikunci ke `TestData`) dan **Global TP/FP/FN** untuk menghindari bias patch kosong pada kelas longsor (~1,71%).
        """
    )
    band_df = pd.DataFrame({
        "Indeks": list(range(14)) + [14, 15, 16],
        "Nama Kanal": BAND_NAMES_14 + SPECTRAL_INDEX_NAMES,
        "Kategori": ["Sentinel-2 Optik"] * 12 + ["ALOS PALSAR Topografi"] * 2 + ["Indeks Spektral Turunan (spectral17)"] * 3,
    })
    st.dataframe(band_df, use_container_width=True, hide_index=True)
