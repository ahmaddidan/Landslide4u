"""
Landslide4Sense Semantic Segmentation Workbench (Streamlit + Streamlit Community Cloud).

Follows Earth-observation cartographic instrument UI principles:
- 2 core neutrals (#F7F6F2 canvas, #EFECE4 panel) + 1 deliberate terracotta accent (#B84A27)
- Crisp 4px technical borders, tabular monospace readouts, zero decorative gradients or emojis
- Directly imports `src/` (zero training-serving skew) and includes built-in `samples/` patches
  so deployed Streamlit Cloud instances work immediately out-of-the-box.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gc
import glob
import json
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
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
from src.metrics import calculate_patch_metrics
from src.analysis import (
    get_rgb_composite,
    get_false_color_composite,
    build_rgb_overlay,
    build_spatial_error_map,
)

st.set_page_config(
    page_title="Landslide4Sense — Segmentation Workbench",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Cartographic / Earth-Observation Instrument Stylesheet (anti-slop: flat matte surfaces, 4px radius, tabular numbers)
st.markdown(
    """
    <style>
        .stApp {
            background-color: #F7F6F2;
            color: #1A1E24;
        }
        section[data-testid="stSidebar"] {
            background-color: #EFECE4;
            border-right: 1px solid #D8D3C8;
        }
        .eo-masthead {
            background-color: #FFFFFF;
            border: 1px solid #D8D3C8;
            border-top: 3px solid #B84A27;
            border-radius: 4px;
            padding: 16px 20px;
            margin-bottom: 12px;
        }
        .eo-kicker {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 11px;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #B84A27;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .eo-title {
            font-size: 26px;
            font-weight: 700;
            color: #1A1E24;
            margin: 0 0 4px 0;
            letter-spacing: -0.015em;
        }
        .eo-subtitle {
            font-size: 13.5px;
            color: #5B6068;
            margin: 0;
        }
        .eo-status-strip {
            background-color: #FFFFFF;
            border: 1px solid #D8D3C8;
            border-radius: 4px;
            padding: 9px 14px;
            margin-bottom: 14px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 12px;
            color: #1A1E24;
            font-variant-numeric: tabular-nums;
            display: flex;
            flex-wrap: wrap;
            gap: 20px;
        }
        .eo-status-strip strong {
            color: #5B6068;
            font-weight: 600;
            margin-right: 5px;
        }
        .eo-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 10px;
            margin: 8px 0 16px 0;
        }
        .eo-kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #D8D3C8;
            border-radius: 4px;
            padding: 10px 14px;
        }
        .eo-kpi-primary {
            border-left: 3px solid #B84A27;
        }
        .eo-kpi-label {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #5B6068;
            margin-bottom: 4px;
        }
        .eo-kpi-value {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 21px;
            font-weight: 700;
            color: #1A1E24;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }
        .eo-kpi-sub {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 11px;
            color: #5B6068;
            margin-top: 3px;
            font-variant-numeric: tabular-nums;
        }
        .eo-legend-bar {
            background-color: #EFECE4;
            border: 1px solid #D8D3C8;
            border-radius: 4px;
            padding: 8px 12px;
            font-size: 12.5px;
            color: #1A1E24;
            margin-top: 6px;
        }
        .eo-swatch {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 2px;
            margin-right: 5px;
            vertical-align: middle;
        }
        .eo-section-head {
            font-size: 15px;
            font-weight: 700;
            color: #1A1E24;
            border-bottom: 1px solid #D8D3C8;
            padding-bottom: 5px;
            margin: 14px 0 10px 0;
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
    seen = set()
    unique = []
    for pat in patterns:
        for p in sorted(glob.glob(pat, recursive=True)):
            norm = os.path.normpath(p)
            if norm not in seen:
                seen.add(norm)
                unique.append(norm)
    return unique


def sync_hf_hub_checkpoints():
    """
    Optional: Set `HF_MODEL_REPO=username/repo` in Streamlit Cloud Secrets/Env
    to auto-download `.pt` checkpoints from Hugging Face Hub into `weights/`.
    """
    repo_id = ""
    try:
        repo_id = str(st.secrets.get("HF_MODEL_REPO", "")).strip()
    except Exception:
        repo_id = ""
    if not repo_id:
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
    except Exception as exc:
        st.sidebar.warning(f"HF Hub sync skipped: {exc}")


@st.cache_resource(max_entries=2, show_spinner="Loading segmentation model...")
def load_model_cached(checkpoint_path: str, fallback_arch: str, fallback_band_mode: str):
    gc.collect()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint_path and os.path.exists(checkpoint_path):
        model, meta = load_model_from_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device,
            fallback_model_cfg={"name": fallback_arch},
            fallback_band_mode=fallback_band_mode,
        )
        if meta.get("stats") is None:
            for sp in [
                f"outputs/channel_stats_{meta['band_mode']}.json",
                "outputs/channel_stats.json",
            ]:
                if os.path.exists(sp):
                    with open(sp, "r", encoding="utf-8") as f:
                        meta["stats"] = json.load(f)
                    break
        meta["has_weights"] = True
        return model, device, meta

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
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.axis("off")
    if colorbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_kpi_grid(items: list):
    cards = []
    for idx, item in enumerate(items):
        cls = "eo-kpi-card eo-kpi-primary" if idx == 0 else "eo-kpi-card"
        sub_html = f'<div class="eo-kpi-sub">{item["sub"]}</div>' if item.get("sub") else ""
        cards.append(
            f'<div class="{cls}">'
            f'<div class="eo-kpi-label">{item["label"]}</div>'
            f'<div class="eo-kpi-value">{item["value"]}</div>'
            f'{sub_html}'
            f'</div>'
        )
    st.markdown(f'<div class="eo-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


sync_hf_hub_checkpoints()

# ----------------- SIDEBAR CONTROLS -----------------
st.sidebar.markdown("### Model & Inference")

available_checkpoints = discover_checkpoints()
chkpt_labels = ["(Demo: Uninitialized Weights)"] + available_checkpoints
selected_chkpt_label = st.sidebar.selectbox(
    "Trained Checkpoint (.pt):",
    chkpt_labels,
    index=1 if available_checkpoints else 0,
)
checkpoint_path = None if selected_chkpt_label.startswith("(Demo") else selected_chkpt_label

uploaded_chkpt = st.sidebar.file_uploader("Upload Checkpoint (.pt):", type=["pt"])
if uploaded_chkpt is not None:
    os.makedirs("weights", exist_ok=True)
    saved_up = os.path.join("weights", uploaded_chkpt.name)
    with open(saved_up, "wb") as f:
        f.write(uploaded_chkpt.getbuffer())
    checkpoint_path = saved_up
    st.sidebar.success(f"Loaded: {uploaded_chkpt.name}")

fallback_arch_label = st.sidebar.selectbox(
    "Fallback Architecture (Demo Mode):",
    list(MODEL_DISPLAY_MAP.keys()),
    index=1,
)
fallback_arch = MODEL_DISPLAY_MAP[fallback_arch_label]

fallback_band_mode = st.sidebar.selectbox(
    "Channel Configuration (Demo Mode):",
    list(BAND_MODE_CHANNELS.keys()),
    index=0,
    help="all14=14ch raw, spectral17=14ch+NDVI/NDWI/BSI, optical12=no DEM/Slope, core11=no 60m B1/B9/B10",
)

tta_mode = st.sidebar.selectbox(
    "Test-Time Augmentation (TTA):",
    ["d4_4x", "d4_8x", "none"],
    index=0,
    help="Averages predictions across spatial flips and 90-degree rotations.",
)

model, device, model_meta = load_model_cached(checkpoint_path, fallback_arch, fallback_band_mode)
default_thr = float(model_meta.get("optimal_threshold", 0.5) or 0.5)
threshold = st.sidebar.slider(
    "Confidence Threshold:",
    min_value=0.10,
    max_value=0.90,
    value=min(0.90, max(0.10, default_thr)),
    step=0.05,
)

min_component_pixels = st.sidebar.slider(
    "Noise Filter (Min Pixels):",
    min_value=0,
    max_value=25,
    value=0,
    step=1,
    help="Removes isolated predicted pixel clusters smaller than N pixels (0 = off; 4 px = 400 m² at 10m resolution).",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Satellite Patch Input (.h5)")

source_options = ["Built-in Real Samples (samples/)", "Local Dataset Folder (data/)", "Upload .h5 File"]
input_mode = st.sidebar.radio("Patch Source:", source_options, index=0)

raw_img = None
gt_mask = None
sample_name = "N/A"

if input_mode == "Built-in Real Samples (samples/)":
    img_dir = os.path.join("samples", "img")
    mask_dir = os.path.join("samples", "mask")
    img_files = sorted(glob.glob(os.path.join(img_dir, "*.h5"))) if os.path.exists(img_dir) else []
    if img_files:
        chosen = st.sidebar.selectbox("Select Real Landslide4Sense Patch:", [os.path.basename(p) for p in img_files])
        img_p = os.path.join(img_dir, chosen)
        mask_p = os.path.join(mask_dir, chosen.replace("image_", "mask_"))
        raw_img, gt_mask = read_h5_image_and_mask(img_p, mask_p if os.path.exists(mask_p) else None)
        sample_name = f"samples / {chosen}"
    else:
        st.sidebar.info("No patches found in samples/. Switch to 'Upload .h5 File'.")
elif input_mode == "Local Dataset Folder (data/)":
    split_opt = st.sidebar.selectbox("Dataset Split:", ["ValidData", "TrainData", "TestData"])
    split_dir = resolve_split_path("data", split_opt)
    img_dir = os.path.join(split_dir, "img")
    mask_dir = os.path.join(split_dir, "mask")
    img_files = sorted(glob.glob(os.path.join(img_dir, "*.h5"))) if os.path.exists(img_dir) else []
    if img_files:
        chosen = st.sidebar.selectbox("Select Patch:", [os.path.basename(p) for p in img_files])
        img_p = os.path.join(img_dir, chosen)
        mask_p = os.path.join(mask_dir, chosen.replace("image_", "mask_"))
        raw_img, gt_mask = read_h5_image_and_mask(img_p, mask_p if os.path.exists(mask_p) else None)
        sample_name = f"{split_opt} / {chosen}"
    else:
        st.sidebar.info(f"No .h5 files found in {img_dir}. Use Built-in Demo Samples or Upload .h5 File.")
else:
    up_img = st.sidebar.file_uploader("Upload Image Patch (image_*.h5):", type=["h5"])
    up_mask = st.sidebar.file_uploader("Upload Ground Truth Mask (mask_*.h5, optional):", type=["h5"])
    if up_img is not None:
        raw_img, gt_mask = read_h5_image_and_mask(up_img, up_mask)
        sample_name = f"Upload: {up_img.name}"

# ----------------- MASTHEAD & STATUS STRIP -----------------
st.markdown(
    """
    <div class="eo-masthead">
        <div class="eo-kicker">Earth Observation Segmentation Workbench</div>
        <h1 class="eo-title">Landslide4Sense Detection</h1>
        <p class="eo-subtitle">
            Sentinel-2 Multispectral (12 Bands) + ALOS PALSAR Topography (Slope, DEM)
            across U-Net, ResU-Net, SMP SegFormer (MiT-B2), and TorchGeo SSL4EO-S12
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

status_txt = (
    f"Checkpoint Active (Val F1 {model_meta['best_f1']:.4f})"
    if model_meta.get("has_weights") and model_meta.get("best_f1") is not None
    else ("Checkpoint Active" if model_meta.get("has_weights") else "Demo Mode (Untrained)")
)
morph_txt = f">={min_component_pixels}px" if min_component_pixels > 1 else "OFF"
st.markdown(
    f"""
    <div class="eo-status-strip">
        <span><strong>MODEL</strong> {model_meta["model_name"]}</span>
        <span><strong>BANDS</strong> {model_meta["band_mode"]} ({model_meta["in_channels"]}ch)</span>
        <span><strong>TTA</strong> {tta_mode}</span>
        <span><strong>THRESHOLD</strong> {threshold:.2f}</span>
        <span><strong>NOISE FILTER</strong> {morph_txt}</span>
        <span><strong>STATUS</strong> {status_txt}</span>
        <span><strong>PATCH</strong> {sample_name}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if not model_meta.get("has_weights"):
    st.markdown(
        """
        <div style="background-color:#FFF7ED;border:1px solid #D8D3C8;border-left:3px solid #B84A27;
                    border-radius:4px;padding:10px 14px;margin-bottom:14px;font-size:13px;color:#1A1E24;">
            <strong>Demo Mode — Untrained Weights:</strong> No trained <code>.pt</code> checkpoint is loaded.
            Predictions shown below come from randomly initialized weights solely to preview the inference
            interface on real Landslide4Sense satellite patches. Upload a trained <code>best_model.pt</code>
            checkpoint in the sidebar (or configure <code>HF_MODEL_REPO</code>) to evaluate real model output.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ----------------- MAIN TABS -----------------
tab_infer, tab_compare, tab_bench, tab_docs = st.tabs([
    "Segmentation & Error Analysis",
    "Side-by-Side Comparison",
    "Benchmark & Training Curves",
    "Methodology & Band Spec",
])

with tab_infer:
    if raw_img is None:
        st.info("Select a patch from the sidebar or upload an `.h5` file (128x128x14) to run segmentation.")
    else:
        res = predict_single_patch(
            model=model,
            raw_img_14ch=raw_img,
            device=device,
            band_mode=model_meta["band_mode"],
            stats_dict=model_meta.get("stats"),
            threshold=threshold,
            tta_mode=tta_mode,
            min_component_pixels=min_component_pixels,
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

        if gt_mask is not None:
            pm = calculate_patch_metrics(pred_mask, gt_mask)
            render_kpi_grid([
                {"label": "F1-Score", "value": f"{pm['f1']:.4f}", "sub": f"Threshold {threshold:.2f}"},
                {"label": "IoU (Jaccard)", "value": f"{pm['iou']:.4f}", "sub": "Spatial overlap"},
                {"label": "Precision", "value": f"{pm['precision']:.4f}", "sub": f"TP {pm['tp']:,} | FP {pm['fp']:,}"},
                {"label": "Recall", "value": f"{pm['recall']:.4f}", "sub": f"FN {pm['fn']:,}"},
                {"label": "Predicted Area", "value": f"{area_info['area_hectares']:.2f} Ha", "sub": f"{area_info['area_m2']:,.0f} m²"},
                {"label": "Ground Truth Area", "value": f"{pm['gt_area_ha']:.2f} Ha", "sub": f"{pm['gt_pixel_pct']:.2f}% pixels"},
            ])
        else:
            render_kpi_grid([
                {"label": "Landslide Pixels", "value": f"{area_info['landslide_pixels']:,}", "sub": "Out of 16,384 px"},
                {"label": "Affected Area", "value": f"{area_info['area_pct']:.2f}%", "sub": "Patch coverage"},
                {"label": "Area (m²)", "value": f"{area_info['area_m2']:,.0f}", "sub": "10m pixel spacing"},
                {"label": "Area (Hectares)", "value": f"{area_info['area_hectares']:.2f} Ha", "sub": "Estimated extent"},
            ])

        st.markdown('<div class="eo-section-head">1. Segmentation, Probability Heatmap &amp; Spatial Error Analysis (TP / FP / FN)</div>', unsafe_allow_html=True)
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            render_image_figure(prob_map, "Probability Heatmap [0-1]", cmap="inferno", vmin=0, vmax=1, colorbar=True)
        with col_b:
            render_image_figure(build_rgb_overlay(rgb_vis, pred_mask), f"RGB + Overlay (Th={threshold:.2f})")
        with col_c:
            if gt_mask is not None:
                render_image_figure(gt_mask, "Ground Truth Mask", cmap="gray", vmin=0, vmax=1)
            else:
                render_image_figure(pred_mask, f"Binary Prediction (Th={threshold:.2f})", cmap="Blues", vmin=0, vmax=1)
        with col_d:
            if gt_mask is not None:
                err_map = build_spatial_error_map(rgb_vis, gt_mask, pred_mask)
                pm = calculate_patch_metrics(pred_mask, gt_mask)
                fig_e, ax_e = plt.subplots(figsize=(4.2, 4.2))
                ax_e.imshow(err_map)
                ax_e.set_title("Spatial Error Map (TP / FP / FN)", fontsize=10, fontweight="bold")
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
                st.info("Upload a ground truth `mask_*.h5` file to display the TP/FP/FN Spatial Error Map.")

        if gt_mask is not None:
            st.markdown(
                """
                <div class="eo-legend-bar">
                    <strong>Spatial Error Map Key:</strong> &nbsp;&nbsp;
                    <span class="eo-swatch" style="background:#19EB40;"></span>True Positive (Correct) &nbsp;&nbsp;
                    <span class="eo-swatch" style="background:#F52626;"></span>False Positive (False Alarm) &nbsp;&nbsp;
                    <span class="eo-swatch" style="background:#FFDB0D;"></span>False Negative (Missed Landslide)
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<div class="eo-section-head">2. Multi-Band Satellite &amp; Spectral Index Diagnostics</div>', unsafe_allow_html=True)
        s1, s2, s3 = st.columns(3)
        with s1:
            render_image_figure(rgb_vis, "True Color RGB (B4-B3-B2)")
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
    st.markdown("### Side-by-Side 2-Model Comparison")
    if raw_img is None:
        st.info("Select or upload an `.h5` patch from the sidebar first.")
    elif len(available_checkpoints) < 2:
        st.info(
            "Place or upload at least 2 `.pt` checkpoints in `outputs/` or `weights/` "
            "(for example ResU-Net vs SMP SegFormer MiT-B2 or TorchGeo SSL4EO) to compare side-by-side."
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
                    m_obj,
                    raw_img,
                    m_dev,
                    band_mode=m_meta["band_mode"],
                    stats_dict=m_meta.get("stats"),
                    threshold=thr_use,
                    tta_mode=tta_mode,
                    min_component_pixels=min_component_pixels,
                )
                st.markdown(f"**{label}:** `{m_meta['model_name']}` ({m_meta['band_mode']}, Th={thr_use:.2f})")
                if gt_mask is not None:
                    pm = calculate_patch_metrics(r["pred_mask"], gt_mask)
                    st.write(f"F1: **{pm['f1']:.4f}** | IoU: **{pm['iou']:.4f}** | P: **{pm['precision']:.4f}** | R: **{pm['recall']:.4f}**")
                    render_image_figure(build_spatial_error_map(rgb_vis, gt_mask, r["pred_mask"]), f"{label} — Spatial Error (TP/FP/FN)")
                else:
                    render_image_figure(build_rgb_overlay(rgb_vis, r["pred_mask"]), f"{label} — Overlay ({r['area_info']['area_hectares']:.2f} Ha)")
                render_image_figure(r["prob_map"], f"{label} — Probability Heatmap", cmap="inferno", vmin=0, vmax=1, colorbar=True)

with tab_bench:
    st.markdown("### Multi-Model Benchmark & Training Curves")
    summary_csv = "outputs/benchmark_summary.csv"
    if os.path.exists(summary_csv):
        st.dataframe(pd.read_csv(summary_csv), use_container_width=True, hide_index=True)
    else:
        st.info("No `outputs/benchmark_summary.csv` found yet. Run `notebooks/Train_Colab.ipynb` or `src/run_experiments.py` to populate benchmark results.")

    sig_csv = "outputs/statistical_significance.csv"
    if os.path.exists(sig_csv):
        st.markdown("#### Paired Wilcoxon Signed-Rank Statistical Significance")
        st.dataframe(pd.read_csv(sig_csv), use_container_width=True, hide_index=True)

    cmp_png = "outputs/benchmark_comparison.png"
    if os.path.exists(cmp_png):
        st.image(cmp_png, caption="Multi-Model Benchmark Comparison", use_container_width=True)

    hero_png = "outputs/hero_4model_comparison.png"
    if os.path.exists(hero_png):
        st.image(hero_png, caption="Multi-Model Qualitative Hero Comparison (Spatial Error Maps)", use_container_width=True)

    hist_csvs = sorted(glob.glob("outputs/**/history.csv", recursive=True))
    if hist_csvs:
        st.markdown("#### Training Curves per Experiment")
        sel_hist = st.selectbox("Select history.csv:", hist_csvs)
        df_h = pd.read_csv(sel_hist)
        st.line_chart(df_h.set_index("epoch")[["train_loss", "val_loss", "val_f1", "val_iou"]])

with tab_docs:
    st.markdown("### Dataset, Band Specification & Architectures")
    st.markdown(
        """
        - **Primary Reference (Scopus Q1)**: Ghorbanzadeh et al. (2022), *Landslide4Sense: Reference Benchmark Data and Deep Learning Models for Landslide Detection*, IEEE TGRS Vol. 60.
        - **4 Model Families**:
          1. **U-Net (Scratch)**: 4-level `[32, 64, 128, 256]` + `512` bottleneck.
          2. **ResU-Net (Scratch)**: Residual Blocks (`Conv3x3-BN-ReLU-Conv3x3-BN + 1x1 shortcut`).
          3. **SMP Transfer Learning (`SegFormer` + `MiT-B2`, plus `UnetPlusPlus + ResNet34`)**: Pretrained encoders via `segmentation_models_pytorch`.
          4. **TorchGeo Transfer Learning (`ResNet50 SSL4EO-S12` + U-Net)**: ResNet-50 self-supervised on Sentinel-2 multispectral imagery with wavelength-aligned `conv1` adaptation.
        - **Band Modes**:
          - `all14`: 12 Sentinel-2 bands (`B1-B12`) + ALOS PALSAR `Slope` & `DEM`.
          - `spectral17`: `all14` + **NDVI**, **NDWI**, **BSI**.
          - `core11`: Drops 60m atmospheric bands (`B1, B9, B10`).
          - `optical12`: Optical bands only (ablation without `Slope` & `DEM`).
        - **Evaluation Protocol**: **Test-Time Augmentation (TTA)** + **Threshold Tuning** locked on `ValidData` and **Global TP/FP/FN** accumulation.
        """
    )
    band_df = pd.DataFrame({
        "Index": list(range(14)) + [14, 15, 16],
        "Channel": BAND_NAMES_14 + SPECTRAL_INDEX_NAMES,
        "Category": ["Sentinel-2 Optical"] * 12 + ["ALOS PALSAR Topography"] * 2 + ["Engineered Spectral Index (spectral17)"] * 3,
    })
    st.dataframe(band_df, use_container_width=True, hide_index=True)
