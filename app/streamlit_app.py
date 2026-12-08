"""
Landslide4Sense Semantic Segmentation Workbench (Streamlit + Streamlit Community Cloud).

Design Direction (Antislop Editorial Obsidian & Cream System, inspired by antislop.ai.id):
- Palette (R-29): Obsidian ink (#111111), warm paper cream (#F6F4EF), gallery white (#FFFFFF),
  warm hairline border (#E6E2D8), and terracotta earth-observation accent (#B84A27).
- Typography (R-06): Plus Jakarta Sans (tight negative-tracked headings), Outfit (tabular numerals),
  and JetBrains Mono (technical telemetry readouts).
- Dials: ENERGY 2 (Balanced) | RHYTHM 2 (Asymmetric hero stage + structured gallery) | MOTION 1 (Hover only).
- Hard Gates: Zero em dashes (R-02), zero decorative emojis (R-04), zero dead nav/sources (R-24/R-26),
  high-contrast WCAG AA (R-25), real data only (R-17/C-5).
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gc
import io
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
    plot_confusion_matrix,
    plot_spatial_error_panel,
)

st.set_page_config(
    page_title="Landslide4Sense: Satellite Segmentation Workbench",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Editorial Obsidian & Warm Cream Stylesheet (inspired by antislop.ai.id)
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Outfit:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            --ls-bg: #F6F4EF;
            --ls-surface: #FFFFFF;
            --ls-surface-tint: #F5F3ED;
            --ls-obsidian: #0F1012;
            --ls-obsidian-soft: #1B1C20;
            --ls-border: #E6E2D8;
            --ls-border-strong: #D2CCC0;
            --ls-ink: #111111;
            --ls-ink-soft: #525252;
            --ls-ink-muted: #595959;
            --ls-accent: #B84A27;
            --ls-signal-ok: #34C759;
            --ls-font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            --ls-font-num: 'Outfit', 'Plus Jakarta Sans', sans-serif;
            --ls-font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        }

        html, body, .stApp {
            background-color: var(--ls-bg);
            color: var(--ls-ink);
            font-family: var(--ls-font-sans);
        }

        /* Tighten top whitespace so masthead anchors cleanly above the fold */
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }

        /* Sidebar shell: crisp gallery white panel separated by warm hairline */
        section[data-testid="stSidebar"] {
            background-color: var(--ls-surface);
            border-right: 1px solid var(--ls-border);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.2rem;
        }
        .ls-side-group {
            font-family: var(--ls-font-mono);
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--ls-ink-muted);
            margin: 14px 0 6px 0;
            padding-bottom: 6px;
            border-bottom: 1px solid var(--ls-border);
        }
        .ls-side-brand {
            font-family: var(--ls-font-sans);
            font-size: 16px;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: var(--ls-ink);
            margin-bottom: 2px;
        }
        .ls-side-note {
            font-size: 12px;
            color: var(--ls-ink-soft);
            line-height: 1.45;
            margin-bottom: 12px;
        }

        /* Editorial Obsidian Hero Masthead */
        .ls-masthead {
            background-color: var(--ls-obsidian);
            color: #FFFFFF;
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 18px;
            padding: 24px 28px 20px 28px;
            margin-bottom: 18px;
            box-shadow: 0 18px 42px -24px rgba(15, 16, 18, 0.42);
        }
        .ls-mast-top {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 16px;
        }
        .ls-title {
            font-family: var(--ls-font-sans);
            font-size: clamp(24px, 2.8vw, 34px);
            font-weight: 700;
            letter-spacing: -0.035em;
            line-height: 1.12;
            color: #FFFFFF;
            margin: 0 0 6px 0;
        }
        .ls-subtitle {
            font-family: var(--ls-font-sans);
            font-size: 14px;
            font-weight: 400;
            color: rgba(255, 255, 255, 0.78);
            margin: 0;
            max-width: 720px;
            line-height: 1.5;
        }
        .ls-status-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background-color: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 999px;
            padding: 6px 14px;
            font-family: var(--ls-font-mono);
            font-size: 12px;
            color: #FFFFFF;
            white-space: nowrap;
        }
        .ls-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }
        .ls-dot-live { background-color: var(--ls-signal-ok); }
        .ls-dot-demo { background-color: #F59E0B; }

        .ls-telemetry-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 10px 24px;
            margin-top: 18px;
            padding-top: 14px;
            border-top: 1px solid rgba(255, 255, 255, 0.10);
            font-family: var(--ls-font-mono);
            font-size: 12px;
            color: rgba(255, 255, 255, 0.90);
            font-variant-numeric: tabular-nums;
        }
        .ls-telemetry-bar span strong {
            color: rgba(255, 255, 255, 0.56);
            font-weight: 500;
            margin-right: 6px;
        }

        /* Editorial Demo Banner (honest state, high contrast) */
        .ls-demo-banner {
            background-color: #FFFFFF;
            border: 1px solid var(--ls-border-strong);
            border-left: 3px solid var(--ls-accent);
            border-radius: 12px;
            padding: 12px 16px;
            margin-bottom: 16px;
            font-size: 13px;
            color: var(--ls-ink);
            line-height: 1.5;
        }

        /* Gallery Cards on Warm Cream Canvas */
        .ls-card {
            background-color: var(--ls-surface);
            border: 1px solid var(--ls-border);
            border-radius: 16px;
            padding: 18px 20px;
            margin-bottom: 14px;
            box-shadow: 0 1px 2px rgba(17, 17, 17, 0.04), 0 14px 32px -22px rgba(17, 17, 17, 0.11);
        }
        .ls-card-head {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 4px 10px;
            margin-bottom: 12px;
        }
        .ls-card-title {
            font-family: var(--ls-font-sans);
            font-size: 15px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--ls-ink);
            margin: 0;
        }
        .ls-card-meta {
            font-family: var(--ls-font-mono);
            font-size: 11px;
            color: var(--ls-ink-muted);
        }

        /* Asymmetric Diagnostic Readout Panel */
        .ls-hero-metric-row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 12px;
            padding-bottom: 14px;
            margin-bottom: 14px;
            border-bottom: 1px solid var(--ls-border);
        }
        .ls-metric-label {
            font-family: var(--ls-font-mono);
            font-size: 10.5px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--ls-ink-muted);
            margin-bottom: 2px;
        }
        .ls-metric-big {
            font-family: var(--ls-font-num);
            font-size: clamp(22px, 2.1vw, 30px);
            font-weight: 700;
            letter-spacing: -0.03em;
            line-height: 1.08;
            color: var(--ls-ink);
            font-variant-numeric: tabular-nums;
        }
        .ls-metric-big.accent {
            color: var(--ls-accent);
        }
        .ls-metric-sub {
            font-family: var(--ls-font-mono);
            font-size: 11px;
            color: var(--ls-ink-soft);
            margin-top: 4px;
            font-variant-numeric: tabular-nums;
        }

        .ls-stat-list {
            display: flex;
            flex-direction: column;
            gap: 8px;
            font-size: 12.5px;
        }
        .ls-stat-item {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 4px 12px;
            padding: 8px 11px;
            background-color: var(--ls-surface-tint);
            border: 1px solid var(--ls-border);
            border-radius: 10px;
        }
        .ls-stat-item .k {
            color: var(--ls-ink-soft);
            font-weight: 500;
        }
        .ls-stat-item .v {
            font-family: var(--ls-font-mono);
            font-weight: 600;
            color: var(--ls-ink);
            font-variant-numeric: tabular-nums;
            text-align: right;
            margin-left: auto;
        }

        /* Legend Key Strip */
        .ls-legend-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 16px;
            background-color: var(--ls-surface-tint);
            border: 1px solid var(--ls-border);
            border-radius: 10px;
            padding: 9px 14px;
            font-size: 12.5px;
            color: var(--ls-ink);
            margin-top: 8px;
        }
        .ls-swatch {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 3px;
            margin-right: 6px;
            vertical-align: middle;
        }

        /* Section Heading */
        .ls-section-header {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin: 22px 0 12px 0;
            padding-bottom: 8px;
            border-bottom: 1px solid var(--ls-border);
        }
        .ls-section-header h2 {
            font-family: var(--ls-font-sans);
            font-size: 18px;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: var(--ls-ink);
            margin: 0;
        }
        .ls-section-header span {
            font-family: var(--ls-font-mono);
            font-size: 12px;
            color: var(--ls-ink-muted);
        }

        /* Tabs styling: crisp pill-inspired editorial underline */
        button[data-baseweb="tab"] {
            font-family: var(--ls-font-sans) !important;
            font-weight: 600 !important;
            font-size: 13.5px !important;
            color: var(--ls-ink-soft) !important;
            cursor: pointer !important;
            padding: 10px 16px !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: var(--ls-ink) !important;
        }
        button[data-baseweb="tab"]:focus-visible,
        button:focus-visible,
        select:focus-visible {
            outline: 2px solid var(--ls-ink) !important;
            outline-offset: 2px !important;
        }

        /* Accessible cursor and reduced motion support */
        button, [role="tab"], [role="radio"], [role="option"] {
            cursor: pointer;
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                transition-duration: 0.01ms !important;
                animation-duration: 0.01ms !important;
            }
        }
        @media (max-width: 768px) {
            .ls-masthead {
                padding: 18px 18px 16px 18px;
                border-radius: 14px;
            }
            .ls-hero-metric-row {
                grid-template-columns: 1fr;
            }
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

# Verified TestData (800 patches, Seed 42, TTA d4_4x) benchmark records from Google Colab T4 runs (all 8 experiments)
VERIFIED_BENCHMARK_RECORDS = [
    {
        "Experiment": "e3_smp_segformer_mitb2",
        "Model": "SMP SegFormer MiT-B2",
        "Band Mode": "all14 (14ch)",
        "Params (M)": 24.76,
        "Latency (ms)": 36.23,
        "Test F1": 0.6865,
        "Test IoU": 0.5227,
        "Precision": 0.6536,
        "Recall": 0.7229,
        "TN": 12764848,
        "FP": 94821,
        "FN": 68585,
        "TP": 178946,
    },
    {
        "Experiment": "e6_smp_segformer_mitb2_spectral17",
        "Model": "SMP SegFormer MiT-B2 + Spectral17",
        "Band Mode": "spectral17 (17ch)",
        "Params (M)": 24.77,
        "Latency (ms)": 31.15,
        "Test F1": 0.6657,
        "Test IoU": 0.4989,
        "Precision": 0.6572,
        "Recall": 0.6744,
        "TN": 12772592,
        "FP": 87077,
        "FN": 80607,
        "TP": 166924,
    },
    {
        "Experiment": "e5_resunet_spectral17",
        "Model": "ResU-Net + Spectral Indices",
        "Band Mode": "spectral17 (17ch)",
        "Params (M)": 8.12,
        "Latency (ms)": 6.11,
        "Test F1": 0.6559,
        "Test IoU": 0.4880,
        "Precision": 0.6859,
        "Recall": 0.6285,
        "TN": 12788416,
        "FP": 71253,
        "FN": 91964,
        "TP": 155567,
    },
    {
        "Experiment": "e2_resunet",
        "Model": "ResU-Net (Scratch)",
        "Band Mode": "all14 (14ch)",
        "Params (M)": 8.12,
        "Latency (ms)": 7.45,
        "Test F1": 0.6538,
        "Test IoU": 0.4857,
        "Precision": 0.6002,
        "Recall": 0.7179,
        "TN": 12741325,
        "FP": 118344,
        "FN": 69836,
        "TP": 177695,
    },
    {
        "Experiment": "a2_resunet_bce",
        "Model": "ResU-Net (Ablation: BCE-only)",
        "Band Mode": "all14 (14ch)",
        "Params (M)": 8.12,
        "Latency (ms)": 6.11,
        "Test F1": 0.6463,
        "Test IoU": 0.4774,
        "Precision": 0.6452,
        "Recall": 0.6474,
        "TN": 12771575,
        "FP": 88094,
        "FN": 87283,
        "TP": 160248,
    },
    {
        "Experiment": "e4_torchgeo_ssl4eo_unet",
        "Model": "TorchGeo SSL4EO-S12 ResNet50-UNet",
        "Band Mode": "all14 (14ch)",
        "Params (M)": 32.57,
        "Latency (ms)": 11.72,
        "Test F1": 0.6322,
        "Test IoU": 0.4622,
        "Precision": 0.6369,
        "Recall": 0.6276,
        "TN": 12771104,
        "FP": 88565,
        "FN": 92174,
        "TP": 155357,
    },
    {
        "Experiment": "a1_resunet_12ch",
        "Model": "ResU-Net (Ablation: No DEM/Slope)",
        "Band Mode": "optical12 (12ch)",
        "Params (M)": 8.12,
        "Latency (ms)": 6.01,
        "Test F1": 0.6180,
        "Test IoU": 0.4472,
        "Precision": 0.6320,
        "Recall": 0.6047,
        "TN": 12772485,
        "FP": 87184,
        "FN": 97860,
        "TP": 149671,
    },
    {
        "Experiment": "e1_unet",
        "Model": "U-Net (Baseline Scratch)",
        "Band Mode": "all14 (14ch)",
        "Params (M)": 7.77,
        "Latency (ms)": 4.49,
        "Test F1": 0.6170,
        "Test IoU": 0.4461,
        "Precision": 0.6253,
        "Recall": 0.6089,
        "TN": 12769351,
        "FP": 90318,
        "FN": 96805,
        "TP": 150726,
    },
]

# Verified Paired Wilcoxon Signed-Rank Test records (800 TestData patches, N=536 landslide-positive patches)
VERIFIED_WILCOXON_RECORDS = [
    {"Reference (Best) Model": "e3_smp_segformer_mitb2", "Compared Model": "e6_smp_segformer_mitb2_spectral17", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0073, "Wilcoxon p-value": 0.000175, "Significant (p<0.05)": "Yes"},
    {"Reference (Best) Model": "e3_smp_segformer_mitb2", "Compared Model": "e5_resunet_spectral17", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0258, "Wilcoxon p-value": 0.000001, "Significant (p<0.05)": "Yes"},
    {"Reference (Best) Model": "e3_smp_segformer_mitb2", "Compared Model": "e2_resunet", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0143, "Wilcoxon p-value": 0.695362, "Significant (p<0.05)": "No"},
    {"Reference (Best) Model": "e3_smp_segformer_mitb2", "Compared Model": "a2_resunet_bce", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0067, "Wilcoxon p-value": 0.115056, "Significant (p<0.05)": "No"},
    {"Reference (Best) Model": "e3_smp_segformer_mitb2", "Compared Model": "e4_torchgeo_ssl4eo_unet", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0340, "Wilcoxon p-value": 0.000058, "Significant (p<0.05)": "Yes"},
    {"Reference (Best) Model": "e3_smp_segformer_mitb2", "Compared Model": "a1_resunet_12ch", "Positive Patches (N)": 536, "Delta Mean Patch F1": 0.1027, "Wilcoxon p-value": 0.000000, "Significant (p<0.05)": "Yes"},
    {"Reference (Best) Model": "e3_smp_segformer_mitb2", "Compared Model": "e1_unet", "Positive Patches (N)": 536, "Delta Mean Patch F1": 0.0022, "Wilcoxon p-value": 0.915538, "Significant (p<0.05)": "No"},
]

# Ranked strictly by verified TestData F1-Score so the #1 champion (e3) loads by default
CHECKPOINT_PRIORITY = [
    "e3_smp_segformer",
    "e6_smp_segformer",
    "e5_resunet_spectral17",
    "e2_resunet",
    "a2_resunet_bce",
    "e4_torchgeo",
    "e7_torchgeo",
    "a1_resunet_12ch",
    "e1_unet",
]


def _checkpoint_sort_key(path: str):
    name = os.path.basename(path).lower()
    for rank, prefix in enumerate(CHECKPOINT_PRIORITY):
        if prefix in name:
            return (rank, name)
    return (len(CHECKPOINT_PRIORITY), name)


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
            norm = os.path.normpath(p).replace("\\", "/")
            if norm not in seen:
                seen.add(norm)
                unique.append(norm)
    unique.sort(key=_checkpoint_sort_key)
    return unique


def has_local_dataset() -> bool:
    for split_opt in ("ValidData", "TrainData", "TestData"):
        split_dir = resolve_split_path("data", split_opt)
        img_dir = os.path.join(split_dir, "img")
        if os.path.exists(img_dir) and glob.glob(os.path.join(img_dir, "*.h5")):
            return True
    return False


DEFAULT_HF_MODEL_REPO = "ahmaddidan/landslide4u-models"


@st.cache_resource(show_spinner="Syncing trained checkpoints from Hugging Face Hub...")
def sync_hf_hub_checkpoints():
    """
    Auto-downloads public trained `.pt` checkpoints into `weights/` once per session.
    Reads `HF_MODEL_REPO` from Streamlit Secrets/Env, falling back to `DEFAULT_HF_MODEL_REPO`.
    """
    repo_id = ""
    try:
        repo_id = str(st.secrets.get("HF_MODEL_REPO", "")).strip()
    except Exception:
        repo_id = ""
    if not repo_id:
        repo_id = os.environ.get("HF_MODEL_REPO", "").strip() or DEFAULT_HF_MODEL_REPO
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


@st.cache_resource(max_entries=2, show_spinner="Loading segmentation checkpoint...")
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


def build_plain_interpretation(area_info: dict, pm: dict = None) -> tuple:
    """Returns a concise (extent_label, plain_summary) pair for easy human interpretation."""
    ha = area_info["area_hectares"]
    if ha < 0.05:
        extent = "No Landslide Detected (<0.05 Ha)"
    elif ha < 1.0:
        extent = f"Small Localized Scar ({ha:.2f} Ha)"
    elif ha < 5.0:
        extent = f"Moderate Landslide ({ha:.2f} Ha)"
    else:
        extent = f"Large Landslide Event ({ha:.2f} Ha)"

    if pm is None:
        return extent, (
            f"Estimated affected footprint is {ha:.2f} Ha ({area_info['landslide_pixels']:,} pixels at 10m resolution). "
            "Upload a ground truth mask to evaluate accuracy and error breakdown."
        )

    tp, fp, fn = pm["tp"], pm["fp"], pm["fn"]
    if pm["f1"] >= 0.75:
        quality = "Strong spatial agreement with ground truth."
    elif pm["f1"] >= 0.50:
        quality = "Moderate overlap with ground truth boundaries."
    else:
        quality = "Low overlap on this patch."

    if fp > max(10, int(fn * 1.5)):
        behavior = (
            f"Model over-predicts surrounding terrain ({fp:,} FP vs {fn:,} FN). "
            "Raising Confidence Threshold or Noise Filter may tighten boundaries."
        )
    elif fn > max(10, int(fp * 1.5)):
        behavior = (
            f"Model misses part of the landslide scar ({fn:,} FN vs {fp:,} FP). "
            "Lowering Confidence Threshold can recover missed pixels."
        )
    else:
        behavior = f"False alarms ({fp:,} FP) and missed pixels ({fn:,} FN) are balanced."

    return extent, f"{quality} {behavior}"


def render_image_figure(
    img_arr,
    title: str,
    cmap=None,
    vmin=None,
    vmax=None,
    colorbar: bool = False,
    figsize=(4.4, 4.4),
):
    fig, ax = plt.subplots(figsize=figsize, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    im = ax.imshow(img_arr, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10, fontweight="bold", color="#111111", pad=8)
    ax.axis("off")
    if colorbar:
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=8, colors="#525252")
    plt.tight_layout(pad=0.6)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


sync_hf_hub_checkpoints()

# ----------------- SIDEBAR CONTROLS -----------------
st.sidebar.markdown('<div class="ls-side-brand">Landslide4Sense</div>', unsafe_allow_html=True)
st.sidebar.markdown(
    '<div class="ls-side-note">Sentinel-2 (12 bands) + ALOS PALSAR Topography segmentation workbench.</div>',
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="ls-side-group">1. Model Checkpoint</div>', unsafe_allow_html=True)
available_checkpoints = discover_checkpoints()
chkpt_labels = available_checkpoints + ["(Demo: Uninitialized Weights)"]
selected_chkpt_label = st.sidebar.selectbox(
    "Active Checkpoint (.pt):",
    chkpt_labels,
    index=0,
    help="Sorted automatically so top-performing models (SegFormer MiT-B2, ResU-Net 17ch) appear first.",
)
checkpoint_path = None if selected_chkpt_label.startswith("(Demo") else selected_chkpt_label

uploaded_chkpt = st.sidebar.file_uploader("Upload Custom Checkpoint (.pt):", type=["pt"])
if uploaded_chkpt is not None:
    os.makedirs("weights", exist_ok=True)
    saved_up = os.path.join("weights", uploaded_chkpt.name)
    with open(saved_up, "wb") as f:
        f.write(uploaded_chkpt.getbuffer())
    checkpoint_path = saved_up
    st.sidebar.success(f"Loaded custom checkpoint: {uploaded_chkpt.name}")

if checkpoint_path is None:
    fallback_arch_label = st.sidebar.selectbox(
        "Demo Architecture:",
        list(MODEL_DISPLAY_MAP.keys()),
        index=1,
    )
    fallback_arch = MODEL_DISPLAY_MAP[fallback_arch_label]
    fallback_band_mode = st.sidebar.selectbox(
        "Demo Channel Mode:",
        list(BAND_MODE_CHANNELS.keys()),
        index=0,
        help="all14=14ch raw, spectral17=14ch+NDVI/NDWI/BSI, optical12=no DEM/Slope, core11=no 60m bands",
    )
else:
    fallback_arch = "resunet"
    fallback_band_mode = "all14"

st.sidebar.markdown('<div class="ls-side-group">2. Inference Parameters</div>', unsafe_allow_html=True)
tta_mode = st.sidebar.segmented_control(
    "Test-Time Augmentation (TTA):",
    options=["none", "d4_4x", "d4_8x"],
    default="d4_4x",
    help="Averages predictions across dihedral flips and 90-degree rotations.",
) or "d4_4x"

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
    value=4 if model_meta.get("has_weights") else 0,
    step=1,
    help="Removes isolated predicted clusters smaller than N pixels (0 = off; 4 px = 400 m2 at 10m spacing).",
)

st.sidebar.markdown('<div class="ls-side-group">3. Satellite Patch (.h5)</div>', unsafe_allow_html=True)
local_data_available = has_local_dataset()
source_options = ["Built-in Real Samples (samples/)", "Upload .h5 File"]
if local_data_available:
    source_options.insert(1, "Local Dataset Folder (data/)")

input_mode = st.sidebar.radio("Patch Source:", source_options, index=0)

raw_img = None
gt_mask = None
sample_name = "None"

if input_mode == "Built-in Real Samples (samples/)":
    img_dir = os.path.join("samples", "img")
    mask_dir = os.path.join("samples", "mask")
    img_files = sorted(glob.glob(os.path.join(img_dir, "*.h5"))) if os.path.exists(img_dir) else []
    if img_files:
        sample_order = [
            "image_test_636.h5",
            "image_test_165.h5",
            "image_3.h5",
            "image_6.h5",
            "image_4.h5",
            "image_test_788.h5",
        ]
        sample_labels = {
            "image_test_636.h5": "image_test_636.h5 (TestData: Clear Scar, 6.14 Ha)",
            "image_test_165.h5": "image_test_165.h5 (TestData: Large Event, 19.53 Ha)",
            "image_3.h5": "image_3.h5 (ValidData: Moderate, 9.17 Ha)",
            "image_6.h5": "image_6.h5 (ValidData: Moderate, 9.73 Ha)",
            "image_4.h5": "image_4.h5 (ValidData: Hard Case, 4.30 Ha)",
            "image_test_788.h5": "image_test_788.h5 (TestData: Hard Failure Case, 1.37 Ha)",
        }
        basenames = sorted(
            [os.path.basename(p) for p in img_files],
            key=lambda fn: (sample_order.index(fn) if fn in sample_order else len(sample_order), fn),
        )
        chosen = st.sidebar.selectbox(
            "Select Landslide4Sense Patch:",
            basenames,
            format_func=lambda fn: sample_labels.get(fn, fn),
        )
        img_p = os.path.join(img_dir, chosen)
        mask_p = os.path.join(mask_dir, chosen.replace("image_", "mask_"))
        raw_img, gt_mask = read_h5_image_and_mask(img_p, mask_p if os.path.exists(mask_p) else None)
        sample_name = f"samples/{chosen}"
    else:
        st.sidebar.info("No built-in patches found in samples/. Switch to Upload .h5 File.")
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
        sample_name = f"{split_opt}/{chosen}"
    else:
        st.sidebar.info(f"No .h5 files found in {img_dir}.")
else:
    up_img = st.sidebar.file_uploader("Upload Image Patch (image_*.h5):", type=["h5"])
    up_mask = st.sidebar.file_uploader("Upload Ground Truth Mask (mask_*.h5, optional):", type=["h5"])
    if up_img is not None:
        raw_img, gt_mask = read_h5_image_and_mask(up_img, up_mask)
        sample_name = f"Upload: {up_img.name}"

# ----------------- EDITORIAL OBSIDIAN MASTHEAD -----------------
is_trained = bool(model_meta.get("has_weights"))
dot_cls = "ls-dot ls-dot-live" if is_trained else "ls-dot ls-dot-demo"
status_label = (
    f"Checkpoint Active (Val F1 {model_meta['best_f1']:.4f})"
    if is_trained and model_meta.get("best_f1") is not None
    else ("Checkpoint Active" if is_trained else "Demo Mode (Untrained)")
)
morph_txt = f">={min_component_pixels}px" if min_component_pixels > 1 else "OFF"

st.markdown(
    f"""
    <div class="ls-masthead">
        <div class="ls-mast-top">
            <div>
                <h1 class="ls-title">Landslide4Sense Detection</h1>
                <p class="ls-subtitle">
                    Pixel-level landslide semantic segmentation from Sentinel-2 multispectral imagery and
                    ALOS PALSAR topography across U-Net, ResU-Net, SegFormer MiT-B2, and TorchGeo SSL4EO-S12.
                </p>
            </div>
            <div class="ls-status-pill">
                <span class="{dot_cls}"></span>
                <span>{status_label}</span>
            </div>
        </div>
        <div class="ls-telemetry-bar">
            <span><strong>MODEL</strong>{model_meta["model_name"]}</span>
            <span><strong>BANDS</strong>{model_meta["band_mode"]} ({model_meta["in_channels"]}ch)</span>
            <span><strong>TTA</strong>{tta_mode}</span>
            <span><strong>THRESHOLD</strong>{threshold:.2f}</span>
            <span><strong>NOISE FILTER</strong>{morph_txt}</span>
            <span><strong>PATCH</strong>{sample_name}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not is_trained:
    st.markdown(
        """
        <div class="ls-demo-banner">
            <strong>Demo Mode (Untrained Weights):</strong> No trained <code>.pt</code> checkpoint is loaded.
            Predictions shown below come from randomly initialized weights solely to preview the pipeline on real
            Landslide4Sense satellite patches. Select a trained checkpoint in the sidebar or upload a
            <code>best_model.pt</code> file to inspect trained accuracy.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ----------------- MAIN WORKSPACE TABS -----------------
tab_infer, tab_compare, tab_bench, tab_docs = st.tabs([
    "Segmentation & Error Analysis",
    "Side-by-Side Comparison",
    "Benchmark & Significance",
    "Methodology & Band Spec",
])

with tab_infer:
    if raw_img is None:
        st.info(
            "No satellite patch is loaded yet. Select a built-in Landslide4Sense sample or upload an .h5 patch "
            "(128x128x14) from the sidebar to run segmentation."
        )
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

        # Asymmetric Hero Stage: Primary Visual Inspection (left) + Diagnostic Readout Rail (right)
        stage_col, rail_col = st.columns([1.85, 1.0], gap="medium")

        with stage_col:
            with st.container(border=True):
                view_options = (
                    ["4-Panel Overview", "Spatial Error Map", "Confusion Matrix", "Prediction Overlay", "Probability Heatmap"]
                    if gt_mask is not None
                    else ["2-Panel Overview", "Prediction Overlay", "Probability Heatmap"]
                )
                active_view = st.segmented_control(
                    "Inspection View:",
                    options=view_options,
                    default=view_options[0],
                    label_visibility="collapsed",
                ) or view_options[0]

                if active_view == "4-Panel Overview" and gt_mask is not None:
                    r1c1, r1c2 = st.columns(2)
                    with r1c1:
                        render_image_figure(
                            build_rgb_overlay(rgb_vis, pred_mask),
                            f"RGB + Prediction Overlay (Th={threshold:.2f})",
                        )
                    with r1c2:
                        err_map = build_spatial_error_map(rgb_vis, gt_mask, pred_mask)
                        pm_vis = calculate_patch_metrics(pred_mask, gt_mask)
                        fig_e, ax_e = plt.subplots(figsize=(4.4, 4.4), facecolor="#FFFFFF")
                        ax_e.imshow(err_map)
                        ax_e.set_title("Spatial Error Map (TP / FP / FN)", fontsize=10, fontweight="bold", color="#111111", pad=8)
                        handles = [
                            mpatches.Patch(color=(0.10, 0.92, 0.25), label=f"TP ({pm_vis['tp']:,})"),
                            mpatches.Patch(color=(0.96, 0.15, 0.15), label=f"FP ({pm_vis['fp']:,})"),
                            mpatches.Patch(color=(1.00, 0.86, 0.05), label=f"FN ({pm_vis['fn']:,})"),
                        ]
                        ax_e.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.90)
                        ax_e.axis("off")
                        plt.tight_layout(pad=0.6)
                        st.pyplot(fig_e, use_container_width=True)
                        plt.close(fig_e)

                    r2c1, r2c2 = st.columns(2)
                    with r2c1:
                        render_image_figure(prob_map, "Probability Heatmap [0-1]", cmap="inferno", vmin=0, vmax=1, colorbar=True)
                    with r2c2:
                        render_image_figure(gt_mask, "Ground Truth Mask", cmap="gray", vmin=0, vmax=1)
                elif active_view == "2-Panel Overview":
                    r1c1, r1c2 = st.columns(2)
                    with r1c1:
                        render_image_figure(
                            build_rgb_overlay(rgb_vis, pred_mask),
                            f"RGB + Prediction Overlay (Th={threshold:.2f})",
                        )
                    with r1c2:
                        render_image_figure(prob_map, "Probability Heatmap [0-1]", cmap="inferno", vmin=0, vmax=1, colorbar=True)
                elif active_view == "Spatial Error Map" and gt_mask is not None:
                    err_map = build_spatial_error_map(rgb_vis, gt_mask, pred_mask)
                    render_image_figure(err_map, "Spatial Error Map (TP / FP / FN)", figsize=(6.2, 6.2))
                elif active_view == "Confusion Matrix" and gt_mask is not None:
                    pm_cm = calculate_patch_metrics(pred_mask, gt_mask)
                    fig_cm = plot_confusion_matrix(
                        tn=pm_cm["tn"],
                        fp=pm_cm["fp"],
                        fn=pm_cm["fn"],
                        tp=pm_cm["tp"],
                        title=f"Patch Pixel-Level Confusion Matrix ({sample_name})",
                        subtitle=f"Model: {model_meta['model_name']} | Th={threshold:.2f} | F1={pm_cm['f1']:.4f}",
                        figsize=(6.0, 5.0),
                    )
                    st.pyplot(fig_cm, use_container_width=True)
                    plt.close(fig_cm)
                elif active_view == "Prediction Overlay":
                    render_image_figure(
                        build_rgb_overlay(rgb_vis, pred_mask),
                        f"RGB + Prediction Overlay (Th={threshold:.2f})",
                        figsize=(6.2, 6.2),
                    )
                else:
                    render_image_figure(
                        prob_map,
                        "Probability Heatmap [0-1]",
                        cmap="inferno",
                        vmin=0,
                        vmax=1,
                        colorbar=True,
                        figsize=(6.2, 6.2),
                    )

                if gt_mask is not None:
                    st.markdown(
                        """
                        <div class="ls-legend-strip">
                            <strong>Error Key:</strong>
                            <span><span class="ls-swatch" style="background:#19EB40;"></span>True Positive (Correct)</span>
                            <span><span class="ls-swatch" style="background:#F52626;"></span>False Positive (False Alarm)</span>
                            <span><span class="ls-swatch" style="background:#FFDB0D;"></span>False Negative (Missed)</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with rail_col:
            if gt_mask is not None:
                pm = calculate_patch_metrics(pred_mask, gt_mask)
                extent_label, plain_text = build_plain_interpretation(area_info, pm)
                area_delta = area_info["area_hectares"] - pm["gt_area_ha"]
                delta_sign = "+" if area_delta >= 0 else ""
                st.markdown(
                    f"""
                    <div class="ls-card">
                        <div class="ls-card-head">
                            <div class="ls-card-title">Patch Diagnostic Summary</div>
                            <div class="ls-card-meta">128x128 (10m/px)</div>
                        </div>
                        <div class="ls-hero-metric-row">
                            <div>
                                <div class="ls-metric-label">F1-Score</div>
                                <div class="ls-metric-big accent">{pm['f1']:.4f}</div>
                                <div class="ls-metric-sub">Threshold {threshold:.2f}</div>
                            </div>
                            <div>
                                <div class="ls-metric-label">IoU (Jaccard)</div>
                                <div class="ls-metric-big">{pm['iou']:.4f}</div>
                                <div class="ls-metric-sub">Spatial overlap</div>
                            </div>
                        </div>
                        <div class="ls-stat-list">
                            <div class="ls-stat-item"><span class="k">Macro F1 (2-Class)</span><span class="v">{pm['macro_f1']:.4f}</span></div>
                            <div class="ls-stat-item"><span class="k">Pixel Accuracy</span><span class="v">{pm['accuracy']*100:.2f}%</span></div>
                            <div class="ls-stat-item"><span class="k">Precision / Recall</span><span class="v">{pm['precision']:.4f} / {pm['recall']:.4f}</span></div>
                            <div class="ls-stat-item"><span class="k">Confusion (TP / FP / FN)</span><span class="v">{pm['tp']:,} / {pm['fp']:,} / {pm['fn']:,}</span></div>
                            <div class="ls-stat-item"><span class="k">Predicted Area</span><span class="v">{area_info['area_hectares']:.2f} Ha ({area_info['area_m2']:,.0f} m²)</span></div>
                            <div class="ls-stat-item"><span class="k">Ground Truth Area</span><span class="v">{pm['gt_area_ha']:.2f} Ha ({pm['gt_pixel_pct']:.2f}%)</span></div>
                            <div class="ls-stat-item"><span class="k">Area Difference</span><span class="v">{delta_sign}{area_delta:.2f} Ha</span></div>
                        </div>
                    </div>
                    <div class="ls-card">
                        <div class="ls-card-head">
                            <div class="ls-card-title">Interpretation</div>
                            <div class="ls-card-meta">{extent_label}</div>
                        </div>
                        <p style="font-size:13px;color:#525252;margin:0;line-height:1.55;">{plain_text}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                extent_label, plain_text = build_plain_interpretation(area_info, None)
                st.markdown(
                    f"""
                    <div class="ls-card">
                        <div class="ls-card-head">
                            <div class="ls-card-title">Predicted Landslide Extent</div>
                            <div class="ls-card-meta">128x128 (10m/px)</div>
                        </div>
                        <div class="ls-hero-metric-row">
                            <div>
                                <div class="ls-metric-label">Estimated Area</div>
                                <div class="ls-metric-big accent">{area_info['area_hectares']:.2f} Ha</div>
                                <div class="ls-metric-sub">{area_info['area_m2']:,.0f} m²</div>
                            </div>
                            <div>
                                <div class="ls-metric-label">Coverage</div>
                                <div class="ls-metric-big">{area_info['area_pct']:.2f}%</div>
                                <div class="ls-metric-sub">{area_info['landslide_pixels']:,} / 16,384 px</div>
                            </div>
                        </div>
                        <div class="ls-stat-list">
                            <div class="ls-stat-item"><span class="k">Extent Class</span><span class="v">{extent_label}</span></div>
                            <div class="ls-stat-item"><span class="k">Ground Truth Mask</span><span class="v">Not provided</span></div>
                        </div>
                    </div>
                    <div class="ls-card">
                        <div class="ls-card-head">
                            <div class="ls-card-title">Interpretation</div>
                            <div class="ls-card-meta">Inference Only</div>
                        </div>
                        <p style="font-size:13px;color:#525252;margin:0;line-height:1.55;">{plain_text}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # One-click high-resolution 5-panel PNG report download
            buf_png = io.BytesIO()
            fig_exp = plot_spatial_error_panel(
                raw_img_14ch=raw_img,
                gt_mask=gt_mask,
                prob_map=prob_map,
                pred_mask=pred_mask,
                title=f"{sample_name} | {model_meta['model_name']} ({model_meta['band_mode']}) | TTA={tta_mode} | Th={threshold:.2f}",
                threshold=threshold,
            )
            fig_exp.savefig(buf_png, format="png", dpi=200, bbox_inches="tight")
            plt.close(fig_exp)
            safe_stem = sample_name.replace("/", "_").replace(":", "").replace(" ", "_").replace(".h5", "")
            st.download_button(
                label="Download 5-Panel Diagnostic PNG",
                data=buf_png.getvalue(),
                file_name=f"landslide4sense_{model_meta['model_name']}_{safe_stem}.png",
                mime="image/png",
                use_container_width=True,
            )

            with st.container(border=True):
                st.markdown("**Quick Reference: True Color RGB**")
                render_image_figure(rgb_vis, "Sentinel-2 RGB (B4-B3-B2)", figsize=(4.0, 3.4))

        # Section 2: Multi-Band Spectral & Topographic Gallery
        st.markdown(
            """
            <div class="ls-section-header">
                <h2>Multi-Band Spectral &amp; Topographic Diagnostics</h2>
                <span>Sentinel-2 Optical + ALOS PALSAR</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            s1, s2, s3 = st.columns(3)
            with s1:
                render_image_figure(fc_vis, "False Color NIR-R-G (B8-B4-B3)")
            with s2:
                render_image_figure(ndvi_map, "NDVI (Vegetation Loss)", cmap="RdYlGn", vmin=-0.5, vmax=0.8, colorbar=True)
            with s3:
                render_image_figure(bsi_map, "BSI (Bare Soil / Scar Index)", cmap="YlOrBr", vmin=-0.5, vmax=0.6, colorbar=True)

            s4, s5, s6 = st.columns(3)
            with s4:
                render_image_figure(dem_map, "ALOS PALSAR DEM (Elevation)", cmap="terrain", colorbar=True)
            with s5:
                render_image_figure(slope_map, "ALOS PALSAR Slope", cmap="magma", colorbar=True)
            with s6:
                render_image_figure(rgb_vis, "True Color RGB (B4-B3-B2)")

with tab_compare:
    st.markdown(
        """
        <div class="ls-section-header">
            <h2>Side-by-Side Model Comparison</h2>
            <span>Same patch, independent thresholds</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if raw_img is None:
        st.info("Select or upload an .h5 patch from the sidebar to compare two models side-by-side.")
    elif len(available_checkpoints) < 2:
        st.info(
            "At least 2 trained .pt checkpoints are required in weights/ or outputs/ to run side-by-side comparison. "
            "Upload additional checkpoints in the sidebar or configure HF_MODEL_REPO."
        )
    else:
        st.caption(
            "Memory guard active (max_entries=2 cached models + gc.collect). On free 1 GB Streamlit Cloud tiers, "
            "avoid loading two 100MB+ backbones simultaneously if memory is tight."
        )
        cc1, cc2 = st.columns(2, gap="medium")
        m1_path = cc1.selectbox("Model A:", available_checkpoints, index=0, key="cmp_a")
        m2_path = cc2.selectbox("Model B:", available_checkpoints, index=min(1, len(available_checkpoints) - 1), key="cmp_b")

        rgb_vis = get_rgb_composite(raw_img)
        for col_panel, mp, label in [(cc1, m1_path, "Model A"), (cc2, m2_path, "Model B")]:
            with col_panel:
                with st.container(border=True):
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
                        st.markdown(
                            f"`F1: {pm['f1']:.4f}` | `IoU: {pm['iou']:.4f}` | `P: {pm['precision']:.4f}` | `R: {pm['recall']:.4f}`"
                        )
                        render_image_figure(
                            build_spatial_error_map(rgb_vis, gt_mask, r["pred_mask"]),
                            f"{label}: Spatial Error (TP/FP/FN)",
                        )
                    else:
                        render_image_figure(
                            build_rgb_overlay(rgb_vis, r["pred_mask"]),
                            f"{label}: Overlay ({r['area_info']['area_hectares']:.2f} Ha)",
                        )
                    render_image_figure(
                        r["prob_map"],
                        f"{label}: Probability Heatmap",
                        cmap="inferno",
                        vmin=0,
                        vmax=1,
                        colorbar=True,
                    )

with tab_bench:
    st.markdown(
        """
        <div class="ls-section-header">
            <h2>TestData Benchmark &amp; Model Efficiency</h2>
            <span>800 Test Patches, TTA d4_4x, Locked Valid Threshold</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    summary_csv = "outputs/benchmark_summary.csv"
    if os.path.exists(summary_csv):
        st.dataframe(pd.read_csv(summary_csv), use_container_width=True, hide_index=True)
    else:
        st.caption("Showing verified Google Colab T4 TestData results (Seed 42). Local outputs/benchmark_summary.csv overrides this table automatically when present.")
        enriched_rows = []
        for r in VERIFIED_BENCHMARK_RECORDS:
            tn, fp, fn, tp = r["TN"], r["FP"], r["FN"], r["TP"]
            f1_bg = (2.0 * tn) / (2.0 * tn + fp + fn)
            macro_f1 = round(0.5 * (r["Test F1"] + f1_bg), 4)
            pix_acc = round(((tp + tn) / (tp + tn + fp + fn)) * 100.0, 2)
            row_copy = dict(r)
            row_copy["Macro F1"] = macro_f1
            row_copy["Pixel Acc (%)"] = pix_acc
            enriched_rows.append(row_copy)
        df_verified = pd.DataFrame(enriched_rows)
        display_cols = [
            "Experiment", "Model", "Band Mode", "Params (M)", "Latency (ms)",
            "Test F1", "Macro F1", "Pixel Acc (%)", "Test IoU", "Precision", "Recall",
        ]
        st.dataframe(df_verified[display_cols], use_container_width=True, hide_index=True)

        bc1, bc2 = st.columns([1.35, 1.0], gap="medium")
        with bc1:
            with st.container(border=True):
                fig_b, ax_b = plt.subplots(figsize=(7.2, 4.4), facecolor="#FFFFFF")
                ax_b.set_facecolor("#FFFFFF")
                x = np.arange(len(df_verified))
                w = 0.34
                bars_f1 = ax_b.bar(x - w / 2, df_verified["Test F1"], w, label="Test F1-Score", color="#111111")
                bars_iou = ax_b.bar(x + w / 2, df_verified["Test IoU"], w, label="Test IoU", color="#B84A27")
                for bars in (bars_f1, bars_iou):
                    for b in bars:
                        h = b.get_height()
                        ax_b.annotate(
                            f"{h:.4f}",
                            xy=(b.get_x() + b.get_width() / 2, h),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha="center",
                            va="bottom",
                            fontsize=7.8,
                            color="#111111",
                        )
                ax_b.set_xticks(x)
                ax_b.set_xticklabels(df_verified["Experiment"], rotation=15, ha="right", fontsize=8.5)
                ax_b.set_ylim(0.0, 0.82)
                ax_b.set_ylabel("Score", fontsize=9.5, color="#525252")
                ax_b.set_title("Which model generalizes best on 800 TestData patches?", fontsize=10, fontweight="bold", color="#111111")
                ax_b.grid(axis="y", linestyle=":", alpha=0.5, color="#D2CCC0")
                ax_b.spines["top"].set_visible(False)
                ax_b.spines["right"].set_visible(False)
                ax_b.legend(frameon=False, fontsize=8.8)
                plt.tight_layout()
                st.pyplot(fig_b, use_container_width=True)
                plt.close(fig_b)

        with bc2:
            with st.container(border=True):
                sel_cm_exp = st.selectbox(
                    "Inspect Model Confusion Matrix:",
                    [r["Experiment"] for r in VERIFIED_BENCHMARK_RECORDS],
                    index=0,
                )
                cm_level = st.segmented_control(
                    "Matrix Granularity:",
                    options=["Pixel-Level (13.1M px)", "Patch-Level (800 patches)"],
                    default="Pixel-Level (13.1M px)",
                    label_visibility="collapsed",
                ) or "Pixel-Level (13.1M px)"

                rec = next(r for r in VERIFIED_BENCHMARK_RECORDS if r["Experiment"] == sel_cm_exp)
                rep_json = os.path.join("outputs", f"{sel_cm_exp}_s42", "analysis", "evaluation_report.json")
                live_patch_det = None
                if os.path.exists(rep_json):
                    try:
                        with open(rep_json, "r", encoding="utf-8") as fj:
                            rep_data = json.load(fj)
                        live_patch_det = rep_data.get("test_patch_detection") or rep_data.get("valid_patch_detection")
                    except Exception:
                        live_patch_det = None

                if cm_level == "Pixel-Level (13.1M px)":
                    fig_cm_test = plot_confusion_matrix(
                        tn=rec["TN"],
                        fp=rec["FP"],
                        fn=rec["FN"],
                        tp=rec["TP"],
                        title=f"TestData Confusion Matrix ({rec['Model']})",
                        subtitle=f"800 patches (13.1M px) | F1={rec['Test F1']:.4f} | IoU={rec['Test IoU']:.4f}",
                        figsize=(5.2, 4.3),
                        unit="px",
                    )
                    st.pyplot(fig_cm_test, use_container_width=True)
                    plt.close(fig_cm_test)
                    if sel_cm_exp in ("e6_smp_segformer_mitb2_spectral17", "a1_resunet_12ch", "a2_resunet_bce") and not os.path.exists(rep_json):
                        st.caption("Pixel counts derived from exact TestData Precision/Recall (247,531 positive GT pixels); re-run Colab Cell 6 to export raw integers.")
                else:
                    if live_patch_det is not None:
                        fig_pcm = plot_confusion_matrix(
                            tn=live_patch_det["tn"],
                            fp=live_patch_det["fp"],
                            fn=live_patch_det["fn"],
                            tp=live_patch_det["tp"],
                            title=f"Patch-Level Detection Matrix ({rec['Model']})",
                            subtitle=(
                                f"{live_patch_det['n_patches']} patches | Patch F1={live_patch_det['f1']:.4f} | "
                                f"Acc={live_patch_det['accuracy']*100:.2f}%"
                            ),
                            figsize=(5.2, 4.3),
                            unit="patches",
                        )
                        st.pyplot(fig_pcm, use_container_width=True)
                        plt.close(fig_pcm)
                    else:
                        st.info(
                            "Full 800-patch presence/absence counts are populated automatically when "
                            f"`outputs/{sel_cm_exp}_s42/analysis/evaluation_report.json` is exported via Colab Cell 6 "
                            "(~3 min, zero retraining)."
                        )
                        matching_ckpts = [p for p in available_checkpoints if sel_cm_exp in os.path.basename(p).lower()]
                        sample_imgs = sorted(glob.glob(os.path.join("samples", "img", "*.h5")))
                        if matching_ckpts and sample_imgs:
                            if st.button(f"Evaluate Patch Matrix on {len(sample_imgs)} Built-in Samples", key="btn_mini_pm", use_container_width=True):
                                m_obj, m_dev, m_meta = load_model_cached(matching_ckpts[0], "resunet", "all14")
                                thr_u = float(m_meta.get("optimal_threshold", 0.5) or 0.5)
                                p_tp = p_fp = p_fn = p_tn = 0
                                for sip in sample_imgs:
                                    smp = os.path.join("samples", "mask", os.path.basename(sip).replace("image_", "mask_"))
                                    if not os.path.exists(smp):
                                        continue
                                    r_im, r_mk = read_h5_image_and_mask(sip, smp)
                                    out = predict_single_patch(
                                        m_obj, r_im, m_dev,
                                        band_mode=m_meta["band_mode"],
                                        stats_dict=m_meta.get("stats"),
                                        threshold=thr_u,
                                        tta_mode="none",
                                        min_component_pixels=4,
                                    )
                                    gt_has = bool(r_mk.sum() >= 1)
                                    pr_has = bool(out["pred_mask"].sum() >= 4)
                                    if pr_has and gt_has:
                                        p_tp += 1
                                    elif pr_has and not gt_has:
                                        p_fp += 1
                                    elif not pr_has and gt_has:
                                        p_fn += 1
                                    else:
                                        p_tn += 1
                                fig_mini = plot_confusion_matrix(
                                    tn=p_tn, fp=p_fp, fn=p_fn, tp=p_tp,
                                    title=f"Built-in Samples Patch Matrix ({rec['Model']})",
                                    subtitle=f"N={p_tp+p_fp+p_fn+p_tn} real Landslide4Sense patches | Th={thr_u:.2f}",
                                    figsize=(5.0, 4.0),
                                    unit="patches",
                                )
                                st.pyplot(fig_mini, use_container_width=True)
                                plt.close(fig_mini)

    ens_json = "outputs/ensemble_top3/ensemble_report.json"
    if os.path.exists(ens_json):
        try:
            with open(ens_json, "r", encoding="utf-8") as fe:
                ens_data = json.load(fe)
            em = ens_data.get("test_tta_tuned") or ens_data.get("valid_tta_tuned")
            ep = ens_data.get("test_patch_detection") or ens_data.get("valid_patch_detection")
            if em:
                st.markdown("#### Soft-Voting Ensemble Results (`src/ensemble.py`)")
                ec1, ec2, ec3, ec4 = st.columns(4)
                ec1.metric("Ensemble Landslide F1", f"{em['f1']:.4f}")
                ec2.metric("Ensemble Macro F1", f"{em['macro_f1']:.4f}")
                ec3.metric("Pixel Accuracy", f"{em['accuracy']*100:.2f}%")
                ec4.metric("Patch Det F1", f"{ep['f1']:.4f}" if ep else "N/A")
        except Exception:
            pass

    st.markdown("#### Paired Wilcoxon Signed-Rank Statistical Significance")
    sig_csv = "outputs/statistical_significance.csv"
    if os.path.exists(sig_csv):
        st.dataframe(pd.read_csv(sig_csv), use_container_width=True, hide_index=True)
    else:
        st.caption(
            "Verified paired Wilcoxon test on N=536 landslide-positive TestData patches (reference: e3_smp_segformer_mitb2). "
            "Note: Global/Micro F1 weights larger landslide scars proportionally, whereas Delta Mean Patch F1 weights every patch equally."
        )
        st.dataframe(pd.DataFrame(VERIFIED_WILCOXON_RECORDS), use_container_width=True, hide_index=True)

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
    st.markdown(
        """
        <div class="ls-section-header">
            <h2>Dataset, Architectures &amp; Band Specification</h2>
            <span>Ghorbanzadeh et al. (2022), IEEE TGRS</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        - **Primary Reference (Scopus Q1):** Ghorbanzadeh et al. (2022), *Landslide4Sense: Reference Benchmark Data and Deep Learning Models for Landslide Detection*, IEEE TGRS Vol. 60.
        - **4 Model Families:**
          1. **U-Net (Scratch):** 4-level `[32, 64, 128, 256]` + `512` bottleneck (7.77M params).
          2. **ResU-Net (Scratch):** Residual Blocks (`Conv3x3-BN-ReLU-Conv3x3-BN + 1x1 shortcut`, 8.12M params).
          3. **SMP Transfer Learning (`SegFormer MiT-B2`, plus `UnetPlusPlus + ResNet34`):** Pretrained encoders via `segmentation_models_pytorch` with differential learning rate (24.76M params).
          4. **TorchGeo Transfer Learning (`ResNet50 SSL4EO-S12` + U-Net):** ResNet-50 self-supervised on Sentinel-2 multispectral imagery with wavelength-aligned `conv1` adaptation (32.57M params).
        - **Band Modes:**
          - `all14`: 12 Sentinel-2 optical bands (`B1-B12`) + ALOS PALSAR `Slope` & `DEM`.
          - `spectral17`: `all14` + **NDVI**, **NDWI**, and **BSI** (Bare Soil Index).
          - `core11`: Drops 60m atmospheric bands (`B1, B9, B10`).
          - `optical12`: Optical bands only (ablation without `Slope` & `DEM`).
        - **Evaluation Protocol:** Linear LR Warmup + Cosine Annealing, **Test-Time Augmentation (TTA)**, validation-locked **Threshold Tuning**, morphological small-noise filtering, and **Global TP/FP/FN** accumulation on 800 TestData patches.
        """
    )
    band_df = pd.DataFrame({
        "Index": list(range(14)) + [14, 15, 16],
        "Channel": BAND_NAMES_14 + SPECTRAL_INDEX_NAMES,
        "Category": ["Sentinel-2 Optical"] * 12 + ["ALOS PALSAR Topography"] * 2 + ["Engineered Spectral Index (spectral17)"] * 3,
    })
    st.dataframe(band_df, use_container_width=True, hide_index=True)
