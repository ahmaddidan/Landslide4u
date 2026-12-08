"""
Landslide4Sense Semantic Segmentation Workbench (Streamlit + Streamlit Community Cloud).

Editorial Obsidian & Warm Cream UI (antislop-ui compliant):
- Palette (R-29): Obsidian ink (#0F1012), warm paper cream (#F6F4EF), gallery white (#FFFFFF),
  warm hairline border (#E6E2D8), and terracotta earth-observation accent (#B84A27).
- Typography (R-06): Plus Jakarta Sans (headings/UI), Outfit (tabular numerals), JetBrains Mono (telemetry).
- Dials: ENERGY 2 (Balanced) | RHYTHM 2 (Asymmetric hero stage + structured grids) | MOTION 1 (Hover only).
- Hard Gates: Zero em dashes (R-02), zero decorative emojis (R-04), trained project models only,
  zero dead nav/controls (R-24/R-26), WCAG AA contrast (R-25), verified data only (R-17/C-5).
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
    BAND_NAMES_14,
    SPECTRAL_INDEX_NAMES,
    compute_spectral_indices,
    resolve_split_path,
)
from src.inference import load_model_from_checkpoint, predict_single_patch
from src.metrics import calculate_patch_metrics
from src.analysis import (
    get_rgb_composite,
    get_false_color_composite,
    build_rgb_overlay,
    build_spatial_error_map,
    plot_confusion_matrix,
    plot_multi_model_comparison,
    plot_spatial_error_panel,
)

st.set_page_config(
    page_title="Landslide4Sense: Satellite Segmentation Workbench",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Editorial Obsidian & Warm Cream Stylesheet
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Outfit:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            --ls-bg: #F6F4EF;
            --ls-surface: #FFFFFF;
            --ls-surface-tint: #F5F3ED;
            --ls-obsidian: #0F1012;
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

        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            max-width: 1360px;
        }

        /* Sidebar shell */
        section[data-testid="stSidebar"] {
            background-color: var(--ls-surface);
            border-right: 1px solid var(--ls-border);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.15rem;
        }
        .ls-side-brand {
            font-family: var(--ls-font-sans);
            font-size: 17px;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: var(--ls-ink);
            margin-bottom: 2px;
        }
        .ls-side-note {
            font-size: 12px;
            color: var(--ls-ink-soft);
            line-height: 1.45;
            margin-bottom: 10px;
        }
        .ls-side-group {
            font-family: var(--ls-font-mono);
            font-size: 10.5px;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--ls-ink-muted);
            margin: 14px 0 6px 0;
            padding-bottom: 5px;
            border-bottom: 1px solid var(--ls-border);
        }
        .ls-side-spec {
            background-color: var(--ls-surface-tint);
            border: 1px solid var(--ls-border);
            border-radius: 10px;
            padding: 9px 11px;
            margin-top: 6px;
            font-family: var(--ls-font-mono);
            font-size: 11px;
            color: var(--ls-ink);
            line-height: 1.55;
            font-variant-numeric: tabular-nums;
        }
        .ls-side-spec strong {
            color: var(--ls-ink-muted);
            font-weight: 500;
        }

        /* Editorial Obsidian Hero Masthead */
        .ls-masthead {
            background-color: var(--ls-obsidian);
            color: #FFFFFF;
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 18px;
            padding: 22px 26px 18px 26px;
            margin-bottom: 16px;
            box-shadow: 0 18px 40px -26px rgba(15, 16, 18, 0.45);
        }
        .ls-mast-top {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 14px;
        }
        .ls-title {
            font-family: var(--ls-font-sans);
            font-size: clamp(23px, 2.7vw, 32px);
            font-weight: 700;
            letter-spacing: -0.035em;
            line-height: 1.12;
            color: #FFFFFF;
            margin: 0 0 6px 0;
        }
        .ls-subtitle {
            font-family: var(--ls-font-sans);
            font-size: 13.5px;
            font-weight: 400;
            color: rgba(255, 255, 255, 0.78);
            margin: 0;
            max-width: 740px;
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
            font-size: 11.5px;
            color: #FFFFFF;
            white-space: nowrap;
        }
        .ls-dot-live {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: var(--ls-signal-ok);
            display: inline-block;
            flex-shrink: 0;
        }
        .ls-telemetry-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 8px 22px;
            margin-top: 16px;
            padding-top: 12px;
            border-top: 1px solid rgba(255, 255, 255, 0.10);
            font-family: var(--ls-font-mono);
            font-size: 11.5px;
            color: rgba(255, 255, 255, 0.90);
            font-variant-numeric: tabular-nums;
        }
        .ls-telemetry-bar span strong {
            color: rgba(255, 255, 255, 0.56);
            font-weight: 500;
            margin-right: 6px;
        }

        /* Gallery Cards on Warm Cream Canvas */
        .ls-card {
            background-color: var(--ls-surface);
            border: 1px solid var(--ls-border);
            border-radius: 16px;
            padding: 16px 18px;
            margin-bottom: 12px;
            box-shadow: 0 1px 2px rgba(17, 17, 17, 0.04), 0 12px 28px -22px rgba(17, 17, 17, 0.10);
        }
        .ls-card-head {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 4px 10px;
            margin-bottom: 11px;
        }
        .ls-card-title {
            font-family: var(--ls-font-sans);
            font-size: 14.5px;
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
            padding-bottom: 12px;
            margin-bottom: 12px;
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
            font-size: clamp(22px, 2.05vw, 30px);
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
            margin-top: 3px;
            font-variant-numeric: tabular-nums;
        }

        .ls-stat-list {
            display: flex;
            flex-direction: column;
            gap: 7px;
            font-size: 12.5px;
        }
        .ls-stat-item {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 3px 10px;
            padding: 7px 10px;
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

        /* Benchmark Highlight Strip (asymmetric emphasis: champion vs supporting) */
        .ls-highlight-grid {
            display: grid;
            grid-template-columns: 1.35fr 1fr 1fr 1fr;
            gap: 12px;
            margin-bottom: 14px;
        }
        .ls-hl-card {
            background-color: var(--ls-surface);
            border: 1px solid var(--ls-border);
            border-radius: 14px;
            padding: 14px 16px;
        }
        .ls-hl-card.primary {
            background-color: var(--ls-obsidian);
            color: #FFFFFF;
            border-color: rgba(255, 255, 255, 0.12);
        }
        .ls-hl-card.primary .ls-metric-label { color: rgba(255, 255, 255, 0.62); }
        .ls-hl-card.primary .ls-metric-big { color: #FFFFFF; }
        .ls-hl-card.primary .ls-metric-sub { color: rgba(255, 255, 255, 0.78); }

        /* Comparison Takeaway Strip */
        .ls-takeaway {
            background-color: var(--ls-surface);
            border: 1px solid var(--ls-border-strong);
            border-left: 3px solid var(--ls-accent);
            border-radius: 10px;
            padding: 10px 14px;
            margin: 10px 0 14px 0;
            font-size: 13px;
            color: var(--ls-ink);
            line-height: 1.5;
        }

        /* Legend Key Strip */
        .ls-legend-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 14px;
            background-color: var(--ls-surface-tint);
            border: 1px solid var(--ls-border);
            border-radius: 10px;
            padding: 8px 13px;
            font-size: 12px;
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
            flex-wrap: wrap;
            gap: 6px 14px;
            margin: 18px 0 11px 0;
            padding-bottom: 7px;
            border-bottom: 1px solid var(--ls-border);
        }
        .ls-section-header h2 {
            font-family: var(--ls-font-sans);
            font-size: 17.5px;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: var(--ls-ink);
            margin: 0;
        }
        .ls-section-header span {
            font-family: var(--ls-font-mono);
            font-size: 11.5px;
            color: var(--ls-ink-muted);
        }

        /* Tabs & interactive focus accessibility */
        button[data-baseweb="tab"] {
            font-family: var(--ls-font-sans) !important;
            font-weight: 600 !important;
            font-size: 13.5px !important;
            color: var(--ls-ink-soft) !important;
            cursor: pointer !important;
            padding: 9px 15px !important;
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
        button, [role="tab"], [role="radio"], [role="option"] {
            cursor: pointer;
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                transition-duration: 0.01ms !important;
                animation-duration: 0.01ms !important;
            }
        }
        @media (max-width: 960px) {
            .ls-highlight-grid {
                grid-template-columns: 1fr 1fr;
            }
        }
        @media (max-width: 680px) {
            .ls-masthead {
                padding: 16px;
                border-radius: 14px;
            }
            .ls-highlight-grid,
            .ls-hero-metric-row {
                grid-template-columns: 1fr;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_HF_MODEL_REPO = "ahmaddidan/landslide4u-models"

# Official verified TestData (800 patches, Seed 42, TTA d4_4x) catalog of the 8 trained models
# Ordered strictly by verified TestData F1-Score so the #1 champion (E3) loads first.
VERIFIED_BENCHMARK_RECORDS = [
    {
        "Experiment": "e3_smp_segformer_mitb2",
        "Code": "E3",
        "Label": "E3: SegFormer MiT-B2 (14ch, TL) [Best]",
        "GridLabel": "E3: SegFormer MiT-B2\n(all14, TL)",
        "Model": "SMP SegFormer MiT-B2",
        "Type": "Transfer Learning",
        "Band Mode": "all14 (14ch)",
        "Params (M)": 24.76,
        "Latency (ms)": 36.23,
        "Threshold": 0.70,
        "Val F1": 0.6974,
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
        "Code": "E6",
        "Label": "E6: SegFormer MiT-B2 (17ch, TL)",
        "GridLabel": "E6: SegFormer MiT-B2\n(spectral17, TL)",
        "Model": "SMP SegFormer MiT-B2 + Spectral17",
        "Type": "Transfer Learning",
        "Band Mode": "spectral17 (17ch)",
        "Params (M)": 24.77,
        "Latency (ms)": 31.15,
        "Threshold": 0.65,
        "Val F1": 0.6723,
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
        "Code": "E5",
        "Label": "E5: ResU-Net (17ch, Scratch)",
        "GridLabel": "E5: ResU-Net\n(spectral17, scratch)",
        "Model": "ResU-Net + Spectral Indices",
        "Type": "From Scratch",
        "Band Mode": "spectral17 (17ch)",
        "Params (M)": 8.12,
        "Latency (ms)": 6.11,
        "Threshold": 0.75,
        "Val F1": 0.6825,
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
        "Code": "E2",
        "Label": "E2: ResU-Net (14ch, Scratch)",
        "GridLabel": "E2: ResU-Net\n(all14, scratch)",
        "Model": "ResU-Net (Scratch)",
        "Type": "From Scratch",
        "Band Mode": "all14 (14ch)",
        "Params (M)": 8.12,
        "Latency (ms)": 7.45,
        "Threshold": 0.85,
        "Val F1": 0.7060,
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
        "Code": "A2",
        "Label": "A2: ResU-Net BCE-only (14ch, Ablation)",
        "GridLabel": "A2: ResU-Net\n(all14, BCE-only)",
        "Model": "ResU-Net (Ablation: BCE-only)",
        "Type": "From Scratch",
        "Band Mode": "all14 (14ch)",
        "Params (M)": 8.12,
        "Latency (ms)": 6.11,
        "Threshold": 0.50,
        "Val F1": 0.6743,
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
        "Code": "E4",
        "Label": "E4: TorchGeo SSL4EO ResNet50 (14ch, TL)",
        "GridLabel": "E4: TorchGeo SSL4EO\n(all14, TL)",
        "Model": "TorchGeo SSL4EO-S12 ResNet50-UNet",
        "Type": "Transfer Learning",
        "Band Mode": "all14 (14ch)",
        "Params (M)": 32.57,
        "Latency (ms)": 11.72,
        "Threshold": 0.30,
        "Val F1": 0.6642,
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
        "Code": "A1",
        "Label": "A1: ResU-Net No DEM/Slope (12ch, Ablation)",
        "GridLabel": "A1: ResU-Net\n(12ch, no DEM/Slope)",
        "Model": "ResU-Net (Ablation: No DEM/Slope)",
        "Type": "From Scratch",
        "Band Mode": "optical12 (12ch)",
        "Params (M)": 8.12,
        "Latency (ms)": 6.01,
        "Threshold": 0.30,
        "Val F1": 0.6445,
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
        "Code": "E1",
        "Label": "E1: U-Net Baseline (14ch, Scratch)",
        "GridLabel": "E1: U-Net\n(all14, scratch)",
        "Model": "U-Net (Baseline Scratch)",
        "Type": "From Scratch",
        "Band Mode": "all14 (14ch)",
        "Params (M)": 7.77,
        "Latency (ms)": 4.49,
        "Threshold": 0.60,
        "Val F1": 0.6546,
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

RECORD_BY_EXP = {r["Experiment"]: r for r in VERIFIED_BENCHMARK_RECORDS}

ALL8_CANONICAL_ORDER = [
    "e1_unet",
    "e2_resunet",
    "e3_smp_segformer_mitb2",
    "e4_torchgeo_ssl4eo_unet",
    "e5_resunet_spectral17",
    "e6_smp_segformer_mitb2_spectral17",
    "a1_resunet_12ch",
    "a2_resunet_bce",
]

RESEARCH_GROUPS = {
    "arch_14ch": {
        "label": "1. Architecture Comparison (14ch: E1 vs E2 vs E3 vs E4)",
        "file": "assets/comparisons/hero_group_arch_14ch_test636.png",
        "keys": ["e1_unet", "e2_resunet", "e3_smp_segformer_mitb2", "e4_torchgeo_ssl4eo_unet"],
        "takeaway": (
            "Compares all 4 model families on identical 14-channel input (all14). On 800 TestData patches, "
            "residual skip connections lift F1 by +3.68% (E2 0.6538 vs E1 0.6170), and Vision Transformer "
            "transfer learning (E3 SegFormer MiT-B2) reaches the top score of 0.6865 (+6.95% over U-Net)."
        ),
    },
    "spectral_17ch": {
        "label": "2. Spectral Index Effect (14ch vs 17ch: E2 vs E5, E3 vs E6)",
        "file": "assets/comparisons/hero_group_spectral_17ch_test636.png",
        "keys": ["e2_resunet", "e5_resunet_spectral17", "e3_smp_segformer_mitb2", "e6_smp_segformer_mitb2_spectral17"],
        "takeaway": (
            "Tests adding NDVI, NDWI, and BSI (17ch). For scratch CNN (ResU-Net), spectral17 raises Test F1 "
            "(0.6538 to 0.6559) and cuts False Positives by nearly 40% (highest Precision: 0.6859). For pretrained "
            "SegFormer, raw 14ch (0.6865) slightly beats 17ch (0.6657) because self-attention already captures band ratios."
        ),
    },
    "ablation": {
        "label": "3. Ablation Study (E2 Full vs A1 No DEM/Slope vs A2 BCE-only)",
        "file": "assets/comparisons/hero_group_ablation_test636.png",
        "keys": ["e2_resunet", "a1_resunet_12ch", "a2_resunet_bce"],
        "takeaway": (
            "Isolates the contribution of topography and Dice loss against E2 ResU-Net (0.6538). Removing ALOS PALSAR "
            "DEM and Slope (A1) drops Test F1 by -3.58% to 0.6180 (Wilcoxon p=0.000000). Removing Batch Dice Loss (A2) "
            "drops Recall by -7.05% (0.7179 to 0.6474) on minority landslide pixels."
        ),
    },
}

SHOWCASE_HERO_PATCHES = [
    ("test_636_best", "TestData #636: Clear Scar (6.14 Ha, Best Case)"),
    ("test_165_large", "TestData #165: Large Landslide Event (19.53 Ha)"),
    ("valid_3_moderate", "ValidData #3: Moderate Complexity (9.17 Ha)"),
    ("test_788_hard", "TestData #788: Subtle Scar (1.37 Ha, Hard Failure Case)"),
]

VERIFIED_WILCOXON_RECORDS = [
    {"Reference (Best)": "E3 (SegFormer 14ch)", "Compared Model": "E6 (SegFormer 17ch)", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0073, "Wilcoxon p-value": 0.000175, "Significant (p<0.05)": "Yes"},
    {"Reference (Best)": "E3 (SegFormer 14ch)", "Compared Model": "E5 (ResU-Net 17ch)", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0258, "Wilcoxon p-value": 0.000001, "Significant (p<0.05)": "Yes"},
    {"Reference (Best)": "E3 (SegFormer 14ch)", "Compared Model": "E2 (ResU-Net 14ch)", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0143, "Wilcoxon p-value": 0.695362, "Significant (p<0.05)": "No"},
    {"Reference (Best)": "E3 (SegFormer 14ch)", "Compared Model": "A2 (ResU-Net BCE-only)", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0067, "Wilcoxon p-value": 0.115056, "Significant (p<0.05)": "No"},
    {"Reference (Best)": "E3 (SegFormer 14ch)", "Compared Model": "E4 (TorchGeo SSL4EO)", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0340, "Wilcoxon p-value": 0.000058, "Significant (p<0.05)": "Yes"},
    {"Reference (Best)": "E3 (SegFormer 14ch)", "Compared Model": "A1 (ResU-Net No DEM/Slope)", "Positive Patches (N)": 536, "Delta Mean Patch F1": 0.1027, "Wilcoxon p-value": 0.000000, "Significant (p<0.05)": "Yes"},
    {"Reference (Best)": "E3 (SegFormer 14ch)", "Compared Model": "E1 (U-Net Baseline)", "Positive Patches (N)": 536, "Delta Mean Patch F1": 0.0022, "Wilcoxon p-value": 0.915538, "Significant (p<0.05)": "No"},
]

SAMPLE_ORDER = [
    "image_test_636.h5",
    "image_test_165.h5",
    "image_3.h5",
    "image_6.h5",
    "image_4.h5",
    "image_test_788.h5",
]
SAMPLE_LABELS = {
    "image_test_636.h5": "TestData #636: Clear Scar (6.14 Ha)",
    "image_test_165.h5": "TestData #165: Large Event (19.53 Ha)",
    "image_3.h5": "ValidData #3: Moderate (9.17 Ha)",
    "image_6.h5": "ValidData #6: Moderate (9.73 Ha)",
    "image_4.h5": "ValidData #4: Hard Case (4.30 Ha)",
    "image_test_788.h5": "TestData #788: Failure Case (1.37 Ha)",
}


def compute_macro_and_acc(rec: dict) -> tuple:
    tn, fp, fn, tp = rec["TN"], rec["FP"], rec["FN"], rec["TP"]
    f1_bg = (2.0 * tn) / (2.0 * tn + fp + fn)
    macro_f1 = round(0.5 * (rec["Test F1"] + f1_bg), 4)
    pix_acc = round(((tp + tn) / (tp + tn + fp + fn)) * 100.0, 2)
    return macro_f1, pix_acc


def resolve_project_checkpoints() -> dict:
    """
    Maps each official trained experiment key (ordered by verified Test F1) to its
    local `.pt` file inside `weights/` or `outputs/`. Excludes uninitialized/external models.
    """
    found = {}
    for rec in VERIFIED_BENCHMARK_RECORDS:
        exp_key = rec["Experiment"]
        candidates = [
            os.path.join("weights", f"{exp_key}_s42_best.pt"),
            os.path.join("outputs", f"{exp_key}_s42", "best_model.pt"),
            os.path.join("outputs", "checkpoints", f"{exp_key}_best.pt"),
        ]
        for path in candidates:
            if os.path.exists(path):
                found[exp_key] = os.path.normpath(path).replace("\\", "/")
                break
    return found


def has_local_dataset() -> bool:
    for split_opt in ("ValidData", "TrainData", "TestData"):
        split_dir = resolve_split_path("data", split_opt)
        img_dir = os.path.join(split_dir, "img")
        if os.path.exists(img_dir) and glob.glob(os.path.join(img_dir, "*.h5")):
            return True
    return False


@st.cache_resource(show_spinner="Syncing trained checkpoints from Hugging Face Hub...")
def sync_hf_hub_checkpoints():
    """
    Auto-downloads the project's public trained `.pt` checkpoints into `weights/` once
    per session from Hugging Face Model Hub (`HF_MODEL_REPO` or `DEFAULT_HF_MODEL_REPO`).
    """
    repo_id = ""
    try:
        repo_id = str(st.secrets.get("HF_MODEL_REPO", "")).strip()
    except Exception:
        repo_id = ""
    if not repo_id:
        repo_id = os.environ.get("HF_MODEL_REPO", "").strip() or DEFAULT_HF_MODEL_REPO
    if not repo_id:
        return None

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
        return None
    except Exception as exc:
        return str(exc)


@st.cache_resource(max_entries=2, show_spinner="Loading trained segmentation model...")
def load_model_cached(checkpoint_path: str):
    gc.collect()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_model_from_checkpoint(checkpoint_path=checkpoint_path, device=device)
    if meta.get("stats") is None:
        for sp in [
            f"outputs/channel_stats_{meta['band_mode']}.json",
            "outputs/channel_stats.json",
        ]:
            if os.path.exists(sp):
                with open(sp, "r", encoding="utf-8") as f:
                    meta["stats"] = json.load(f)
                break
    return model, device, meta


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
            "Upload an optional ground truth mask to compute F1, IoU, and TP/FP/FN error maps."
        )

    fp, fn = pm["fp"], pm["fn"]
    if pm["f1"] >= 0.75:
        quality = "Strong spatial agreement with ground truth."
    elif pm["f1"] >= 0.50:
        quality = "Moderate overlap with ground truth boundaries."
    else:
        quality = "Low overlap on this challenging patch."

    if fp > max(10, int(fn * 1.5)):
        behavior = (
            f"Model flags extra surrounding terrain ({fp:,} FP vs {fn:,} FN). "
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
    ax.set_title(title, fontsize=9.8, fontweight="bold", color="#111111", pad=7)
    ax.axis("off")
    if colorbar:
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=8, colors="#525252")
    plt.tight_layout(pad=0.55)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def run_sequential_hero_figure(
    exp_keys: list,
    ckpt_map: dict,
    raw_img: np.ndarray,
    gt_mask,
    title: str,
    tta_mode: str,
    min_pixels: int,
    max_cols: int = 5,
) -> tuple:
    """
    Loads one checkpoint at a time, evaluates on `raw_img`, immediately frees memory,
    and returns `(png_bytes, summary_df)` for safe live multi-model hero comparisons.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preds = []
    rows = []
    prog = st.progress(0.0, text="Running sequential model inference...")

    valid_keys = [k for k in exp_keys if k in ckpt_map]
    for i, ek in enumerate(valid_keys):
        rec = RECORD_BY_EXP[ek]
        prog.progress((i) / max(1, len(valid_keys)), text=f"Evaluating {rec['Code']}: {rec['Model']} ({i+1}/{len(valid_keys)})...")
        m_obj, m_meta = load_model_from_checkpoint(ckpt_map[ek], device=device)
        thr_u = float(m_meta.get("optimal_threshold", rec["Threshold"]) or rec["Threshold"])
        out = predict_single_patch(
            model=m_obj,
            raw_img_14ch=raw_img,
            device=device,
            band_mode=m_meta["band_mode"],
            stats_dict=m_meta.get("stats"),
            threshold=thr_u,
            tta_mode=tta_mode,
            min_component_pixels=min_pixels,
        )
        preds.append({
            "name": rec["GridLabel"],
            "pred_mask": out["pred_mask"],
            "threshold": thr_u,
        })
        if gt_mask is not None:
            pm = calculate_patch_metrics(out["pred_mask"], gt_mask)
            rows.append({
                "Code": rec["Code"],
                "Model": rec["Model"],
                "Band Mode": rec["Band Mode"],
                "Threshold": round(thr_u, 2),
                "Patch F1": round(pm["f1"], 4),
                "Macro F1": round(pm["macro_f1"], 4),
                "Patch IoU": round(pm["iou"], 4),
                "Precision": round(pm["precision"], 4),
                "Recall": round(pm["recall"], 4),
                "Pred Area (Ha)": round(out["area_info"]["area_hectares"], 2),
            })
        else:
            rows.append({
                "Code": rec["Code"],
                "Model": rec["Model"],
                "Band Mode": rec["Band Mode"],
                "Threshold": round(thr_u, 2),
                "Pred Pixels": out["area_info"]["landslide_pixels"],
                "Pred Area (Ha)": round(out["area_info"]["area_hectares"], 2),
            })
        del m_obj
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    prog.progress(1.0, text="Rendering high-resolution hero comparison figure...")
    fig = plot_multi_model_comparison(
        raw_img_14ch=raw_img,
        gt_mask=gt_mask,
        model_predictions=preds,
        title=title,
        max_cols=max_cols,
        dpi=200,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    prog.empty()

    df_out = pd.DataFrame(rows)
    if "Patch F1" in df_out.columns:
        df_out = df_out.sort_values("Patch F1", ascending=False).reset_index(drop=True)
    return buf.getvalue(), df_out


# Sync official trained checkpoints from Hugging Face Hub once per session
sync_err = sync_hf_hub_checkpoints()
checkpoint_map = resolve_project_checkpoints()
available_exp_keys = list(checkpoint_map.keys())

# ----------------- SIDEBAR CONTROLS (TRAINED MODELS ONLY) -----------------
st.sidebar.markdown('<div class="ls-side-brand">Landslide4Sense</div>', unsafe_allow_html=True)
st.sidebar.markdown(
    '<div class="ls-side-note">Multi-model satellite landslide segmentation workbench (8 trained checkpoints).</div>',
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="ls-side-group">1. Trained Model</div>', unsafe_allow_html=True)
if not available_exp_keys:
    st.error(
        "Trained project checkpoints are not available locally yet. "
        f"Verify internet access to Hugging Face Hub (`{DEFAULT_HF_MODEL_REPO}`) or place `.pt` files inside `weights/`."
    )
    if sync_err:
        st.caption(f"Sync error detail: {sync_err}")
    if st.button("Retry Checkpoint Sync"):
        sync_hf_hub_checkpoints.clear()
        st.rerun()
    st.stop()

selected_exp_key = st.sidebar.selectbox(
    "Select Model:",
    available_exp_keys,
    index=0,
    format_func=lambda k: RECORD_BY_EXP[k]["Label"],
    help="Only the 8 official models trained for this project are listed, ranked by verified TestData F1.",
)
sel_rec = RECORD_BY_EXP[selected_exp_key]
sel_macro_f1, sel_pix_acc = compute_macro_and_acc(sel_rec)
st.sidebar.markdown(
    f"""
    <div class="ls-side-spec">
        <strong>TYPE</strong> {sel_rec['Type']}<br>
        <strong>BANDS</strong> {sel_rec['Band Mode']} &middot; <strong>PARAMS</strong> {sel_rec['Params (M)']:.2f}M<br>
        <strong>TEST F1</strong> {sel_rec['Test F1']:.4f} &middot; <strong>MACRO F1</strong> {sel_macro_f1:.4f}<br>
        <strong>TEST IoU</strong> {sel_rec['Test IoU']:.4f} &middot; <strong>ACC</strong> {sel_pix_acc:.2f}%
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="ls-side-group">2. Inference Controls</div>', unsafe_allow_html=True)
tta_mode = st.sidebar.segmented_control(
    "Test-Time Augmentation (TTA):",
    options=["none", "d4_4x", "d4_8x"],
    default="d4_4x",
    help="Averages sigmoid probabilities across spatial flips and 90-degree rotations.",
) or "d4_4x"

checkpoint_path = checkpoint_map[selected_exp_key]
model, device, model_meta = load_model_cached(checkpoint_path)
default_thr = float(model_meta.get("optimal_threshold", sel_rec["Threshold"]) or sel_rec["Threshold"])

threshold = st.sidebar.slider(
    "Confidence Threshold:",
    min_value=0.10,
    max_value=0.90,
    value=min(0.90, max(0.10, round(default_thr, 2))),
    step=0.05,
    key=f"thr_{selected_exp_key}",
    help="Defaults automatically to each model's locked optimal validation threshold (t*).",
)

min_component_pixels = st.sidebar.slider(
    "Noise Filter (Min Pixels):",
    min_value=0,
    max_value=25,
    value=4,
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
sample_short = "None"

if input_mode == "Built-in Real Samples (samples/)":
    img_dir = os.path.join("samples", "img")
    mask_dir = os.path.join("samples", "mask")
    img_files = sorted(glob.glob(os.path.join(img_dir, "*.h5"))) if os.path.exists(img_dir) else []
    if img_files:
        basenames = sorted(
            [os.path.basename(p) for p in img_files],
            key=lambda fn: (SAMPLE_ORDER.index(fn) if fn in SAMPLE_ORDER else len(SAMPLE_ORDER), fn),
        )
        chosen = st.sidebar.selectbox(
            "Select Landslide4Sense Patch:",
            basenames,
            format_func=lambda fn: SAMPLE_LABELS.get(fn, fn),
        )
        img_p = os.path.join(img_dir, chosen)
        mask_p = os.path.join(mask_dir, chosen.replace("image_", "mask_"))
        raw_img, gt_mask = read_h5_image_and_mask(img_p, mask_p if os.path.exists(mask_p) else None)
        sample_name = f"samples/{chosen}"
        sample_short = SAMPLE_LABELS.get(chosen, chosen)
    else:
        st.sidebar.info("No built-in patches found in samples/. Switch to Upload .h5 File.")
elif input_mode == "Local Dataset Folder (data/)":
    split_opt = st.sidebar.selectbox("Dataset Split:", ["TestData", "ValidData", "TrainData"])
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
        sample_short = f"{split_opt}: {chosen}"
    else:
        st.sidebar.info(f"No .h5 files found in {img_dir}.")
else:
    up_img = st.sidebar.file_uploader("Upload Image Patch (image_*.h5):", type=["h5"])
    up_mask = st.sidebar.file_uploader("Upload Ground Truth Mask (mask_*.h5, optional):", type=["h5"])
    if up_img is not None:
        raw_img, gt_mask = read_h5_image_and_mask(up_img, up_mask)
        sample_name = f"Upload: {up_img.name}"
        sample_short = up_img.name

# ----------------- EDITORIAL OBSIDIAN MASTHEAD -----------------
morph_txt = f">={min_component_pixels}px" if min_component_pixels > 1 else "OFF"
st.markdown(
    f"""
    <div class="ls-masthead">
        <div class="ls-mast-top">
            <div>
                <h1 class="ls-title">Landslide4Sense Detection</h1>
                <p class="ls-subtitle">
                    Pixel-level landslide semantic segmentation on Sentinel-2 multispectral imagery and
                    ALOS PALSAR topography across 8 trained experiments (U-Net, ResU-Net, SegFormer MiT-B2, TorchGeo SSL4EO-S12).
                </p>
            </div>
            <div class="ls-status-pill">
                <span class="ls-dot-live"></span>
                <span>{len(available_exp_keys)} Trained Models Ready</span>
            </div>
        </div>
        <div class="ls-telemetry-bar">
            <span><strong>ACTIVE</strong>{sel_rec['Code']} ({sel_rec['Model']})</span>
            <span><strong>CATEGORY</strong>{sel_rec['Type']}</span>
            <span><strong>BANDS</strong>{sel_rec['Band Mode']}</span>
            <span><strong>TTA</strong>{tta_mode}</span>
            <span><strong>THRESHOLD</strong>{threshold:.2f}</span>
            <span><strong>NOISE FILTER</strong>{morph_txt}</span>
            <span><strong>PATCH</strong>{sample_name}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------- MAIN WORKSPACE TABS -----------------
tab_infer, tab_compare, tab_bench, tab_docs = st.tabs([
    "Segmentation & Diagnostics",
    "Hero Model Comparison",
    "Benchmark & Significance",
    "Methodology & References",
])

# ================= TAB 1: SINGLE-MODEL SEGMENTATION =================
with tab_infer:
    if raw_img is None:
        st.info(
            "No satellite patch is loaded yet. Select a built-in Landslide4Sense patch or upload an .h5 file "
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
                        ax_e.set_title("Spatial Error Map (TP / FP / FN)", fontsize=9.8, fontweight="bold", color="#111111", pad=7)
                        handles = [
                            mpatches.Patch(color=(0.10, 0.92, 0.25), label=f"TP ({pm_vis['tp']:,})"),
                            mpatches.Patch(color=(0.96, 0.15, 0.15), label=f"FP ({pm_vis['fp']:,})"),
                            mpatches.Patch(color=(1.00, 0.86, 0.05), label=f"FN ({pm_vis['fn']:,})"),
                        ]
                        ax_e.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.90)
                        ax_e.axis("off")
                        plt.tight_layout(pad=0.55)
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
                    render_image_figure(
                        build_spatial_error_map(rgb_vis, gt_mask, pred_mask),
                        f"{sel_rec['Code']}: Spatial Error Map (TP / FP / FN)",
                        figsize=(6.0, 6.0),
                    )
                elif active_view == "Confusion Matrix" and gt_mask is not None:
                    pm_cm = calculate_patch_metrics(pred_mask, gt_mask)
                    fig_cm = plot_confusion_matrix(
                        tn=pm_cm["tn"],
                        fp=pm_cm["fp"],
                        fn=pm_cm["fn"],
                        tp=pm_cm["tp"],
                        title=f"Patch Pixel Confusion Matrix ({sample_short})",
                        subtitle=f"{sel_rec['Code']}: {sel_rec['Model']} | Th={threshold:.2f} | F1={pm_cm['f1']:.4f}",
                        figsize=(6.0, 4.9),
                        unit="px",
                    )
                    st.pyplot(fig_cm, use_container_width=True)
                    plt.close(fig_cm)
                elif active_view == "Prediction Overlay":
                    render_image_figure(
                        build_rgb_overlay(rgb_vis, pred_mask),
                        f"RGB + Prediction Overlay (Th={threshold:.2f})",
                        figsize=(6.0, 6.0),
                    )
                else:
                    render_image_figure(
                        prob_map,
                        "Probability Heatmap [0-1]",
                        cmap="inferno",
                        vmin=0,
                        vmax=1,
                        colorbar=True,
                        figsize=(6.0, 6.0),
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
                                <div class="ls-metric-label">Landslide F1</div>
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
                            <div class="ls-stat-item"><span class="k">TP / FP / FN</span><span class="v">{pm['tp']:,} / {pm['fp']:,} / {pm['fn']:,}</span></div>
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
                        <p style="font-size:12.5px;color:#525252;margin:0;line-height:1.55;">{plain_text}</p>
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
                        <p style="font-size:12.5px;color:#525252;margin:0;line-height:1.55;">{plain_text}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            buf_png = io.BytesIO()
            fig_exp = plot_spatial_error_panel(
                raw_img_14ch=raw_img,
                gt_mask=gt_mask,
                prob_map=prob_map,
                pred_mask=pred_mask,
                title=f"{sample_short} | {sel_rec['Code']}: {sel_rec['Model']} ({sel_rec['Band Mode']}) | TTA={tta_mode} | Th={threshold:.2f}",
                threshold=threshold,
            )
            fig_exp.savefig(buf_png, format="png", dpi=200, bbox_inches="tight")
            plt.close(fig_exp)
            safe_stem = sample_name.replace("/", "_").replace(":", "").replace(" ", "_").replace(".h5", "")
            st.download_button(
                label="Download 5-Panel Diagnostic PNG",
                data=buf_png.getvalue(),
                file_name=f"landslide4sense_{selected_exp_key}_{safe_stem}.png",
                mime="image/png",
                use_container_width=True,
            )

            with st.container(border=True):
                render_image_figure(rgb_vis, "Reference: True Color RGB (B4-B3-B2)", figsize=(4.0, 3.2))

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

# ================= TAB 2: HERO MODEL COMPARISON =================
with tab_compare:
    st.markdown(
        """
        <div class="ls-section-header">
            <h2>Qualitative Hero Model Comparison</h2>
            <span>RGB | Ground Truth | TP/FP/FN Error Maps across all 8 models</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cmp_mode = st.segmented_control(
        "Comparison Mode:",
        options=["All 8 Models (2x5 Hero)", "Research Groups", "Head-to-Head (2 Models)"],
        default="All 8 Models (2x5 Hero)",
        label_visibility="collapsed",
    ) or "All 8 Models (2x5 Hero)"

    hero_meta_path = os.path.join("assets", "comparisons", "hero_metrics_summary.json")
    hero_meta = {}
    if os.path.exists(hero_meta_path):
        try:
            with open(hero_meta_path, "r", encoding="utf-8") as fh:
                hero_meta = json.load(fh)
        except Exception:
            hero_meta = {}

    if cmp_mode == "All 8 Models (2x5 Hero)":
        sel_col, btn_col = st.columns([2.2, 1.0], gap="medium")
        with sel_col:
            patch_slug = st.selectbox(
                "Pre-Rendered Showcase Patch (Instant, Zero Extra RAM):",
                [s for s, _ in SHOWCASE_HERO_PATCHES],
                format_func=lambda s: dict(SHOWCASE_HERO_PATCHES)[s],
            )
        png_path = os.path.join("assets", "comparisons", f"hero_all8_{patch_slug}.png")

        if os.path.exists(png_path):
            with open(png_path, "rb") as fimg:
                png_bytes = fimg.read()
            with btn_col:
                st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
                st.download_button(
                    label="Download All-8 Hero PNG",
                    data=png_bytes,
                    file_name=f"hero_all8_{patch_slug}.png",
                    mime="image/png",
                    use_container_width=True,
                )
            with st.container(border=True):
                st.image(png_bytes, use_container_width=True)

            if patch_slug in hero_meta:
                m_dict = hero_meta[patch_slug]["models"]
                tbl_rows = []
                for ek in ALL8_CANONICAL_ORDER:
                    if ek in m_dict:
                        r = RECORD_BY_EXP[ek]
                        mm = m_dict[ek]
                        tbl_rows.append({
                            "Code": r["Code"],
                            "Model": r["Model"],
                            "Type": r["Type"],
                            "Band Mode": r["Band Mode"],
                            "t*": mm["threshold"],
                            "Patch F1": mm["f1"],
                            "Macro F1": mm["macro_f1"],
                            "Patch IoU": mm["iou"],
                            "Precision": mm["precision"],
                            "Recall": mm["recall"],
                            "Pred Area (Ha)": mm["pred_area_ha"],
                            "GT Area (Ha)": mm["gt_area_ha"],
                        })
                df_pm = pd.DataFrame(tbl_rows).sort_values("Patch F1", ascending=False).reset_index(drop=True)
                st.dataframe(df_pm, use_container_width=True, hide_index=True)
                st.caption(
                    "Note: The terracotta border highlights the highest F1 on this individual patch. "
                    "Single-patch rankings vary by terrain, cloud cover, and scar size; use the full "
                    "800-patch TestData benchmark in Tab 3 for overall model ranking."
                )
        else:
            st.info(
                f"Pre-rendered figure `{png_path}` not found. Run `py -3.10 src/generate_hero_comparisons.py` "
                "or generate a live comparison below."
            )

        with st.expander(f"Generate Live All-8 Hero on Current Sidebar Patch ({sample_short})"):
            st.caption(
                "Evaluates all 8 checkpoints sequentially (one model in memory at a time with gc.collect) "
                "using the active TTA mode and noise filter. Useful for custom uploaded .h5 patches."
            )
            if raw_img is None:
                st.info("Load or upload an .h5 patch in the sidebar first.")
            elif st.button("Run Live All-8 Hero Comparison", key="btn_live_all8"):
                live_png, live_df = run_sequential_hero_figure(
                    exp_keys=ALL8_CANONICAL_ORDER,
                    ckpt_map=checkpoint_map,
                    raw_img=raw_img,
                    gt_mask=gt_mask,
                    title=f"All-8 Models Live Comparison: {sample_short} (TTA={tta_mode}, Morph>={min_component_pixels}px)",
                    tta_mode=tta_mode,
                    min_pixels=min_component_pixels,
                    max_cols=5,
                )
                st.image(live_png, use_container_width=True)
                st.download_button(
                    label="Download Live All-8 Hero PNG",
                    data=live_png,
                    file_name=f"live_hero_all8_{sample_name.replace('/', '_').replace('.h5', '')}.png",
                    mime="image/png",
                )
                st.dataframe(live_df, use_container_width=True, hide_index=True)

    elif cmp_mode == "Research Groups":
        g_col, g_btn = st.columns([2.2, 1.0], gap="medium")
        with g_col:
            grp_key = st.selectbox(
                "Select Academic Comparison Group:",
                list(RESEARCH_GROUPS.keys()),
                format_func=lambda k: RESEARCH_GROUPS[k]["label"],
            )
        grp_info = RESEARCH_GROUPS[grp_key]
        st.markdown(f'<div class="ls-takeaway"><strong>Scientific Takeaway:</strong> {grp_info["takeaway"]}</div>', unsafe_allow_html=True)

        if os.path.exists(grp_info["file"]):
            with open(grp_info["file"], "rb") as fg:
                g_bytes = fg.read()
            with g_btn:
                st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
                st.download_button(
                    label="Download Group Hero PNG",
                    data=g_bytes,
                    file_name=os.path.basename(grp_info["file"]),
                    mime="image/png",
                    use_container_width=True,
                )
            with st.container(border=True):
                st.image(g_bytes, caption="Flagship TestData Patch #636 (Clear Scar, 6.14 Ha, TTA=d4_4x)", use_container_width=True)

        if raw_img is not None:
            if st.button(f"Generate This Group Hero on Sidebar Patch ({sample_short})", key="btn_live_grp"):
                live_g_png, live_g_df = run_sequential_hero_figure(
                    exp_keys=grp_info["keys"],
                    ckpt_map=checkpoint_map,
                    raw_img=raw_img,
                    gt_mask=gt_mask,
                    title=f"{grp_info['label']} on {sample_short} (TTA={tta_mode})",
                    tta_mode=tta_mode,
                    min_pixels=min_component_pixels,
                    max_cols=6,
                )
                st.image(live_g_png, use_container_width=True)
                st.download_button(
                    label="Download Custom Group Hero PNG",
                    data=live_g_png,
                    file_name=f"hero_{grp_key}_{sample_name.replace('/', '_').replace('.h5', '')}.png",
                    mime="image/png",
                )
                st.dataframe(live_g_df, use_container_width=True, hide_index=True)

    else:
        if raw_img is None:
            st.info("Select or upload an .h5 patch from the sidebar to compare two models head-to-head.")
        elif len(available_exp_keys) < 2:
            st.info("At least 2 trained project models are required for head-to-head comparison.")
        else:
            st.caption(
                "Memory guard active (max_entries=2 cached models + gc.collect). Defaults to E3 (Best) vs E1 (Baseline) "
                "using each model's locked optimal validation threshold (t*)."
            )
            default_b = available_exp_keys.index("e1_unet") if "e1_unet" in available_exp_keys else len(available_exp_keys) - 1
            cc1, cc2 = st.columns(2, gap="medium")
            ek_a = cc1.selectbox("Model A:", available_exp_keys, index=0, format_func=lambda k: RECORD_BY_EXP[k]["Label"], key="h2h_a")
            ek_b = cc2.selectbox("Model B:", available_exp_keys, index=default_b, format_func=lambda k: RECORD_BY_EXP[k]["Label"], key="h2h_b")

            rgb_vis = get_rgb_composite(raw_img)
            results_pair = {}
            for ek, slot in [(ek_a, "A"), (ek_b, "B")]:
                m_obj, m_dev, m_meta = load_model_cached(checkpoint_map[ek])
                rec_i = RECORD_BY_EXP[ek]
                thr_u = float(m_meta.get("optimal_threshold", rec_i["Threshold"]) or rec_i["Threshold"])
                r_out = predict_single_patch(
                    m_obj, raw_img, m_dev,
                    band_mode=m_meta["band_mode"],
                    stats_dict=m_meta.get("stats"),
                    threshold=thr_u,
                    tta_mode=tta_mode,
                    min_component_pixels=min_component_pixels,
                )
                pm_i = calculate_patch_metrics(r_out["pred_mask"], gt_mask) if gt_mask is not None else None
                results_pair[slot] = (rec_i, thr_u, r_out, pm_i)

            if gt_mask is not None:
                pm_a, pm_b = results_pair["A"][3], results_pair["B"][3]
                d1, d2, d3, d4 = st.columns(4)
                d1.metric(f"{results_pair['A'][0]['Code']} F1 vs {results_pair['B'][0]['Code']}", f"{pm_a['f1']:.4f}", f"{pm_a['f1']-pm_b['f1']:+.4f}")
                d2.metric(f"{results_pair['A'][0]['Code']} IoU vs {results_pair['B'][0]['Code']}", f"{pm_a['iou']:.4f}", f"{pm_a['iou']-pm_b['iou']:+.4f}")
                d3.metric("False Alarms (FP)", f"{pm_a['fp']:,}", f"{pm_a['fp']-pm_b['fp']:+,} px", delta_color="inverse")
                d4.metric("Missed Landslide (FN)", f"{pm_a['fn']:,}", f"{pm_a['fn']-pm_b['fn']:+,} px", delta_color="inverse")

            for col_panel, slot in [(cc1, "A"), (cc2, "B")]:
                rec_i, thr_u, r_out, pm_i = results_pair[slot]
                with col_panel:
                    with st.container(border=True):
                        st.markdown(f"**Model {slot}: {rec_i['Code']} ({rec_i['Model']})** &middot; `{rec_i['Band Mode']}` &middot; `t*={thr_u:.2f}`")
                        if pm_i is not None:
                            st.caption(
                                f"F1: {pm_i['f1']:.4f} | Macro F1: {pm_i['macro_f1']:.4f} | IoU: {pm_i['iou']:.4f} | "
                                f"P: {pm_i['precision']:.4f} | R: {pm_i['recall']:.4f}"
                            )
                            render_image_figure(
                                build_spatial_error_map(rgb_vis, gt_mask, r_out["pred_mask"]),
                                f"{rec_i['Code']}: Spatial Error Map (TP/FP/FN)",
                            )
                        else:
                            render_image_figure(
                                build_rgb_overlay(rgb_vis, r_out["pred_mask"]),
                                f"{rec_i['Code']}: Overlay ({r_out['area_info']['area_hectares']:.2f} Ha)",
                            )
                        render_image_figure(
                            r_out["prob_map"],
                            f"{rec_i['Code']}: Probability Heatmap [0-1]",
                            cmap="inferno",
                            vmin=0,
                            vmax=1,
                            colorbar=True,
                        )

# ================= TAB 3: BENCHMARK & SIGNIFICANCE =================
with tab_bench:
    st.markdown(
        """
        <div class="ls-section-header">
            <h2>TestData Benchmark &amp; Statistical Significance</h2>
            <span>800 Test Patches (13.1M px), TTA d4_4x, Locked Valid Threshold</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="ls-highlight-grid">
            <div class="ls-hl-card primary">
                <div class="ls-metric-label">Champion Model (E3)</div>
                <div class="ls-metric-big">0.6865</div>
                <div class="ls-metric-sub">Landslide F1 &middot; Macro F1 0.8401 &middot; IoU 0.5227</div>
            </div>
            <div class="ls-hl-card">
                <div class="ls-metric-label">Pixel Accuracy (E3 &amp; E5)</div>
                <div class="ls-metric-big">98.75%</div>
                <div class="ls-metric-sub">Across 13,107,200 test pixels</div>
            </div>
            <div class="ls-hl-card">
                <div class="ls-metric-label">Highest Precision (E5)</div>
                <div class="ls-metric-big accent">0.6859</div>
                <div class="ls-metric-sub">ResU-Net 17ch &middot; 6.11 ms/patch</div>
            </div>
            <div class="ls-hl-card">
                <div class="ls-metric-label">Topography Ablation (A1)</div>
                <div class="ls-metric-big">-3.58%</div>
                <div class="ls-metric-sub">F1 drop without DEM &amp; Slope (p=0.000)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    enriched_rows = []
    for rank, r in enumerate(VERIFIED_BENCHMARK_RECORDS, start=1):
        macro_f1, pix_acc = compute_macro_and_acc(r)
        enriched_rows.append({
            "Rank": rank,
            "Code": r["Code"],
            "Model": r["Model"],
            "Type": r["Type"],
            "Band Mode": r["Band Mode"],
            "Params (M)": r["Params (M)"],
            "Latency (ms)": r["Latency (ms)"],
            "t*": r["Threshold"],
            "Test F1": r["Test F1"],
            "Macro F1": macro_f1,
            "Pixel Acc (%)": pix_acc,
            "Test IoU": r["Test IoU"],
            "Precision": r["Precision"],
            "Recall": r["Recall"],
            "Experiment": r["Experiment"],
        })
    df_verified = pd.DataFrame(enriched_rows)

    summary_csv = "outputs/benchmark_summary.csv"
    if os.path.exists(summary_csv):
        st.caption("Loaded live `outputs/benchmark_summary.csv` from local evaluation.")
        st.dataframe(pd.read_csv(summary_csv), use_container_width=True, hide_index=True)
    else:
        st.caption("Verified Google Colab T4 TestData results (Seed 42). All 8 experiments exceed Macro F1 0.80.")
        st.dataframe(df_verified.drop(columns=["Experiment"]), use_container_width=True, hide_index=True)

    bc1, bc2 = st.columns([1.32, 1.0], gap="medium")
    with bc1:
        with st.container(border=True):
            chart_mode = st.segmented_control(
                "Chart View:",
                options=["F1 & IoU Ranking", "Accuracy vs Speed (ms)"],
                default="F1 & IoU Ranking",
                label_visibility="collapsed",
            ) or "F1 & IoU Ranking"

            if chart_mode == "F1 & IoU Ranking":
                fig_b, ax_b = plt.subplots(figsize=(7.4, 4.5), facecolor="#FFFFFF")
                ax_b.set_facecolor("#FFFFFF")
                x = np.arange(len(df_verified))
                w = 0.27
                b_mf1 = ax_b.bar(x - w, df_verified["Macro F1"], w, label="Macro F1 (2-Class)", color="#9CA3AF")
                b_f1 = ax_b.bar(x, df_verified["Test F1"], w, label="Landslide F1", color="#111111")
                b_iou = ax_b.bar(x + w, df_verified["Test IoU"], w, label="Landslide IoU", color="#B84A27")
                for bars in (b_mf1, b_f1, b_iou):
                    for b in bars:
                        h = b.get_height()
                        ax_b.annotate(
                            f"{h:.2f}",
                            xy=(b.get_x() + b.get_width() / 2, h),
                            xytext=(0, 2),
                            textcoords="offset points",
                            ha="center",
                            va="bottom",
                            fontsize=6.8,
                            color="#111111",
                        )
                ax_b.axhline(0.80, color="#B84A27", linestyle="--", linewidth=1.0, alpha=0.55, label="0.80 Reference")
                ax_b.set_xticks(x)
                ax_b.set_xticklabels(df_verified["Code"], fontsize=9.5, fontweight="bold")
                ax_b.set_ylim(0.0, 0.96)
                ax_b.set_ylabel("Score", fontsize=9.5, color="#525252")
                ax_b.set_title("TestData Macro F1, Landslide F1 & IoU across 8 Experiments", fontsize=10, fontweight="bold", color="#111111")
                ax_b.grid(axis="y", linestyle=":", alpha=0.5, color="#D2CCC0")
                ax_b.spines["top"].set_visible(False)
                ax_b.spines["right"].set_visible(False)
                ax_b.legend(frameon=False, fontsize=8.0, ncol=2, loc="lower right")
                plt.tight_layout()
                st.pyplot(fig_b, use_container_width=True)
                plt.close(fig_b)
            else:
                fig_s, ax_s = plt.subplots(figsize=(7.4, 4.5), facecolor="#FFFFFF")
                ax_s.set_facecolor("#FFFFFF")
                for _, row in df_verified.iterrows():
                    col = "#B84A27" if row["Type"] == "Transfer Learning" else "#111111"
                    sz = max(70, float(row["Params (M)"]) * 11)
                    ax_s.scatter(row["Latency (ms)"], row["Test F1"], s=sz, color=col, alpha=0.88, edgecolors="#FFFFFF", linewidths=1.2)
                    ax_s.annotate(
                        f"{row['Code']} ({row['Test F1']:.3f})",
                        (row["Latency (ms)"], row["Test F1"]),
                        textcoords="offset points",
                        xytext=(6, 5),
                        fontsize=8.3,
                        fontweight="bold",
                        color="#111111",
                    )
                legend_pts = [
                    plt.Line2D([0], [0], marker="o", color="w", label="Transfer Learning", markerfacecolor="#B84A27", markersize=9),
                    plt.Line2D([0], [0], marker="o", color="w", label="From Scratch", markerfacecolor="#111111", markersize=9),
                ]
                ax_s.set_xlabel("Inference Latency per Patch on T4 GPU (ms, lower is faster)", fontsize=9.2, color="#525252")
                ax_s.set_ylabel("TestData Landslide F1-Score", fontsize=9.2, color="#525252")
                ax_s.set_title("Accuracy vs Speed Trade-off (bubble size = Params M)", fontsize=10, fontweight="bold", color="#111111")
                ax_s.set_xlim(0, 44)
                ax_s.set_ylim(0.60, 0.705)
                ax_s.grid(True, linestyle=":", alpha=0.55, color="#D2CCC0")
                ax_s.spines["top"].set_visible(False)
                ax_s.spines["right"].set_visible(False)
                ax_s.legend(handles=legend_pts, frameon=False, fontsize=8.8, loc="lower right")
                plt.tight_layout()
                st.pyplot(fig_s, use_container_width=True)
                plt.close(fig_s)

    with bc2:
        with st.container(border=True):
            sel_cm_exp = st.selectbox(
                "Inspect Confusion Matrix:",
                [r["Experiment"] for r in VERIFIED_BENCHMARK_RECORDS],
                index=0,
                format_func=lambda k: RECORD_BY_EXP[k]["Label"],
            )
            cm_level = st.segmented_control(
                "Matrix Granularity:",
                options=["Pixel-Level (13.1M px)", "Patch-Level (800 patches)"],
                default="Pixel-Level (13.1M px)",
                label_visibility="collapsed",
            ) or "Pixel-Level (13.1M px)"

            rec = RECORD_BY_EXP[sel_cm_exp]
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
                    title=f"TestData Matrix ({rec['Code']}: {rec['Model']})",
                    subtitle=f"800 patches (13.1M px) | F1={rec['Test F1']:.4f} | IoU={rec['Test IoU']:.4f}",
                    figsize=(5.2, 4.25),
                    unit="px",
                )
                st.pyplot(fig_cm_test, use_container_width=True)
                plt.close(fig_cm_test)
                if sel_cm_exp in ("e6_smp_segformer_mitb2_spectral17", "a1_resunet_12ch", "a2_resunet_bce") and not os.path.exists(rep_json):
                    st.caption("Counts derived from exact TestData Precision/Recall (247,531 positive GT pixels).")
            else:
                if live_patch_det is not None:
                    fig_pcm = plot_confusion_matrix(
                        tn=live_patch_det["tn"],
                        fp=live_patch_det["fp"],
                        fn=live_patch_det["fn"],
                        tp=live_patch_det["tp"],
                        title=f"Patch-Level Matrix ({rec['Code']}: {rec['Model']})",
                        subtitle=f"{live_patch_det['n_patches']} patches | F1={live_patch_det['f1']:.4f} | Acc={live_patch_det['accuracy']*100:.2f}%",
                        figsize=(5.2, 4.25),
                        unit="patches",
                    )
                    st.pyplot(fig_pcm, use_container_width=True)
                    plt.close(fig_pcm)
                else:
                    st.info(
                        f"Full 800-patch counts load automatically from `outputs/{sel_cm_exp}_s42/analysis/evaluation_report.json` "
                        "after running Colab Cell 6 (~3 min, zero retraining)."
                    )
                    sample_imgs = sorted(glob.glob(os.path.join("samples", "img", "*.h5")))
                    if sel_cm_exp in checkpoint_map and sample_imgs:
                        if st.button(f"Run Patch Matrix on {len(sample_imgs)} Built-in Samples", key="btn_mini_pm", use_container_width=True):
                            m_obj, m_dev, m_meta = load_model_cached(checkpoint_map[sel_cm_exp])
                            thr_u = float(m_meta.get("optimal_threshold", rec["Threshold"]) or rec["Threshold"])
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
                                title=f"Built-in Samples Patch Matrix ({rec['Code']})",
                                subtitle=f"N={p_tp+p_fp+p_fn+p_tn} real patches | t*={thr_u:.2f}",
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

    st.markdown(
        """
        <div class="ls-section-header">
            <h2>Paired Wilcoxon Signed-Rank Statistical Significance</h2>
            <span>N=536 positive TestData patches vs E3 (SegFormer 14ch)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    sig_csv = "outputs/statistical_significance.csv"
    if os.path.exists(sig_csv):
        st.dataframe(pd.read_csv(sig_csv), use_container_width=True, hide_index=True)
    else:
        st.caption(
            "Global/Micro F1 weights larger landslide scars proportionally (where E3 SegFormer excels: 0.6865), "
            "whereas Delta Mean Patch F1 weights every patch equally (where full-resolution CNN skips in E5 are competitive on tiny scars)."
        )
        st.dataframe(pd.DataFrame(VERIFIED_WILCOXON_RECORDS), use_container_width=True, hide_index=True)

    hist_csvs = sorted(glob.glob("outputs/**/history.csv", recursive=True))
    if hist_csvs:
        st.markdown("#### Training Curves per Experiment")
        sel_hist = st.selectbox("Select history.csv:", hist_csvs)
        df_h = pd.read_csv(sel_hist)
        st.line_chart(df_h.set_index("epoch")[["train_loss", "val_loss", "val_f1", "val_iou"]])

# ================= TAB 4: METHODOLOGY & REFERENCES =================
with tab_docs:
    st.markdown(
        """
        <div class="ls-section-header">
            <h2>Recommended Comparison Framework</h2>
            <span>Structured evaluation for reporting &amp; defense</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    fw_df = pd.DataFrame([
        {"Comparison Type": "1. Architecture (14ch)", "Models Compared": "E1 vs E2 vs E3 vs E4", "Question Answered": "Which backbone (CNN scratch vs Transformer TL vs Geospatial SSL) generalizes best on identical 14ch input?"},
        {"Comparison Type": "2. Spectral Indices", "Models Compared": "E2 vs E5, E3 vs E6", "Question Answered": "Do NDVI, NDWI, and BSI (17ch) improve F1/Precision for both scratch CNN and pretrained Transformer?"},
        {"Comparison Type": "3. Ablation Study", "Models Compared": "E2 vs A1, E2 vs A2", "Question Answered": "How much do ALOS PALSAR DEM/Slope (+3.58% F1) and Batch Dice Loss (+7.05% Recall) contribute?"},
        {"Comparison Type": "4. Qualitative Hero & Compute", "Models Compared": "All 8 models (Best, Moderate, Hard)", "Question Answered": "Where do TP/FP/FN occur visually, and what is the F1 vs latency (ms/patch) trade-off?"},
    ])
    st.dataframe(fw_df, use_container_width=True, hide_index=True)

    st.markdown(
        """
        <div class="ls-section-header">
            <h2>Dataset, Pretrained Sources &amp; Training Protocol</h2>
            <span>Ghorbanzadeh et al. (2022), IEEE TGRS</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        - **Primary Reference (Scopus Q1):** Ghorbanzadeh et al. (2022), *Landslide4Sense: Reference Benchmark Data and Deep Learning Models for Landslide Detection*, IEEE TGRS Vol. 60 ([Zenodo Dataset](https://zenodo.org/records/10463239)).
        - **Split Sizes (Paired 128x128 .h5):** `TrainData = 3,799` | `ValidData = 245` | `TestData = 800` (13,107,200 pixels; ~1.89% positive landslide class).
        - **Pretrained Transfer Learning Sources:**
          - **SMP SegFormer (`MiT-B2`, E3 & E6):** [`smp-hub/mit_b2.imagenet`](https://huggingface.co/smp-hub/mit_b2.imagenet) (ImageNet-1K pretrained Mix Transformer; [Xie et al., 2021](https://arxiv.org/abs/2105.15203)).
          - **TorchGeo `SSL4EO-S12 ResNet-50` (E4):** [`torchgeo/resnet50_sentinel2_all_moco`](https://huggingface.co/torchgeo/resnet50_sentinel2_all_moco) (self-supervised MoCo v2 on ~3M Sentinel-2 13-band patches; [Wang et al., 2023](https://arxiv.org/abs/2211.07044)).
          - **Trained Project Weights Hub:** [`ahmaddidan/landslide4u-models`](https://huggingface.co/ahmaddidan/landslide4u-models) (8 `.pt` checkpoints, 467.6 MB total).
        - **Training Configuration:** `AdamW` (`weight_decay=1e-4`), `batch_size=16`, `lr=5e-4` (scratch, 80 epochs / 19,040 iters) or `lr=4e-4` with differential LR `0.25x`/`0.20x` (transfer learning, 60 epochs / 14,280 iters), Linear Warmup + Cosine Annealing, `BCE + Batch Dice Loss`, AMP `fp16`, D4 spatial augmentation, TTA `d4_4x`, and validation-locked threshold tuning (`t*`).
        """
    )

    st.markdown("#### 17-Channel Input Specification")
    band_df = pd.DataFrame({
        "Index": list(range(14)) + [14, 15, 16],
        "Channel": BAND_NAMES_14 + SPECTRAL_INDEX_NAMES,
        "Category": ["Sentinel-2 Optical"] * 12 + ["ALOS PALSAR Topography"] * 2 + ["Engineered Spectral Index (spectral17)"] * 3,
    })
    st.dataframe(band_df, use_container_width=True, hide_index=True)
