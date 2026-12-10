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
            min-width: 300px !important;
            max-width: 320px !important;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 0.9rem;
            padding-bottom: 1.5rem;
        }
        .ls-side-brand {
            font-family: var(--ls-font-sans);
            font-size: 16.5px;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: var(--ls-ink);
            margin-bottom: 1px;
        }
        .ls-side-note {
            font-size: 11.5px;
            color: var(--ls-ink-soft);
            line-height: 1.4;
            margin-bottom: 8px;
        }
        .ls-side-group {
            font-family: var(--ls-font-mono);
            font-size: 10px;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--ls-ink-muted);
            margin: 11px 0 5px 0;
            padding-bottom: 4px;
            border-bottom: 1px solid var(--ls-border);
        }
        .ls-side-spec {
            background-color: var(--ls-surface-tint);
            border: 1px solid var(--ls-border);
            border-radius: 10px;
            padding: 9px 11px;
            margin-top: 6px;
            font-family: var(--ls-font-mono);
            font-size: 10.6px;
            color: var(--ls-ink);
            line-height: 1.52;
            font-variant-numeric: tabular-nums;
            overflow-wrap: break-word;
        }
        .ls-side-spec .ls-file-val {
            font-size: 9.1px;
            letter-spacing: -0.02em;
            overflow-wrap: anywhere;
        }
        .ls-side-spec strong {
            color: var(--ls-ink-muted);
            font-weight: 600;
        }
        .ls-spec-divider {
            border: 0;
            border-top: 1px dashed var(--ls-border-strong);
            margin: 6px 0;
        }
        .ls-spec-kicker {
            font-size: 9.5px;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: var(--ls-accent);
            font-weight: 600;
            margin-bottom: 2px;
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
            align-items: center;
            flex-wrap: nowrap;
            gap: 8px;
            padding: 7px 10px;
            background-color: var(--ls-surface-tint);
            border: 1px solid var(--ls-border);
            border-radius: 10px;
        }
        .ls-stat-item .k {
            color: var(--ls-ink-soft);
            font-weight: 500;
            font-size: 12px;
            white-space: nowrap;
        }
        .ls-stat-item .v {
            font-family: var(--ls-font-mono);
            font-size: 11.8px;
            font-weight: 600;
            color: var(--ls-ink);
            font-variant-numeric: tabular-nums;
            text-align: right;
            white-space: nowrap;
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
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
            background-color: var(--ls-surface);
            border: 1px solid var(--ls-border);
            border-radius: 14px;
            padding: 14px 16px;
        }
        .ls-hl-card .ls-metric-label {
            font-size: 9.5px;
            letter-spacing: 0.03em;
            min-height: 26px;
            display: flex;
            align-items: flex-start;
        }
        .ls-hl-card .ls-metric-sub {
            margin-top: auto;
            padding-top: 6px;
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

# Official verified TestData (800 patches, 3 seeds: 42/123/2024, TTA d4_8x) catalog of all 9 trained models.
# Synchronized with Google Drive `benchmark_runs_raw.csv`, `evaluation_report.json`, and `ensemble_report.json`.
# Ordered strictly by 3-seed Mean TestData F1-Score so the #1 champion (E3) loads first.
VERIFIED_BENCHMARK_RECORDS = [
    {
        "Experiment": "e3_smp_segformer_mitb2",
        "Code": "E3",
        "BestSeed": 42,
        "Label": "E3: SegFormer 14ch [Best]",
        "GridLabel": "E3: SegFormer MiT-B2\n(all14, s42)",
        "Model": "SMP SegFormer MiT-B2",
        "Type": "Transfer Learning",
        "Band Mode": "all14 (14ch)",
        "Arch": "SegFormer + MiT-B2 (ViT, 16 blks)",
        "Encoder": "[64, 128, 320, 512] | depths [3,4,6,3]",
        "Bottleneck": "512 ch (4x4, stride 32)",
        "Decoder": "All-MLP Fuse 256 -> Up4x Bilinear",
        "Pretrain": "ImageNet-1K (SMP stem adapt)",
        "Loss": "BCE + BatchDice (1:1)",
        "Schedule": "60 ep x 3 seeds | LR 4e-4 (0.25x enc)",
        "ExactParams": 24756865,
        "SizeMB": 94.56,
        "Params (M)": 24.76,
        "MeanF1": 0.6637,
        "StdF1": 0.0208,
        "MeanMacroF1": 0.8286,
        "MeanAcc": 98.72,
        "MeanIoU": 0.4970,
        "StdIoU": 0.0235,
        "MeanPrec": 0.6597,
        "MeanRec": 0.6691,
        "MeanPatchF1": 0.8714,
        "MeanLat": 28.03,
        "Latency (ms)": 27.21,
        "Threshold": 0.70,
        "Val F1": 0.6993,
        "Test F1": 0.6877,
        "Morph F1": 0.6878,
        "Test IoU": 0.5240,
        "Precision": 0.6570,
        "Recall": 0.7214,
        "TN": 12766440,
        "FP": 93229,
        "FN": 68962,
        "TP": 178569,
        "PatchDetF1": 0.8767,
        "PatchCM": {"n": 800, "tp": 473, "fp": 70, "fn": 63, "tn": 194, "f1": 0.8767, "acc": 83.37, "tta": "d4_8x", "seed": 42},
    },
    {
        "Experiment": "e6_smp_segformer_mitb2_spectral17",
        "Code": "E6",
        "BestSeed": 42,
        "Label": "E6: SegFormer 17ch (TL)",
        "GridLabel": "E6: SegFormer MiT-B2\n(spectral17, s42)",
        "Model": "SMP SegFormer MiT-B2 + Spectral17",
        "Type": "Transfer Learning",
        "Band Mode": "spectral17 (17ch)",
        "Arch": "SegFormer + MiT-B2 (ViT, 16 blks)",
        "Encoder": "[64, 128, 320, 512] | depths [3,4,6,3]",
        "Bottleneck": "512 ch (4x4, stride 32)",
        "Decoder": "All-MLP Fuse 256 -> Up4x Bilinear",
        "Pretrain": "ImageNet-1K + NDVI/NDWI/BSI",
        "Loss": "BCE + BatchDice (1:1)",
        "Schedule": "60 ep x 3 seeds | LR 4e-4 (0.25x enc)",
        "ExactParams": 24766273,
        "SizeMB": 94.60,
        "Params (M)": 24.77,
        "MeanF1": 0.6554,
        "StdF1": 0.0155,
        "MeanMacroF1": 0.8244,
        "MeanAcc": 98.72,
        "MeanIoU": 0.4876,
        "StdIoU": 0.0171,
        "MeanPrec": 0.6645,
        "MeanRec": 0.6470,
        "MeanPatchF1": 0.8807,
        "MeanLat": 30.90,
        "Latency (ms)": 28.59,
        "Threshold": 0.65,
        "Val F1": 0.6737,
        "Test F1": 0.6682,
        "Morph F1": 0.6683,
        "Test IoU": 0.5017,
        "Precision": 0.6618,
        "Recall": 0.6746,
        "TN": 12774338,
        "FP": 85331,
        "FN": 80536,
        "TP": 166995,
        "PatchDetF1": 0.8793,
        "PatchCM": {"n": 800, "tp": 470, "fp": 63, "fn": 66, "tn": 201, "f1": 0.8793, "acc": 83.87, "tta": "d4_8x", "seed": 42},
    },
    {
        "Experiment": "e2_resunet",
        "Code": "E2",
        "BestSeed": 2024,
        "Label": "E2: ResU-Net (14ch, Scratch)",
        "GridLabel": "E2: ResU-Net\n(all14, s2024)",
        "Model": "ResU-Net (Scratch)",
        "Type": "From Scratch",
        "Band Mode": "all14 (14ch)",
        "Arch": "4-Level ResU-Net (ResBlock 3x3+1x1)",
        "Encoder": "[32, 64, 128, 256] | MaxPool 2x2",
        "Bottleneck": "512 ch (8x8) | Dropout2d 0.1",
        "Decoder": "[256, 128, 64, 32] | ConvT2d + Skip",
        "Pretrain": "None (From Scratch)",
        "Loss": "BCE + BatchDice (1:1)",
        "Schedule": "80 ep x 3 seeds | AdamW 5e-4",
        "ExactParams": 8117761,
        "SizeMB": 31.06,
        "Params (M)": 8.12,
        "MeanF1": 0.6522,
        "StdF1": 0.0160,
        "MeanMacroF1": 0.8226,
        "MeanAcc": 98.62,
        "MeanIoU": 0.4841,
        "StdIoU": 0.0176,
        "MeanPrec": 0.6216,
        "MeanRec": 0.6872,
        "MeanPatchF1": 0.8837,
        "MeanLat": 6.92,
        "Latency (ms)": 6.40,
        "Threshold": 0.85,
        "Val F1": 0.6738,
        "Test F1": 0.6672,
        "Morph F1": 0.6678,
        "Test IoU": 0.5006,
        "Precision": 0.6416,
        "Recall": 0.6950,
        "TN": 12763573,
        "FP": 96096,
        "FN": 75500,
        "TP": 172031,
        "PatchDetF1": 0.8869,
        "PatchCM": {"n": 800, "tp": 498, "fp": 89, "fn": 38, "tn": 175, "f1": 0.8869, "acc": 84.12, "tta": "d4_8x", "seed": 2024},
    },
    {
        "Experiment": "a2_resunet_bce",
        "Code": "A2",
        "BestSeed": 2024,
        "Label": "A2: ResU-Net BCE-only (14ch)",
        "GridLabel": "A2: ResU-Net\n(BCE-only, s2024)",
        "Model": "ResU-Net (Ablation: BCE-only)",
        "Type": "From Scratch",
        "Band Mode": "all14 (14ch)",
        "Arch": "4-Level ResU-Net (ResBlock 3x3+1x1)",
        "Encoder": "[32, 64, 128, 256] | MaxPool 2x2",
        "Bottleneck": "512 ch (8x8) | Dropout2d 0.1",
        "Decoder": "[256, 128, 64, 32] | ConvT2d + Skip",
        "Pretrain": "None (Ablation: no Dice loss)",
        "Loss": "BCE-only (dice_weight=0)",
        "Schedule": "80 ep x 3 seeds | AdamW 5e-4",
        "ExactParams": 8117761,
        "SizeMB": 31.06,
        "Params (M)": 8.12,
        "MeanF1": 0.6508,
        "StdF1": 0.0053,
        "MeanMacroF1": 0.8221,
        "MeanAcc": 98.71,
        "MeanIoU": 0.4823,
        "StdIoU": 0.0059,
        "MeanPrec": 0.6651,
        "MeanRec": 0.6373,
        "MeanPatchF1": 0.8856,
        "MeanLat": 7.22,
        "Latency (ms)": 8.78,
        "Threshold": 0.55,
        "Val F1": 0.6825,
        "Test F1": 0.6567,
        "Morph F1": 0.6572,
        "Test IoU": 0.4888,
        "Precision": 0.6752,
        "Recall": 0.6391,
        "TN": 12783586,
        "FP": 76083,
        "FN": 89336,
        "TP": 158195,
        "PatchDetF1": 0.8916,
        "PatchCM": {"n": 800, "tp": 510, "fp": 98, "fn": 26, "tn": 166, "f1": 0.8916, "acc": 84.50, "tta": "d4_8x", "seed": 2024},
    },
    {
        "Experiment": "e7_torchgeo_ssl4eo_spectral17",
        "Code": "E7",
        "BestSeed": 42,
        "Label": "E7: SSL4EO ResNet50 (17ch, TL)",
        "GridLabel": "E7: TorchGeo SSL4EO\n(spectral17, s42)",
        "Model": "TorchGeo SSL4EO-S12 + Spectral17",
        "Type": "Transfer Learning",
        "Band Mode": "spectral17 (17ch)",
        "Arch": "ResNet-50 + 5-Stage U-Net Decoder",
        "Encoder": "[64, 256, 512, 1024, 2048]",
        "Bottleneck": "2048 ch (4x4) | Dropout2d 0.1",
        "Decoder": "[256, 128, 64, 32, 32] | Bilinear+Skip",
        "Pretrain": "SSL4EO-S12 S2 MoCo v2 + Spectral17",
        "Loss": "BCE + BatchDice (1:1)",
        "Schedule": "60 ep x 3 seeds | LR 4e-4 (0.20x enc)",
        "ExactParams": 32576481,
        "SizeMB": 124.61,
        "Params (M)": 32.58,
        "MeanF1": 0.6484,
        "StdF1": 0.0100,
        "MeanMacroF1": 0.8208,
        "MeanAcc": 98.68,
        "MeanIoU": 0.4797,
        "StdIoU": 0.0110,
        "MeanPrec": 0.6545,
        "MeanRec": 0.6434,
        "MeanPatchF1": 0.8916,
        "MeanLat": 13.68,
        "Latency (ms)": 12.39,
        "Threshold": 0.50,
        "Val F1": 0.6715,
        "Test F1": 0.6598,
        "Morph F1": 0.6604,
        "Test IoU": 0.4924,
        "Precision": 0.6405,
        "Recall": 0.6804,
        "TN": 12765129,
        "FP": 94540,
        "FN": 79107,
        "TP": 168424,
        "PatchDetF1": 0.8790,
        "PatchCM": {"n": 800, "tp": 512, "fp": 117, "fn": 24, "tn": 147, "f1": 0.8790, "acc": 82.37, "tta": "d4_8x", "seed": 42},
    },
    {
        "Experiment": "e5_resunet_spectral17",
        "Code": "E5",
        "BestSeed": 123,
        "Label": "E5: ResU-Net (17ch, Scratch)",
        "GridLabel": "E5: ResU-Net\n(spectral17, s123)",
        "Model": "ResU-Net + Spectral Indices",
        "Type": "From Scratch",
        "Band Mode": "spectral17 (17ch)",
        "Arch": "4-Level ResU-Net (ResBlock 3x3+1x1)",
        "Encoder": "[32, 64, 128, 256] | MaxPool 2x2",
        "Bottleneck": "512 ch (8x8) | Dropout2d 0.1",
        "Decoder": "[256, 128, 64, 32] | ConvT2d + Skip",
        "Pretrain": "None (Scratch + NDVI/NDWI/BSI)",
        "Loss": "BCE + BatchDice (1:1)",
        "Schedule": "80 ep x 3 seeds | AdamW 5e-4",
        "ExactParams": 8118721,
        "SizeMB": 31.06,
        "Params (M)": 8.12,
        "MeanF1": 0.6427,
        "StdF1": 0.0247,
        "MeanMacroF1": 0.8180,
        "MeanAcc": 98.70,
        "MeanIoU": 0.4738,
        "StdIoU": 0.0266,
        "MeanPrec": 0.6682,
        "MeanRec": 0.6208,
        "MeanPatchF1": 0.8918,
        "MeanLat": 6.00,
        "Latency (ms)": 6.24,
        "Threshold": 0.70,
        "Val F1": 0.6847,
        "Test F1": 0.6611,
        "Morph F1": 0.6612,
        "Test IoU": 0.4938,
        "Precision": 0.6534,
        "Recall": 0.6690,
        "TN": 12771808,
        "FP": 87861,
        "FN": 81930,
        "TP": 165601,
        "PatchDetF1": 0.8976,
        "PatchCM": {"n": 800, "tp": 482, "fp": 56, "fn": 54, "tn": 208, "f1": 0.8976, "acc": 86.25, "tta": "d4_8x", "seed": 123},
    },
    {
        "Experiment": "e4_torchgeo_ssl4eo_unet",
        "Code": "E4",
        "BestSeed": 2024,
        "Label": "E4: SSL4EO ResNet50 (14ch, TL)",
        "GridLabel": "E4: TorchGeo SSL4EO\n(all14, s2024)",
        "Model": "TorchGeo SSL4EO-S12 ResNet50-UNet",
        "Type": "Transfer Learning",
        "Band Mode": "all14 (14ch)",
        "Arch": "ResNet-50 + 5-Stage U-Net Decoder",
        "Encoder": "[64, 256, 512, 1024, 2048]",
        "Bottleneck": "2048 ch (4x4) | Dropout2d 0.1",
        "Decoder": "[256, 128, 64, 32, 32] | Bilinear+Skip",
        "Pretrain": "SSL4EO-S12 S2 MoCo v2 (conv1 map)",
        "Loss": "BCE + BatchDice (1:1)",
        "Schedule": "60 ep x 3 seeds | LR 4e-4 (0.20x enc)",
        "ExactParams": 32567073,
        "SizeMB": 124.57,
        "Params (M)": 32.57,
        "MeanF1": 0.6336,
        "StdF1": 0.0044,
        "MeanMacroF1": 0.8134,
        "MeanAcc": 98.64,
        "MeanIoU": 0.4637,
        "StdIoU": 0.0047,
        "MeanPrec": 0.6452,
        "MeanRec": 0.6226,
        "MeanPatchF1": 0.8948,
        "MeanLat": 14.32,
        "Latency (ms)": 11.92,
        "Threshold": 0.45,
        "Val F1": 0.6845,
        "Test F1": 0.6385,
        "Morph F1": 0.6385,
        "Test IoU": 0.4690,
        "Precision": 0.6602,
        "Recall": 0.6182,
        "TN": 12780895,
        "FP": 78774,
        "FN": 94506,
        "TP": 153025,
        "PatchDetF1": 0.8927,
        "PatchCM": {"n": 800, "tp": 499, "fp": 83, "fn": 37, "tn": 181, "f1": 0.8927, "acc": 85.00, "tta": "d4_8x", "seed": 2024},
    },
    {
        "Experiment": "e1_unet",
        "Code": "E1",
        "BestSeed": 123,
        "Label": "E1: U-Net Baseline (14ch)",
        "GridLabel": "E1: U-Net\n(all14, s123)",
        "Model": "U-Net (Baseline Scratch)",
        "Type": "From Scratch",
        "Band Mode": "all14 (14ch)",
        "Arch": "4-Level U-Net (DoubleConv 3x3)",
        "Encoder": "[32, 64, 128, 256] | MaxPool 2x2",
        "Bottleneck": "512 ch (8x8) | Dropout2d 0.1",
        "Decoder": "[256, 128, 64, 32] | ConvT2d + Skip",
        "Pretrain": "None (From Scratch)",
        "Loss": "BCE + BatchDice (1:1)",
        "Schedule": "80 ep x 3 seeds | AdamW 5e-4",
        "ExactParams": 7766209,
        "SizeMB": 29.69,
        "Params (M)": 7.77,
        "MeanF1": 0.6233,
        "StdF1": 0.0056,
        "MeanMacroF1": 0.8080,
        "MeanAcc": 98.59,
        "MeanIoU": 0.4527,
        "StdIoU": 0.0059,
        "MeanPrec": 0.6303,
        "MeanRec": 0.6167,
        "MeanPatchF1": 0.8866,
        "MeanLat": 4.24,
        "Latency (ms)": 4.17,
        "Threshold": 0.85,
        "Val F1": 0.6641,
        "Test F1": 0.6288,
        "Morph F1": 0.6288,
        "Test IoU": 0.4586,
        "Precision": 0.6467,
        "Recall": 0.6119,
        "TN": 12776923,
        "FP": 82746,
        "FN": 96072,
        "TP": 151459,
        "PatchDetF1": 0.8891,
        "PatchCM": {"n": 800, "tp": 477, "fp": 60, "fn": 59, "tn": 204, "f1": 0.8891, "acc": 85.12, "tta": "d4_8x", "seed": 123},
    },
    {
        "Experiment": "a1_resunet_12ch",
        "Code": "A1",
        "BestSeed": 123,
        "Label": "A1: ResU-Net 12ch (No DEM)",
        "GridLabel": "A1: ResU-Net\n(12ch, s123)",
        "Model": "ResU-Net (Ablation: No DEM/Slope)",
        "Type": "From Scratch",
        "Band Mode": "optical12 (12ch)",
        "Arch": "4-Level ResU-Net (ResBlock 3x3+1x1)",
        "Encoder": "[32, 64, 128, 256] | MaxPool 2x2",
        "Bottleneck": "512 ch (8x8) | Dropout2d 0.1",
        "Decoder": "[256, 128, 64, 32] | ConvT2d + Skip",
        "Pretrain": "None (Ablation: B1-B12 only)",
        "Loss": "BCE + BatchDice (1:1)",
        "Schedule": "80 ep x 3 seeds | AdamW 5e-4",
        "ExactParams": 8117121,
        "SizeMB": 31.05,
        "Params (M)": 8.12,
        "MeanF1": 0.6121,
        "StdF1": 0.0310,
        "MeanMacroF1": 0.8019,
        "MeanAcc": 98.39,
        "MeanIoU": 0.4415,
        "StdIoU": 0.0320,
        "MeanPrec": 0.5711,
        "MeanRec": 0.6688,
        "MeanPatchF1": 0.8214,
        "MeanLat": 6.85,
        "Latency (ms)": 6.15,
        "Threshold": 0.25,
        "Val F1": 0.6415,
        "Test F1": 0.6396,
        "Morph F1": 0.6406,
        "Test IoU": 0.4702,
        "Precision": 0.5727,
        "Recall": 0.7243,
        "TN": 12725894,
        "FP": 133775,
        "FN": 68240,
        "TP": 179291,
        "PatchDetF1": 0.8080,
        "PatchCM": {"n": 800, "tp": 446, "fp": 122, "fn": 90, "tn": 142, "f1": 0.8080, "acc": 73.50, "tta": "d4_8x", "seed": 123},
    },
]

TOP9_SINGLE_RUN_RECORDS = [
    {"#": 1, "Code": "E3", "Checkpoint": "e3_smp_segformer_mitb2_s42_best.pt", "Seed": 42, "Bands": "all14", "t*": 0.70, "Val F1": 0.6993, "Test F1": 0.6877, "Macro F1": 0.8407, "Acc %": 98.76, "IoU": 0.5240, "Prec": 0.6570, "Recall": 0.7214, "Patch F1": 0.8767},
    {"#": 2, "Code": "E6", "Checkpoint": "e6_smp_segformer_mitb2_spectral17_s42_best.pt", "Seed": 42, "Bands": "spectral17", "t*": 0.65, "Val F1": 0.6737, "Test F1": 0.6682, "Macro F1": 0.8309, "Acc %": 98.73, "IoU": 0.5017, "Prec": 0.6618, "Recall": 0.6746, "Patch F1": 0.8793},
    {"#": 3, "Code": "E2", "Checkpoint": "e2_resunet_s2024_best.pt", "Seed": 2024, "Bands": "all14", "t*": 0.85, "Val F1": 0.6738, "Test F1": 0.6672, "Macro F1": 0.8303, "Acc %": 98.69, "IoU": 0.5006, "Prec": 0.6416, "Recall": 0.6950, "Patch F1": 0.8869},
    {"#": 4, "Code": "E5", "Checkpoint": "e5_resunet_spectral17_s123_best.pt", "Seed": 123, "Bands": "spectral17", "t*": 0.70, "Val F1": 0.6847, "Test F1": 0.6611, "Macro F1": 0.8272, "Acc %": 98.70, "IoU": 0.4938, "Prec": 0.6534, "Recall": 0.6690, "Patch F1": 0.8976},
    {"#": 5, "Code": "E6", "Checkpoint": "e6_smp_segformer_mitb2_spectral17_s123_best.pt", "Seed": 123, "Bands": "spectral17", "t*": 0.80, "Val F1": 0.6787, "Test F1": 0.6600, "Macro F1": 0.8268, "Acc %": 98.75, "IoU": 0.4925, "Prec": 0.6805, "Recall": 0.6406, "Patch F1": 0.8787},
    {"#": 6, "Code": "E7", "Checkpoint": "e7_torchgeo_ssl4eo_spectral17_s42_best.pt", "Seed": 42, "Bands": "spectral17", "t*": 0.50, "Val F1": 0.6715, "Test F1": 0.6598, "Macro F1": 0.8265, "Acc %": 98.68, "IoU": 0.4924, "Prec": 0.6405, "Recall": 0.6804, "Patch F1": 0.8790},
    {"#": 7, "Code": "A2", "Checkpoint": "a2_resunet_bce_s2024_best.pt", "Seed": 2024, "Bands": "all14", "t*": 0.55, "Val F1": 0.6825, "Test F1": 0.6567, "Macro F1": 0.8251, "Acc %": 98.74, "IoU": 0.4888, "Prec": 0.6752, "Recall": 0.6391, "Patch F1": 0.8916},
    {"#": 8, "Code": "E2", "Checkpoint": "e2_resunet_s42_best.pt", "Seed": 42, "Bands": "all14", "t*": 0.85, "Val F1": 0.7055, "Test F1": 0.6541, "Macro F1": 0.8234, "Acc %": 98.57, "IoU": 0.4860, "Prec": 0.6016, "Recall": 0.7168, "Patch F1": 0.8799},
    {"#": 9, "Code": "E3", "Checkpoint": "e3_smp_segformer_mitb2_s123_best.pt", "Seed": 123, "Bands": "all14", "t*": 0.55, "Val F1": 0.6686, "Test F1": 0.6528, "Macro F1": 0.8232, "Acc %": 98.72, "IoU": 0.4846, "Prec": 0.6710, "Recall": 0.6356, "Patch F1": 0.8751},
]

VERIFIED_ENSEMBLE_RECORD = {
    "name": "Soft-Voting Top-3 (E3 s42 0.45 + E6 s42 0.30 + E5 s42 0.25)",
    "tta": "d4_8x",
    "threshold": 0.40,
    "test_f1": 0.6893,
    "test_morph_f1": 0.6896,
    "macro_f1": 0.8413,
    "morph_macro_f1": 0.8414,
    "pixel_acc_pct": 98.68,
    "iou": 0.5259,
    "morph_iou": 0.5263,
    "precision": 0.6195,
    "recall": 0.7769,
    "tp": 192296,
    "fp": 118091,
    "fn": 55235,
    "tn": 12741578,
    "patch_f1": 0.8819,
    "patch_acc_pct": 83.50,
    "patch_tp": 493,
    "patch_fp": 89,
    "patch_fn": 43,
    "patch_tn": 175,
}

RECORD_BY_EXP = {r["Experiment"]: r for r in VERIFIED_BENCHMARK_RECORDS}

ALL9_CANONICAL_ORDER = [
    "e1_unet",
    "e2_resunet",
    "e3_smp_segformer_mitb2",
    "e4_torchgeo_ssl4eo_unet",
    "e5_resunet_spectral17",
    "e6_smp_segformer_mitb2_spectral17",
    "e7_torchgeo_ssl4eo_spectral17",
    "a1_resunet_12ch",
    "a2_resunet_bce",
]

RESEARCH_GROUPS = {
    "arch_14ch": {
        "label": "1. Architecture Comparison (14ch: E1 vs E2 vs E3 vs E4)",
        "file": "assets/comparisons/hero_group_arch_14ch_test636.png",
        "keys": ["e1_unet", "e2_resunet", "e3_smp_segformer_mitb2", "e4_torchgeo_ssl4eo_unet"],
        "takeaway": (
            "Compares all 4 model families on identical 14-channel input (all14, 3-seed mean, TTA d4_8x). "
            "Residual skip connections lift Mean F1 by +0.0289 (E2 0.6522 vs E1 0.6233), and Vision Transformer "
            "transfer learning (E3 SegFormer MiT-B2) achieves the top Mean F1 of 0.6637 (peak s42: 0.6877)."
        ),
    },
    "spectral_17ch": {
        "label": "2. Spectral Index Effect (14ch vs 17ch: E2/E5, E3/E6, E4/E7)",
        "file": "assets/comparisons/hero_group_spectral_17ch_test636.png",
        "keys": [
            "e2_resunet",
            "e5_resunet_spectral17",
            "e3_smp_segformer_mitb2",
            "e6_smp_segformer_mitb2_spectral17",
            "e4_torchgeo_ssl4eo_unet",
            "e7_torchgeo_ssl4eo_spectral17",
        ],
        "takeaway": (
            "Tests adding NDVI, NDWI, and BSI (17ch, 3-seed mean, TTA d4_8x). For TorchGeo SSL4EO-S12 (E4 to E7), "
            "spectral indices raise Mean F1 by +0.0148 (0.6336 to 0.6484). For ResU-Net (E5) and SegFormer (E6), "
            "mean pixel F1 dips slightly (-0.0095 and -0.0083) while Patch Det F1 improves for both (and E5 gains +0.0466 Precision)."
        ),
    },
    "ablation": {
        "label": "3. Ablation Study (E2 Full vs A1 No DEM/Slope vs A2 BCE-only)",
        "file": "assets/comparisons/hero_group_ablation_test636.png",
        "keys": ["e2_resunet", "a1_resunet_12ch", "a2_resunet_bce"],
        "takeaway": (
            "Isolates topography and Dice loss against E2 ResU-Net (0.6522 +/- 0.0160, 3 seeds). Removing ALOS PALSAR "
            "DEM and Slope (A1) drops Mean F1 by -0.0401 to 0.6121 (widest std: 0.0310) and cuts Patch Det F1 by -0.0623. "
            "Removing Batch Dice Loss (A2: 0.6508 +/- 0.0053) tightens variance and Precision (+0.0435) but lowers Recall (-0.0499)."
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
    {"Reference (Best)": "E3 (SegFormer 14ch, s42)", "Compared Model": "E6 (SegFormer 17ch, s42)", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0103, "Wilcoxon p-value": 0.000002, "Significant (p<0.05)": "Yes"},
    {"Reference (Best)": "E3 (SegFormer 14ch, s42)", "Compared Model": "E2 (ResU-Net 14ch, s2024)", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0307, "Wilcoxon p-value": 0.000001, "Significant (p<0.05)": "Yes"},
    {"Reference (Best)": "E3 (SegFormer 14ch, s42)", "Compared Model": "E5 (ResU-Net 17ch, s123)", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0188, "Wilcoxon p-value": 0.000394, "Significant (p<0.05)": "Yes"},
    {"Reference (Best)": "E3 (SegFormer 14ch, s42)", "Compared Model": "E7 (TorchGeo SSL4EO 17ch, s42)", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0413, "Wilcoxon p-value": 0.000036, "Significant (p<0.05)": "Yes"},
    {"Reference (Best)": "E3 (SegFormer 14ch, s42)", "Compared Model": "A2 (ResU-Net BCE-only, s2024)", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0429, "Wilcoxon p-value": 0.000000, "Significant (p<0.05)": "Yes"},
    {"Reference (Best)": "E3 (SegFormer 14ch, s42)", "Compared Model": "A1 (ResU-Net No DEM/Slope, s123)", "Positive Patches (N)": 536, "Delta Mean Patch F1": 0.0531, "Wilcoxon p-value": 0.000006, "Significant (p<0.05)": "Yes"},
    {"Reference (Best)": "E3 (SegFormer 14ch, s42)", "Compared Model": "E4 (TorchGeo SSL4EO 14ch, s2024)", "Positive Patches (N)": 536, "Delta Mean Patch F1": -0.0300, "Wilcoxon p-value": 0.000001, "Significant (p<0.05)": "Yes"},
    {"Reference (Best)": "E3 (SegFormer 14ch, s42)", "Compared Model": "E1 (U-Net Baseline, s123)", "Positive Patches (N)": 536, "Delta Mean Patch F1": 0.0002, "Wilcoxon p-value": 0.025091, "Significant (p<0.05)": "Yes"},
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


def _get_hf_settings() -> tuple:
    repo_id = ""
    hf_token = ""
    try:
        repo_id = str(st.secrets.get("HF_MODEL_REPO", "")).strip()
        hf_token = str(st.secrets.get("HF_TOKEN", "")).strip()
    except Exception:
        pass
    if not repo_id:
        repo_id = os.environ.get("HF_MODEL_REPO", "").strip() or DEFAULT_HF_MODEL_REPO
    if not hf_token:
        hf_token = os.environ.get("HF_TOKEN", "").strip()
    return repo_id, (hf_token if hf_token else False)


def _find_local_checkpoint(exp_key: str) -> str:
    rec = RECORD_BY_EXP[exp_key]
    best_seed = rec["BestSeed"]
    candidates = [
        os.path.join("weights", f"{exp_key}_s{best_seed}_best.pt"),
        os.path.join("outputs", f"{exp_key}_s{best_seed}", "best_model.pt"),
        os.path.join("weights", f"{exp_key}_s42_best.pt"),
        os.path.join("outputs", f"{exp_key}_s42", "best_model.pt"),
        os.path.join("outputs", "checkpoints", f"{exp_key}_best.pt"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return os.path.normpath(path).replace("\\", "/")
    return ""


def resolve_project_checkpoints() -> dict:
    """
    Maps each official trained experiment key to its locally available `.pt` file
    inside `weights/` or `outputs/`, preferring each experiment's best seed.
    """
    found = {}
    for rec in VERIFIED_BENCHMARK_RECORDS:
        exp_key = rec["Experiment"]
        local_path = _find_local_checkpoint(exp_key)
        if local_path:
            found[exp_key] = local_path
    return found


def has_local_dataset() -> bool:
    for split_opt in ("ValidData", "TrainData", "TestData"):
        split_dir = resolve_split_path("data", split_opt)
        img_dir = os.path.join(split_dir, "img")
        if os.path.exists(img_dir) and glob.glob(os.path.join(img_dir, "*.h5")):
            return True
    return False


@st.cache_resource(show_spinner="Downloading selected best-seed checkpoint from Hugging Face Hub...")
def fetch_hf_checkpoint_once(exp_key: str, seed: int) -> tuple:
    """
    Downloads only the single requested best-seed `.pt` file (31-131 MB) on demand
    instead of pulling the full 27-checkpoint archive (1.86 GB) on container startup.
    Returns `(local_path_or_none, error_message_or_none)`.
    """
    repo_id, token_arg = _get_hf_settings()
    fname = f"{exp_key}_s{seed}_best.pt"
    local_target = os.path.join("weights", fname)
    if os.path.exists(local_target):
        return os.path.normpath(local_target).replace("\\", "/"), None
    try:
        from huggingface_hub import hf_hub_download

        os.makedirs("weights", exist_ok=True)
        hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="model",
            local_dir="weights",
            token=token_arg,
        )
        return os.path.normpath(local_target).replace("\\", "/"), None
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "GatedRepoError" in type(exc).__name__ or "gated" in msg.lower():
            return None, (
                f"Hugging Face repo `{repo_id}` currently requires authentication (gated/401). "
                "Disable gated access in repository Settings or configure a read-only `HF_TOKEN`."
            )
        return None, msg


def ensure_model_checkpoint(exp_key: str) -> tuple:
    """
    Returns `(checkpoint_path_or_none, warning_or_error_or_none)` for an official experiment.
    Prefers the local best-seed file; otherwise falls back to local s42 if cached, or fetches on demand.
    """
    local_path = _find_local_checkpoint(exp_key)
    if local_path:
        return local_path, None
    rec = RECORD_BY_EXP[exp_key]
    return fetch_hf_checkpoint_once(exp_key, rec["BestSeed"])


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


# Official catalog (all 9 experiments ranked by 3-seed Mean Test F1); weights load on demand.
all_exp_keys = [r["Experiment"] for r in VERIFIED_BENCHMARK_RECORDS]

# ----------------- SIDEBAR CONTROLS (TRAINED MODELS ONLY) -----------------
st.sidebar.markdown('<div class="ls-side-brand">Landslide4Sense</div>', unsafe_allow_html=True)
st.sidebar.markdown(
    '<div class="ls-side-note">Multi-model satellite landslide segmentation workbench (9 configs, 27 trained runs).</div>',
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="ls-side-group">1. Trained Model</div>', unsafe_allow_html=True)
selected_exp_key = st.sidebar.selectbox(
    "Select Model:",
    all_exp_keys,
    index=0,
    format_func=lambda k: RECORD_BY_EXP[k]["Label"],
    help="All 9 official experiments trained across 3 seeds (42, 123, 2024), ranked by Mean TestData F1 (TTA d4_8x).",
)
sel_rec = RECORD_BY_EXP[selected_exp_key]
checkpoint_path, sync_err = ensure_model_checkpoint(selected_exp_key)
checkpoint_map = resolve_project_checkpoints()
available_exp_keys = list(checkpoint_map.keys())
sel_macro_f1, sel_pix_acc = compute_macro_and_acc(sel_rec)
active_weight_name = os.path.basename(checkpoint_path) if checkpoint_path else f"Not synced (s{sel_rec['BestSeed']})"
st.sidebar.markdown(
    f"""
    <div class="ls-side-spec">
        <strong>TYPE</strong> {sel_rec['Type']}<br>
        <strong>BANDS</strong> {sel_rec['Band Mode']} &middot; <strong>BEST</strong> s{sel_rec['BestSeed']}<br>
        <strong>PARAMS</strong> {sel_rec['Params (M)']:.2f}M ({sel_rec['SizeMB']:.1f} MiB)<br>
        <strong>MEAN F1</strong> {sel_rec['MeanF1']:.4f} &plusmn; {sel_rec['StdF1']:.4f} (3 seeds)<br>
        <strong>BEST F1</strong> {sel_rec['Test F1']:.4f} &middot; <strong>IoU</strong> {sel_rec['Test IoU']:.4f}<br>
        <strong>MACRO</strong> {sel_macro_f1:.4f} &middot; <strong>ACC</strong> {sel_pix_acc:.2f}%
        <hr class="ls-spec-divider">
        <div class="ls-spec-kicker">Architecture Spec</div>
        <strong>ARCH</strong> {sel_rec['Arch']}<br>
        <strong>ENC</strong> {sel_rec['Encoder']}<br>
        <strong>BOTTLENECK</strong> {sel_rec['Bottleneck']}<br>
        <strong>DEC</strong> {sel_rec['Decoder']}<br>
        <strong>PRETRAIN</strong> {sel_rec['Pretrain']}<br>
        <strong>LOSS</strong> {sel_rec['Loss']}<br>
        <strong>TRAIN</strong> {sel_rec['Schedule']}<br>
        <strong>FILE</strong> <span class="ls-file-val">{active_weight_name}</span>
    </div>
    """,
    unsafe_allow_html=True,
)
if sync_err:
    st.sidebar.warning(sync_err)
    if st.sidebar.button("Retry Download", use_container_width=True):
        fetch_hf_checkpoint_once.clear()
        st.rerun()

st.sidebar.markdown('<div class="ls-side-group">2. Inference Controls</div>', unsafe_allow_html=True)
tta_mode = st.sidebar.segmented_control(
    "Test-Time Augmentation (TTA):",
    options=["none", "d4_4x", "d4_8x"],
    default="d4_4x",
    help="Averages sigmoid probabilities across spatial flips and 90-degree rotations (benchmark uses d4_8x).",
) or "d4_4x"

model = device = model_meta = None
default_thr = float(sel_rec["Threshold"])
if checkpoint_path:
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
                    ALOS PALSAR topography across 9 experiments x 3 seeds (27 trained runs: U-Net, ResU-Net, SegFormer MiT-B2, TorchGeo SSL4EO-S12).
                </p>
            </div>
            <div class="ls-status-pill">
                <span class="ls-dot-live"></span>
                <span>{len(available_exp_keys)}/9 Cached &middot; 27 Runs Verified</span>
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
    if model is None:
        st.warning(
            f"Checkpoint for **{sel_rec['Code']} ({sel_rec['Model']})** is not cached locally yet. "
            f"{sync_err or ''} Tabs 2 to 4 (Hero Comparison, 9-Model Benchmark, and Methodology) remain fully available."
        )
    elif raw_img is None:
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
                    ["4-Panel", "Error Map", "Overlay", "Heatmap", "Matrix"]
                    if gt_mask is not None
                    else ["2-Panel", "Overlay", "Heatmap"]
                )
                active_view = st.segmented_control(
                    "Inspection View:",
                    options=view_options,
                    default=view_options[0],
                    label_visibility="collapsed",
                ) or view_options[0]

                if active_view == "4-Panel" and gt_mask is not None:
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
                elif active_view == "2-Panel":
                    r1c1, r1c2 = st.columns(2)
                    with r1c1:
                        render_image_figure(
                            build_rgb_overlay(rgb_vis, pred_mask),
                            f"RGB + Prediction Overlay (Th={threshold:.2f})",
                        )
                    with r1c2:
                        render_image_figure(prob_map, "Probability Heatmap [0-1]", cmap="inferno", vmin=0, vmax=1, colorbar=True)
                elif active_view == "Error Map" and gt_mask is not None:
                    render_image_figure(
                        build_spatial_error_map(rgb_vis, gt_mask, pred_mask),
                        f"{sel_rec['Code']}: Spatial Error Map (TP / FP / FN)",
                        figsize=(6.0, 6.0),
                    )
                elif active_view == "Matrix" and gt_mask is not None:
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
                elif active_view == "Overlay":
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
                            <div class="ls-stat-item"><span class="k">Prec / Recall</span><span class="v">{pm['precision']:.4f} / {pm['recall']:.4f}</span></div>
                            <div class="ls-stat-item"><span class="k">TP / FP / FN</span><span class="v">{pm['tp']:,} / {pm['fp']:,} / {pm['fn']:,}</span></div>
                            <div class="ls-stat-item"><span class="k">Pred Area</span><span class="v">{area_info['area_hectares']:.2f} Ha ({area_info['area_m2']:,.0f} m²)</span></div>
                            <div class="ls-stat-item"><span class="k">GT Area</span><span class="v">{pm['gt_area_ha']:.2f} Ha ({pm['gt_pixel_pct']:.2f}%)</span></div>
                            <div class="ls-stat-item"><span class="k">Area Delta</span><span class="v">{delta_sign}{area_delta:.2f} Ha</span></div>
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
            <span>RGB | Ground Truth | TP/FP/FN Error Maps across all 9 experiments</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cmp_mode = st.segmented_control(
        "Comparison Mode:",
        options=["All Models Hero", "Research Groups", "Head-to-Head (2 Models)"],
        default="All Models Hero",
        label_visibility="collapsed",
    ) or "All Models Hero"

    hero_meta_path = os.path.join("assets", "comparisons", "hero_metrics_summary.json")
    hero_meta = {}
    if os.path.exists(hero_meta_path):
        try:
            with open(hero_meta_path, "r", encoding="utf-8") as fh:
                hero_meta = json.load(fh)
        except Exception:
            hero_meta = {}

    if cmp_mode == "All Models Hero":
        colab_hero_path = os.path.join("assets", "comparisons", "hero_9model_colab_d4_8x.png")
        showcase_options = list(SHOWCASE_HERO_PATCHES)
        if os.path.exists(colab_hero_path):
            showcase_options.append(("colab_9model", "TestData #799: All-9 Best-Seed (Cloudy Slope Diagnostic, TTA=d4_8x)"))

        sel_col, btn_col = st.columns([2.2, 1.0], gap="medium")
        with sel_col:
            patch_slug = st.selectbox(
                "Pre-Rendered Showcase Patch (Instant, Zero Extra RAM):",
                [s for s, _ in showcase_options],
                format_func=lambda s: dict(showcase_options)[s],
            )
        if patch_slug == "colab_9model":
            png_path = colab_hero_path
            dl_label = "Download All-9 Hero PNG"
        else:
            p9 = os.path.join("assets", "comparisons", f"hero_all9_{patch_slug}.png")
            p8 = os.path.join("assets", "comparisons", f"hero_all8_{patch_slug}.png")
            png_path = p9 if os.path.exists(p9) else p8
            dl_label = "Download All-9 Hero PNG" if os.path.exists(p9) else "Download Pre-Rendered Hero PNG"

        if os.path.exists(png_path):
            with open(png_path, "rb") as fimg:
                png_bytes = fimg.read()
            with btn_col:
                st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
                st.download_button(
                    label=dl_label,
                    data=png_bytes,
                    file_name=os.path.basename(png_path),
                    mime="image/png",
                    use_container_width=True,
                )
            with st.container(border=True):
                st.image(png_bytes, use_container_width=True)

            if patch_slug in hero_meta:
                m_dict = hero_meta[patch_slug]["models"]
                tbl_rows = []
                for ek in ALL9_CANONICAL_ORDER:
                    if ek in m_dict:
                        r = RECORD_BY_EXP[ek]
                        mm = m_dict[ek]
                        tbl_rows.append({
                            "Code": r["Code"],
                            "Model": r["Model"],
                            "Bands": r["Band Mode"].split()[0],
                            "t*": mm["threshold"],
                            "F1": mm["f1"],
                            "Macro F1": mm["macro_f1"],
                            "IoU": mm["iou"],
                            "Prec": mm["precision"],
                            "Recall": mm["recall"],
                            "Pred (Ha)": mm["pred_area_ha"],
                            "GT (Ha)": mm["gt_area_ha"],
                        })
                df_pm = pd.DataFrame(tbl_rows).sort_values("F1", ascending=False).reset_index(drop=True)
                st.dataframe(
                    df_pm,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Code": st.column_config.TextColumn("Code", width="small"),
                        "Model": st.column_config.TextColumn("Model", width="medium"),
                        "Bands": st.column_config.TextColumn("Bands", width="small"),
                        "t*": st.column_config.NumberColumn("t*", format="%.2f", width="small"),
                        "F1": st.column_config.NumberColumn("Patch F1", format="%.4f", width="small"),
                        "Macro F1": st.column_config.NumberColumn("Macro F1", format="%.4f", width="small"),
                        "IoU": st.column_config.NumberColumn("IoU", format="%.4f", width="small"),
                        "Prec": st.column_config.NumberColumn("Prec", format="%.4f", width="small"),
                        "Recall": st.column_config.NumberColumn("Recall", format="%.4f", width="small"),
                        "Pred (Ha)": st.column_config.NumberColumn("Pred Ha", format="%.2f", width="small"),
                        "GT (Ha)": st.column_config.NumberColumn("GT Ha", format="%.2f", width="small"),
                    },
                )
                extra_note = (
                    " Showing pre-rendered All-8 (s42) showcase grid; select TestData #799 (All-9 Best-Seed) in the dropdown "
                    "or re-run `python src/generate_hero_comparisons.py --tta d4_8x` with all 9 best seeds cached."
                    if os.path.basename(png_path).startswith("hero_all8_")
                    else ""
                )
                st.caption(
                    "Note: The terracotta border highlights the highest F1 on this individual patch. "
                    "Single-patch rankings vary by terrain, cloud cover, and scar size; use the full "
                    "800-patch, 3-seed TestData benchmark in Tab 3 for overall model ranking." + extra_note
                )
            elif patch_slug == "colab_9model":
                st.caption(
                    "Exported directly from Google Colab T4 GPU after completing all 27 runs (9 best-seed models, TTA=d4_8x, locked ValidData threshold t*)."
                )
        else:
            st.info(
                f"Pre-rendered figure `{png_path}` not found. Run `python src/generate_hero_comparisons.py --tta d4_8x` "
                "or generate a live comparison below."
            )

        with st.expander(f"Generate Live Multi-Model Hero on Current Sidebar Patch ({sample_short})"):
            st.caption(
                f"Evaluates all locally cached official checkpoints ({len(available_exp_keys)}/9 cached) sequentially "
                "(one model in memory at a time with gc.collect) using the active TTA mode and noise filter."
            )
            if raw_img is None:
                st.info("Load or upload an .h5 patch in the sidebar first.")
            elif len(available_exp_keys) < 2:
                st.info("Select and sync at least 2 checkpoints to run live multi-model comparison.")
            elif st.button(f"Run Live {len(available_exp_keys)}-Model Hero Comparison", key="btn_live_all9"):
                live_png, live_df = run_sequential_hero_figure(
                    exp_keys=ALL9_CANONICAL_ORDER,
                    ckpt_map=checkpoint_map,
                    raw_img=raw_img,
                    gt_mask=gt_mask,
                    title=f"All-{len(available_exp_keys)} Models Live Comparison: {sample_short} (TTA={tta_mode}, Morph>={min_component_pixels}px)",
                    tta_mode=tta_mode,
                    min_pixels=min_component_pixels,
                    max_cols=6 if len(available_exp_keys) >= 9 else 5,
                )
                st.image(live_png, use_container_width=True)
                st.download_button(
                    label="Download Live Hero PNG",
                    data=live_png,
                    file_name=f"live_hero_{sample_name.replace('/', '_').replace('.h5', '')}.png",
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
                st.image(g_bytes, caption="Flagship TestData Patch #636 (Clear Scar, 6.14 Ha)", use_container_width=True)

        if raw_img is not None and len(available_exp_keys) >= 2:
            if st.button(f"Generate This Group Hero on Sidebar Patch ({sample_short})", key="btn_live_grp"):
                live_g_png, live_g_df = run_sequential_hero_figure(
                    exp_keys=grp_info["keys"],
                    ckpt_map=checkpoint_map,
                    raw_img=raw_img,
                    gt_mask=gt_mask,
                    title=f"{grp_info['label']} on {sample_short} (TTA={tta_mode})",
                    tta_mode=tta_mode,
                    min_pixels=min_component_pixels,
                    max_cols=4 if grp_key == "spectral_17ch" else 6,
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
        else:
            st.caption(
                "Memory guard active (max_entries=2 cached models + gc.collect). Downloads selected best-seed weights "
                "on demand. Defaults to E3 (Best) vs E1 (Baseline) using each model's locked threshold (t*)."
            )
            default_b = all_exp_keys.index("e1_unet") if "e1_unet" in all_exp_keys else len(all_exp_keys) - 1
            cc1, cc2 = st.columns(2, gap="medium")
            ek_a = cc1.selectbox("Model A:", all_exp_keys, index=0, format_func=lambda k: RECORD_BY_EXP[k]["Label"], key="h2h_a")
            ek_b = cc2.selectbox("Model B:", all_exp_keys, index=default_b, format_func=lambda k: RECORD_BY_EXP[k]["Label"], key="h2h_b")

            cp_a, err_a = ensure_model_checkpoint(ek_a)
            cp_b, err_b = ensure_model_checkpoint(ek_b)
            if not cp_a or not cp_b:
                st.warning(f"Unable to load both selected checkpoints locally. {err_a or err_b or ''}")
            else:
                rgb_vis = get_rgb_composite(raw_img)
                results_pair = {}
                for ek, cp_i, slot in [(ek_a, cp_a, "A"), (ek_b, cp_b, "B")]:
                    m_obj, m_dev, m_meta = load_model_cached(cp_i)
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
            <span>800 Test Patches (13.1M px) &middot; 9 Configs x 3 Seeds (27 Runs) &middot; TTA d4_8x</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="ls-highlight-grid">
            <div class="ls-hl-card primary">
                <div class="ls-metric-label">Top Single Model (E3)</div>
                <div class="ls-metric-big">0.6637</div>
                <div class="ls-metric-sub">&plusmn; 0.0208 (3 seeds) &middot; Peak s42: 0.6877</div>
            </div>
            <div class="ls-hl-card">
                <div class="ls-metric-label">Soft-Voting Ensemble (Top-3)</div>
                <div class="ls-metric-big accent">0.6896</div>
                <div class="ls-metric-sub">Morph &gt;=4px (raw 0.6893) &middot; Recall 0.7769</div>
            </div>
            <div class="ls-hl-card">
                <div class="ls-metric-label">Top Patch Detection (E4)</div>
                <div class="ls-metric-big">0.8948</div>
                <div class="ls-metric-sub">3-seed mean &middot; Peak run E7 s2024: 0.9012</div>
            </div>
            <div class="ls-hl-card">
                <div class="ls-metric-label">Topography Ablation (A1)</div>
                <div class="ls-metric-big">-0.0401</div>
                <div class="ls-metric-sub">Mean F1 drop vs E2 &middot; Patch Det -0.0623</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mean_rows = []
    best_rows = []
    for rank, r in enumerate(VERIFIED_BENCHMARK_RECORDS, start=1):
        macro_f1, pix_acc = compute_macro_and_acc(r)
        mean_rows.append({
            "#": rank,
            "Code": r["Code"],
            "Model": r["Model"],
            "Type": "TL" if r["Type"] == "Transfer Learning" else "Scratch",
            "Bands": r["Band Mode"].split()[0],
            "Params": r["Params (M)"],
            "ms/p": r["MeanLat"],
            "Mean F1": r["MeanF1"],
            "F1 (+/- Std)": f"{r['MeanF1']:.4f} +/- {r['StdF1']:.4f}",
            "Macro F1": r["MeanMacroF1"],
            "Acc %": r["MeanAcc"],
            "IoU": r["MeanIoU"],
            "IoU (+/- Std)": f"{r['MeanIoU']:.4f} +/- {r['StdIoU']:.4f}",
            "Prec": r["MeanPrec"],
            "Recall": r["MeanRec"],
            "Patch F1": r["MeanPatchF1"],
            "Best Seed": f"s{r['BestSeed']} ({r['Test F1']:.4f})",
            "Experiment": r["Experiment"],
        })
        best_rows.append({
            "Code": r["Code"],
            "Model": r["Model"],
            "Seed": r["BestSeed"],
            "Bands": r["Band Mode"].split()[0],
            "ms/p": r["Latency (ms)"],
            "t*": r["Threshold"],
            "Test F1": r["Test F1"],
            "Morph F1": r["Morph F1"],
            "Macro F1": macro_f1,
            "Acc %": pix_acc,
            "IoU": r["Test IoU"],
            "Prec": r["Precision"],
            "Recall": r["Recall"],
            "Patch F1": r["PatchDetF1"],
        })
    df_verified = pd.DataFrame(mean_rows)
    df_best = pd.DataFrame(best_rows).sort_values("Test F1", ascending=False).reset_index(drop=True)
    df_best.insert(0, "#", range(1, len(df_best) + 1))

    summary_csv = "outputs/benchmark_summary.csv"
    if os.path.exists(summary_csv):
        st.caption("Loaded live `outputs/benchmark_summary.csv` from local evaluation.")
        st.dataframe(pd.read_csv(summary_csv), use_container_width=True, hide_index=True)
    else:
        tbl_view = st.segmented_control(
            "Leaderboard View:",
            options=["Top 9 Configs (3-Seed Mean)", "Best Seed per Config (9)", "Top 9 Individual Runs (of 27)"],
            default="Top 9 Configs (3-Seed Mean)",
            label_visibility="collapsed",
        ) or "Top 9 Configs (3-Seed Mean)"

        if tbl_view == "Top 9 Configs (3-Seed Mean)":
            st.caption(
                "Verified Google Colab T4 TestData results across 3 seeds (42, 123, 2024), TTA d4_8x, synced with `benchmark_runs_raw.csv`. "
                "All 9 experiments exceed Mean Macro F1 0.80."
            )
            st.dataframe(
                df_verified.drop(columns=["Experiment", "Mean F1", "IoU"]),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "#": st.column_config.NumberColumn("#", format="%d", width="small"),
                    "Code": st.column_config.TextColumn("Code", width="small"),
                    "Model": st.column_config.TextColumn("Model", width="medium"),
                    "Type": st.column_config.TextColumn("Type", width="small"),
                    "Bands": st.column_config.TextColumn("Bands", width="small"),
                    "Params": st.column_config.NumberColumn("M", format="%.2f", width="small"),
                    "ms/p": st.column_config.NumberColumn("ms", format="%.2f", width="small"),
                    "F1 (+/- Std)": st.column_config.TextColumn("F1 (Mean +/- Std)", width="medium"),
                    "Macro F1": st.column_config.NumberColumn("Macro F1", format="%.4f", width="small"),
                    "Acc %": st.column_config.NumberColumn("Acc %", format="%.2f%%", width="small"),
                    "IoU (+/- Std)": st.column_config.TextColumn("IoU (Mean +/- Std)", width="medium"),
                    "Prec": st.column_config.NumberColumn("Prec", format="%.4f", width="small"),
                    "Recall": st.column_config.NumberColumn("Recall", format="%.4f", width="small"),
                    "Patch F1": st.column_config.NumberColumn("Patch F1", format="%.4f", width="small"),
                    "Best Seed": st.column_config.TextColumn("Best Seed", width="small"),
                },
            )
        elif tbl_view == "Best Seed per Config (9)":
            st.caption("Top-performing seed checkpoint for each of the 9 configurations (ranked by TestData Landslide F1, TTA d4_8x).")
            st.dataframe(
                df_best,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "#": st.column_config.NumberColumn("#", format="%d", width="small"),
                    "Code": st.column_config.TextColumn("Code", width="small"),
                    "Model": st.column_config.TextColumn("Model", width="medium"),
                    "Seed": st.column_config.NumberColumn("Seed", format="%d", width="small"),
                    "Bands": st.column_config.TextColumn("Bands", width="small"),
                    "ms/p": st.column_config.NumberColumn("ms", format="%.2f", width="small"),
                    "t*": st.column_config.NumberColumn("t*", format="%.2f", width="small"),
                    "Test F1": st.column_config.NumberColumn("Test F1", format="%.4f", width="small"),
                    "Morph F1": st.column_config.NumberColumn("+Morph", format="%.4f", width="small"),
                    "Macro F1": st.column_config.NumberColumn("Macro F1", format="%.4f", width="small"),
                    "Acc %": st.column_config.NumberColumn("Acc %", format="%.2f%%", width="small"),
                    "IoU": st.column_config.NumberColumn("IoU", format="%.4f", width="small"),
                    "Prec": st.column_config.NumberColumn("Prec", format="%.4f", width="small"),
                    "Recall": st.column_config.NumberColumn("Recall", format="%.4f", width="small"),
                    "Patch F1": st.column_config.NumberColumn("Patch F1", format="%.4f", width="small"),
                },
            )
        else:
            st.caption("Top 9 highest-scoring individual `.pt` checkpoints out of all 27 trained runs (TTA d4_8x, TestData 800 patches).")
            st.dataframe(
                pd.DataFrame(TOP9_SINGLE_RUN_RECORDS),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "#": st.column_config.NumberColumn("#", format="%d", width="small"),
                    "Code": st.column_config.TextColumn("Code", width="small"),
                    "Checkpoint": st.column_config.TextColumn("Checkpoint (.pt)", width="large"),
                    "Seed": st.column_config.NumberColumn("Seed", format="%d", width="small"),
                    "Bands": st.column_config.TextColumn("Bands", width="small"),
                    "t*": st.column_config.NumberColumn("t*", format="%.2f", width="small"),
                    "Val F1": st.column_config.NumberColumn("Val F1", format="%.4f", width="small"),
                    "Test F1": st.column_config.NumberColumn("Test F1", format="%.4f", width="small"),
                    "Macro F1": st.column_config.NumberColumn("Macro F1", format="%.4f", width="small"),
                    "Acc %": st.column_config.NumberColumn("Acc %", format="%.2f%%", width="small"),
                    "IoU": st.column_config.NumberColumn("IoU", format="%.4f", width="small"),
                    "Prec": st.column_config.NumberColumn("Prec", format="%.4f", width="small"),
                    "Recall": st.column_config.NumberColumn("Recall", format="%.4f", width="small"),
                    "Patch F1": st.column_config.NumberColumn("Patch F1", format="%.4f", width="small"),
                },
            )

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
                fig_b, ax_b = plt.subplots(figsize=(7.6, 4.5), facecolor="#FFFFFF")
                ax_b.set_facecolor("#FFFFFF")
                x = np.arange(len(df_verified))
                w = 0.27
                b_mf1 = ax_b.bar(x - w, df_verified["Macro F1"], w, label="Macro F1 (2-Class)", color="#9CA3AF")
                b_f1 = ax_b.bar(x, df_verified["Mean F1"], w, label="Mean Landslide F1", color="#111111")
                b_iou = ax_b.bar(x + w, df_verified["IoU"], w, label="Mean Landslide IoU", color="#B84A27")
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
                            fontsize=6.4,
                            color="#111111",
                        )
                ax_b.axhline(0.80, color="#B84A27", linestyle="--", linewidth=1.0, alpha=0.55, label="0.80 Ref")
                ax_b.set_xticks(x)
                ax_b.set_xticklabels(df_verified["Code"], fontsize=9.2, fontweight="bold")
                ax_b.set_ylim(0.0, 0.99)
                ax_b.set_ylabel("3-Seed Mean Score", fontsize=9.5, color="#525252")
                ax_b.set_title("TestData Mean Macro F1, Landslide F1 & IoU (9 Configs, TTA d4_8x)", fontsize=9.8, fontweight="bold", color="#111111", pad=26)
                ax_b.grid(axis="y", linestyle=":", alpha=0.5, color="#D2CCC0")
                ax_b.spines["top"].set_visible(False)
                ax_b.spines["right"].set_visible(False)
                ax_b.legend(
                    frameon=True,
                    facecolor="#F6F4EF",
                    edgecolor="#E6E2D8",
                    fontsize=7.6,
                    ncol=4,
                    loc="lower center",
                    bbox_to_anchor=(0.5, 1.01),
                )
                plt.tight_layout()
                st.pyplot(fig_b, use_container_width=True)
                plt.close(fig_b)
            else:
                fig_s, ax_s = plt.subplots(figsize=(7.6, 4.5), facecolor="#FFFFFF")
                ax_s.set_facecolor("#FFFFFF")
                label_offsets = {
                    "E3": (-42, 8),
                    "E6": (-48, 8),
                    "E2": (7, 5),
                    "A2": (7, -11),
                    "E7": (7, 5),
                    "E5": (7, -10),
                    "E4": (7, -11),
                    "E1": (7, 4),
                    "A1": (7, 4),
                }
                for _, row in df_verified.iterrows():
                    col = "#B84A27" if row["Type"] == "TL" else "#111111"
                    sz = max(70, float(row["Params"]) * 11)
                    ax_s.scatter(row["ms/p"], row["Mean F1"], s=sz, color=col, alpha=0.88, edgecolors="#FFFFFF", linewidths=1.2)
                    ox, oy = label_offsets.get(row["Code"], (6, 5))
                    ax_s.annotate(
                        f"{row['Code']} ({row['Mean F1']:.3f})",
                        (row["ms/p"], row["Mean F1"]),
                        textcoords="offset points",
                        xytext=(ox, oy),
                        fontsize=8.1,
                        fontweight="bold",
                        color="#111111",
                    )
                legend_pts = [
                    plt.Line2D([0], [0], marker="o", color="w", label="Transfer Learning", markerfacecolor="#B84A27", markersize=9),
                    plt.Line2D([0], [0], marker="o", color="w", label="From Scratch", markerfacecolor="#111111", markersize=9),
                ]
                ax_s.set_xlabel("Mean Inference Latency per Patch on T4 GPU (ms, lower is faster)", fontsize=9.2, color="#525252")
                ax_s.set_ylabel("3-Seed Mean TestData F1-Score", fontsize=9.2, color="#525252")
                ax_s.set_title("Accuracy vs Speed Trade-off (9 Configs, bubble size = Params M)", fontsize=9.8, fontweight="bold", color="#111111", pad=22)
                ax_s.set_xlim(0, 39)
                ax_s.set_ylim(0.598, 0.680)
                ax_s.grid(True, linestyle=":", alpha=0.55, color="#D2CCC0")
                ax_s.spines["top"].set_visible(False)
                ax_s.spines["right"].set_visible(False)
                ax_s.legend(
                    handles=legend_pts,
                    frameon=True,
                    facecolor="#F6F4EF",
                    edgecolor="#E6E2D8",
                    fontsize=8.4,
                    ncol=2,
                    loc="lower center",
                    bbox_to_anchor=(0.5, 1.01),
                )
                plt.tight_layout()
                st.pyplot(fig_s, use_container_width=True)
                plt.close(fig_s)

    with bc2:
        with st.container(border=True):
            sel_cm_exp = st.selectbox(
                "Inspect Best-Seed Confusion Matrix:",
                [r["Experiment"] for r in VERIFIED_BENCHMARK_RECORDS],
                index=0,
                format_func=lambda k: f"{RECORD_BY_EXP[k]['Label']} [s{RECORD_BY_EXP[k]['BestSeed']}]",
            )
            cm_level = st.segmented_control(
                "Matrix Granularity:",
                options=["Pixel-Level (13.1M px)", "Patch-Level (800 patches)"],
                default="Pixel-Level (13.1M px)",
                label_visibility="collapsed",
            ) or "Pixel-Level (13.1M px)"

            rec = RECORD_BY_EXP[sel_cm_exp]
            rep_json = os.path.join("outputs", f"{sel_cm_exp}_s{rec['BestSeed']}", "analysis", "evaluation_report.json")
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
                    title=f"TestData Matrix ({rec['Code']} s{rec['BestSeed']}: {rec['Model']})",
                    subtitle=f"800 patches (13.1M px) | F1={rec['Test F1']:.4f} | IoU={rec['Test IoU']:.4f}",
                    figsize=(5.2, 4.05),
                    unit="px",
                )
                st.pyplot(fig_cm_test, use_container_width=True)
                plt.close(fig_cm_test)
                st.caption(f"Exact pixel counts for best seed s{rec['BestSeed']} (13,107,200 test px, TTA=d4_8x, t*={rec['Threshold']:.2f}).")
            else:
                pcm_src = live_patch_det
                if pcm_src is not None:
                    fig_pcm = plot_confusion_matrix(
                        tn=pcm_src["tn"],
                        fp=pcm_src["fp"],
                        fn=pcm_src["fn"],
                        tp=pcm_src["tp"],
                        title=f"Patch-Level Matrix ({rec['Code']} s{rec['BestSeed']})",
                        subtitle=f"{pcm_src['n_patches']} patches | F1={pcm_src['f1']:.4f} | Acc={pcm_src['accuracy']*100:.2f}%",
                        figsize=(5.2, 4.05),
                        unit="patches",
                    )
                    st.pyplot(fig_pcm, use_container_width=True)
                    plt.close(fig_pcm)
                else:
                    vp = rec["PatchCM"]
                    fig_pcm = plot_confusion_matrix(
                        tn=vp["tn"],
                        fp=vp["fp"],
                        fn=vp["fn"],
                        tp=vp["tp"],
                        title=f"Patch-Level Matrix ({rec['Code']} s{vp['seed']}: {rec['Model']})",
                        subtitle=f"{vp['n']} patches | TTA={vp['tta']} | F1={vp['f1']:.4f} | Acc={vp['acc']:.2f}%",
                        figsize=(5.2, 4.05),
                        unit="patches",
                    )
                    st.pyplot(fig_pcm, use_container_width=True)
                    plt.close(fig_pcm)
                    st.caption(f"Verified from Google Drive `evaluation_report.json` (best seed s{vp['seed']}, >= 4 px, TTA={vp['tta']}).")

    st.markdown(
        """
        <div class="ls-section-header">
            <h2>Soft-Voting Ensemble (Top-3 Mixed-Channel)</h2>
            <span>E3 s42 (0.45) + E6 s42 (0.30) + E5 s42 (0.25) | TTA d4_8x | locked t* = 0.40</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    ens_json = "outputs/ensemble_top3/ensemble_report.json"
    ens_show = VERIFIED_ENSEMBLE_RECORD
    ens_source_note = "Verified from Google Drive `outputs/ensemble_top3/ensemble_report.json` (800 TestData patches, TTA d4_8x, zero retraining)."
    if os.path.exists(ens_json):
        try:
            with open(ens_json, "r", encoding="utf-8") as fe:
                ens_data = json.load(fe)
            em = ens_data.get("test_tta_tuned") or ens_data.get("valid_tta_tuned")
            emm = ens_data.get("test_tta_morph") or em
            ep = ens_data.get("test_patch_detection") or ens_data.get("valid_patch_detection")
            if em:
                ens_show = {
                    "test_f1": em["f1"],
                    "test_morph_f1": emm["f1"],
                    "macro_f1": em["macro_f1"],
                    "pixel_acc_pct": em["accuracy"] * 100.0,
                    "iou": em["iou"],
                    "recall": em["recall"],
                    "precision": em["precision"],
                    "patch_f1": ep["f1"] if ep else 0.0,
                    "patch_acc_pct": ep["accuracy"] * 100.0 if ep else 0.0,
                }
                ens_source_note = "Loaded live from local `outputs/ensemble_top3/ensemble_report.json`."
        except Exception:
            pass
    with st.container(border=True):
        ec1, ec2, ec3, ec4, ec5 = st.columns(5)
        ec1.metric("Landslide F1 (TTA)", f"{ens_show['test_f1']:.4f}", f"{ens_show['test_f1'] - 0.6877:+.4f} vs E3 s42")
        ec2.metric("F1 + Morph (>=4px)", f"{ens_show['test_morph_f1']:.4f}", f"{ens_show['test_morph_f1'] - 0.6877:+.4f} vs E3 s42")
        ec3.metric("Macro F1 / Acc", f"{ens_show['macro_f1']:.4f}", f"{ens_show['pixel_acc_pct']:.2f}% px")
        ec4.metric("IoU / Recall", f"{ens_show['iou']:.4f}", f"R={ens_show['recall']:.4f}")
        ec5.metric("Patch Det (800p)", f"{ens_show['patch_f1']:.4f}", f"Acc {ens_show['patch_acc_pct']:.2f}%")
        st.caption(ens_source_note)

    st.markdown(
        """
        <div class="ls-section-header">
            <h2>Paired Wilcoxon Signed-Rank Statistical Significance</h2>
            <span>N=536 positive TestData patches vs E3 (SegFormer 14ch, s42) &middot; TTA d4_8x</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    sig_csv = "outputs/statistical_significance.csv"
    if os.path.exists(sig_csv):
        st.dataframe(pd.read_csv(sig_csv), use_container_width=True, hide_index=True)
    else:
        st.caption(
            "Global/Micro F1 weights larger landslide scars proportionally (where E3 s42 excels: 0.6877), "
            "whereas Delta Mean Patch F1 weights every patch equally (where full-resolution CNN and SSL4EO skips achieve higher recall on smaller scars)."
        )
        st.dataframe(
            pd.DataFrame(VERIFIED_WILCOXON_RECORDS),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Reference (Best)": st.column_config.TextColumn("Reference", width="medium"),
                "Compared Model": st.column_config.TextColumn("Compared Model", width="medium"),
                "Positive Patches (N)": st.column_config.NumberColumn("N", format="%d", width="small"),
                "Delta Mean Patch F1": st.column_config.NumberColumn("Delta Patch F1", format="%+.4f", width="small"),
                "Wilcoxon p-value": st.column_config.NumberColumn("p-value", format="%.6f", width="small"),
                "Significant (p<0.05)": st.column_config.TextColumn("Sig. (p<0.05)", width="small"),
            },
        )

    colab_bar = os.path.join("assets", "comparisons", "benchmark_comparison_9model.png")
    colab_curves = os.path.join("assets", "comparisons", "all_models_learning_curves.png")
    if os.path.exists(colab_bar) or os.path.exists(colab_curves):
        with st.expander("Colab Training Curves & 9-Model Benchmark Plots"):
            if os.path.exists(colab_bar):
                st.image(colab_bar, caption="Grouped 3-Seed Mean Benchmark Comparison (9 Experiments, TTA=d4_8x)", use_container_width=True)
            if os.path.exists(colab_curves):
                st.image(colab_curves, caption="Training & Validation Learning Curves across Completed Runs", use_container_width=True)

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
        {"Comparison Type": "1. Architecture (14ch)", "Models Compared": "E1 vs E2 vs E3 vs E4", "Question Answered": "Which backbone (CNN scratch vs Transformer TL vs Geospatial SSL) generalizes best across 3 seeds on identical 14ch input?"},
        {"Comparison Type": "2. Spectral Indices", "Models Compared": "E2/E5, E3/E6, E4/E7", "Question Answered": "Do NDVI, NDWI, and BSI (17ch) improve F1, Precision, or Patch Detection across CNN, ViT, and SSL4EO backbones?"},
        {"Comparison Type": "3. Ablation Study", "Models Compared": "E2 vs A1, E2 vs A2", "Question Answered": "How much do ALOS PALSAR DEM/Slope (+0.0401 Mean F1) and Batch Dice Loss (+0.0499 Mean Recall) contribute?"},
        {"Comparison Type": "4. Qualitative Hero & Compute", "Models Compared": "All 9 models (Best, Moderate, Hard)", "Question Answered": "Where do TP/FP/FN occur visually, and what is the 3-seed F1 vs latency (ms/patch) trade-off?"},
    ])
    st.dataframe(
        fw_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Comparison Type": st.column_config.TextColumn("Tier", width="small"),
            "Models Compared": st.column_config.TextColumn("Models", width="small"),
            "Question Answered": st.column_config.TextColumn("Scientific Question Answered", width="large"),
        },
    )

    st.markdown(
        """
        <div class="ls-section-header">
            <h2>Complete 9-Model Architecture Specifications</h2>
            <span>Exact encoder stages, bottleneck, decoder, pretraining &amp; loss (E1-E7, A1, A2)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    arch_rows = [
        {
            "Code": RECORD_BY_EXP[ek]["Code"],
            "Architecture": RECORD_BY_EXP[ek]["Arch"],
            "Bands": RECORD_BY_EXP[ek]["Band Mode"].split()[0],
            "Encoder": RECORD_BY_EXP[ek]["Encoder"],
            "Bottleneck": RECORD_BY_EXP[ek]["Bottleneck"],
            "Decoder": RECORD_BY_EXP[ek]["Decoder"],
            "Loss": RECORD_BY_EXP[ek]["Loss"],
            "Params": f"{RECORD_BY_EXP[ek]['ExactParams']:,}",
        }
        for ek in ALL9_CANONICAL_ORDER
    ]
    st.dataframe(pd.DataFrame(arch_rows), use_container_width=True, hide_index=True)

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
        - **Split Sizes (Paired 128x128 .h5):** `TrainData = 3,799` | `ValidData = 245` | `TestData = 800` (13,107,200 pixels; 247,531 positive; ~1.89% landslide class).
        - **Pretrained Transfer Learning Sources:**
          - **SMP SegFormer (`MiT-B2`, E3 & E6):** [`smp-hub/mit_b2.imagenet`](https://huggingface.co/smp-hub/mit_b2.imagenet) (ImageNet-1K pretrained Mix Transformer; [Xie et al., 2021](https://arxiv.org/abs/2105.15203)).
          - **TorchGeo `SSL4EO-S12 ResNet-50` (E4 & E7):** [`torchgeo/resnet50_sentinel2_all_moco`](https://huggingface.co/torchgeo/resnet50_sentinel2_all_moco) (self-supervised MoCo v2 on ~3M Sentinel-2 13-band patches; [Wang et al., 2023](https://arxiv.org/abs/2211.07044)).
          - **Trained Project Weights Hub:** [`ahmaddidan/landslide4u-models`](https://huggingface.co/ahmaddidan/landslide4u-models) (27 `.pt` checkpoints via Git LFS, 1.86 GB total; loaded on demand per selected model).
        - **Training Configuration:** 3 random seeds (`42, 123, 2024`), `AdamW` (`weight_decay=1e-4`), `batch_size=16`, `lr=5e-4` (scratch, 80 epochs / 19,040 iters) or `lr=4e-4` with differential LR `0.25x`/`0.20x` (transfer learning, 60 epochs / 14,280 iters), Linear Warmup + Cosine Annealing, `BCE + Batch Dice Loss`, AMP `fp16`, D4 spatial augmentation, TTA `d4_8x`, and validation-locked threshold tuning (`t*`).
        """
    )

    st.markdown(
        """
        <div class="ls-section-header">
            <h2>17-Channel Input Specification</h2>
            <span>12 Sentinel-2 Optical + 2 ALOS PALSAR + 3 Engineered Indices</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    band_df = pd.DataFrame({
        "Index": list(range(14)) + [14, 15, 16],
        "Channel": BAND_NAMES_14 + SPECTRAL_INDEX_NAMES,
        "Category": ["Sentinel-2 Optical"] * 12 + ["ALOS PALSAR Topography"] * 2 + ["Engineered Spectral Index (spectral17)"] * 3,
    })
    st.dataframe(band_df, use_container_width=True, hide_index=True)
