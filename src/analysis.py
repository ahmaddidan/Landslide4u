"""
Spatial Error Analysis Maps (TP / FP / FN), Probability Heatmaps,
Multi-Band Spectral Diagnostics, Threshold Sensitivity, & Benchmark Visualizations.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Optional, List, Dict, Any

from src.dataset import compute_spectral_indices
from src.metrics import calculate_patch_metrics, compute_landslide_area


def stretch_band(arr: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(arr, (p_low, p_high))
    if hi > lo:
        return np.clip((arr - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    return np.zeros_like(arr, dtype=np.float32)


def get_rgb_composite(raw_img_14ch: np.ndarray) -> np.ndarray:
    """Sentinel-2 True Color RGB: B4 (idx 3), B3 (idx 2), B2 (idx 1)."""
    r = stretch_band(raw_img_14ch[:, :, 3])
    g = stretch_band(raw_img_14ch[:, :, 2])
    b = stretch_band(raw_img_14ch[:, :, 1])
    return np.stack([r, g, b], axis=-1)


def get_false_color_composite(raw_img_14ch: np.ndarray) -> np.ndarray:
    """
    Sentinel-2 Color Infrared (False Color): NIR (B8, idx 7), Red (B4, idx 3), Green (B3, idx 2).
    Healthy vegetation appears bright red; exposed landslide scars appear cyan/gray/white.
    """
    nir = stretch_band(raw_img_14ch[:, :, 7])
    red = stretch_band(raw_img_14ch[:, :, 3])
    grn = stretch_band(raw_img_14ch[:, :, 2])
    return np.stack([nir, red, grn], axis=-1)


def build_rgb_overlay(
    rgb_vis: np.ndarray,
    pred_mask: np.ndarray,
    color=(1.0, 0.15, 0.15),
    alpha: float = 0.55,
) -> np.ndarray:
    overlay = rgb_vis.copy()
    mask_bool = pred_mask >= 0.5
    for c in range(3):
        overlay[mask_bool, c] = (1.0 - alpha) * overlay[mask_bool, c] + alpha * color[c]
    return np.clip(overlay, 0.0, 1.0)


def build_spatial_error_map(
    rgb_vis: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    alpha: float = 0.72,
) -> np.ndarray:
    """
    Generates a colorblind-safe RGB-blended Spatial Error Analysis Map over Sentinel-2 imagery:
      - True Positive  (TP: Pred=1, GT=1) -> Electric Cyan  #00E5FF (0.00, 0.90, 1.00)
      - False Positive (FP: Pred=1, GT=0) -> Vivid Amber    #FFB703 (1.00, 0.72, 0.01)
      - False Negative (FN: Pred=0, GT=1) -> Hot Magenta    #FF2A6D (1.00, 0.16, 0.43)
      - True Negative  (TN: Pred=0, GT=0) -> Slightly dimmed RGB background
    """
    gt = gt_mask >= 0.5
    pr = pred_mask >= 0.5

    tp = pr & gt
    fp = pr & (~gt)
    fn = (~pr) & gt

    # Dim RGB background slightly so error classes stand out sharply over green canopy
    canvas = np.clip(rgb_vis * 0.65, 0.0, 1.0)

    colors = {
        "tp": (tp, (0.00, 0.90, 1.00)),
        "fp": (fp, (1.00, 0.72, 0.01)),
        "fn": (fn, (1.00, 0.16, 0.43)),
    }
    for _, (mask_region, col) in colors.items():
        if mask_region.any():
            for c in range(3):
                canvas[mask_region, c] = (1.0 - alpha) * canvas[mask_region, c] + alpha * col[c]

    return np.clip(canvas, 0.0, 1.0)


def plot_spatial_error_panel(
    raw_img_14ch: np.ndarray,
    gt_mask: Optional[np.ndarray],
    prob_map: np.ndarray,
    pred_mask: np.ndarray,
    title: str = "Spatial Landslide Analysis",
    threshold: float = 0.5,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    5-panel publication-grade diagnostic figure:
    (1) RGB, (2) Ground Truth, (3) Probability Heatmap, (4) RGB + Overlay, (5) TP/FP/FN Error Map.
    """
    rgb_vis = get_rgb_composite(raw_img_14ch)
    overlay = build_rgb_overlay(rgb_vis, pred_mask)

    fig, axes = plt.subplots(1, 5, figsize=(21, 4.4))

    axes[0].imshow(rgb_vis)
    axes[0].set_title("Sentinel-2 RGB (B4-B3-B2)", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    if gt_mask is not None:
        axes[1].imshow(gt_mask, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Ground Truth Mask", fontsize=10, fontweight="bold")
    else:
        axes[1].text(0.5, 0.5, "No Ground Truth", ha="center", va="center", color="gray")
        axes[1].set_title("Ground Truth Mask", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    im_heat = axes[2].imshow(prob_map, cmap="inferno", vmin=0, vmax=1)
    axes[2].set_title("Probability Heatmap", fontsize=10, fontweight="bold")
    axes[2].axis("off")
    plt.colorbar(im_heat, ax=axes[2], fraction=0.046, pad=0.04)

    area_info = compute_landslide_area(pred_mask)
    axes[3].imshow(overlay)
    axes[3].set_title(
        f"Prediction Overlay (Th={threshold:.2f})\nEst. Area: {area_info['area_hectares']:.2f} Ha",
        fontsize=10,
        fontweight="bold",
    )
    axes[3].axis("off")

    if gt_mask is not None:
        err_map = build_spatial_error_map(rgb_vis, gt_mask, pred_mask)
        pm = calculate_patch_metrics(pred_mask, gt_mask)
        axes[4].imshow(err_map)
        axes[4].set_title(
            f"Spatial Error Map (TP/FP/FN)\nF1={pm['f1']:.3f} | IoU={pm['iou']:.3f}",
            fontsize=10,
            fontweight="bold",
        )
        legend_handles = [
            mpatches.Patch(color=(0.00, 0.90, 1.00), label=f"TP ({pm['tp']:,})"),
            mpatches.Patch(color=(1.00, 0.72, 0.01), label=f"FP ({pm['fp']:,})"),
            mpatches.Patch(color=(1.00, 0.16, 0.43), label=f"FN ({pm['fn']:,})"),
        ]
        axes[4].legend(handles=legend_handles, loc="lower right", fontsize=7.5, framealpha=0.85)
    else:
        axes[4].imshow(pred_mask, cmap="Blues", vmin=0, vmax=1)
        axes[4].set_title("Binary Mask", fontsize=10, fontweight="bold")
    axes[4].axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_multiband_diagnostics(
    raw_img_14ch: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
    title: str = "Multi-Band Satellite & Spectral Index Diagnostics",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    6-panel spectral & topographic analysis:
    RGB, False Color (NIR-R-G), NDVI, BSI (Bare Soil Index), DEM Elevation, Slope.
    """
    rgb_vis = get_rgb_composite(raw_img_14ch)
    fc_vis = get_false_color_composite(raw_img_14ch)
    spec = compute_spectral_indices(raw_img_14ch)
    ndvi = spec[:, :, 0]
    bsi = spec[:, :, 2]
    slope = raw_img_14ch[:, :, 12]
    dem = raw_img_14ch[:, :, 13]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))

    axes[0, 0].imshow(rgb_vis)
    axes[0, 0].set_title("True Color RGB (B4-B3-B2)", fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(fc_vis)
    axes[0, 1].set_title("False Color NIR-R-G (B8-B4-B3)", fontweight="bold")
    axes[0, 1].axis("off")

    im_ndvi = axes[0, 2].imshow(ndvi, cmap="RdYlGn", vmin=-0.5, vmax=0.8)
    axes[0, 2].set_title("NDVI (Vegetation Loss Indicator)", fontweight="bold")
    axes[0, 2].axis("off")
    plt.colorbar(im_ndvi, ax=axes[0, 2], fraction=0.046, pad=0.04)

    im_bsi = axes[1, 0].imshow(bsi, cmap="YlOrBr", vmin=-0.5, vmax=0.6)
    axes[1, 0].set_title("BSI (Bare Soil / Scar Index)", fontweight="bold")
    axes[1, 0].axis("off")
    plt.colorbar(im_bsi, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im_dem = axes[1, 1].imshow(dem, cmap="cividis")
    axes[1, 1].set_title("ALOS PALSAR DEM (Elevation · Cividis)", fontweight="bold")
    axes[1, 1].axis("off")
    plt.colorbar(im_dem, ax=axes[1, 1], fraction=0.046, pad=0.04)

    im_slp = axes[1, 2].imshow(slope, cmap="magma")
    axes[1, 2].set_title("ALOS PALSAR Slope", fontweight="bold")
    axes[1, 2].axis("off")
    plt.colorbar(im_slp, ax=axes[1, 2], fraction=0.046, pad=0.04)

    if gt_mask is not None and gt_mask.sum() > 0:
        for ax in axes.flat:
            ax.contour(gt_mask, levels=[0.5], colors=["cyan"], linewidths=0.8)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_threshold_sensitivity(
    sweep_rows: List[Dict[str, Any]],
    best_threshold: float,
    title: str = "Validation Threshold Sensitivity Analysis",
    save_path: Optional[str] = None,
) -> plt.Figure:
    df = pd.DataFrame(sweep_rows)
    fig, ax = plt.subplots(figsize=(8.5, 5))

    ax.plot(df["threshold"], df["f1"], label="F1-Score", color="#059669", lw=2.3, marker="o")
    ax.plot(df["threshold"], df["iou"], label="IoU (Jaccard)", color="#D97706", lw=2.0, marker="s")
    ax.plot(df["threshold"], df["precision"], label="Precision", color="#2563EB", lw=1.6, linestyle="--")
    ax.plot(df["threshold"], df["recall"], label="Recall", color="#DC2626", lw=1.6, linestyle="--")

    ax.axvline(best_threshold, color="#111827", linestyle=":", lw=1.8, label=f"Optimal t* = {best_threshold:.2f}")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Confidence Threshold", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=9.5)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_model_benchmark_comparison(
    df_results: pd.DataFrame,
    title: str = "Landslide4Sense Multi-Model Benchmark Comparison",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Grouped bar chart comparing F1, IoU, Precision, and Recall across experiments.
    """
    metrics = ["f1", "iou", "precision", "recall"]
    labels = df_results["experiment"].tolist()
    x = np.arange(len(labels))
    width = 0.19
    colors = ["#059669", "#D97706", "#2563EB", "#DC2626"]
    names = ["F1-Score", "IoU", "Precision", "Recall"]

    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 2.1), 5.2))
    for i, (m, col, nm) in enumerate(zip(metrics, colors, names)):
        vals = df_results[m].values
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=nm, color=col, alpha=0.9)
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9.5)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", ncol=4, fontsize=9)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_multi_model_comparison(
    raw_img_14ch: np.ndarray,
    gt_mask: Optional[np.ndarray],
    model_predictions: List[Dict[str, Any]],
    title: str = "Multi-Model Qualitative Comparison (Spatial Error Maps)",
    save_path: Optional[str] = None,
    max_cols: int = 5,
    dpi: int = 240,
) -> plt.Figure:
    """
    Publication-grade Hero Figure comparing RGB, Ground Truth, and N models using
    TP/FP/FN Spatial Error Maps with per-model F1 and IoU readouts.

    Automatically uses a single row when `2 + N <= 6`, or wraps into a crisp multi-row
    grid (e.g., 2x5 for RGB + Ground Truth + all 8 models) so panels remain legible.
    Highlights the highest-F1 model on the patch with a crisp terracotta frame.

    Each item in `model_predictions` must contain:
      - 'name': str (display title)
      - 'pred_mask': np.ndarray (H, W) binary mask
      - optional 'threshold': float
    """
    n_models = len(model_predictions)
    has_gt = gt_mask is not None
    total_panels = (2 if has_gt else 1) + n_models

    if total_panels <= 6:
        n_rows, n_cols = 1, total_panels
    else:
        n_cols = min(max_cols, total_panels)
        n_rows = int(np.ceil(total_panels / n_cols))

    rgb_vis = get_rgb_composite(raw_img_14ch)

    # Pre-compute metrics to highlight the top-F1 model on this patch
    patch_metrics = []
    best_f1 = -1.0
    if has_gt:
        for mp in model_predictions:
            pm = calculate_patch_metrics(mp["pred_mask"], gt_mask)
            patch_metrics.append(pm)
            if pm["f1"] > best_f1:
                best_f1 = pm["f1"]

    fig_w = 3.55 * n_cols
    fig_h = 5.15 if n_rows == 1 else (4.35 * n_rows + 0.95)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), facecolor="#FFFFFF")
    axes_flat = np.array(axes).reshape(-1)

    for ax in axes_flat:
        ax.set_facecolor("#FFFFFF")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#E6E2D8")
            sp.set_linewidth(1.0)

    # Panel 0: True Color RGB
    axes_flat[0].imshow(rgb_vis)
    axes_flat[0].set_title("Sentinel-2 RGB\n(B4-B3-B2)", fontsize=9.8, fontweight="bold", color="#111111", pad=7)

    # Panel 1: Ground Truth (if provided)
    offset = 1
    if has_gt:
        gt_area = compute_landslide_area(gt_mask)
        axes_flat[1].imshow(gt_mask, cmap="gray", vmin=0, vmax=1)
        axes_flat[1].set_title(
            f"Ground Truth Mask\n({gt_area['area_hectares']:.2f} Ha | {gt_area['landslide_pixels']:,} px)",
            fontsize=9.8,
            fontweight="bold",
            color="#111111",
            pad=7,
        )
        offset = 2

    # Model panels
    for idx, mp in enumerate(model_predictions):
        ax = axes_flat[offset + idx]
        pred_mask = mp["pred_mask"]
        thr_str = f" | t*={mp['threshold']:.2f}" if mp.get("threshold") is not None else ""
        if has_gt:
            pm = patch_metrics[idx]
            err_map = build_spatial_error_map(rgb_vis, gt_mask, pred_mask)
            ax.imshow(err_map)
            is_top = (best_f1 > 0.0) and abs(pm["f1"] - best_f1) < 1e-6
            title_color = "#B84A27" if is_top else "#111111"
            ax.set_title(
                f"{mp['name']}\nF1={pm['f1']:.3f} | IoU={pm['iou']:.3f}{thr_str}",
                fontsize=9.2,
                fontweight="bold",
                color=title_color,
                pad=7,
            )
            if is_top:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#B84A27")
                    sp.set_linewidth(2.4)
        else:
            ov = build_rgb_overlay(rgb_vis, pred_mask)
            area_info = compute_landslide_area(pred_mask)
            ax.imshow(ov)
            ax.set_title(
                f"{mp['name']}\nArea={area_info['area_hectares']:.2f} Ha{thr_str}",
                fontsize=9.2,
                fontweight="bold",
                color="#111111",
                pad=7,
            )

    # Hide any unused trailing cells in multi-row grids
    for empty_i in range(total_panels, len(axes_flat)):
        axes_flat[empty_i].axis("off")

    if has_gt:
        legend_handles = [
            mpatches.Patch(color=(0.00, 0.90, 1.00), label="True Positive (Correct Landslide)"),
            mpatches.Patch(color=(1.00, 0.72, 0.01), label="False Positive (False Alarm)"),
            mpatches.Patch(color=(1.00, 0.16, 0.43), label="False Negative (Missed Landslide)"),
            mpatches.Patch(facecolor="none", edgecolor="#C2410C", linewidth=2.0, label="Top F1 on Patch"),
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=4,
            fontsize=8.8,
            frameon=True,
            edgecolor="#E2E8F0",
            facecolor="#F8FAFC",
            bbox_to_anchor=(0.5, 0.014),
        )
        bottom_margin = 0.075 if n_rows > 1 else 0.115
    else:
        bottom_margin = 0.025

    top_margin = 0.865 if n_rows > 1 else 0.775
    suptitle_y = 0.968 if n_rows > 1 else 0.955
    fig.subplots_adjust(
        left=0.015,
        right=0.985,
        top=top_margin,
        bottom=bottom_margin,
        wspace=0.08,
        hspace=0.33 if n_rows > 1 else 0.10,
    )
    fig.suptitle(title, fontsize=12.8, fontweight="bold", color="#111111", y=suptitle_y)

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0.22, facecolor="#FFFFFF")
    return fig


def plot_confusion_matrix(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    title: str = "Pixel-Level Confusion Matrix",
    subtitle: Optional[str] = None,
    save_path: Optional[str] = None,
    figsize=(5.4, 4.6),
    unit: str = "px",
) -> plt.Figure:
    """
    Renders a publication-grade 2x2 Confusion Matrix using row-normalized percentages
    for the heatmap color scale while displaying both percentage and exact counts (`px` or `patches`).
    """
    counts = np.array([[int(tn), int(fp)], [int(fn), int(tp)]], dtype=np.int64)
    row_sums = counts.sum(axis=1, keepdims=True)
    pcts = np.divide(
        counts.astype(np.float64) * 100.0,
        np.maximum(row_sums, 1),
    )

    cell_tags = [
        ["TN (Non-Landslide)", "FP (False Alarm)"],
        ["FN (Missed)", "TP (Detected)"],
    ]

    fig, ax = plt.subplots(figsize=figsize, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    im = ax.imshow(pcts, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")

    for r in range(2):
        for c in range(2):
            pct_val = pcts[r, c]
            cnt_val = counts[r, c]
            text_color = "#FFFFFF" if pct_val >= 52.0 else "#111111"
            sub_color = "#E5E7EB" if pct_val >= 52.0 else "#525252"
            ax.text(
                c,
                r - 0.10,
                f"{pct_val:.2f}%",
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color=text_color,
            )
            ax.text(
                c,
                r + 0.14,
                f"{cnt_val:,} {unit}",
                ha="center",
                va="center",
                fontsize=9.5,
                color=sub_color,
            )
            ax.text(
                c,
                r + 0.32,
                cell_tags[r][c],
                ha="center",
                va="center",
                fontsize=8.2,
                color=sub_color,
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Non-Landslide (0)", "Landslide (1)"], fontsize=9.5, color="#111111")
    ax.set_yticklabels(["Non-Landslide (0)", "Landslide (1)"], fontsize=9.5, color="#111111", rotation=90, va="center")
    ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold", color="#111111", labelpad=8)
    ax.set_ylabel("True Label", fontsize=10, fontweight="bold", color="#111111", labelpad=8)

    full_title = f"{title}\n{subtitle}" if subtitle else title
    ax.set_title(full_title, fontsize=10.5, fontweight="bold", color="#111111", pad=10)

    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Row-Normalized (%)", fontsize=8.5, color="#525252")
    cb.ax.tick_params(labelsize=8, colors="#525252")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
