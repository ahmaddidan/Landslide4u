"""
Global Evaluation Metrics, Patch Metrics, & Validation Threshold Tuning.

Avoids per-patch mean averaging bias in severely imbalanced landslide segmentation
by accumulating global TP, FP, FN, TN counts across the entire split before computing
Precision, Recall, F1-Score, and IoU (Jaccard Index).
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Any, Optional


class GlobalMetricsAccumulator:
    def __init__(self, threshold: float = 0.5, eps: float = 1e-7):
        self.threshold = threshold
        self.eps = eps
        self.reset()

    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    def update(self, logits_or_probs: torch.Tensor, targets: torch.Tensor, is_logits: bool = True):
        with torch.no_grad():
            probs = torch.sigmoid(logits_or_probs) if is_logits else logits_or_probs
            preds = (probs >= self.threshold).long()
            targs = (targets >= 0.5).long()

            if preds.shape != targs.shape:
                targs = targs.view_as(preds)

            self.tp += int(((preds == 1) & (targs == 1)).sum().item())
            self.fp += int(((preds == 1) & (targs == 0)).sum().item())
            self.fn += int(((preds == 0) & (targs == 1)).sum().item())
            self.tn += int(((preds == 0) & (targs == 0)).sum().item())

    def compute(self) -> Dict[str, Any]:
        tp = float(self.tp)
        fp = float(self.fp)
        fn = float(self.fn)
        tn = float(self.tn)
        total = tp + fp + fn + tn + self.eps

        precision = tp / (tp + fp + self.eps)
        recall = tp / (tp + fn + self.eps)
        f1 = (2.0 * precision * recall) / (precision + recall + self.eps)
        f1_bg = (2.0 * tn) / (2.0 * tn + fp + fn + self.eps)
        macro_f1 = 0.5 * (f1 + f1_bg)
        iou = tp / (tp + fp + fn + self.eps)
        accuracy = (tp + tn) / total
        positive_ratio = (tp + fn) / total

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "f1_bg": f1_bg,
            "macro_f1": macro_f1,
            "iou": iou,
            "accuracy": accuracy,
            "positive_ratio": positive_ratio,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }


def compute_landslide_area(binary_mask: np.ndarray, pixel_size_m: float = 10.0) -> Dict[str, float]:
    """
    Computes physical landslide area from a binary segmentation mask.
    Landslide4Sense Sentinel-2 patches have ~10m x 10m pixel spacing (100 m^2 = 0.01 Ha per pixel).
    """
    mask_bin = (binary_mask >= 0.5)
    landslide_pixels = int(mask_bin.sum())
    total_pixels = int(mask_bin.size)
    area_m2 = landslide_pixels * (pixel_size_m ** 2)
    area_ha = area_m2 / 10000.0
    pct = (landslide_pixels / max(1, total_pixels)) * 100.0
    return {
        "landslide_pixels": landslide_pixels,
        "total_pixels": total_pixels,
        "area_pct": pct,
        "area_m2": area_m2,
        "area_hectares": area_ha,
    }


def calculate_patch_metrics(
    pred_mask: np.ndarray,
    target_mask: np.ndarray,
    pixel_size_m: float = 10.0,
    eps: float = 1e-7,
) -> Dict[str, Any]:
    """
    Computes single-patch pixel confusion matrix, Precision, Recall, F1, IoU, and physical area.
    Accepts either NumPy arrays or PyTorch tensors.
    """
    if isinstance(pred_mask, torch.Tensor):
        pred_mask = pred_mask.detach().cpu().numpy()
    if isinstance(target_mask, torch.Tensor):
        target_mask = target_mask.detach().cpu().numpy()

    preds = (pred_mask >= 0.5)
    targs = (target_mask >= 0.5)

    tp = float((preds & targs).sum())
    fp = float((preds & ~targs).sum())
    fn = float((~preds & targs).sum())
    tn = float((~preds & ~targs).sum())
    total = tp + fp + fn + tn + eps

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = (2.0 * precision * recall) / (precision + recall + eps)
    f1_bg = (2.0 * tn) / (2.0 * tn + fp + fn + eps)
    macro_f1 = 0.5 * (f1 + f1_bg)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / total

    area_pred = compute_landslide_area(preds, pixel_size_m=pixel_size_m)
    area_gt = compute_landslide_area(targs, pixel_size_m=pixel_size_m)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f1_bg": f1_bg,
        "macro_f1": macro_f1,
        "iou": iou,
        "accuracy": accuracy,
        "gt_pixel_pct": (tp + fn) / total * 100.0,
        "pred_pixel_pct": (tp + fp) / total * 100.0,
        "pred_area_m2": area_pred["area_m2"],
        "pred_area_ha": area_pred["area_hectares"],
        "gt_area_m2": area_gt["area_m2"],
        "gt_area_ha": area_gt["area_hectares"],
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def compute_patch_level_detection_metrics(
    all_probs: List[np.ndarray],
    all_targets: List[np.ndarray],
    threshold: float = 0.5,
    min_positive_pixels: int = 4,
    eps: float = 1e-7,
) -> Dict[str, Any]:
    """
    Computes patch-level landslide presence/absence detection metrics across all patches
    (e.g., 800 TestData patches): answers whether a 1.28km x 1.28km tile contains a landslide.
    """
    probs_flat = np.concatenate(all_probs, axis=0)    # (N, 1, H, W)
    targs_flat = np.concatenate(all_targets, axis=0)  # (N, 1, H, W)

    n_patches = probs_flat.shape[0]
    gt_pos = np.array([(targs_flat[i, 0] >= 0.5).sum() >= 1 for i in range(n_patches)], dtype=bool)
    pr_pos = np.array([(probs_flat[i, 0] >= threshold).sum() >= int(min_positive_pixels) for i in range(n_patches)], dtype=bool)

    tp = float((pr_pos & gt_pos).sum())
    fp = float((pr_pos & ~gt_pos).sum())
    fn = float((~pr_pos & gt_pos).sum())
    tn = float((~pr_pos & ~gt_pos).sum())
    total = tp + fp + fn + tn + eps

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = (2.0 * precision * recall) / (precision + recall + eps)
    f1_bg = (2.0 * tn) / (2.0 * tn + fp + fn + eps)
    macro_f1 = 0.5 * (f1 + f1_bg)
    accuracy = (tp + tn) / total

    return {
        "n_patches": int(n_patches),
        "min_positive_pixels": int(min_positive_pixels),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def find_optimal_threshold(
    all_probs: List[np.ndarray],
    all_targets: List[np.ndarray],
    thresholds: Optional[List[float]] = None,
    metric_key: str = "f1",
) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    """
    Sweeps probability thresholds on the validation set using global TP/FP/FN
    accumulation to locate the optimal operating threshold t*.
    """
    if thresholds is None:
        thresholds = [round(x, 2) for x in np.arange(0.15, 0.86, 0.05)]

    probs_flat = np.concatenate([p.reshape(-1) for p in all_probs], axis=0)
    targs_flat = (np.concatenate([t.reshape(-1) for t in all_targets], axis=0) >= 0.5)

    eps = 1e-7
    sweep_rows: List[Dict[str, Any]] = []
    best_thr = 0.5
    best_row: Dict[str, Any] = {}
    best_score = -1.0

    for thr in thresholds:
        preds = probs_flat >= thr
        tp = float((preds & targs_flat).sum())
        fp = float((preds & ~targs_flat).sum())
        fn = float((~preds & targs_flat).sum())
        tn = float((~preds & ~targs_flat).sum())

        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = (2.0 * precision * recall) / (precision + recall + eps)
        f1_bg = (2.0 * tn) / (2.0 * tn + fp + fn + eps)
        macro_f1 = 0.5 * (f1 + f1_bg)
        iou = tp / (tp + fp + fn + eps)
        accuracy = (tp + tn) / (tp + fp + fn + tn + eps)

        row = {
            "threshold": float(thr),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "f1_bg": f1_bg,
            "macro_f1": macro_f1,
            "iou": iou,
            "accuracy": accuracy,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }
        sweep_rows.append(row)

        if row[metric_key] > best_score:
            best_score = row[metric_key]
            best_thr = float(thr)
            best_row = row

    return best_thr, best_row, sweep_rows
