"""
Soft-Voting Multi-Model Ensemble Engine for Landslide4Sense Semantic Segmentation.

Combines calibrated sigmoid probability maps across heterogeneous trained checkpoints
(including mixed channel configurations such as `all14` 14ch + `spectral17` 17ch) with
zero retraining required. Loads one model at a time to stay within Google Colab T4 VRAM
and standard laptop RAM limits.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gc
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from typing import List, Optional, Dict, Any

from src.dataset import LandslideDataset
from src.inference import (
    load_model_from_checkpoint,
    predict_with_tta,
    predict_single_patch,
    remove_small_components,
)
from src.metrics import (
    compute_landslide_area,
    compute_patch_level_detection_metrics,
    find_optimal_threshold,
)
from src.evaluate import compute_metrics_from_arrays, export_per_patch_metrics
from src.analysis import plot_confusion_matrix, plot_threshold_sensitivity


def _normalize_weights(n_models: int, weights: Optional[List[float]]) -> List[float]:
    if not weights:
        return [1.0 / n_models] * n_models
    if len(weights) != n_models:
        raise ValueError(f"Expected {n_models} ensemble weights, got {len(weights)}.")
    w = [float(x) for x in weights]
    total = sum(w)
    if total <= 0:
        raise ValueError("Ensemble weights must sum to a positive value.")
    return [x / total for x in w]


def _collect_model_split_probs(
    checkpoint_path: str,
    data_dir: str,
    split: str,
    device: torch.device,
    tta_mode: str = "d4_4x",
    batch_size: int = 16,
) -> tuple:
    """
    Loads a single checkpoint, builds the split dataset using that checkpoint's exact
    `band_mode` and `channel_stats`, runs TTA inference, and releases the model from memory.
    """
    model, meta = load_model_from_checkpoint(checkpoint_path, device=device)
    ds_cfg = meta["config"].get("dataset", {})
    use_clip = bool(ds_cfg.get("use_outlier_clip", True))

    ds = LandslideDataset(
        data_dir=data_dir,
        split=split,
        band_mode=meta["band_mode"],
        is_train=False,
        stats_dict=meta.get("stats"),
        use_outlier_clip=use_clip,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    use_amp = (device.type == "cuda")

    probs_chunks = []
    targs_chunks = []
    with torch.no_grad():
        for imgs, masks in loader:
            imgs = imgs.to(device, non_blocking=True)
            probs = predict_with_tta(model, imgs, tta_mode=tta_mode, use_amp=use_amp)
            probs_chunks.append(probs.cpu().numpy().astype(np.float32))
            targs_chunks.append(masks.numpy().astype(np.float32))

    sample_ids = [s["id"] for s in ds.samples]
    probs_all = np.concatenate(probs_chunks, axis=0) if probs_chunks else np.empty((0, 1, 128, 128), dtype=np.float32)
    targs_all = np.concatenate(targs_chunks, axis=0) if targs_chunks else np.empty((0, 1, 128, 128), dtype=np.float32)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return probs_all, targs_all, sample_ids, ds, meta


def predict_ensemble_single_patch(
    checkpoint_paths: List[str],
    raw_img_14ch: np.ndarray,
    device: torch.device,
    weights: Optional[List[float]] = None,
    threshold: float = 0.5,
    tta_mode: str = "d4_4x",
    min_component_pixels: int = 0,
    pixel_size_m: float = 10.0,
) -> Dict[str, Any]:
    """
    Runs memory-safe weighted soft-voting ensemble inference on a single 14-channel patch.
    """
    valid_paths = [p for p in checkpoint_paths if os.path.exists(p)]
    if len(valid_paths) < 2:
        raise ValueError(f"Ensemble requires at least 2 existing checkpoints; found {len(valid_paths)}.")

    norm_w = _normalize_weights(len(valid_paths), weights)
    prob_sum = None
    member_info = []

    for ckpt_p, w in zip(valid_paths, norm_w):
        model, meta = load_model_from_checkpoint(ckpt_p, device=device)
        res = predict_single_patch(
            model=model,
            raw_img_14ch=raw_img_14ch,
            device=device,
            band_mode=meta["band_mode"],
            stats_dict=meta.get("stats"),
            threshold=threshold,
            tta_mode=tta_mode,
            min_component_pixels=0,
        )
        p_map = res["prob_map"].astype(np.float32)
        prob_sum = (w * p_map) if prob_sum is None else (prob_sum + w * p_map)
        member_info.append({
            "checkpoint": ckpt_p,
            "model_name": meta["model_name"],
            "band_mode": meta["band_mode"],
            "weight": round(w, 4),
        })
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pred_mask = (prob_sum >= threshold).astype(np.float32)
    if min_component_pixels and int(min_component_pixels) > 1:
        pred_mask = remove_small_components(pred_mask, min_pixels=int(min_component_pixels))
    area_info = compute_landslide_area(pred_mask, pixel_size_m=pixel_size_m)

    return {
        "prob_map": prob_sum,
        "pred_mask": pred_mask,
        "area_info": area_info,
        "members": member_info,
    }


def evaluate_ensemble(
    checkpoint_paths: List[str],
    data_dir: str,
    output_dir: str = "outputs/ensemble_top3",
    weights: Optional[List[float]] = None,
    tta_mode: str = "d4_4x",
    tune_threshold: bool = True,
    fixed_threshold: float = 0.5,
    min_component_pixels: int = 4,
    batch_size: int = 16,
    export_plots: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates a weighted soft-voting ensemble on ValidData (tuning optimal threshold t*)
    and TestData (using locked t*), exporting JSON report, per-patch CSV, and 300-DPI
    pixel & patch-level confusion matrices.
    """
    valid_paths = [p for p in checkpoint_paths if os.path.exists(p)]
    if len(valid_paths) < 2:
        raise FileNotFoundError(
            f"Soft-voting ensemble needs at least 2 valid checkpoints, got {len(valid_paths)}: {checkpoint_paths}"
        )

    norm_w = _normalize_weights(len(valid_paths), weights)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 72)
    print(f"[*] Soft-Voting Ensemble ({len(valid_paths)} models) | TTA={tta_mode} | Device={device}")
    for p, w in zip(valid_paths, norm_w):
        print(f"    - weight={w:.3f} | {p}")
    print("=" * 72)

    # 1. Accumulate weighted ValidData probabilities one model at a time
    val_prob_ens = None
    val_targs_ref = None
    val_ids_ref = None
    val_ds_ref = None
    members_meta = []

    for p, w in zip(valid_paths, norm_w):
        print(f"[*] ValidData inference: {os.path.basename(os.path.dirname(p))}/{os.path.basename(p)} (w={w:.3f})...")
        probs, targs, sids, ds, meta = _collect_model_split_probs(
            p, data_dir=data_dir, split="ValidData", device=device, tta_mode=tta_mode, batch_size=batch_size
        )
        if val_ids_ref is None:
            val_ids_ref = sids
            val_targs_ref = targs
            val_ds_ref = ds
            val_prob_ens = w * probs
        else:
            assert sids == val_ids_ref, "ValidData sample ID ordering mismatch across ensemble members!"
            val_prob_ens += w * probs
        members_meta.append({
            "checkpoint": p,
            "model_name": meta["model_name"],
            "band_mode": meta["band_mode"],
            "in_channels": meta["in_channels"],
            "weight": round(w, 4),
        })

    val_metrics_05 = compute_metrics_from_arrays([val_prob_ens], [val_targs_ref], threshold=fixed_threshold)
    optimal_threshold = fixed_threshold
    val_metrics_tuned = val_metrics_05
    if tune_threshold:
        optimal_threshold, val_metrics_tuned, sweep_rows = find_optimal_threshold([val_prob_ens], [val_targs_ref])
        pd.DataFrame(sweep_rows).to_csv(os.path.join(output_dir, "ensemble_threshold_sweep_valid.csv"), index=False)
        if export_plots:
            fig_t = plot_threshold_sensitivity(
                sweep_rows=sweep_rows,
                best_threshold=optimal_threshold,
                title=f"Ensemble Validation Threshold Sensitivity ({len(valid_paths)} models, TTA={tta_mode})",
                save_path=os.path.join(output_dir, "ensemble_threshold_sensitivity.png"),
            )
            plt.close(fig_t)

    val_metrics_tuned = compute_metrics_from_arrays([val_prob_ens], [val_targs_ref], threshold=optimal_threshold)
    val_metrics_morph = compute_metrics_from_arrays(
        [val_prob_ens], [val_targs_ref], threshold=optimal_threshold, min_component_pixels=min_component_pixels
    )
    val_patch_det = compute_patch_level_detection_metrics(
        [val_prob_ens], [val_targs_ref], threshold=optimal_threshold, min_positive_pixels=min_component_pixels
    )

    print(
        f"[VALID] Ensemble (t*={optimal_threshold:.2f}) -> "
        f"Landslide F1: {val_metrics_tuned['f1']:.4f} | Macro F1: {val_metrics_tuned['macro_f1']:.4f} | "
        f"Pixel Acc: {val_metrics_tuned['accuracy']*100:.2f}% | IoU: {val_metrics_tuned['iou']:.4f} | "
        f"Morph(>={min_component_pixels}px) F1: {val_metrics_morph['f1']:.4f}"
    )

    # 2. Accumulate weighted TestData probabilities using locked t*
    test_metrics_tuned = None
    test_metrics_morph = None
    test_patch_det = None
    test_prob_ens = None
    test_targs_ref = None
    test_ds_ref = None

    probe_test = LandslideDataset(data_dir=data_dir, split="TestData", band_mode="all14", is_train=False)
    if len(probe_test) > 0 and probe_test.has_masks:
        test_ids_ref = None
        for p, w in zip(valid_paths, norm_w):
            print(f"[*] TestData inference: {os.path.basename(os.path.dirname(p))}/{os.path.basename(p)} (w={w:.3f})...")
            probs, targs, sids, ds, _ = _collect_model_split_probs(
                p, data_dir=data_dir, split="TestData", device=device, tta_mode=tta_mode, batch_size=batch_size
            )
            if test_ids_ref is None:
                test_ids_ref = sids
                test_targs_ref = targs
                test_ds_ref = ds
                test_prob_ens = w * probs
            else:
                assert sids == test_ids_ref, "TestData sample ID ordering mismatch across ensemble members!"
                test_prob_ens += w * probs

        test_metrics_tuned = compute_metrics_from_arrays([test_prob_ens], [test_targs_ref], threshold=optimal_threshold)
        test_metrics_morph = compute_metrics_from_arrays(
            [test_prob_ens], [test_targs_ref], threshold=optimal_threshold, min_component_pixels=min_component_pixels
        )
        test_patch_det = compute_patch_level_detection_metrics(
            [test_prob_ens], [test_targs_ref], threshold=optimal_threshold, min_positive_pixels=min_component_pixels
        )

        print("=" * 72)
        print(f"TESTDATA ENSEMBLE RESULTS ({len(test_ds_ref)} patches | locked t*={optimal_threshold:.2f}):")
        print(
            f"  TTA={tta_mode:<5}       -> F1: {test_metrics_tuned['f1']:.4f} | "
            f"Macro F1: {test_metrics_tuned['macro_f1']:.4f} | Pixel Acc: {test_metrics_tuned['accuracy']*100:.2f}% | "
            f"IoU: {test_metrics_tuned['iou']:.4f} | P: {test_metrics_tuned['precision']:.4f} | R: {test_metrics_tuned['recall']:.4f}"
        )
        print(
            f"  TTA+Morph(>={min_component_pixels}px) -> F1: {test_metrics_morph['f1']:.4f} | "
            f"Macro F1: {test_metrics_morph['macro_f1']:.4f} | IoU: {test_metrics_morph['iou']:.4f}"
        )
        print(
            f"  Confusion (Px)   -> TP: {test_metrics_tuned['tp']:,} | FP: {test_metrics_tuned['fp']:,} | "
            f"FN: {test_metrics_tuned['fn']:,} | TN: {test_metrics_tuned['tn']:,}"
        )
        print(
            f"  Patch Det ({test_patch_det['n_patches']}p) -> F1: {test_patch_det['f1']:.4f} | "
            f"Macro F1: {test_patch_det['macro_f1']:.4f} | Acc: {test_patch_det['accuracy']*100:.2f}% "
            f"(TP:{test_patch_det['tp']} FP:{test_patch_det['fp']} FN:{test_patch_det['fn']} TN:{test_patch_det['tn']})"
        )
        print("=" * 72)

    # 3. Export per-patch CSV and 300-DPI Confusion Matrices
    per_patch_csv = os.path.join(output_dir, "ensemble_per_patch_metrics.csv")
    if test_prob_ens is not None:
        export_per_patch_metrics([test_prob_ens], [test_targs_ref], test_ds_ref, optimal_threshold, per_patch_csv)
    else:
        export_per_patch_metrics([val_prob_ens], [val_targs_ref], val_ds_ref, optimal_threshold, per_patch_csv)

    saved_figs = []
    if export_plots:
        cm_m = test_metrics_tuned if test_metrics_tuned is not None else val_metrics_tuned
        pm_m = test_patch_det if test_patch_det is not None else val_patch_det
        split_tag = "TestData" if test_metrics_tuned is not None else "ValidData"

        cm_px_path = os.path.join(output_dir, f"ensemble_{split_tag}_confusion_matrix.png")
        plt.close(plot_confusion_matrix(
            tn=cm_m["tn"], fp=cm_m["fp"], fn=cm_m["fn"], tp=cm_m["tp"],
            title=f"Ensemble {split_tag} Pixel-Level Confusion Matrix ({len(valid_paths)} Models)",
            subtitle=f"TTA: {tta_mode} | t*={optimal_threshold:.2f} | Macro F1={cm_m['macro_f1']:.4f} | Landslide F1={cm_m['f1']:.4f}",
            save_path=cm_px_path,
            unit="px",
        ))
        saved_figs.append(cm_px_path)

        cm_pt_path = os.path.join(output_dir, f"ensemble_{split_tag}_patch_confusion_matrix.png")
        plt.close(plot_confusion_matrix(
            tn=pm_m["tn"], fp=pm_m["fp"], fn=pm_m["fn"], tp=pm_m["tp"],
            title=f"Ensemble {split_tag} Patch-Level Detection Matrix ({len(valid_paths)} Models)",
            subtitle=f"{pm_m['n_patches']} patches | Patch F1={pm_m['f1']:.4f} | Acc={pm_m['accuracy']*100:.2f}%",
            save_path=cm_pt_path,
            unit="patches",
        ))
        saved_figs.append(cm_pt_path)

    report = {
        "members": members_meta,
        "tta_mode": tta_mode,
        "optimal_threshold": optimal_threshold,
        "min_component_pixels": int(min_component_pixels),
        "valid_tta_05": val_metrics_05,
        "valid_tta_tuned": val_metrics_tuned,
        "valid_tta_morph": val_metrics_morph,
        "valid_patch_detection": val_patch_det,
        "test_tta_tuned": test_metrics_tuned,
        "test_tta_morph": test_metrics_morph,
        "test_patch_detection": test_patch_det,
        "per_patch_metrics_csv": per_patch_csv,
        "saved_figures": saved_figs,
    }
    report_path = os.path.join(output_dir, "ensemble_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[*] Saved ensemble report to: {report_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate Soft-Voting Multi-Model Ensemble on Landslide4Sense")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="Paths to 2+ trained best_model.pt checkpoints (e.g. e3 e6 e5)",
    )
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Optional per-model weights (e.g. 0.45 0.30 0.25)")
    parser.add_argument("--data-dir", type=str, default="data", help="Root dataset directory containing ValidData & TestData")
    parser.add_argument("--output-dir", type=str, default="outputs/ensemble_top3", help="Directory to save ensemble outputs")
    parser.add_argument("--tta", type=str, default="d4_4x", choices=["none", "d4_4x", "d4_8x"], help="TTA mode")
    parser.add_argument("--no-tune", action="store_true", help="Disable threshold tuning on ValidData")
    parser.add_argument("--threshold", type=float, default=0.5, help="Fixed threshold if --no-tune is passed")
    parser.add_argument("--min-pixels", type=int, default=4, help="Morphological filter minimum connected pixels")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size")
    args = parser.parse_args()

    evaluate_ensemble(
        checkpoint_paths=args.checkpoints,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        weights=args.weights,
        tta_mode=args.tta,
        tune_threshold=not args.no_tune,
        fixed_threshold=args.threshold,
        min_component_pixels=args.min_pixels,
        batch_size=args.batch_size,
        export_plots=True,
    )


if __name__ == "__main__":
    main()
