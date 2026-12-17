"""
Evaluation Engine with Test-Time Augmentation (TTA), Validation Threshold Tuning,
TestData Scoring, Probability Heatmaps, & Spatial Error Analysis Maps (TP / FP / FN).
"""

import logging
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import time
import h5py
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, List

from src.dataset import LandslideDataset
from src.inference import load_model_from_checkpoint, predict_with_tta, remove_small_components
from src.metrics import (
    GlobalMetricsAccumulator,
    calculate_patch_metrics,
    compute_patch_level_detection_metrics,
    find_optimal_threshold,
)
from src.analysis import (
    plot_spatial_error_panel,
    plot_multiband_diagnostics,
    plot_threshold_sensitivity,
    plot_confusion_matrix,
)


def collect_split_predictions(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    tta_mode: str = "d4_4x",
) -> tuple:
    model.eval()
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    use_amp = (device.type == "cuda")

    with torch.no_grad():
        for imgs, masks in dataloader:
            imgs = imgs.to(device, non_blocking=True)
            probs = predict_with_tta(model, imgs, tta_mode=tta_mode, use_amp=use_amp)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(masks.numpy())

    return all_probs, all_targets


def benchmark_model_efficiency(
    model: torch.nn.Module,
    in_channels: int,
    device: torch.device,
    checkpoint_path: Optional[str] = None,
    warmup: int = 5,
    runs: int = 20,
) -> Dict[str, Any]:
    """
    Measures parameter count, checkpoint disk footprint, and mean single-patch
    (1xCx128x128) forward latency in milliseconds for accuracy-vs-compute analysis.
    """
    model.eval()
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    size_mb = (
        round(os.path.getsize(checkpoint_path) / (1024 ** 2), 2)
        if checkpoint_path and os.path.exists(checkpoint_path)
        else None
    )
    x = torch.randn(1, in_channels, 128, 128, device=device)
    use_amp = (device.type == "cuda")

    with torch.no_grad():
        for _ in range(warmup):
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    _ = model(x)
            else:
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    _ = model(x)
            else:
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, runs)

    return {
        "trainable_params": n_params,
        "params_millions": round(n_params / 1e6, 2),
        "checkpoint_size_mb": size_mb,
        "latency_ms_per_patch": round(elapsed_ms, 2),
        "device": str(device),
    }


def export_per_patch_metrics(
    all_probs: List[np.ndarray],
    all_targets: List[np.ndarray],
    dataset: LandslideDataset,
    threshold: float,
    output_csv_path: str,
) -> str:
    """
    Computes and saves per-patch segmentation metrics (F1, IoU, Precision, Recall, Area Ha)
    for every patch in `dataset` so downstream paired statistical tests (Wilcoxon) and
    error-distribution histograms can be computed directly.
    """
    probs_flat = np.concatenate(all_probs, axis=0)   # (N, 1, H, W)
    targs_flat = np.concatenate(all_targets, axis=0) # (N, 1, H, W)
    rows = []
    n_total = min(len(dataset.samples), probs_flat.shape[0])
    for idx in range(n_total):
        sid = dataset.samples[idx]["id"]
        pred_mask = (probs_flat[idx, 0] >= threshold).astype(np.float32)
        gt_mask = (targs_flat[idx, 0] > 0.5).astype(np.float32)
        pm = calculate_patch_metrics(pred_mask, gt_mask)
        rows.append({
            "sample_id": sid,
            "gt_pixels": int(gt_mask.sum()),
            "pred_pixels": int(pred_mask.sum()),
            "tp": pm["tp"],
            "fp": pm["fp"],
            "fn": pm["fn"],
            "f1": round(pm["f1"], 6),
            "iou": round(pm["iou"], 6),
            "precision": round(pm["precision"], 6),
            "recall": round(pm["recall"], 6),
            "gt_area_ha": round(pm["gt_area_ha"], 4),
            "pred_area_ha": round(pm["pred_area_ha"], 4),
        })
    os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv_path, index=False)
    return output_csv_path


def compute_metrics_from_arrays(
    all_probs: List[np.ndarray],
    all_targets: List[np.ndarray],
    threshold: float = 0.5,
    min_component_pixels: int = 0,
) -> Dict[str, Any]:
    if min_component_pixels and int(min_component_pixels) > 1:
        acc = GlobalMetricsAccumulator(threshold=0.5)
        for p_batch, t_batch in zip(all_probs, all_targets):
            cleaned_batch = np.zeros_like(p_batch, dtype=np.float32)
            for b in range(p_batch.shape[0]):
                bin_mask = (p_batch[b, 0] >= threshold).astype(np.float32)
                cleaned_batch[b, 0] = remove_small_components(bin_mask, min_pixels=int(min_component_pixels))
            acc.update(torch.from_numpy(cleaned_batch), torch.from_numpy(t_batch), is_logits=False)
    else:
        acc = GlobalMetricsAccumulator(threshold=threshold)
        for p, t in zip(all_probs, all_targets):
            acc.update(torch.from_numpy(p), torch.from_numpy(t), is_logits=False)
    m = acc.compute()
    m["threshold"] = float(threshold)
    m["min_component_pixels"] = int(min_component_pixels)
    return m


def _read_raw_h5(img_path: str, mask_path: Optional[str]):
    with h5py.File(img_path, "r") as hf:
        raw_img = np.array(hf["img" if "img" in hf else list(hf.keys())[0]], dtype=np.float32)
    gt_mask = None
    if mask_path is not None and os.path.exists(mask_path):
        with h5py.File(mask_path, "r") as hf:
            m = np.array(hf["mask" if "mask" in hf else list(hf.keys())[0]], dtype=np.float32)
        gt_mask = (np.nan_to_num(m, nan=0.0) > 0.5).astype(np.float32)
    return raw_img, gt_mask


def export_visual_analysis(
    model: torch.nn.Module,
    dataset: LandslideDataset,
    device: torch.device,
    output_dir: str,
    split_label: str,
    threshold: float = 0.5,
    tta_mode: str = "d4_4x",
    max_samples: int = 4,
    precomputed_probs: Optional[List[np.ndarray]] = None,
):
    """
    Scores all landslide-positive patches (gt_mask >= 20 px) and automatically exports:
      - Top-K Best Cases (`*_best_case_rank*_id*.png`)
      - Top-K Failure Cases (`*_failure_case_rank*_id*.png`)
      - Multi-Band Spectral & Topographic Diagnostics on the hardest failure case
    Reuses `precomputed_probs` when provided to avoid redundant full-split TTA inference.
    Falls back to exporting first `max_samples` predictions when masks are unavailable.
    """
    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    saved_paths = []
    use_amp = (device.type == "cuda")
    probs_flat = np.concatenate(precomputed_probs, axis=0) if precomputed_probs else None

    def _get_prob_map(patch_idx: int) -> np.ndarray:
        if probs_flat is not None and patch_idx < probs_flat.shape[0]:
            return probs_flat[patch_idx, 0]
        img_tensor, _ = dataset[patch_idx]
        x = img_tensor.unsqueeze(0).to(device)
        return predict_with_tta(model, x, tta_mode=tta_mode, use_amp=use_amp)[0, 0].cpu().numpy()

    if dataset.has_masks:
        scored = []
        for idx in range(len(dataset)):
            info = dataset.samples[idx]
            if info["mask"] is None or not os.path.exists(info["mask"]):
                continue
            with h5py.File(info["mask"], "r") as hf:
                m = np.array(hf["mask" if "mask" in hf else list(hf.keys())[0]], dtype=np.float32)
            gt_mask = (np.nan_to_num(m, nan=0.0) > 0.5).astype(np.float32)
            if gt_mask.sum() < 20:
                continue

            prob_map = _get_prob_map(idx)
            pred_mask = (prob_map >= threshold).astype(np.float32)
            pm = calculate_patch_metrics(pred_mask, gt_mask)
            scored.append((pm["f1"], idx, info["id"]))

        if not scored:
            return saved_paths

        scored.sort(key=lambda item: item[0], reverse=True)
        k_each = max(1, max_samples // 2)
        best_cases = scored[:k_each]
        best_indices = {item[1] for item in best_cases}
        failure_cases = [item for item in reversed(scored) if item[1] not in best_indices][:k_each]

        export_plan = []
        for rank, (f1_val, idx, sid) in enumerate(best_cases, start=1):
            export_plan.append(("best_case", rank, f1_val, idx, sid))
        for rank, (f1_val, idx, sid) in enumerate(failure_cases, start=1):
            export_plan.append(("failure_case", rank, f1_val, idx, sid))

        for case_type, rank, f1_val, idx, sample_id in export_plan:
            info = dataset.samples[idx]
            raw_img, gt_mask = _read_raw_h5(info["img"], info["mask"])
            prob_map = _get_prob_map(idx)
            pred_mask = (prob_map >= threshold).astype(np.float32)

            label_tag = "BEST CASE" if case_type == "best_case" else "FAILURE CASE"
            err_path = os.path.join(output_dir, f"{split_label}_{case_type}_rank{rank}_id{sample_id}.png")
            fig = plot_spatial_error_panel(
                raw_img_14ch=raw_img,
                gt_mask=gt_mask,
                prob_map=prob_map,
                pred_mask=pred_mask,
                title=f"{split_label} {label_tag} #{rank} (Patch #{sample_id}) | F1={f1_val:.3f} | TTA={tta_mode} | Th={threshold:.2f}",
                threshold=threshold,
                save_path=err_path,
            )
            plt.close(fig)
            saved_paths.append(err_path)

            # Save multi-band spectral & topographic diagnostics on the hardest failure case (or best case if no failure)
            if (case_type == "failure_case" and rank == 1) or (not failure_cases and case_type == "best_case" and rank == 1):
                diag_path = os.path.join(output_dir, f"{split_label}_multiband_diagnostics_{case_type}_id{sample_id}.png")
                fig_d = plot_multiband_diagnostics(
                    raw_img_14ch=raw_img,
                    gt_mask=gt_mask,
                    title=f"{split_label} {label_tag} #{rank} (Patch #{sample_id}) — Spectral Indices & Topography",
                    save_path=diag_path,
                )
                plt.close(fig_d)
                saved_paths.append(diag_path)

        return saved_paths

    # Fallback when no masks are present
    for idx in range(min(len(dataset), max_samples)):
        info = dataset.samples[idx]
        raw_img, _ = _read_raw_h5(info["img"], None)
        img_tensor, _ = dataset[idx]
        x = img_tensor.unsqueeze(0).to(device)
        prob_map = predict_with_tta(model, x, tta_mode=tta_mode, use_amp=use_amp)[0, 0].cpu().numpy()
        pred_mask = (prob_map >= threshold).astype(np.float32)

        sample_id = info["id"]
        err_path = os.path.join(output_dir, f"{split_label}_prediction_id{sample_id}.png")
        fig = plot_spatial_error_panel(
            raw_img_14ch=raw_img,
            gt_mask=None,
            prob_map=prob_map,
            pred_mask=pred_mask,
            title=f"{split_label} Patch #{sample_id} | TTA={tta_mode} | Threshold={threshold:.2f}",
            threshold=threshold,
            save_path=err_path,
        )
        plt.close(fig)
        saved_paths.append(err_path)

    return saved_paths


def evaluate_checkpoint(
    checkpoint_path: str,
    data_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    tta_mode: str = "d4_4x",
    tune_threshold: bool = True,
    fixed_threshold: float = 0.5,
    export_plots: bool = True,
    max_plot_samples: int = 4,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Loading checkpoint: {checkpoint_path} (device={device})")
    model, meta = load_model_from_checkpoint(checkpoint_path, device=device)

    config = meta["config"]
    ds_cfg = config.get("dataset", {})
    resolved_data_dir = data_dir or ds_cfg.get("data_dir", "data")
    band_mode = meta["band_mode"]
    stats_dict = meta["stats"]
    use_clip = bool(ds_cfg.get("use_outlier_clip", True))

    exp_dir = output_dir or os.path.dirname(os.path.abspath(checkpoint_path))
    analysis_dir = os.path.join(exp_dir, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    valid_ds = LandslideDataset(
        data_dir=resolved_data_dir,
        split=ds_cfg.get("valid_split", "ValidData"),
        band_mode=band_mode,
        is_train=False,
        stats_dict=stats_dict,
        use_outlier_clip=use_clip,
    )
    test_ds = LandslideDataset(
        data_dir=resolved_data_dir,
        split=ds_cfg.get("test_split", "TestData"),
        band_mode=band_mode,
        is_train=False,
        stats_dict=stats_dict,
        use_outlier_clip=use_clip,
    )

    batch_size = int(config.get("training", {}).get("batch_size", 16))
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # 1. Evaluate ValidData WITHOUT TTA vs WITH TTA
    print(f"[*] Evaluating ValidData ({len(valid_ds)} patches) without TTA...")
    val_probs_no_tta, val_targs = collect_split_predictions(model, valid_loader, device, tta_mode="none")
    val_metrics_no_tta = compute_metrics_from_arrays(val_probs_no_tta, val_targs, threshold=fixed_threshold)

    print(f"[*] Evaluating ValidData ({len(valid_ds)} patches) WITH TTA ({tta_mode})...")
    val_probs_tta, _ = collect_split_predictions(model, valid_loader, device, tta_mode=tta_mode)
    val_metrics_tta_05 = compute_metrics_from_arrays(val_probs_tta, val_targs, threshold=fixed_threshold)

    # 2. Threshold tuning strictly on ValidData (TTA probabilities)
    optimal_threshold = fixed_threshold
    val_metrics_tuned = val_metrics_tta_05
    sweep_rows = []
    if tune_threshold:
        optimal_threshold, val_metrics_tuned, sweep_rows = find_optimal_threshold(val_probs_tta, val_targs)
        pd.DataFrame(sweep_rows).to_csv(os.path.join(analysis_dir, "threshold_sweep_valid.csv"), index=False)
        val_metrics_tuned = compute_metrics_from_arrays(val_probs_tta, val_targs, threshold=optimal_threshold)
        if export_plots:
            fig_t = plot_threshold_sensitivity(
                sweep_rows=sweep_rows,
                best_threshold=optimal_threshold,
                title=f"Validation Threshold Sensitivity ({meta['model_name']}, {band_mode}, TTA={tta_mode})",
                save_path=os.path.join(analysis_dir, "threshold_sensitivity.png"),
            )
            plt.close(fig_t)

        # Atomically persist optimal threshold back into checkpoint for web app & deployment
        chkpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(chkpt, dict) and "model_state_dict" in chkpt:
            chkpt["optimal_threshold"] = optimal_threshold
            tmp_path = f"{checkpoint_path}.tmp"
            try:
                torch.save(chkpt, tmp_path)
                os.replace(tmp_path, checkpoint_path)
            except Exception:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError as rm_err:
                        logging.getLogger(__name__).debug("Failed cleaning temp checkpoint %s: %s", tmp_path, rm_err)
                raise

    val_metrics_tta_morph4 = compute_metrics_from_arrays(
        val_probs_tta, val_targs, threshold=optimal_threshold, min_component_pixels=4
    )

    val_patch_det = compute_patch_level_detection_metrics(
        val_probs_tta, val_targs, threshold=optimal_threshold, min_positive_pixels=4
    )

    print("=" * 68)
    print(f"VALIDATION COMPARISON ({meta['model_name']} | {band_mode}):")
    print(f"  No-TTA (Th=0.50)       -> F1: {val_metrics_no_tta['f1']:.4f} | IoU: {val_metrics_no_tta['iou']:.4f} | P: {val_metrics_no_tta['precision']:.4f} | R: {val_metrics_no_tta['recall']:.4f}")
    print(f"  TTA={tta_mode:<5} (Th=0.50)   -> F1: {val_metrics_tta_05['f1']:.4f} | IoU: {val_metrics_tta_05['iou']:.4f} | P: {val_metrics_tta_05['precision']:.4f} | R: {val_metrics_tta_05['recall']:.4f}")
    print(f"  TTA={tta_mode:<5} (Th={optimal_threshold:.2f}*)  -> F1: {val_metrics_tuned['f1']:.4f} | Macro F1: {val_metrics_tuned['macro_f1']:.4f} | Pixel Acc: {val_metrics_tuned['accuracy']*100:.2f}% | IoU: {val_metrics_tuned['iou']:.4f}")
    print(f"  TTA+Morph(>=4px)       -> F1: {val_metrics_tta_morph4['f1']:.4f} | Macro F1: {val_metrics_tta_morph4['macro_f1']:.4f} | IoU: {val_metrics_tta_morph4['iou']:.4f}")
    print(f"  Patch Detection ({len(valid_ds)}p) -> F1: {val_patch_det['f1']:.4f} | Acc: {val_patch_det['accuracy']*100:.2f}% (TP:{val_patch_det['tp']} FP:{val_patch_det['fp']} FN:{val_patch_det['fn']} TN:{val_patch_det['tn']})")
    print("=" * 68)

    # 3. Evaluate TestData using locked optimal threshold from ValidData
    test_metrics_no_tta = None
    test_metrics_tta = None
    test_metrics_tta_morph4 = None
    test_patch_det = None
    if len(test_ds) > 0 and test_ds.has_masks:
        print(f"[*] Evaluating TestData ({len(test_ds)} patches) with locked threshold t*={optimal_threshold:.2f} ...")
        test_probs_no_tta, test_targs = collect_split_predictions(model, test_loader, device, tta_mode="none")
        test_metrics_no_tta = compute_metrics_from_arrays(test_probs_no_tta, test_targs, threshold=optimal_threshold)

        test_probs_tta, _ = collect_split_predictions(model, test_loader, device, tta_mode=tta_mode)
        test_metrics_tta = compute_metrics_from_arrays(test_probs_tta, test_targs, threshold=optimal_threshold)
        test_metrics_tta_morph4 = compute_metrics_from_arrays(
            test_probs_tta, test_targs, threshold=optimal_threshold, min_component_pixels=4
        )
        test_patch_det = compute_patch_level_detection_metrics(
            test_probs_tta, test_targs, threshold=optimal_threshold, min_positive_pixels=4
        )

        print("=" * 68)
        print(f"TESTDATA RESULTS ({len(test_ds)} patches | locked t*={optimal_threshold:.2f}):")
        print(f"  No-TTA           -> F1: {test_metrics_no_tta['f1']:.4f} | IoU: {test_metrics_no_tta['iou']:.4f} | P: {test_metrics_no_tta['precision']:.4f} | R: {test_metrics_no_tta['recall']:.4f}")
        print(f"  TTA={tta_mode:<5}       -> F1: {test_metrics_tta['f1']:.4f} | Macro F1: {test_metrics_tta['macro_f1']:.4f} | Pixel Acc: {test_metrics_tta['accuracy']*100:.2f}% | IoU: {test_metrics_tta['iou']:.4f}")
        print(f"  TTA+Morph(>=4px) -> F1: {test_metrics_tta_morph4['f1']:.4f} | Macro F1: {test_metrics_tta_morph4['macro_f1']:.4f} | IoU: {test_metrics_tta_morph4['iou']:.4f}")
        print(f"  Confusion (Px)   -> TP: {test_metrics_tta['tp']:,} | FP: {test_metrics_tta['fp']:,} | FN: {test_metrics_tta['fn']:,} | TN: {test_metrics_tta['tn']:,}")
        print(f"  Patch Det ({len(test_ds)}p) -> F1: {test_patch_det['f1']:.4f} | Macro F1: {test_patch_det['macro_f1']:.4f} | Acc: {test_patch_det['accuracy']*100:.2f}% (TP:{test_patch_det['tp']} FP:{test_patch_det['fp']} FN:{test_patch_det['fn']} TN:{test_patch_det['tn']})")
        print("=" * 68)
    else:
        print("[Info] TestData has no ground-truth masks; skipping quantitative TestData scoring.")

    # 4. Export per-patch metrics CSV (for Wilcoxon significance test) & model efficiency profile
    per_patch_csv = os.path.join(analysis_dir, "per_patch_metrics.csv")
    if len(test_ds) > 0 and test_ds.has_masks:
        export_per_patch_metrics(test_probs_tta, test_targs, test_ds, optimal_threshold, per_patch_csv)
    else:
        export_per_patch_metrics(val_probs_tta, val_targs, valid_ds, optimal_threshold, per_patch_csv)

    efficiency = benchmark_model_efficiency(
        model=model,
        in_channels=int(meta["in_channels"]),
        device=device,
        checkpoint_path=checkpoint_path,
    )
    print(
        f"[*] Efficiency Profile: {efficiency['params_millions']:.2f}M params | "
        f"{efficiency['latency_ms_per_patch']:.2f} ms/patch ({efficiency['device']})"
    )

    # 5. Generate Confusion Matrix + Best-Case vs Failure-Case Spatial Error Maps & Multi-Band Diagnostics
    saved_figs = []
    if export_plots:
        cm_metrics = test_metrics_tta if test_metrics_tta is not None else val_metrics_tuned
        cm_split = "TestData" if test_metrics_tta is not None else "ValidData"
        cm_path = os.path.join(analysis_dir, f"{cm_split}_confusion_matrix.png")
        fig_cm = plot_confusion_matrix(
            tn=cm_metrics["tn"],
            fp=cm_metrics["fp"],
            fn=cm_metrics["fn"],
            tp=cm_metrics["tp"],
            title=f"{cm_split} Pixel-Level Confusion Matrix ({meta['model_name']})",
            subtitle=f"Band: {band_mode} | TTA: {tta_mode} | Macro F1={cm_metrics['macro_f1']:.4f} | Landslide F1={cm_metrics['f1']:.4f}",
            save_path=cm_path,
            unit="px",
        )
        plt.close(fig_cm)
        saved_figs.append(cm_path)

        patch_cm = test_patch_det if test_patch_det is not None else val_patch_det
        patch_cm_path = os.path.join(analysis_dir, f"{cm_split}_patch_confusion_matrix.png")
        fig_pcm = plot_confusion_matrix(
            tn=patch_cm["tn"],
            fp=patch_cm["fp"],
            fn=patch_cm["fn"],
            tp=patch_cm["tp"],
            title=f"{cm_split} Patch-Level Detection Matrix ({meta['model_name']})",
            subtitle=f"{patch_cm['n_patches']} patches | Patch F1={patch_cm['f1']:.4f} | Acc={patch_cm['accuracy']*100:.2f}%",
            save_path=patch_cm_path,
            unit="patches",
        )
        plt.close(fig_pcm)
        saved_figs.append(patch_cm_path)

        target_ds = test_ds if (len(test_ds) > 0 and test_ds.has_masks) else valid_ds
        target_name = "TestData" if target_ds is test_ds else "ValidData"
        target_probs = test_probs_tta if target_ds is test_ds else val_probs_tta
        saved_figs.extend(
            export_visual_analysis(
                model=model,
                dataset=target_ds,
                device=device,
                output_dir=analysis_dir,
                split_label=target_name,
                threshold=optimal_threshold,
                tta_mode=tta_mode,
                max_samples=max_plot_samples,
                precomputed_probs=target_probs,
            )
        )
        print(f"[*] Exported {len(saved_figs)} confusion matrix, best/failure case & diagnostic plots to {analysis_dir}")

    report = {
        "checkpoint": checkpoint_path,
        "model_name": meta["model_name"],
        "band_mode": band_mode,
        "in_channels": meta["in_channels"],
        "tta_mode": tta_mode,
        "optimal_threshold": optimal_threshold,
        "model_efficiency": efficiency,
        "per_patch_metrics_csv": per_patch_csv,
        "valid_no_tta": val_metrics_no_tta,
        "valid_tta_05": val_metrics_tta_05,
        "valid_tta_tuned": val_metrics_tuned,
        "valid_tta_morph4": val_metrics_tta_morph4,
        "valid_patch_detection": val_patch_det,
        "test_no_tta": test_metrics_no_tta,
        "test_tta_tuned": test_metrics_tta,
        "test_tta_morph4": test_metrics_tta_morph4,
        "test_patch_detection": test_patch_det,
        "saved_figures": saved_figs,
    }
    report_path = os.path.join(analysis_dir, "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[*] Saved complete evaluation report to: {report_path}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate Landslide4Sense Checkpoint with TTA & Spatial Error Analysis")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt checkpoint")
    parser.add_argument("--data-dir", type=str, default=None, help="Override data root directory")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to store evaluation outputs")
    parser.add_argument("--tta", type=str, default="d4_4x", choices=["none", "d4_4x", "d4_8x"], help="TTA mode")
    parser.add_argument("--no-tune", action="store_true", help="Disable validation threshold tuning (keep 0.5)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Default fixed threshold")
    parser.add_argument("--max-plots", type=int, default=4, help="Max spatial error maps to export")
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        tta_mode=args.tta,
        tune_threshold=not args.no_tune,
        fixed_threshold=args.threshold,
        export_plots=True,
        max_plot_samples=args.max_plots,
    )


if __name__ == "__main__":
    main()
