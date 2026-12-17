"""
Generates publication-grade All-Model & Research-Group Qualitative Hero Comparison
figures (RGB | Ground Truth | TP/FP/FN Spatial Error Maps) across all 9 trained
Landslide4Sense checkpoints (E1-E7, A1, A2), preferring each experiment's best seed
from the 3-seed (42, 123, 2024) TTA=d4_8x benchmark.

Loads one checkpoint at a time so generation runs cleanly on both Google Colab GPU
and standard CPU laptops. Saves static PNGs to `assets/comparisons/` for instant
zero-RAM viewing in Streamlit Community Cloud and direct inclusion in academic reports.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gc
import json
import argparse
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.inference import load_model_from_checkpoint, predict_single_patch, remove_small_components
from src.metrics import calculate_patch_metrics, compute_landslide_area
from src.analysis import plot_multi_model_comparison

ALL_MODEL_SPECS = [
    ("e1_unet", "E1: U-Net\n(all14, s123)"),
    ("e2_resunet", "E2: ResU-Net\n(all14, s2024)"),
    ("e3_smp_segformer_mitb2", "E3: SegFormer MiT-B2\n(all14, s42)"),
    ("e4_torchgeo_ssl4eo_unet", "E4: TorchGeo SSL4EO\n(all14, s2024)"),
    ("e5_resunet_spectral17", "E5: ResU-Net\n(spectral17, s123)"),
    ("e6_smp_segformer_mitb2_spectral17", "E6: SegFormer MiT-B2\n(spectral17, s42)"),
    ("e7_torchgeo_ssl4eo_spectral17", "E7: TorchGeo SSL4EO\n(spectral17, s42)"),
    ("a1_resunet_12ch", "A1: ResU-Net\n(12ch, s123)"),
    ("a2_resunet_bce", "A2: ResU-Net\n(BCE-only, s2024)"),
]

BEST_SEEDS = {
    "e1_unet": 123,
    "e2_resunet": 2024,
    "e3_smp_segformer_mitb2": 42,
    "e4_torchgeo_ssl4eo_unet": 2024,
    "e5_resunet_spectral17": 123,
    "e6_smp_segformer_mitb2_spectral17": 42,
    "e7_torchgeo_ssl4eo_spectral17": 42,
    "a1_resunet_12ch": 123,
    "a2_resunet_bce": 2024,
}

RESEARCH_GROUPS = {
    "arch_14ch": (
        "Architecture Comparison (14ch Baseline vs Transfer Learning)",
        ["e1_unet", "e2_resunet", "e3_smp_segformer_mitb2", "e4_torchgeo_ssl4eo_unet"],
        6,
    ),
    "spectral_17ch": (
        "Feature Engineering Comparison (14ch vs 17ch + NDVI/NDWI/BSI)",
        [
            "e2_resunet",
            "e5_resunet_spectral17",
            "e3_smp_segformer_mitb2",
            "e6_smp_segformer_mitb2_spectral17",
            "e4_torchgeo_ssl4eo_unet",
            "e7_torchgeo_ssl4eo_spectral17",
        ],
        4,
    ),
    "ablation": (
        "Ablation Study (Full ResU-Net vs No DEM/Slope vs BCE-only)",
        ["e2_resunet", "a1_resunet_12ch", "a2_resunet_bce"],
        5,
    ),
}

DEFAULT_PATCHES = [
    ("test_636_best", "samples/img/image_test_636.h5", "samples/mask/mask_test_636.h5", "TestData Patch #636 (Clear Scar, 6.14 Ha)"),
    ("test_165_large", "samples/img/image_test_165.h5", "samples/mask/mask_test_165.h5", "TestData Patch #165 (Large Event, 19.53 Ha)"),
    ("valid_3_moderate", "samples/img/image_3.h5", "samples/mask/mask_3.h5", "ValidData Patch #3 (Moderate Case, 9.17 Ha)"),
    ("valid_6_moderate", "samples/img/image_6.h5", "samples/mask/mask_6.h5", "ValidData Patch #6 (Multi-Scar Moderate, 9.73 Ha)"),
    ("valid_4_hard", "samples/img/image_4.h5", "samples/mask/mask_4.h5", "ValidData Patch #4 (Fragmented Terrain, 4.30 Ha)"),
    ("test_788_hard", "samples/img/image_test_788.h5", "samples/mask/mask_test_788.h5", "TestData Patch #788 (Subtle Hard Case, 1.37 Ha)"),
]

RESEARCH_GROUP_PATCHES = [
    ("test_636_best", "test636"),
    ("test_165_large", "test165"),
    ("valid_4_hard", "valid4"),
]

# Top-3 Mixed-Channel Soft-Voting Ensemble (verified weights & ValidData-locked t* = 0.40)
ENSEMBLE_WEIGHTS = {
    "e3_smp_segformer_mitb2": 0.45,
    "e6_smp_segformer_mitb2_spectral17": 0.30,
    "e5_resunet_spectral17": 0.25,
}
ENSEMBLE_THRESHOLD = 0.40


def _resolve_checkpoint(exp_key: str, weights_dir: str) -> str:
    seed = BEST_SEEDS.get(exp_key, 42)
    candidates = [
        os.path.join(weights_dir, f"{exp_key}_s{seed}_best.pt"),
        os.path.join("outputs", f"{exp_key}_s{seed}", "best_model.pt"),
        os.path.join(weights_dir, f"{exp_key}_s42_best.pt"),
        os.path.join("outputs", f"{exp_key}_s42", "best_model.pt"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return ""


def generate_all_comparisons(
    weights_dir: str = "weights",
    output_dir: str = "assets/comparisons",
    tta_mode: str = "d4_8x",
    min_component_pixels: int = 4,
    dpi: int = 200,
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    available_specs = []
    for key, label in ALL_MODEL_SPECS:
        cp = _resolve_checkpoint(key, weights_dir)
        if cp:
            available_specs.append((key, label, cp))
        else:
            print(f"[Skip] Checkpoint not found for {key}")

    if len(available_specs) < 2:
        raise FileNotFoundError(f"Need at least 2 trained checkpoints in '{weights_dir}/' or 'outputs/'.")

    # Load all target patches once
    loaded_patches = []
    for slug, img_p, msk_p, title_label in DEFAULT_PATCHES:
        if not (os.path.exists(img_p) and os.path.exists(msk_p)):
            print(f"[Skip] Sample pair missing: {img_p}")
            continue
        with h5py.File(img_p, "r") as hf:
            raw_img = np.nan_to_num(np.array(hf["img"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        with h5py.File(msk_p, "r") as hf:
            gt_mask = (np.nan_to_num(np.array(hf["mask"], dtype=np.float32), nan=0.0) > 0.5).astype(np.float32)
        loaded_patches.append((slug, raw_img, gt_mask, title_label))

    # Predict one model at a time across all loaded patches (low RAM footprint)
    preds_by_patch = {slug: {} for slug, _, _, _ in loaded_patches}
    probs_for_ens = {slug: {} for slug, _, _, _ in loaded_patches}
    metrics_summary = {}

    for key, label, cp in available_specs:
        print(f"[*] Running {key} (TTA={tta_mode}, morph>={min_component_pixels}px) across {len(loaded_patches)} patches...")
        model, meta = load_model_from_checkpoint(cp, device=device)
        thr = float(meta.get("optimal_threshold", 0.5) or 0.5)
        for slug, raw_img, gt_mask, _ in loaded_patches:
            res = predict_single_patch(
                model=model,
                raw_img_14ch=raw_img,
                device=device,
                band_mode=meta["band_mode"],
                stats_dict=meta.get("stats"),
                threshold=thr,
                tta_mode=tta_mode,
                min_component_pixels=min_component_pixels,
            )
            if key in ENSEMBLE_WEIGHTS:
                probs_for_ens[slug][key] = res["prob_map"].astype(np.float32)
            pm = calculate_patch_metrics(res["pred_mask"], gt_mask)
            preds_by_patch[slug][key] = {
                "name": label,
                "pred_mask": res["pred_mask"],
                "threshold": thr,
                "metrics": {
                    "f1": round(pm["f1"], 4),
                    "macro_f1": round(pm["macro_f1"], 4),
                    "iou": round(pm["iou"], 4),
                    "precision": round(pm["precision"], 4),
                    "recall": round(pm["recall"], 4),
                    "accuracy_pct": round(pm["accuracy"] * 100.0, 2),
                    "tp": int(pm["tp"]),
                    "fp": int(pm["fp"]),
                    "fn": int(pm["fn"]),
                    "tn": int(pm["tn"]),
                    "pred_area_ha": round(res["area_info"]["area_hectares"], 2),
                    "gt_area_ha": round(pm["gt_area_ha"], 2),
                    "threshold": round(thr, 2),
                },
            }
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Compute verified Top-3 Soft-Voting Ensemble (0.45 E3 + 0.30 E6 + 0.25 E5) for symmetrical 12-panel (2x6) grid
    for slug, _, gt_mask, _ in loaded_patches:
        if all(k in probs_for_ens[slug] for k in ENSEMBLE_WEIGHTS):
            ens_prob = sum(w * probs_for_ens[slug][k] for k, w in ENSEMBLE_WEIGHTS.items())
            ens_mask = (ens_prob >= ENSEMBLE_THRESHOLD).astype(np.float32)
            if min_component_pixels > 1:
                ens_mask = remove_small_components(ens_mask, min_pixels=min_component_pixels)
            pm_e = calculate_patch_metrics(ens_mask, gt_mask)
            area_e = compute_landslide_area(ens_mask)
            preds_by_patch[slug]["ensemble_top3"] = {
                "name": "ENS: Soft-Voting Top-3\n(E3+E6+E5, mixed)",
                "pred_mask": ens_mask,
                "threshold": ENSEMBLE_THRESHOLD,
                "metrics": {
                    "f1": round(pm_e["f1"], 4),
                    "macro_f1": round(pm_e["macro_f1"], 4),
                    "iou": round(pm_e["iou"], 4),
                    "precision": round(pm_e["precision"], 4),
                    "recall": round(pm_e["recall"], 4),
                    "accuracy_pct": round(pm_e["accuracy"] * 100.0, 2),
                    "tp": int(pm_e["tp"]),
                    "fp": int(pm_e["fp"]),
                    "fn": int(pm_e["fn"]),
                    "tn": int(pm_e["tn"]),
                    "pred_area_ha": round(area_e["area_hectares"], 2),
                    "gt_area_ha": round(pm_e["gt_area_ha"], 2),
                    "threshold": ENSEMBLE_THRESHOLD,
                },
            }

    # Export All-N + Top-3 Ensemble Hero Grids (symmetrical 2x6 = 12 panels for 9 models + Ensemble)
    n_models = len(available_specs)
    grid_cols = 6 if n_models >= 9 else 5
    prefix = f"hero_all{n_models}"
    for slug, raw_img, gt_mask, title_label in loaded_patches:
        ordered_preds = [preds_by_patch[slug][k] for k, _, _ in available_specs]
        has_ens = "ensemble_top3" in preds_by_patch[slug]
        if has_ens:
            ordered_preds.append(preds_by_patch[slug]["ensemble_top3"])
        out_png = os.path.join(output_dir, f"{prefix}_{slug}.png")
        ens_lbl = " + Top-3 Ensemble" if has_ens else ""
        fig = plot_multi_model_comparison(
            raw_img_14ch=raw_img,
            gt_mask=gt_mask,
            model_predictions=ordered_preds,
            title=f"All-{n_models} Models{ens_lbl} Qualitative Comparison: {title_label} (TTA={tta_mode}, Morph>={min_component_pixels}px)",
            save_path=out_png,
            max_cols=grid_cols,
            dpi=dpi,
        )
        plt.close(fig)
        print(f"  [SAVED] {out_png} ({os.path.getsize(out_png) / 1024:.1f} KB)")

        m_out = {k: preds_by_patch[slug][k]["metrics"] for k, _, _ in available_specs}
        if has_ens:
            m_out["ensemble_top3"] = preds_by_patch[slug]["ensemble_top3"]["metrics"]
        metrics_summary[slug] = {
            "title": title_label,
            "image_file": f"{prefix}_{slug}.png",
            "n_models": n_models,
            "has_ensemble": has_ens,
            "tta_mode": tta_mode,
            "models": m_out,
        }

    # Export Focused Research-Group Hero Figures across 3 contrasting terrain patches
    patch_lookup = {p[0]: p for p in loaded_patches}
    for p_slug, p_short in RESEARCH_GROUP_PATCHES:
        if p_slug not in patch_lookup:
            continue
        slug, raw_img, gt_mask, title_label = patch_lookup[p_slug]
        for g_slug, (g_title, keys, g_cols) in RESEARCH_GROUPS.items():
            grp_preds = [preds_by_patch[slug][k] for k in keys if k in preds_by_patch[slug]]
            if len(grp_preds) >= 2:
                out_g = os.path.join(output_dir, f"hero_group_{g_slug}_{p_short}.png")
                fig_g = plot_multi_model_comparison(
                    raw_img_14ch=raw_img,
                    gt_mask=gt_mask,
                    model_predictions=grp_preds,
                    title=f"{g_title}: {title_label} (TTA={tta_mode})",
                    save_path=out_g,
                    max_cols=g_cols,
                    dpi=dpi,
                )
                plt.close(fig_g)
                print(f"  [SAVED] {out_g} ({os.path.getsize(out_g) / 1024:.1f} KB)")

    summary_path = os.path.join(output_dir, "hero_metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"[*] Saved exact hero metrics summary to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate All-9 & Research-Group Hero Comparison PNGs")
    parser.add_argument("--weights-dir", type=str, default="weights")
    parser.add_argument("--output-dir", type=str, default="assets/comparisons")
    parser.add_argument("--tta", type=str, default="d4_8x", choices=["none", "d4_4x", "d4_8x"])
    parser.add_argument("--min-pixels", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    generate_all_comparisons(
        weights_dir=args.weights_dir,
        output_dir=args.output_dir,
        tta_mode=args.tta,
        min_component_pixels=args.min_pixels,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
