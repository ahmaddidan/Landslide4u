"""
Multi-Model & Band-Configuration Benchmark Runner.
Trains selected experiments (U-Net, ResU-Net, SMP Transfer Learning, TorchGeo SSL4EO-S12,
plus Spectral17 & Ablations), runs TTA + Threshold-Tuned evaluation, aggregates Mean +/- Std,
and exports CSV, Markdown, and benchmark comparison bar charts.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gc
import argparse
import h5py
import yaml
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import List, Optional

from src.train import train
from src.evaluate import evaluate_checkpoint
from src.dataset import LandslideDataset
from src.inference import load_model_from_checkpoint, predict_single_patch
from src.analysis import plot_model_benchmark_comparison, plot_multi_model_comparison

DEFAULT_CONFIGS = [
    "configs/e1_unet.yaml",
    "configs/e2_resunet.yaml",
    "configs/e3_smp_segformer_mitb2.yaml",
    "configs/e4_torchgeo_ssl4eo_unet.yaml",
    "configs/e5_resunet_spectral17.yaml",
    "configs/e6_smp_segformer_mitb2_spectral17.yaml",
    "configs/e7_torchgeo_ssl4eo_spectral17.yaml",
    "configs/a1_resunet_12ch.yaml",
    "configs/a2_resunet_bce.yaml",
]


def _df_to_markdown_safe(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return "```text\n" + df.to_string(index=False) + "\n```"


def run_benchmark(
    config_paths: List[str],
    seeds: List[int],
    data_dir: Optional[str] = None,
    output_dir: str = "outputs",
    tta_mode: str = "d4_4x",
    smoke_train: bool = False,
    disable_pretrained: bool = False,
) -> pd.DataFrame:
    rows = []
    for cfg_path in config_paths:
        if not os.path.exists(cfg_path):
            print(f"[Warning] Config not found: {cfg_path}")
            continue
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        exp_name = cfg.get("experiment_name", "exp")

        for seed in seeds:
            tr_summary = train(
                config_path=cfg_path,
                override_seed=seed,
                override_data_dir=data_dir,
                override_output_dir=output_dir,
                smoke_train=smoke_train,
                auto_resume=True,
                disable_pretrained_download=disable_pretrained,
            )
            ev_report = evaluate_checkpoint(
                checkpoint_path=tr_summary["best_checkpoint"],
                data_dir=data_dir,
                output_dir=tr_summary["exp_dir"],
                tta_mode=tta_mode,
                tune_threshold=True,
                export_plots=True,
                max_plot_samples=4,
            )
            # Prefer TestData TTA metrics if labeled TestData exists, else ValidData TTA tuned
            primary = ev_report["test_tta_tuned"] or ev_report["valid_tta_tuned"]
            eval_split = "TestData" if ev_report["test_tta_tuned"] is not None else "ValidData"

            eff = ev_report.get("model_efficiency", {})
            pdet = ev_report.get("test_patch_detection") or ev_report.get("valid_patch_detection") or {}
            rows.append({
                "experiment": exp_name,
                "model": ev_report["model_name"],
                "band_mode": ev_report["band_mode"],
                "channels": ev_report["in_channels"],
                "seed": seed,
                "eval_split": eval_split,
                "tta_mode": tta_mode,
                "optimal_threshold": ev_report["optimal_threshold"],
                "f1": primary["f1"],
                "macro_f1": primary.get("macro_f1"),
                "pixel_acc": primary.get("accuracy"),
                "patch_det_f1": pdet.get("f1"),
                "iou": primary["iou"],
                "precision": primary["precision"],
                "recall": primary["recall"],
                "params_m": eff.get("params_millions"),
                "latency_ms": eff.get("latency_ms_per_patch"),
                "valid_no_tta_f1": ev_report["valid_no_tta"]["f1"],
                "valid_tta_f1": ev_report["valid_tta_tuned"]["f1"],
                "checkpoint": tr_summary["best_checkpoint"],
                "per_patch_csv": ev_report.get("per_patch_metrics_csv"),
            })

    df_raw = pd.DataFrame(rows)
    os.makedirs(output_dir, exist_ok=True)
    raw_csv = os.path.join(output_dir, "benchmark_runs_raw.csv")
    df_raw.to_csv(raw_csv, index=False)

    # Aggregate Mean +/- Std per experiment
    agg_rows = []
    plot_rows = []
    for exp, grp in df_raw.groupby("experiment", sort=False):
        n = len(grp)
        ddof = 1 if n > 1 else 0
        f1_m, f1_s = grp["f1"].mean(), grp["f1"].std(ddof=ddof)
        mf1_m = grp["macro_f1"].mean() if "macro_f1" in grp and grp["macro_f1"].notna().any() else None
        acc_m = grp["pixel_acc"].mean() if "pixel_acc" in grp and grp["pixel_acc"].notna().any() else None
        pdet_m = grp["patch_det_f1"].mean() if "patch_det_f1" in grp and grp["patch_det_f1"].notna().any() else None
        iou_m, iou_s = grp["iou"].mean(), grp["iou"].std(ddof=ddof)
        p_m, p_s = grp["precision"].mean(), grp["precision"].std(ddof=ddof)
        r_m, r_s = grp["recall"].mean(), grp["recall"].std(ddof=ddof)

        agg_rows.append({
            "Experiment": exp,
            "Model": grp["model"].iloc[0],
            "Band Mode": f"{grp['band_mode'].iloc[0]} ({grp['channels'].iloc[0]}ch)",
            "Params (M)": grp["params_m"].iloc[0],
            "Latency (ms)": round(float(grp["latency_ms"].mean()), 2) if grp["latency_ms"].notna().any() else None,
            "Split": grp["eval_split"].iloc[0],
            "Seeds": n,
            "F1-Score": f"{f1_m:.4f} +/- {f1_s:.4f}" if n > 1 else f"{f1_m:.4f}",
            "Macro F1": f"{mf1_m:.4f}" if mf1_m is not None else None,
            "Pixel Acc": f"{acc_m*100:.2f}%" if acc_m is not None else None,
            "Patch Det F1": f"{pdet_m:.4f}" if pdet_m is not None else None,
            "IoU": f"{iou_m:.4f} +/- {iou_s:.4f}" if n > 1 else f"{iou_m:.4f}",
            "Precision": f"{p_m:.4f} +/- {p_s:.4f}" if n > 1 else f"{p_m:.4f}",
            "Recall": f"{r_m:.4f} +/- {r_s:.4f}" if n > 1 else f"{r_m:.4f}",
        })
        plot_rows.append({
            "experiment": exp,
            "f1": f1_m,
            "iou": iou_m,
            "precision": p_m,
            "recall": r_m,
        })

    df_summary = pd.DataFrame(agg_rows)
    summary_csv = os.path.join(output_dir, "benchmark_summary.csv")
    summary_md = os.path.join(output_dir, "benchmark_summary.md")
    df_summary.to_csv(summary_csv, index=False)

    md_text = "# Landslide4Sense Multi-Model Benchmark Summary\n\n"
    md_text += _df_to_markdown_safe(df_summary) + "\n\n"

    # Run paired Wilcoxon signed-rank statistical significance test when >= 2 experiments exist
    df_sig = _compute_statistical_significance(df_raw, output_dir=output_dir)
    if df_sig is not None and len(df_sig) > 0:
        md_text += "## Statistical Significance (Paired Wilcoxon Signed-Rank Test on Positive Patches)\n\n"
        md_text += _df_to_markdown_safe(df_sig) + "\n\n"

    md_text += "## Raw Run Records\n\n" + _df_to_markdown_safe(df_raw) + "\n"
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write(md_text)

    if len(plot_rows) > 0:
        fig = plot_model_benchmark_comparison(
            pd.DataFrame(plot_rows),
            save_path=os.path.join(output_dir, "benchmark_comparison.png"),
        )
        plt.close(fig)

    # Generate 4-Model (Multi-Model) Qualitative Hero Comparison Figure when >= 2 experiments ran
    if len(df_raw) > 0 and df_raw["experiment"].nunique() >= 2:
        _generate_hero_comparison(
            df_raw=df_raw,
            data_dir=data_dir or "data",
            output_dir=output_dir,
            tta_mode=tta_mode,
        )

    print("\n" + "=" * 72)
    print(df_summary.to_string(index=False))
    print("=" * 72)
    return df_summary


def _compute_statistical_significance(df_raw: pd.DataFrame, output_dir: str) -> Optional[pd.DataFrame]:
    """
    Runs a paired Wilcoxon signed-rank test on per-patch F1 scores across all
    landslide-positive patches comparing the top-performing experiment against
    every other experiment. Saves `statistical_significance.csv`.
    """
    if len(df_raw) == 0 or df_raw["experiment"].nunique() < 2 or "per_patch_csv" not in df_raw.columns:
        return None
    try:
        from scipy.stats import wilcoxon

        best_per_exp = []
        for exp_name, grp in df_raw.groupby("experiment", sort=False):
            row = grp.sort_values("f1", ascending=False).iloc[0]
            csv_p = row.get("per_patch_csv")
            if csv_p and os.path.exists(csv_p):
                best_per_exp.append((exp_name, float(row["f1"]), csv_p))

        if len(best_per_exp) < 2:
            return None

        best_per_exp.sort(key=lambda item: item[1], reverse=True)
        ref_exp, _, ref_csv = best_per_exp[0]
        df_ref = pd.read_csv(ref_csv)
        df_ref = df_ref[df_ref["gt_pixels"] > 0][["sample_id", "f1"]].rename(columns={"f1": "f1_ref"})

        sig_rows = []
        for cmp_exp, _, cmp_csv in best_per_exp[1:]:
            df_cmp = pd.read_csv(cmp_csv)
            df_cmp = df_cmp[df_cmp["gt_pixels"] > 0][["sample_id", "f1"]].rename(columns={"f1": "f1_cmp"})
            merged = pd.merge(df_ref, df_cmp, on="sample_id", how="inner")
            if len(merged) < 5:
                continue
            diffs = merged["f1_ref"].values - merged["f1_cmp"].values
            delta_mean = float(np.mean(diffs))
            if np.allclose(diffs, 0.0):
                p_val = 1.0
            else:
                _, p_val = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
                p_val = float(p_val)
            sig_rows.append({
                "Reference (Best) Model": ref_exp,
                "Compared Model": cmp_exp,
                "Positive Patches (N)": int(len(merged)),
                "Delta Mean Patch F1": round(delta_mean, 4),
                "Wilcoxon p-value": round(p_val, 6),
                "Significant (p<0.05)": "Yes" if p_val < 0.05 else "No",
            })

        if not sig_rows:
            return None
        df_sig = pd.DataFrame(sig_rows)
        sig_csv = os.path.join(output_dir, "statistical_significance.csv")
        df_sig.to_csv(sig_csv, index=False)
        print(f"[*] Saved paired Wilcoxon statistical significance report to: {sig_csv}")
        return df_sig
    except Exception as exc:
        print(f"[Warning] Statistical significance test skipped: {exc}")
        return None


def _generate_hero_comparison(
    df_raw: pd.DataFrame,
    data_dir: str,
    output_dir: str,
    tta_mode: str = "d4_4x",
    max_models: int = 10,
):
    """
    Loads the best checkpoint per experiment (up to `max_models`) and generates
    a single side-by-side qualitative hero comparison figure on a representative
    landslide patch from TestData (or ValidData fallback).
    """
    try:
        target_split = "TestData"
        ds = LandslideDataset(data_dir=data_dir, split="TestData", band_mode="all14", is_train=False)
        if len(ds) == 0 or not ds.has_masks:
            target_split = "ValidData"
            ds = LandslideDataset(data_dir=data_dir, split="ValidData", band_mode="all14", is_train=False)
        if len(ds) == 0 or not ds.has_masks:
            return None

        # Pick a representative patch whose landslide area is closest to ~600 px (clear, non-trivial scar)
        best_patch = None
        best_dist = float("inf")
        for info in ds.samples:
            if not info["mask"] or not os.path.exists(info["mask"]):
                continue
            with h5py.File(info["mask"], "r") as hf:
                m = np.array(hf["mask" if "mask" in hf else list(hf.keys())[0]], dtype=np.float32)
            pos = float((np.nan_to_num(m, nan=0.0) > 0.5).sum())
            if pos >= 150:
                dist = abs(pos - 600.0)
                if dist < best_dist:
                    best_dist = dist
                    best_patch = info
        if best_patch is None:
            return None

        with h5py.File(best_patch["img"], "r") as hf:
            raw_img = np.array(hf["img" if "img" in hf else list(hf.keys())[0]], dtype=np.float32)
        with h5py.File(best_patch["mask"], "r") as hf:
            m = np.array(hf["mask" if "mask" in hf else list(hf.keys())[0]], dtype=np.float32)
        gt_mask = (np.nan_to_num(m, nan=0.0) > 0.5).astype(np.float32)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_preds = []
        for exp_name, grp in list(df_raw.groupby("experiment", sort=False))[:max_models]:
            best_row = grp.sort_values("f1", ascending=False).iloc[0]
            chkpt_path = best_row["checkpoint"]
            if not os.path.exists(chkpt_path):
                continue
            model, meta = load_model_from_checkpoint(chkpt_path, device=device)
            thr = float(best_row["optimal_threshold"])
            res = predict_single_patch(
                model=model,
                raw_img_14ch=raw_img,
                device=device,
                band_mode=meta["band_mode"],
                stats_dict=meta.get("stats"),
                threshold=thr,
                tta_mode=tta_mode,
            )
            model_preds.append({
                "name": f"{exp_name}\n({meta['band_mode']})",
                "pred_mask": res["pred_mask"],
                "threshold": thr,
            })
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if len(model_preds) < 2:
            return None

        hero_path = os.path.join(output_dir, "hero_4model_comparison.png")
        fig = plot_multi_model_comparison(
            raw_img_14ch=raw_img,
            gt_mask=gt_mask,
            model_predictions=model_preds,
            title=f"Multi-Model Qualitative Comparison — {target_split} Patch #{best_patch['id']} (TTA={tta_mode})",
            save_path=hero_path,
            max_cols=6 if len(model_preds) >= 9 else 5,
        )
        plt.close(fig)
        print(f"[*] Exported Multi-Model Hero Comparison Figure to: {hero_path}")
        return hero_path
    except Exception as exc:
        print(f"[Warning] Hero comparison figure skipped: {exc}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Run Multi-Model Landslide4Sense Benchmark")
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--tta", type=str, default="d4_4x", choices=["none", "d4_4x", "d4_8x"])
    parser.add_argument("--smoke-train", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    run_benchmark(
        config_paths=args.configs,
        seeds=args.seeds,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        tta_mode=args.tta,
        smoke_train=args.smoke_train,
        disable_pretrained=args.no_pretrained,
    )


if __name__ == "__main__":
    main()
