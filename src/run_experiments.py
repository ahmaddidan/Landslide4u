"""
Multi-Model & Band-Configuration Benchmark Runner.
Trains selected experiments (U-Net, ResU-Net, SMP Transfer Learning, TorchGeo SSL4EO-S12,
plus Spectral17 & Ablations), runs TTA + Threshold-Tuned evaluation, aggregates Mean +/- Std,
and exports CSV, Markdown, and benchmark comparison bar charts.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import yaml
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import List, Optional

from src.train import train
from src.evaluate import evaluate_checkpoint
from src.analysis import plot_model_benchmark_comparison

DEFAULT_CONFIGS = [
    "configs/e1_unet.yaml",
    "configs/e2_resunet.yaml",
    "configs/e3_smp_segformer_mitb2.yaml",
    "configs/e4_torchgeo_ssl4eo_unet.yaml",
    "configs/e5_resunet_spectral17.yaml",
]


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
                max_plot_samples=3,
            )
            # Prefer TestData TTA metrics if labeled TestData exists, else ValidData TTA tuned
            primary = ev_report["test_tta_tuned"] or ev_report["valid_tta_tuned"]
            eval_split = "TestData" if ev_report["test_tta_tuned"] is not None else "ValidData"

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
                "iou": primary["iou"],
                "precision": primary["precision"],
                "recall": primary["recall"],
                "valid_no_tta_f1": ev_report["valid_no_tta"]["f1"],
                "valid_tta_f1": ev_report["valid_tta_tuned"]["f1"],
                "checkpoint": tr_summary["best_checkpoint"],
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
        iou_m, iou_s = grp["iou"].mean(), grp["iou"].std(ddof=ddof)
        p_m, p_s = grp["precision"].mean(), grp["precision"].std(ddof=ddof)
        r_m, r_s = grp["recall"].mean(), grp["recall"].std(ddof=ddof)

        agg_rows.append({
            "Experiment": exp,
            "Model": grp["model"].iloc[0],
            "Band Mode": f"{grp['band_mode'].iloc[0]} ({grp['channels'].iloc[0]}ch)",
            "Split": grp["eval_split"].iloc[0],
            "Seeds": n,
            "F1-Score": f"{f1_m:.4f} +/- {f1_s:.4f}" if n > 1 else f"{f1_m:.4f}",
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
    md_text += df_summary.to_markdown(index=False) + "\n\n"
    md_text += "## Raw Run Records\n\n" + df_raw.to_markdown(index=False) + "\n"
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write(md_text)

    if len(plot_rows) > 0:
        fig = plot_model_benchmark_comparison(
            pd.DataFrame(plot_rows),
            save_path=os.path.join(output_dir, "benchmark_comparison.png"),
        )
        plt.close(fig)

    print("\n" + "=" * 72)
    print(df_summary.to_string(index=False))
    print("=" * 72)
    return df_summary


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
