"""
Training History Plotter & Visualizer
Reads CSV training history logs and generates publication-grade figures:
1. Loss Curves (Train Loss vs Validation Loss)
2. Metric Curves (Validation F1-Score & IoU over epochs)
3. Model Comparison Curves (e.g. U-Net vs ResU-Net)
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import glob
import argparse
import pandas as pd
import matplotlib.pyplot as plt

def plot_single_history(csv_path: str, output_dir: str):
    base_name = os.path.splitext(os.path.basename(csv_path))[0]
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 1. Loss Curve
    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss", color="#2563EB", lw=2)
    axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss", color="#DC2626", lw=2, linestyle="--")
    axes[0].set_title(f"Loss Curves - {base_name}", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Loss", fontsize=11)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=10)

    # 2. Metric Curves (F1 & IoU)
    axes[1].plot(df["epoch"], df["val_f1"], label="Val F1-Score", color="#059669", lw=2)
    axes[1].plot(df["epoch"], df["val_iou"], label="Val IoU", color="#D97706", lw=2, linestyle="--")
    axes[1].plot(df["epoch"], df["val_precision"], label="Precision", color="#6B7280", lw=1.2, alpha=0.7)
    axes[1].plot(df["epoch"], df["val_recall"], label="Recall", color="#8B5CF6", lw=1.2, alpha=0.7)
    axes[1].set_title(f"Metrics Progression - {base_name}", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Score [0 - 1]", fontsize=11)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=10)

    plt.tight_layout()
    out_path = os.path.join(output_dir, f"{base_name}_curves.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[*] Saved curve plot to: {out_path}")

def plot_comparison(log_dir: str, output_dir: str):
    csv_files = glob.glob(os.path.join(log_dir, "*_history.csv"))
    if len(csv_files) < 2:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    palette = ["#2563EB", "#DC2626", "#059669", "#D97706", "#8B5CF6"]

    for i, f in enumerate(csv_files[:5]):
        label = os.path.splitext(os.path.basename(f))[0].replace("_history", "")
        df = pd.read_csv(f)
        c = palette[i % len(palette)]
        axes[0].plot(df["epoch"], df["val_loss"], label=f"{label} Val Loss", color=c, lw=1.8)
        axes[1].plot(df["epoch"], df["val_f1"], label=f"{label} Val F1", color=c, lw=1.8)

    axes[0].set_title("Validation Loss Comparison", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Loss", fontsize=11)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=9)

    axes[1].set_title("Validation F1-Score Comparison", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("F1-Score", fontsize=11)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    cmp_path = os.path.join(output_dir, "benchmark_comparison.png")
    plt.savefig(cmp_path, dpi=300)
    plt.close(fig)
    print(f"[*] Saved benchmark comparison plot to: {cmp_path}")

def main():
    parser = argparse.ArgumentParser(description="Plot training history curves")
    parser.add_argument("--log-dir", type=str, default="outputs/logs", help="Directory containing history CSVs")
    parser.add_argument("--output-dir", type=str, default="outputs/figures", help="Directory to save figures")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    csv_files = glob.glob(os.path.join(args.log_dir, "*_history.csv"))
    if not csv_files:
        print(f"[!] No history CSV files found in {args.log_dir}")
        return

    for f in csv_files:
        plot_single_history(f, args.output_dir)

    plot_comparison(args.log_dir, args.output_dir)

if __name__ == "__main__":
    main()
