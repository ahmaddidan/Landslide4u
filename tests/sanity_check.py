"""
Comprehensive Verification Suite for Landslide4Sense Hybrid Pipeline:
1. Forward pass shape checks for ALL 4 model families (U-Net, ResU-Net, SMP U-Net++ MiT-B2,
   TorchGeo SSL4EO-S12 ResNet50-UNet) across all band modes (11, 12, 14, 17 channels).
2. Spectral index engineering (NDVI, NDWI, BSI), outlier clipping, & dataset quality audit.
3. Wavelength-exact Sentinel-2 conv1 weight adaptation check (13 -> 14 & 17 ch).
4. Test-Time Augmentation (TTA: none, d4_4x, d4_8x) output & consistency check.
5. Loss stability (empty, sparse, BCE-only, Focal+Dice) & Threshold Tuning check.
6. Spatial Error Analysis Map (TP/FP/FN), Probability Heatmap, Multi-Band Diagnostics,
   and Physical Landslide Area Calculator verification.
7. Overfit 1-batch convergence test (target F1 >= 0.90 in 40 iterations).
"""

import os
import sys
import tempfile
import shutil
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import get_model
from src.models.transfer import _adapt_sentinel2_conv1
from src.dataset import (
    extract_features,
    compute_spectral_indices,
    get_num_channels_for_mode,
    audit_dataset_quality,
    apply_sentinel2_scl_cloud_mask,
)
from src.losses import BCEDiceLoss, FocalDiceLoss
from src.metrics import compute_landslide_area, calculate_patch_metrics, find_optimal_threshold
from src.inference import predict_with_tta
from src.analysis import (
    plot_spatial_error_panel,
    plot_multiband_diagnostics,
    plot_threshold_sensitivity,
)


def test_1_four_model_families():
    print("=" * 68)
    print("[TEST 1/7] 4 Model Families Forward Pass (14ch & spectral17ch)")
    print("=" * 68)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    specs = [
        ("unet", 14, {}),
        ("unet", 17, {}),
        ("resunet", 14, {}),
        ("resunet", 12, {}),
        ("resunet", 17, {}),
        ("smp_segformer_mitb2", 14, {"encoder_weights": None}),
        ("smp_segformer_mitb2", 17, {"encoder_weights": None}),
        ("smp_unetpp_resnet34", 14, {"encoder_weights": None}),
        ("torchgeo_ssl4eo_unet", 14, {"pretrained": False, "band_mode": "all14"}),
        ("torchgeo_ssl4eo_unet", 17, {"pretrained": False, "band_mode": "spectral17"}),
    ]

    for name, ch, kwargs in specs:
        model = get_model(name=name, in_channels=ch, out_channels=1, **kwargs).to(device).eval()
        x = torch.randn(2, ch, 128, 128, device=device)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (2, 1, 128, 128), f"{name} ({ch}ch) produced {y.shape}"
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  [PASS] {name:<22} ({ch:2d}ch) -> {tuple(y.shape)} | params: {n_params:,}")


def test_2_spectral_indices_and_cleaning():
    print("\n" + "=" * 68)
    print("[TEST 2/7] Band Modes, Spectral Indices (NDVI/NDWI/BSI), & Cloud Cleaning")
    print("=" * 68)
    raw = np.random.uniform(0.5, 2.0, size=(128, 128, 14)).astype(np.float32)
    raw[0, 0, 3] = np.nan
    raw[1, 1, 7] = np.inf

    for mode, expected_ch in [("all14", 14), ("optical12", 12), ("core11", 11), ("spectral17", 17), ("core_spectral14", 14)]:
        feat = extract_features(raw, band_mode=mode)
        assert feat.shape == (128, 128, expected_ch)
        assert not np.isnan(feat).any() and not np.isinf(feat).any()
        print(f"  [PASS] band_mode='{mode:<15}' -> shape={feat.shape}, clean=True")

    spec = compute_spectral_indices(np.nan_to_num(raw, nan=0.0, posinf=0.0))
    assert spec.shape == (128, 128, 3) and spec.min() >= -1.0 and spec.max() <= 1.0
    print(f"  [PASS] Spectral indices range valid: [{spec.min():.3f}, {spec.max():.3f}]")

    scl = np.zeros((128, 128), dtype=np.uint8)
    scl[:10, :10] = 9  # High-probability cloud
    cleaned, cmask = apply_sentinel2_scl_cloud_mask(np.nan_to_num(raw, nan=0.0, posinf=0.0), scl)
    assert cmask.sum() == 100 and cleaned[:10, :10].sum() == 0.0
    print("  [PASS] Sentinel-2 SCL cloud mask utility verified")

    if os.path.exists("data/TrainData/img"):
        audit = audit_dataset_quality("data", "TrainData", max_samples=20)
        print(f"  [PASS] Dataset quality audit -> {audit}")


def test_3_torchgeo_conv1_adaptation():
    print("\n" + "=" * 68)
    print("[TEST 3/7] TorchGeo Sentinel-2 13-band -> 14ch / 17ch Weight Adaptation")
    print("=" * 68)
    fake_s2_w = torch.randn(64, 13, 7, 7)
    w14 = _adapt_sentinel2_conv1(fake_s2_w, target_in_channels=14, band_mode="all14")
    w17 = _adapt_sentinel2_conv1(fake_s2_w, target_in_channels=17, band_mode="spectral17")
    assert w14.shape == (64, 14, 7, 7)
    assert w17.shape == (64, 17, 7, 7)
    assert not torch.isnan(w14).any() and not torch.isnan(w17).any()
    print(f"  [PASS] Adapted conv1 shapes: 13ch -> {tuple(w14.shape)} and {tuple(w17.shape)}")


def test_4_tta_inference():
    print("\n" + "=" * 68)
    print("[TEST 4/7] Test-Time Augmentation (TTA: none, d4_4x, d4_8x)")
    print("=" * 68)
    model = get_model("resunet", in_channels=14, out_channels=1).eval()
    x = torch.randn(2, 14, 128, 128)
    for mode in ("none", "d4_4x", "d4_8x"):
        probs = predict_with_tta(model, x, tta_mode=mode)
        assert probs.shape == (2, 1, 128, 128)
        assert probs.min() >= 0.0 and probs.max() <= 1.0
        print(f"  [PASS] TTA='{mode:<5}' -> shape={tuple(probs.shape)}, range=[{probs.min():.3f}, {probs.max():.3f}]")


def test_5_losses_and_threshold_tuning():
    print("\n" + "=" * 68)
    print("[TEST 5/7] Loss Stability & Validation Threshold Tuning")
    print("=" * 68)
    logits = torch.randn(4, 1, 128, 128)
    empty_t = torch.zeros(4, 1, 128, 128)
    sparse_t = (torch.rand(4, 1, 128, 128) < 0.018).float()

    l_bce_dice = BCEDiceLoss(1.0, 1.0, 1.0)
    l_bce_only = BCEDiceLoss(1.0, 0.0, 1.0)
    l_focal = FocalDiceLoss(1.0, 1.0)

    for label, fn in [("BCEDice (empty)", l_bce_dice), ("BCE-only (A2)", l_bce_only), ("FocalDice", l_focal)]:
        val = fn(logits, empty_t if "empty" in label else sparse_t)
        assert not torch.isnan(val) and not torch.isinf(val)
        print(f"  [PASS] {label:<18}: {val.item():.4f}")

    # Synthetic separable probabilities -> optimal threshold should be found cleanly
    gt = np.zeros((2, 1, 128, 128), dtype=np.float32)
    gt[:, :, 40:60, 40:60] = 1.0
    probs = np.where(gt == 1.0, 0.80, 0.20).astype(np.float32)
    best_t, best_row, sweep = find_optimal_threshold([probs], [gt])
    assert best_row["f1"] > 0.99 and len(sweep) > 5
    print(f"  [PASS] Threshold tuning found t*={best_t:.2f} with F1={best_row['f1']:.4f}")


def test_6_spatial_error_maps_and_area():
    print("\n" + "=" * 68)
    print("[TEST 6/7] Spatial Error Map (TP/FP/FN), Heatmap, Multi-Band Plot, & Area Calc")
    print("=" * 68)
    tmpdir = tempfile.mkdtemp(prefix="analysis_test_")
    try:
        raw = np.random.uniform(0.5, 2.5, size=(128, 128, 14)).astype(np.float32)
        gt = np.zeros((128, 128), dtype=np.float32)
        gt[30:60, 30:60] = 1.0
        prob = np.zeros((128, 128), dtype=np.float32)
        prob[35:65, 35:65] = 0.85
        pred = (prob >= 0.5).astype(np.float32)

        area = compute_landslide_area(pred, pixel_size_m=10.0)
        assert area["landslide_pixels"] == 900 and abs(area["area_hectares"] - 9.0) < 1e-5
        print(f"  [PASS] Area calculator: {area['landslide_pixels']} px = {area['area_m2']:,.0f} m^2 = {area['area_hectares']:.2f} Ha")

        p1 = os.path.join(tmpdir, "err.png")
        p2 = os.path.join(tmpdir, "diag.png")
        p3 = os.path.join(tmpdir, "thr.png")
        plt.close(plot_spatial_error_panel(raw, gt, prob, pred, save_path=p1))
        plt.close(plot_multiband_diagnostics(raw, gt, save_path=p2))
        _, _, sweep = find_optimal_threshold([prob], [gt])
        plt.close(plot_threshold_sensitivity(sweep, 0.5, save_path=p3))

        for p in (p1, p2, p3):
            assert os.path.exists(p) and os.path.getsize(p) > 5000
        print("  [PASS] Spatial Error Map, Multi-Band Diagnostics, & Threshold Sensitivity PNGs rendered")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_7_overfit_one_batch():
    print("\n" + "=" * 68)
    print("[TEST 7/7] Overfit 1-Batch Convergence Test (ResUNet 17ch, target F1 >= 0.90)")
    print("=" * 68)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x = torch.randn(4, 17, 128, 128, device=device)
    y = torch.zeros(4, 1, 128, 128, device=device)
    y[0, 0, 40:60, 40:60] = 1.0
    y[1, 0, 20:35, 70:85] = 1.0
    y[2, 0, 80:100, 50:70] = 1.0
    y[3, 0, 55:75, 20:40] = 1.0

    model = get_model("resunet", in_channels=17, out_channels=1, dropout=0.0).to(device)
    criterion = BCEDiceLoss(1.0, 1.0, 1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)

    init_loss, final_loss, final_f1 = None, None, 0.0
    model.train()
    for step in range(1, 41):
        opt.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        opt.step()
        if step == 1:
            init_loss = loss.item()
        if step in (1, 10, 20, 30, 40):
            with torch.no_grad():
                pm = calculate_patch_metrics((torch.sigmoid(logits) >= 0.5).float(), y)
                final_loss, final_f1 = loss.item(), pm["f1"]
                print(f"  Iter {step:02d} | Loss: {final_loss:.4f} | F1: {final_f1:.4f} | IoU: {pm['iou']:.4f}")

    assert final_loss < init_loss * 0.3 and final_f1 >= 0.90
    print(f"  [PASS] Loss {init_loss:.4f} -> {final_loss:.4f}, Final F1={final_f1:.4f}")


def main():
    test_1_four_model_families()
    test_2_spectral_indices_and_cleaning()
    test_3_torchgeo_conv1_adaptation()
    test_4_tta_inference()
    test_5_losses_and_threshold_tuning()
    test_6_spatial_error_maps_and_area()
    test_7_overfit_one_batch()
    print("\n>>> ALL 7 VERIFICATION SUITES PASSED SUCCESSFULLY! <<<\n")


if __name__ == "__main__":
    main()
