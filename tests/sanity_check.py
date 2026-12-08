"""
Comprehensive Verification Suite for Landslide4Sense Hybrid Pipeline:
1. Forward pass shape checks for ALL 4 model families (U-Net, ResU-Net, SMP SegFormer MiT-B2 &
   U-Net++ ResNet34, TorchGeo SSL4EO-S12 ResNet50-UNet) across band modes (12, 14, 17 channels).
2. Real Landslide4Sense `samples/` integrity check + band modes, spectral indices (NDVI, NDWI,
   BSI), & Sentinel-2 SCL cloud mask utility.
3. Wavelength-exact Sentinel-2 conv1 weight adaptation check (13 -> 14 & 17 ch).
4. Test-Time Augmentation (TTA: none, d4_4x, d4_8x) & Morphological small-noise filter check.
5. Linear LR Warmup + Cosine scheduler progression, loss stability, & Threshold Tuning check.
6. Spatial Error Analysis Map (TP/FP/FN), Multi-Model Hero Comparison Figure, Multi-Band
   Diagnostics, Threshold Sensitivity Plot, & Physical Landslide Area Calculator on real patch.
7. Overfit 1-batch convergence test (target F1 >= 0.90 in 40 iterations).
"""

import os
import sys
import glob
import h5py
import tempfile
import shutil
import warnings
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
    apply_sentinel2_scl_cloud_mask,
)
from src.losses import BCEDiceLoss, FocalDiceLoss
from src.metrics import (
    GlobalMetricsAccumulator,
    compute_landslide_area,
    calculate_patch_metrics,
    compute_patch_level_detection_metrics,
    find_optimal_threshold,
)
from src.inference import predict_with_tta, remove_small_components
from src.train import build_scheduler, _atomic_torch_save
from src.evaluate import benchmark_model_efficiency
from src.ensemble import _normalize_weights, predict_ensemble_single_patch
from src.run_experiments import _compute_statistical_significance
from src.analysis import (
    plot_spatial_error_panel,
    plot_multiband_diagnostics,
    plot_threshold_sensitivity,
    plot_multi_model_comparison,
    plot_confusion_matrix,
)


def _load_first_real_sample():
    img_path = os.path.join("samples", "img", "image_3.h5")
    mask_path = os.path.join("samples", "mask", "mask_3.h5")
    with h5py.File(img_path, "r") as hf:
        raw = np.array(hf["img"], dtype=np.float32)
    with h5py.File(mask_path, "r") as hf:
        gt = (np.nan_to_num(np.array(hf["mask"], dtype=np.float32), nan=0.0) > 0.5).astype(np.float32)
    return raw, gt


def test_1_four_model_families():
    print("=" * 68)
    print("[TEST 1/7] 4 Model Families Forward Pass (12ch, 14ch & spectral17ch)")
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


def test_2_real_samples_and_spectral_indices():
    print("\n" + "=" * 68)
    print("[TEST 2/7] Real Landslide4Sense Samples, Band Modes & Spectral Indices")
    print("=" * 68)
    expected_samples = [
        ("image_3.h5", 300),
        ("image_4.h5", 300),
        ("image_6.h5", 300),
        ("image_test_165.h5", 100),
        ("image_test_636.h5", 100),
        ("image_test_788.h5", 100),
    ]
    for fname, min_px in expected_samples:
        ip = os.path.join("samples", "img", fname)
        mp = os.path.join("samples", "mask", fname.replace("image_", "mask_"))
        assert os.path.exists(ip) and os.path.exists(mp), f"Missing real sample pair: {fname}"
        with h5py.File(ip, "r") as hf:
            arr = np.array(hf["img"], dtype=np.float32)
        with h5py.File(mp, "r") as hf:
            msk = np.array(hf["mask"], dtype=np.float32)
        assert arr.shape == (128, 128, 14), f"Bad image shape: {arr.shape}"
        assert msk.shape == (128, 128), f"Bad mask shape: {msk.shape}"
        mean_val = float(np.nanmean(arr))
        pos_px = int((msk > 0.5).sum())
        assert 0.2 < mean_val < 10.0, f"Unexpected scale for real Landslide4Sense patch: mean={mean_val}"
        assert pos_px >= min_px, f"Expected informative landslide patch, got {pos_px} px"
        print(f"  [PASS] Real patch {fname:<18} -> shape={arr.shape}, mean={mean_val:.3f}, landslide_px={pos_px}")

    raw, _ = _load_first_real_sample()
    raw_corrupt = raw.copy()
    raw_corrupt[0, 0, 3] = np.nan
    raw_corrupt[1, 1, 7] = np.inf

    for mode, expected_ch in [("all14", 14), ("optical12", 12), ("core11", 11), ("spectral17", 17), ("core_spectral14", 14)]:
        feat = extract_features(raw_corrupt, band_mode=mode)
        assert feat.shape == (128, 128, expected_ch)
        assert not np.isnan(feat).any() and not np.isinf(feat).any()
        print(f"  [PASS] band_mode='{mode:<15}' -> shape={feat.shape}, clean=True")

    spec = compute_spectral_indices(raw)
    assert spec.shape == (128, 128, 3) and spec.min() >= -1.0 and spec.max() <= 1.0
    print(f"  [PASS] Real patch spectral indices range valid: [{spec.min():.3f}, {spec.max():.3f}]")

    scl = np.zeros((128, 128), dtype=np.uint8)
    scl[:10, :10] = 9  # High-probability cloud
    cleaned, cmask = apply_sentinel2_scl_cloud_mask(raw, scl)
    assert cmask.sum() == 100 and cleaned[:10, :10].sum() == 0.0
    print("  [PASS] Sentinel-2 SCL cloud mask utility verified")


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


def test_4_tta_and_morphological_filter():
    print("\n" + "=" * 68)
    print("[TEST 4/7] Test-Time Augmentation (TTA) & Morphological Noise Filter")
    print("=" * 68)
    model = get_model("resunet", in_channels=14, out_channels=1).eval()
    x = torch.randn(2, 14, 128, 128)
    for mode in ("none", "d4_4x", "d4_8x"):
        probs = predict_with_tta(model, x, tta_mode=mode)
        assert probs.shape == (2, 1, 128, 128)
        assert probs.min() >= 0.0 and probs.max() <= 1.0
        print(f"  [PASS] TTA='{mode:<5}' -> shape={tuple(probs.shape)}, range=[{probs.min():.3f}, {probs.max():.3f}]")

    noisy_mask = np.zeros((128, 128), dtype=np.float32)
    noisy_mask[30:40, 30:40] = 1.0  # 100 px genuine landslide cluster
    noisy_mask[5, 5] = 1.0          # 1 px salt noise
    noisy_mask[10, 10:12] = 1.0     # 2 px salt noise
    noisy_mask[90:92, 90:92] = 1.0  # 4 px borderline cluster (kept at min_pixels=4)
    cleaned = remove_small_components(noisy_mask, min_pixels=4)
    assert int(cleaned.sum()) == 104, f"Expected 104 kept pixels, got {int(cleaned.sum())}"
    assert cleaned[5, 5] == 0.0 and cleaned[10, 10] == 0.0 and cleaned[35, 35] == 1.0
    print(f"  [PASS] Morphological filter (min_pixels=4): {int(noisy_mask.sum())} px -> {int(cleaned.sum())} px (removed 1px & 2px noise)")


def test_5_lr_warmup_losses_and_threshold_tuning():
    print("\n" + "=" * 68)
    print("[TEST 5/7] Linear LR Warmup, Loss Stability, & Threshold Tuning")
    print("=" * 68)
    dummy_param = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW([dummy_param], lr=1e-3)
    sched, sched_type = build_scheduler(opt, {"type": "cosine", "warmup_epochs": 5, "min_lr": 1e-6}, epochs=60)
    assert sched_type == "cosine"
    lrs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(60):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
    assert abs(lrs[0] - 1e-4) < 1e-7, f"Expected warmup start LR 1e-4, got {lrs[0]}"
    assert lrs[4] > lrs[0] and abs(lrs[5] - 1e-3) < 1e-6, f"Expected peak LR 1e-3 at epoch 6, got {lrs[5]}"
    assert lrs[-1] < 1e-5, f"Expected cosine decay near min_lr, got {lrs[-1]}"
    print(f"  [PASS] Linear Warmup -> Cosine LR: ep1={lrs[0]:.6f} -> ep6={lrs[5]:.6f} -> ep60={lrs[-1]:.6f}")

    # Verify Macro F1, Pixel Accuracy, Patch-Level Detection, & Ensemble weight normalization
    acc = GlobalMetricsAccumulator()
    acc.tn, acc.fp, acc.fn, acc.tp = 12764848, 94821, 68585, 178946
    gm = acc.compute()
    assert abs(gm["macro_f1"] - 0.8401) < 0.001 and abs(gm["accuracy"] - 0.9875) < 0.001
    nw = _normalize_weights(3, [0.45, 0.30, 0.25])
    assert abs(sum(nw) - 1.0) < 1e-6 and abs(nw[0] - 0.45) < 1e-6
    p_mock = [np.zeros((4, 1, 16, 16), dtype=np.float32)]
    t_mock = [np.zeros((4, 1, 16, 16), dtype=np.float32)]
    p_mock[0][:2, 0, :4, :4] = 0.9
    t_mock[0][:2, 0, :4, :4] = 1.0
    pdm = compute_patch_level_detection_metrics(p_mock, t_mock, threshold=0.5, min_positive_pixels=4)
    assert pdm["f1"] > 0.99 and pdm["n_patches"] == 4
    print(f"  [PASS] Macro F1={gm['macro_f1']:.4f}, Pixel Acc={gm['accuracy']*100:.2f}%, Patch Det F1={pdm['f1']:.4f}, Ensemble weights OK")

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

    gt = np.zeros((2, 1, 128, 128), dtype=np.float32)
    gt[:, :, 40:60, 40:60] = 1.0
    probs = np.where(gt == 1.0, 0.80, 0.20).astype(np.float32)
    best_t, best_row, sweep = find_optimal_threshold([probs], [gt])
    assert best_row["f1"] > 0.99 and "macro_f1" in best_row and "accuracy" in best_row and len(sweep) > 5
    print(f"  [PASS] Threshold tuning found t*={best_t:.2f} with F1={best_row['f1']:.4f}")


def test_6_spatial_error_maps_hero_and_area():
    print("\n" + "=" * 68)
    print("[TEST 6/7] Spatial Error Map, Multi-Model Hero Figure, & Area Calc (Real Patch)")
    print("=" * 68)
    tmpdir = tempfile.mkdtemp(prefix="analysis_test_")
    try:
        raw, gt = _load_first_real_sample()
        # Shift ground truth slightly to simulate TP, FP, FN for visual test
        prob = np.roll(gt, shift=2, axis=1) * 0.85 + 0.05
        pred = (prob >= 0.5).astype(np.float32)

        area = compute_landslide_area(gt, pixel_size_m=10.0)
        assert area["landslide_pixels"] == int(gt.sum()) and abs(area["area_hectares"] - gt.sum() * 0.01) < 1e-5
        print(f"  [PASS] Area calculator (real mask_3): {area['landslide_pixels']} px = {area['area_m2']:,.0f} m^2 = {area['area_hectares']:.2f} Ha")

        p1 = os.path.join(tmpdir, "err.png")
        p2 = os.path.join(tmpdir, "diag.png")
        p3 = os.path.join(tmpdir, "thr.png")
        p4 = os.path.join(tmpdir, "hero_4model.png")
        p5 = os.path.join(tmpdir, "confusion_matrix.png")
        plt.close(plot_spatial_error_panel(raw, gt, prob, pred, save_path=p1))
        plt.close(plot_multiband_diagnostics(raw, gt, save_path=p2))
        _, _, sweep = find_optimal_threshold([prob], [gt])
        plt.close(plot_threshold_sensitivity(sweep, 0.5, save_path=p3))

        hero_preds = [
            {"name": "U-Net (14ch)", "pred_mask": np.roll(gt, shift=3, axis=0), "threshold": 0.50},
            {"name": "ResU-Net (14ch)", "pred_mask": np.roll(gt, shift=2, axis=1), "threshold": 0.45},
            {"name": "SMP SegFormer MiT-B2", "pred_mask": np.roll(gt, shift=1, axis=1), "threshold": 0.50},
            {"name": "TorchGeo SSL4EO-S12", "pred_mask": gt.copy(), "threshold": 0.55},
        ]
        plt.close(plot_multi_model_comparison(raw, gt, hero_preds, save_path=p4))
        plt.close(plot_confusion_matrix(tn=12764848, fp=94821, fn=68585, tp=178946, save_path=p5))

        for p in (p1, p2, p3, p4, p5):
            assert os.path.exists(p) and os.path.getsize(p) > 5000, f"Figure missing or tiny: {p}"
        print("  [PASS] Spatial Error Map, Multi-Band Diagnostics, Threshold Curve, 4-Model Hero, & Confusion Matrix PNG rendered")

        # Verify atomic checkpoint save, efficiency profiler, and Wilcoxon statistical significance
        chk_p = os.path.join(tmpdir, "atomic_test.pt")
        _atomic_torch_save({"ok": True, "epoch": 1}, chk_p)
        assert os.path.exists(chk_p) and not os.path.exists(chk_p + ".tmp")
        eff = benchmark_model_efficiency(get_model("unet", in_channels=14), 14, torch.device("cpu"), chk_p, warmup=1, runs=2)
        assert eff["params_millions"] > 7.0 and eff["latency_ms_per_patch"] > 0.0

        import pandas as pd
        c1 = os.path.join(tmpdir, "m1.csv")
        c2 = os.path.join(tmpdir, "m2.csv")
        pd.DataFrame({"sample_id": list(range(10)), "gt_pixels": [500] * 10, "f1": [0.80 + 0.01 * i for i in range(10)]}).to_csv(c1, index=False)
        pd.DataFrame({"sample_id": list(range(10)), "gt_pixels": [500] * 10, "f1": [0.65 + 0.01 * i for i in range(10)]}).to_csv(c2, index=False)
        df_mock = pd.DataFrame([
            {"experiment": "model_a", "f1": 0.85, "per_patch_csv": c1},
            {"experiment": "model_b", "f1": 0.70, "per_patch_csv": c2},
        ])
        df_sig = _compute_statistical_significance(df_mock, output_dir=tmpdir)
        assert df_sig is not None and len(df_sig) == 1 and df_sig["Significant (p<0.05)"].iloc[0] == "Yes"
        print(f"  [PASS] Atomic save, Efficiency profiler ({eff['params_millions']}M, {eff['latency_ms_per_patch']}ms), & Wilcoxon test (p={df_sig['Wilcoxon p-value'].iloc[0]})")

        # Verify mixed-channel Soft-Voting Ensemble single-patch inference (14ch + 17ch checkpoints)
        ck14 = os.path.join(tmpdir, "m14.pt")
        ck17 = os.path.join(tmpdir, "m17.pt")
        m14 = get_model("unet", in_channels=14, features=[8, 16, 32, 64], bottleneck_dim=128)
        m17 = get_model("unet", in_channels=17, features=[8, 16, 32, 64], bottleneck_dim=128)
        _atomic_torch_save({"model_state_dict": m14.state_dict(), "config": {"model": {"name": "unet", "features": [8, 16, 32, 64], "bottleneck_dim": 128}, "dataset": {"band_mode": "all14", "channels": 14}}}, ck14)
        _atomic_torch_save({"model_state_dict": m17.state_dict(), "config": {"model": {"name": "unet", "features": [8, 16, 32, 64], "bottleneck_dim": 128}, "dataset": {"band_mode": "spectral17", "channels": 17}}}, ck17)
        ens_out = predict_ensemble_single_patch([ck14, ck17], raw, torch.device("cpu"), weights=[0.6, 0.4], tta_mode="none", min_component_pixels=4)
        assert ens_out["prob_map"].shape == (128, 128) and ens_out["pred_mask"].shape == (128, 128)
        print("  [PASS] Soft-Voting Ensemble (mixed 14ch + 17ch checkpoints) verified")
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
    test_2_real_samples_and_spectral_indices()
    test_3_torchgeo_conv1_adaptation()
    test_4_tta_and_morphological_filter()
    test_5_lr_warmup_losses_and_threshold_tuning()
    test_6_spatial_error_maps_hero_and_area()
    test_7_overfit_one_batch()
    print("\n>>> ALL 7 VERIFICATION SUITES PASSED SUCCESSFULLY! <<<\n")


if __name__ == "__main__":
    main()
