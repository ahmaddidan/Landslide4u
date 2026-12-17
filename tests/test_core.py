"""Automated pytest unit & Streamlit Dual-Theme AppTest regression suite for Landsense4u."""
from __future__ import annotations

import io
import os
import sys

import h5py
import numpy as np
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.ui.charts import build_agreement_map
from app.ui.registry import ALL9_CANONICAL_ORDER, VERIFIED_BENCHMARK_RECORDS, build_arch_tree_spec
from app.ui.runtime_io import read_h5_image_and_mask, resolve_project_checkpoints
from src.dataset import compute_spectral_indices, extract_features
from src.inference import remove_small_components
from src.metrics import GlobalMetricsAccumulator, calculate_patch_metrics


def test_extract_features_all_band_modes():
    raw = np.random.default_rng(42).uniform(0.05, 0.9, size=(128, 128, 14)).astype(np.float32)
    assert extract_features(raw, "optical12").shape == (128, 128, 12)
    assert extract_features(raw, "all14").shape == (128, 128, 14)
    s17 = extract_features(raw, "spectral17")
    assert s17.shape == (128, 128, 17)
    assert np.isfinite(s17).all()
    idx = compute_spectral_indices(raw)
    assert idx.shape == (128, 128, 3) and np.isfinite(idx).all()


def test_metrics_and_morphological_filter():
    mask = np.zeros((32, 32), dtype=np.float32)
    mask[2:6, 2:6] = 1.0   # 16 px connected component (keep)
    mask[20, 20:22] = 1.0  # 2 px noise speck (remove with min_pixels=4)
    cleaned = remove_small_components(mask, min_pixels=4)
    assert int(cleaned.sum()) == 16

    gt = np.zeros((32, 32), dtype=np.float32)
    gt[2:6, 2:6] = 1.0
    pm = calculate_patch_metrics(cleaned, gt)
    assert pm["f1"] == pytest.approx(1.0, abs=1e-5)
    assert pm["iou"] == pytest.approx(1.0, abs=1e-5)
    assert pm["tp"] == 16 and pm["fp"] == 0 and pm["fn"] == 0

    import torch
    acc = GlobalMetricsAccumulator(threshold=0.5)
    acc.update(torch.from_numpy(cleaned).unsqueeze(0).unsqueeze(0), torch.from_numpy(gt).unsqueeze(0).unsqueeze(0), is_logits=False)
    res = acc.compute()
    assert res["f1"] == pytest.approx(1.0, abs=1e-5)


def test_h5_reader_chw_transpose_and_validation():
    buf_chw = io.BytesIO()
    with h5py.File(buf_chw, "w") as hf:
        hf.create_dataset("img", data=np.ones((14, 128, 128), dtype=np.float32))
    buf_chw.seek(0)
    arr, msk = read_h5_image_and_mask(buf_chw)
    assert arr.shape == (128, 128, 14) and msk is None

    buf_bad = io.BytesIO()
    with h5py.File(buf_bad, "w") as hf:
        hf.create_dataset("img", data=np.ones((128, 128, 3), dtype=np.float32))
    buf_bad.seek(0)
    with pytest.raises(ValueError, match="minimal 12 band"):
        read_h5_image_and_mask(buf_bad)


def test_arch_specs_and_agreement_map():
    assert len(VERIFIED_BENCHMARK_RECORDS) == 9
    for ek in ALL9_CANONICAL_ORDER:
        spec = build_arch_tree_spec(ek)
        assert len(spec["stages"]) == 5
        assert [s["id"] for s in spec["stages"]] == ["input", "encoder", "bottleneck", "decoder", "head"]

    rgb = np.zeros((32, 32, 3), dtype=np.float32)
    ma = np.zeros((32, 32), dtype=np.float32)
    mb = np.zeros((32, 32), dtype=np.float32)
    ma[0:4, 0:4] = 1.0
    mb[2:6, 0:4] = 1.0
    vis, counts = build_agreement_map(rgb, ma, mb)
    assert vis.shape == (32, 32, 3)
    assert counts["both"] == 8 and counts["only_a"] == 8 and counts["only_b"] == 8
    assert counts["agreement_iou"] == pytest.approx(8 / 24, abs=1e-5)


def test_streamlit_dual_theme_all_pages_smoke():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app/streamlit_app.py", default_timeout=60)
    at.run()
    assert not at.exception and not at.error and not at.warning

    for btn_key, expected_page in [
        ("nav_btn_benchmark", "Benchmark"),
        ("nav_btn_model_explorer", "Model Explorer"),
        ("nav_btn_architecture_lab", "Architecture Lab"),
        ("nav_btn_live_lab", "Live Lab"),
    ]:
        at.button(key=btn_key).click().run()
        assert at.session_state["page"] == expected_page
        assert not at.exception and not at.error and not at.warning

    # Switch to Light Mode on Live Lab and navigate back to Home
    at.button(key="theme_toggle_btn").click().run()
    assert at.session_state["theme"] == "light"
    assert not at.exception and not at.error and not at.warning

    at.button(key="nav_btn_home").click().run()
    assert at.session_state["page"] == "Home"
    assert not at.exception and not at.error and not at.warning


def test_sidebar_free_live_lab_models_ensemble_and_presets():
    from streamlit.testing.v1 import AppTest

    has_local_weights = len(resolve_project_checkpoints()) >= 3

    at = AppTest.from_file("app/streamlit_app.py", default_timeout=90)
    at.session_state["splash_done"] = True
    at.session_state["page"] = "Live Lab"
    at.session_state["wb_mode_sel"] = "Single-Model Live"
    at.session_state["live_single_engine"] = "e2_resunet"
    at.run()
    assert len(at.sidebar) == 0, "Sidebar must be completely removed"
    assert not at.exception and not at.error
    if has_local_weights:
        assert not at.warning

    # Switch inline engine to Soft-Voting Top-3 Ensemble + Bands tab
    at.session_state["live_single_engine"] = "ensemble_top3"
    at.session_state["infer_view_mode"] = "Bands"
    at.run()
    assert not at.exception and not at.error
    if has_local_weights:
        assert not at.warning

    # Switch to Head-to-Head and trigger 1-click Demo Preset (Single vs Ensemble)
    at.session_state["wb_mode_sel"] = "Head-to-Head (2 Models)"
    at.run()
    assert not at.exception and not at.error
    at.button(key="pre_e3_ens").click().run()
    assert at.session_state["h2h_model_a"] == "e3_smp_segformer_mitb2"
    assert at.session_state["h2h_model_b"] == "ensemble_top3"
    assert not at.exception and not at.error
    if has_local_weights:
        assert not at.warning
