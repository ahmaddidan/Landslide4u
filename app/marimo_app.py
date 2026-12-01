import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", app_title="Landslide4Sense — Segmentation Workbench")


@app.cell
def _():
    import io
    import os
    import sys
    import glob
    import json
    from functools import lru_cache

    _project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

    import h5py
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    import marimo as mo

    from src.dataset import (
        BAND_MODE_CHANNELS,
        BAND_NAMES_14,
        SPECTRAL_INDEX_NAMES,
        resolve_split_path,
    )
    from src.models import get_model
    from src.inference import load_model_from_checkpoint, predict_single_patch
    from src.metrics import calculate_patch_metrics
    from src.analysis import plot_spatial_error_panel, plot_multiband_diagnostics

    return (
        BAND_MODE_CHANNELS,
        BAND_NAMES_14,
        SPECTRAL_INDEX_NAMES,
        calculate_patch_metrics,
        get_model,
        glob,
        h5py,
        io,
        json,
        load_model_from_checkpoint,
        lru_cache,
        mo,
        np,
        os,
        pd,
        plot_multiband_diagnostics,
        plot_spatial_error_panel,
        plt,
        predict_single_patch,
        resolve_split_path,
        torch,
    )


@app.cell
def _(
    BAND_MODE_CHANNELS,
    get_model,
    glob,
    h5py,
    io,
    json,
    load_model_from_checkpoint,
    lru_cache,
    mo,
    np,
    os,
    torch,
):
    MODEL_DISPLAY_MAP = {
        "U-Net (Baseline Scratch)": "unet",
        "ResU-Net (Residual Scratch)": "resunet",
        "SMP Transfer Learning (SegFormer MiT-B2)": "smp_segformer_mitb2",
        "SMP Transfer Learning (U-Net++ ResNet34)": "smp_unetpp_resnet34",
        "TorchGeo Transfer Learning (SSL4EO-S12 ResNet50-UNet)": "torchgeo_ssl4eo_unet",
    }

    # Cartographic / Earth-Observation Instrument Design Tokens (anti-slop: 2 neutrals + 1 terracotta accent, crisp 4px radius)
    WORKBENCH_CSS = """
    <style>
      :root {
        --eo-canvas: #F7F6F2;
        --eo-panel: #EFECE4;
        --eo-surface: #FFFFFF;
        --eo-ink: #1A1E24;
        --eo-muted: #5B6068;
        --eo-border: #D8D3C8;
        --eo-accent: #B84A27;
      }
      body, .marimo-container {
        background-color: var(--eo-canvas) !important;
        color: var(--eo-ink) !important;
      }
      .eo-masthead {
        background-color: var(--eo-surface);
        border: 1px solid var(--eo-border);
        border-top: 3px solid var(--eo-accent);
        border-radius: 4px;
        padding: 16px 20px;
        margin-bottom: 12px;
      }
      .eo-kicker {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 11px;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--eo-accent);
        font-weight: 700;
        margin-bottom: 4px;
      }
      .eo-title {
        font-size: 24px;
        font-weight: 700;
        color: var(--eo-ink);
        margin: 0 0 4px 0;
        letter-spacing: -0.015em;
      }
      .eo-subtitle {
        font-size: 13.5px;
        color: var(--eo-muted);
        margin: 0;
      }
      .eo-control-deck {
        background-color: var(--eo-panel);
        border: 1px solid var(--eo-border);
        border-radius: 4px;
        padding: 14px 16px;
        margin-bottom: 10px;
      }
      .eo-section-label {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 11px;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--eo-muted);
        border-bottom: 1px solid var(--eo-border);
        padding-bottom: 4px;
        margin-bottom: 8px;
        font-weight: 600;
      }
      .eo-status-strip {
        background-color: var(--eo-surface);
        border: 1px solid var(--eo-border);
        border-radius: 4px;
        padding: 8px 14px;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 12px;
        color: var(--eo-ink);
        font-variant-numeric: tabular-nums;
        display: flex;
        flex-wrap: wrap;
        gap: 18px;
      }
      .eo-status-item strong {
        color: var(--eo-muted);
        font-weight: 600;
        margin-right: 4px;
      }
      .eo-kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 10px;
        margin: 10px 0 14px 0;
      }
      .eo-kpi-card {
        background-color: var(--eo-surface);
        border: 1px solid var(--eo-border);
        border-radius: 4px;
        padding: 10px 14px;
      }
      .eo-kpi-card.eo-kpi-primary {
        border-left: 3px solid var(--eo-accent);
      }
      .eo-kpi-label {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--eo-muted);
        margin-bottom: 4px;
      }
      .eo-kpi-value {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 21px;
        font-weight: 700;
        color: var(--eo-ink);
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
      }
      .eo-kpi-sub {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 11px;
        color: var(--eo-muted);
        margin-top: 3px;
        font-variant-numeric: tabular-nums;
      }
      .eo-legend-bar {
        background-color: var(--eo-panel);
        border: 1px solid var(--eo-border);
        border-radius: 4px;
        padding: 8px 12px;
        font-size: 12.5px;
        color: var(--eo-ink);
        margin-top: 8px;
      }
      .eo-swatch {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 2px;
        margin-right: 5px;
        vertical-align: middle;
      }
    </style>
    """

    def render_kpi_grid(items):
        _cards = []
        for _idx, _item in enumerate(items):
            _cls = "eo-kpi-card eo-kpi-primary" if _idx == 0 else "eo-kpi-card"
            _sub = f'<div class="eo-kpi-sub">{_item["sub"]}</div>' if _item.get("sub") else ""
            _cards.append(
                f'<div class="{_cls}">'
                f'<div class="eo-kpi-label">{_item["label"]}</div>'
                f'<div class="eo-kpi-value">{_item["value"]}</div>'
                f'{_sub}'
                f'</div>'
            )
        return mo.Html(f'<div class="eo-kpi-grid">{"".join(_cards)}</div>')

    def sync_hf_hub_checkpoints():
        _repo_id = os.environ.get("HF_MODEL_REPO", "").strip()
        if not _repo_id:
            return
        try:
            from huggingface_hub import HfApi, hf_hub_download

            _api = HfApi()
            os.makedirs("weights", exist_ok=True)
            for _fname in _api.list_repo_files(repo_id=_repo_id, repo_type="model"):
                if _fname.endswith(".pt"):
                    _local_target = os.path.join("weights", os.path.basename(_fname))
                    if not os.path.exists(_local_target):
                        hf_hub_download(
                            repo_id=_repo_id,
                            filename=_fname,
                            repo_type="model",
                            local_dir="weights",
                        )
        except Exception as _exc:
            print(f"[Info] HF Hub sync skipped: {_exc}")

    def discover_checkpoints():
        _patterns = [
            "outputs/**/best_model.pt",
            "outputs/checkpoints/*.pt",
            "weights/*.pt",
        ]
        _seen = set()
        _found = []
        for _pat in _patterns:
            for _p in sorted(glob.glob(_pat, recursive=True)):
                _norm = os.path.normpath(_p)
                if _norm not in _seen:
                    _seen.add(_norm)
                    _found.append(_norm)
        return _found

    @lru_cache(maxsize=6)
    def get_cached_model(checkpoint_path: str, fallback_arch: str, fallback_band_mode: str):
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if checkpoint_path and os.path.exists(checkpoint_path):
            _model, _meta = load_model_from_checkpoint(
                checkpoint_path=checkpoint_path,
                device=_device,
                fallback_model_cfg={"name": fallback_arch},
                fallback_band_mode=fallback_band_mode,
            )
            if _meta.get("stats") is None:
                for _sp in [
                    f"outputs/channel_stats_{_meta['band_mode']}.json",
                    "outputs/channel_stats.json",
                ]:
                    if os.path.exists(_sp):
                        with open(_sp, "r", encoding="utf-8") as _f:
                            _meta["stats"] = json.load(_f)
                        break
            _meta["has_weights"] = True
            return _model, _device, _meta

        _in_ch = BAND_MODE_CHANNELS[fallback_band_mode]
        _model = get_model(
            name=fallback_arch,
            in_channels=_in_ch,
            out_channels=1,
            band_mode=fallback_band_mode,
            pretrained=False,
            encoder_weights=None,
        ).to(_device)
        _model.eval()
        _stats = None
        for _sp in [
            f"outputs/channel_stats_{fallback_band_mode}.json",
            "outputs/channel_stats.json",
        ]:
            if os.path.exists(_sp):
                with open(_sp, "r", encoding="utf-8") as _f:
                    _stats = json.load(_f)
                break
        return _model, _device, {
            "model_name": fallback_arch,
            "band_mode": fallback_band_mode,
            "in_channels": _in_ch,
            "optimal_threshold": 0.5,
            "stats": _stats,
            "has_weights": False,
            "best_f1": None,
            "epoch": None,
        }

    def read_h5_payload(img_source, mask_source=None):
        _img_arg = io.BytesIO(img_source) if isinstance(img_source, (bytes, bytearray)) else img_source
        with h5py.File(_img_arg, "r") as _hf:
            _key = "img" if "img" in _hf else list(_hf.keys())[0]
            _raw = np.array(_hf[_key], dtype=np.float32)
            _inline_m = np.array(_hf["mask"], dtype=np.float32) if "mask" in _hf else None

        _gt = None
        if mask_source is not None:
            _msk_arg = io.BytesIO(mask_source) if isinstance(mask_source, (bytes, bytearray)) else mask_source
            with h5py.File(_msk_arg, "r") as _hf:
                _mkey = "mask" if "mask" in _hf else list(_hf.keys())[0]
                _gt = (np.nan_to_num(np.array(_hf[_mkey], dtype=np.float32), nan=0.0) > 0.5).astype(np.float32)
        elif _inline_m is not None:
            _gt = (np.nan_to_num(_inline_m, nan=0.0) > 0.5).astype(np.float32)

        return np.nan_to_num(_raw, nan=0.0, posinf=0.0, neginf=0.0), _gt

    sync_hf_hub_checkpoints()
    return (
        MODEL_DISPLAY_MAP,
        WORKBENCH_CSS,
        discover_checkpoints,
        get_cached_model,
        read_h5_payload,
        render_kpi_grid,
    )


@app.cell
def _(
    BAND_MODE_CHANNELS,
    MODEL_DISPLAY_MAP,
    WORKBENCH_CSS,
    discover_checkpoints,
    mo,
):
    _chkpts = discover_checkpoints()
    _chkpt_options = ["(Demo: Uninitialized Weights)"] + _chkpts
    _default_chkpt = _chkpts[0] if _chkpts else _chkpt_options[0]

    ui_chkpt = mo.ui.dropdown(
        options=_chkpt_options,
        value=_default_chkpt,
        label="Trained Checkpoint (.pt)",
        full_width=True,
    )
    ui_upload_chkpt = mo.ui.file(
        filetypes=[".pt"],
        label="Upload Checkpoint (.pt)",
    )
    ui_arch = mo.ui.dropdown(
        options=list(MODEL_DISPLAY_MAP.keys()),
        value="ResU-Net (Residual Scratch)",
        label="Fallback Architecture (Demo Mode)",
        full_width=True,
    )
    ui_band_mode = mo.ui.dropdown(
        options=list(BAND_MODE_CHANNELS.keys()),
        value="all14",
        label="Channel Configuration (Demo Mode)",
        full_width=True,
    )
    ui_tta = mo.ui.dropdown(
        options=["d4_4x", "d4_8x", "none"],
        value="d4_4x",
        label="Test-Time Augmentation (TTA)",
        full_width=True,
    )
    ui_threshold = mo.ui.slider(
        start=0.10,
        stop=0.90,
        step=0.05,
        value=0.50,
        label="Confidence Threshold",
        show_value=True,
        full_width=True,
    )
    ui_split = mo.ui.dropdown(
        options=["ValidData", "TrainData", "TestData"],
        value="ValidData",
        label="Dataset Split (data/)",
        full_width=True,
    )
    ui_upload_img = mo.ui.file(
        filetypes=[".h5"],
        label="Upload Image Patch (image_*.h5)",
    )
    ui_upload_mask = mo.ui.file(
        filetypes=[".h5"],
        label="Upload Ground Truth Mask (mask_*.h5, optional)",
    )

    _masthead = mo.Html(
        f"{WORKBENCH_CSS}"
        '<div class="eo-masthead">'
        '<div class="eo-kicker">Earth Observation Segmentation Workbench</div>'
        '<h1 class="eo-title">Landslide4Sense Detection</h1>'
        '<p class="eo-subtitle">'
        'Sentinel-2 Multispectral (12 Bands) + ALOS PALSAR Topography (Slope, DEM) '
        'across U-Net, ResU-Net, SMP SegFormer (MiT-B2), and TorchGeo SSL4EO-S12'
        '</p>'
        '</div>'
    )

    _left_col = mo.vstack([
        mo.Html('<div class="eo-section-label">Model &amp; Inference Parameters</div>'),
        mo.hstack([ui_chkpt, ui_upload_chkpt], widths="equal", gap=0.75),
        mo.hstack([ui_arch, ui_band_mode, ui_tta, ui_threshold], widths="equal", gap=0.75),
    ], gap=0.5)

    _right_col = mo.vstack([
        mo.Html('<div class="eo-section-label">Satellite Patch Input (.h5)</div>'),
        ui_split,
        mo.hstack([ui_upload_img, ui_upload_mask], widths="equal", gap=0.75),
    ], gap=0.5)

    _control_deck = mo.hstack([_left_col, _right_col], widths=[1.55, 1.0], gap=1.25).style({
        "background-color": "#EFECE4",
        "border": "1px solid #D8D3C8",
        "border-radius": "4px",
        "padding": "14px 16px",
        "margin-bottom": "10px",
    })

    mo.vstack([
        _masthead,
        _control_deck,
    ], gap=0.25)

    return (
        ui_arch,
        ui_band_mode,
        ui_chkpt,
        ui_split,
        ui_threshold,
        ui_tta,
        ui_upload_chkpt,
        ui_upload_img,
        ui_upload_mask,
    )


@app.cell
def _(glob, mo, os, resolve_split_path, ui_split):
    _split_dir = resolve_split_path("data", ui_split.value)
    _img_dir = os.path.join(_split_dir, "img")
    _files = sorted(glob.glob(os.path.join(_img_dir, "*.h5"))) if os.path.exists(_img_dir) else []
    _names = [os.path.basename(_p) for _p in _files]

    ui_patch = mo.ui.dropdown(
        options=_names if _names else ["(No .h5 files found in data/)"],
        value=_names[0] if _names else "(No .h5 files found in data/)",
        label=f"Select Patch from {ui_split.value}",
        full_width=True,
    )
    ui_patch
    return (ui_patch,)


@app.cell
def _(
    MODEL_DISPLAY_MAP,
    get_cached_model,
    os,
    read_h5_payload,
    resolve_split_path,
    ui_arch,
    ui_band_mode,
    ui_chkpt,
    ui_patch,
    ui_split,
    ui_upload_chkpt,
    ui_upload_img,
    ui_upload_mask,
):
    _chkpt_path = None
    if ui_upload_chkpt.value:
        os.makedirs("weights", exist_ok=True)
        _up = ui_upload_chkpt.value[0]
        _dst = os.path.join("weights", _up.name)
        with open(_dst, "wb") as _f:
            _f.write(_up.contents)
        _chkpt_path = _dst
    elif ui_chkpt.value and not ui_chkpt.value.startswith("(Demo"):
        _chkpt_path = ui_chkpt.value

    active_model, active_device, model_meta = get_cached_model(
        checkpoint_path=_chkpt_path or "",
        fallback_arch=MODEL_DISPLAY_MAP[ui_arch.value],
        fallback_band_mode=ui_band_mode.value,
    )

    raw_img = None
    gt_mask = None
    sample_label = "N/A"

    if ui_upload_img.value:
        _img_file = ui_upload_img.value[0]
        _msk_bytes = ui_upload_mask.value[0].contents if ui_upload_mask.value else None
        raw_img, gt_mask = read_h5_payload(_img_file.contents, _msk_bytes)
        sample_label = f"Upload: {_img_file.name}"
    elif not ui_patch.value.startswith("(No .h5"):
        _sp_dir = resolve_split_path("data", ui_split.value)
        _img_p = os.path.join(_sp_dir, "img", ui_patch.value)
        _msk_p = os.path.join(_sp_dir, "mask", ui_patch.value.replace("image_", "mask_"))
        if os.path.exists(_img_p):
            raw_img, gt_mask = read_h5_payload(_img_p, _msk_p if os.path.exists(_msk_p) else None)
            sample_label = f"{ui_split.value} / {ui_patch.value}"

    return active_device, active_model, gt_mask, model_meta, raw_img, sample_label


@app.cell
def _(
    BAND_NAMES_14,
    SPECTRAL_INDEX_NAMES,
    active_device,
    active_model,
    calculate_patch_metrics,
    gt_mask,
    mo,
    model_meta,
    os,
    pd,
    plot_multiband_diagnostics,
    plot_spatial_error_panel,
    plt,
    predict_single_patch,
    raw_img,
    render_kpi_grid,
    sample_label,
    ui_threshold,
    ui_tta,
):
    _status_txt = (
        f"Checkpoint Active (Val F1 {model_meta['best_f1']:.4f})"
        if model_meta.get("has_weights") and model_meta.get("best_f1") is not None
        else ("Checkpoint Active" if model_meta.get("has_weights") else "Demo Mode (Untrained)")
    )

    _status_strip = mo.Html(
        '<div class="eo-status-strip">'
        f'<span class="eo-status-item"><strong>MODEL</strong> {model_meta["model_name"]}</span>'
        f'<span class="eo-status-item"><strong>BANDS</strong> {model_meta["band_mode"]} ({model_meta["in_channels"]}ch)</span>'
        f'<span class="eo-status-item"><strong>TTA</strong> {ui_tta.value}</span>'
        f'<span class="eo-status-item"><strong>STATUS</strong> {_status_txt}</span>'
        f'<span class="eo-status-item"><strong>PATCH</strong> {sample_label}</span>'
        '</div>'
    )

    if raw_img is None:
        _tab_infer = mo.callout(
            mo.md("Select an `.h5` patch from `data/` or upload an `image_*.h5` file above to run landslide segmentation."),
            kind="info",
        )
        _tab_diag = _tab_infer
    else:
        _res = predict_single_patch(
            model=active_model,
            raw_img_14ch=raw_img,
            device=active_device,
            band_mode=model_meta["band_mode"],
            stats_dict=model_meta.get("stats"),
            threshold=float(ui_threshold.value),
            tta_mode=ui_tta.value,
        )
        _prob_map = _res["prob_map"]
        _pred_mask = _res["pred_mask"]
        _area = _res["area_info"]

        if gt_mask is not None:
            _pm = calculate_patch_metrics(_pred_mask, gt_mask)
            _kpi_row = render_kpi_grid([
                {"label": "F1-Score", "value": f"{_pm['f1']:.4f}", "sub": f"Threshold {ui_threshold.value:.2f}"},
                {"label": "IoU (Jaccard)", "value": f"{_pm['iou']:.4f}", "sub": "Spatial overlap"},
                {"label": "Precision", "value": f"{_pm['precision']:.4f}", "sub": f"TP {_pm['tp']:,} | FP {_pm['fp']:,}"},
                {"label": "Recall", "value": f"{_pm['recall']:.4f}", "sub": f"FN {_pm['fn']:,}"},
                {"label": "Predicted Area", "value": f"{_area['area_hectares']:.2f} Ha", "sub": f"{_area['area_m2']:,.0f} m²"},
                {"label": "Ground Truth Area", "value": f"{_pm['gt_area_ha']:.2f} Ha", "sub": f"{_pm['gt_pixel_pct']:.2f}% pixels"},
            ])
        else:
            _kpi_row = render_kpi_grid([
                {"label": "Landslide Pixels", "value": f"{_area['landslide_pixels']:,}", "sub": "Out of 16,384 px"},
                {"label": "Affected Area", "value": f"{_area['area_pct']:.2f}%", "sub": "Patch coverage"},
                {"label": "Area (m²)", "value": f"{_area['area_m2']:,.0f}", "sub": "10m pixel spacing"},
                {"label": "Area (Hectares)", "value": f"{_area['area_hectares']:.2f} Ha", "sub": "Estimated extent"},
            ])

        _fig_err = plot_spatial_error_panel(
            raw_img_14ch=raw_img,
            gt_mask=gt_mask,
            prob_map=_prob_map,
            pred_mask=_pred_mask,
            title=f"{sample_label} | Model={model_meta['model_name']} | TTA={ui_tta.value} | Th={ui_threshold.value:.2f}",
            threshold=float(ui_threshold.value),
        )
        _fig_diag = plot_multiband_diagnostics(
            raw_img_14ch=raw_img,
            gt_mask=gt_mask,
            title=f"{sample_label} — Spectral Indices & Topography",
        )

        _legend_html = mo.Html(
            '<div class="eo-legend-bar">'
            '<strong>Spatial Error Map Key:</strong> &nbsp;&nbsp;'
            '<span class="eo-swatch" style="background:#19EB40;"></span>True Positive (Correct) &nbsp;&nbsp;'
            '<span class="eo-swatch" style="background:#F52626;"></span>False Positive (False Alarm) &nbsp;&nbsp;'
            '<span class="eo-swatch" style="background:#FFDB0D;"></span>False Negative (Missed Landslide)'
            '</div>'
        )

        _tab_infer = mo.vstack([
            _kpi_row,
            mo.as_html(_fig_err),
            _legend_html,
        ], gap=0.5)
        _tab_diag = mo.as_html(_fig_diag)

        plt.close(_fig_err)
        plt.close(_fig_diag)

    _bench_parts = []
    if os.path.exists("outputs/benchmark_summary.csv"):
        _bench_parts.append(mo.md("### Multi-Model Benchmark Summary"))
        _bench_parts.append(mo.ui.table(pd.read_csv("outputs/benchmark_summary.csv"), selection=None))
    else:
        _bench_parts.append(mo.callout(
            mo.md("No `outputs/benchmark_summary.csv` found yet. Run `notebooks/Train_Colab.ipynb` or `src/run_experiments.py` to populate benchmark results."),
            kind="info",
        ))

    _band_df = pd.DataFrame({
        "Index": list(range(14)) + [14, 15, 16],
        "Channel": BAND_NAMES_14 + SPECTRAL_INDEX_NAMES,
        "Source / Category": ["Sentinel-2 Optical"] * 12 + ["ALOS PALSAR Topography"] * 2 + ["Engineered Spectral Index (spectral17)"] * 3,
    })
    _bench_parts.append(mo.md("### 17-Channel Input Specification"))
    _bench_parts.append(mo.ui.table(_band_df, selection=None))
    _tab_bench = mo.vstack(_bench_parts, gap=0.75)

    _tabs = mo.ui.tabs({
        "Segmentation & Error Analysis": _tab_infer,
        "Spectral & Topographic Diagnostics": _tab_diag,
        "Benchmark & Band Reference": _tab_bench,
    })

    mo.vstack([_status_strip, _tabs], gap=0.75)
    return ()


if __name__ == "__main__":
    app.run()
