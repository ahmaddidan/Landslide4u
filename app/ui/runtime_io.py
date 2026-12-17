"""Runtime I/O, Hugging Face checkpoint sync, PyTorch caching, HDF5 validation & Live Soft-Voting Ensemble."""
from __future__ import annotations

import base64
import gc
import glob
import hashlib
import io
import json
import logging
import os
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.analysis import plot_multi_model_comparison
from src.dataset import resolve_split_path
from src.inference import load_model_from_checkpoint, predict_single_patch, remove_small_components
from src.metrics import calculate_patch_metrics, compute_landslide_area

logger = logging.getLogger(__name__)

DEFAULT_HF_MODEL_REPO = "ahmaddidan/landslide4u-models"

ENSEMBLE_WEIGHTS_TOP3 = {
    "e3_smp_segformer_mitb2": 0.45,
    "e6_smp_segformer_mitb2_spectral17": 0.30,
    "e5_resunet_spectral17": 0.25,
}
ENSEMBLE_THRESHOLD_TOP3 = 0.40


def project_path(*parts: str) -> str:
    """Resolves paths relative to repository root so local & Streamlit Cloud cwd behave identically."""
    return os.path.normpath(os.path.join(PROJECT_ROOT, *parts))


@st.cache_data(show_spinner=False)
def load_asset_data_uri(filename: str) -> str:
    """Returns a cached base64 data URI for local app/assets/* images (100% Cloud-safe)."""
    asset_path = Path(PROJECT_ROOT) / "app" / "assets" / filename
    if not asset_path.exists():
        return ""
    ext = asset_path.suffix.lower()
    mime = "image/png" if ext == ".png" else ("image/webp" if ext == ".webp" else "image/jpeg")
    b64 = base64.b64encode(asset_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def load_hero_metrics_summary() -> dict:
    p = Path(PROJECT_ROOT) / "assets" / "comparisons" / "hero_metrics_summary.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.debug("Failed loading hero_metrics_summary.json: %s", exc)
        return {}


def _get_hf_settings() -> tuple[str, str | bool]:
    repo_id = ""
    hf_token = ""
    try:
        repo_id = str(st.secrets.get("HF_MODEL_REPO", "")).strip()
        hf_token = str(st.secrets.get("HF_TOKEN", "")).strip()
    except Exception as exc:
        logger.debug("st.secrets unavailable (falling back to env): %s", exc)
    if not repo_id:
        repo_id = os.environ.get("HF_MODEL_REPO", "").strip() or DEFAULT_HF_MODEL_REPO
    if not hf_token:
        hf_token = os.environ.get("HF_TOKEN", "").strip()
    return repo_id, (hf_token if hf_token else False)


def _find_local_checkpoint(exp_key: str, best_seed: int) -> str:
    candidates = [
        project_path("weights", f"{exp_key}_s{best_seed}_best.pt"),
        project_path("outputs", f"{exp_key}_s{best_seed}", "best_model.pt"),
        project_path("weights", f"{exp_key}_s42_best.pt"),
        project_path("outputs", f"{exp_key}_s42", "best_model.pt"),
        project_path("outputs", "checkpoints", f"{exp_key}_best.pt"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return os.path.normpath(path).replace("\\", "/")
    return ""


def resolve_project_checkpoints(records: list[dict] | None = None) -> dict[str, str]:
    if records is None:
        from app.ui.registry import VERIFIED_BENCHMARK_RECORDS
        records = VERIFIED_BENCHMARK_RECORDS
    found = {}
    for rec in records:
        ek = rec["Experiment"]
        lp = _find_local_checkpoint(ek, rec["BestSeed"])
        if lp:
            found[ek] = lp
    return found


def has_local_dataset() -> bool:
    data_root = project_path("data")
    for split_opt in ("ValidData", "TrainData", "TestData"):
        split_dir = resolve_split_path(data_root, split_opt)
        img_dir = os.path.join(split_dir, "img")
        if os.path.exists(img_dir) and glob.glob(os.path.join(img_dir, "*.h5")):
            return True
    return False


@st.cache_resource(show_spinner="Mengunduh checkpoint best-seed terpilih dari Hugging Face Hub...")
def fetch_hf_checkpoint_once(exp_key: str, seed: int) -> tuple[str | None, str | None]:
    repo_id, token_arg = _get_hf_settings()
    fname = f"{exp_key}_s{seed}_best.pt"
    weights_dir = project_path("weights")
    local_target = os.path.join(weights_dir, fname)
    if os.path.exists(local_target):
        return os.path.normpath(local_target).replace("\\", "/"), None
    try:
        from huggingface_hub import hf_hub_download

        os.makedirs(weights_dir, exist_ok=True)
        hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="model",
            local_dir=weights_dir,
            token=token_arg,
        )
        return os.path.normpath(local_target).replace("\\", "/"), None
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "GatedRepoError" in type(exc).__name__ or "gated" in msg.lower():
            return None, (
                f"Repositori Hugging Face `{repo_id}` memerlukan autentikasi (gated/401). "
                "Nonaktifkan gated access pada Settings atau atur secret `HF_TOKEN` (read-only) di Streamlit Cloud."
            )
        return None, msg


def ensure_model_checkpoint(exp_key: str) -> tuple[str | None, str | None]:
    from app.ui.registry import RECORD_BY_EXP

    rec = RECORD_BY_EXP[exp_key]
    lp = _find_local_checkpoint(exp_key, rec["BestSeed"])
    if lp:
        return lp, None
    return fetch_hf_checkpoint_once(exp_key, rec["BestSeed"])


@st.cache_resource(max_entries=2, show_spinner="Memuat model segmentasi terlatih...")
def load_model_cached(checkpoint_path: str):
    gc.collect()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_model_from_checkpoint(checkpoint_path=checkpoint_path, device=device)
    if meta.get("stats") is None:
        for sp in [
            project_path("outputs", f"channel_stats_{meta['band_mode']}.json"),
            project_path("outputs", "channel_stats.json"),
        ]:
            if os.path.exists(sp):
                with open(sp, "r", encoding="utf-8") as f:
                    meta["stats"] = json.load(f)
                break
    return model, device, meta


def compute_patch_signature(raw_img: np.ndarray) -> str:
    """Fast deterministic hash of a satellite patch array for instant prob_map caching."""
    arr = np.ascontiguousarray(raw_img, dtype=np.float32)
    return f"{arr.shape}_{hashlib.md5(arr.tobytes()).hexdigest()[:12]}"


def apply_threshold_and_morph(
    prob_map: np.ndarray,
    threshold: float,
    min_component_pixels: int = 4,
) -> dict:
    """Instant (<10ms) post-processing from cached sigmoid probability map."""
    pred_mask = (prob_map >= float(threshold)).astype(np.float32)
    if int(min_component_pixels) > 1:
        pred_mask = remove_small_components(pred_mask, min_pixels=int(min_component_pixels))
    area_info = compute_landslide_area(pred_mask)
    return {
        "prob_map": prob_map,
        "pred_mask": pred_mask,
        "area_info": area_info,
    }


@st.cache_data(max_entries=16, show_spinner=False)
def compute_single_prob_map_cached(
    exp_key: str,
    checkpoint_path: str,
    patch_sig: str,
    _raw_img: np.ndarray,
    tta_mode: str = "d4_4x",
) -> tuple[np.ndarray, float, dict]:
    """Caches single-model sigmoid prob_map per (exp_key, patch_sig, tta_mode) so threshold/tab changes run in <50ms."""
    from app.ui.registry import RECORD_BY_EXP

    model, device, model_meta = load_model_cached(checkpoint_path)
    rec = RECORD_BY_EXP[exp_key]
    locked_thr = float(model_meta.get("optimal_threshold", rec["Threshold"]) or rec["Threshold"])
    out = predict_single_patch(
        model=model,
        raw_img_14ch=_raw_img,
        device=device,
        band_mode=model_meta["band_mode"],
        stats_dict=model_meta.get("stats"),
        threshold=locked_thr,
        tta_mode=tta_mode,
        min_component_pixels=0,
    )
    meta_summary = {
        "band_mode": model_meta["band_mode"],
        "device": str(device),
        "locked_threshold": locked_thr,
    }
    return out["prob_map"].astype(np.float32), locked_thr, meta_summary


@st.cache_data(max_entries=8, show_spinner=False)
def compute_ensemble_prob_map_cached(
    patch_sig: str,
    _raw_img: np.ndarray,
    tta_mode: str = "d4_4x",
) -> tuple[np.ndarray | None, dict[str, float], str | None]:
    """
    Runs memory-safe sequential Soft-Voting Top-3 Ensemble (0.45 E3 + 0.30 E6 + 0.25 E5)
    once per (patch_sig, tta_mode), caching the fused probability map for instant slider/tab updates.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        load_model_cached.clear()
        gc.collect()
    prob_acc = None
    member_areas: dict[str, float] = {}

    for ek, weight in ENSEMBLE_WEIGHTS_TOP3.items():
        cp, err = ensure_model_checkpoint(ek)
        if not cp:
            return None, {}, f"Gagal memuat anggota ensemble `{ek}`: {err or 'checkpoint tidak tersedia'}"
        m_obj, m_meta = load_model_from_checkpoint(cp, device=device)
        out = predict_single_patch(
            model=m_obj,
            raw_img_14ch=_raw_img,
            device=device,
            band_mode=m_meta["band_mode"],
            stats_dict=m_meta.get("stats"),
            threshold=float(m_meta.get("optimal_threshold", 0.5) or 0.5),
            tta_mode=tta_mode,
            min_component_pixels=0,
        )
        p_map = out["prob_map"].astype(np.float32)
        prob_acc = (weight * p_map) if prob_acc is None else (prob_acc + weight * p_map)
        member_areas[ek] = round(out["area_info"]["area_hectares"], 2)
        del m_obj
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return prob_acc.astype(np.float32), member_areas, None


def predict_soft_voting_ensemble_live(
    raw_img_14ch: np.ndarray,
    tta_mode: str = "d4_4x",
    threshold: float = ENSEMBLE_THRESHOLD_TOP3,
    min_component_pixels: int = 4,
) -> tuple[dict | None, str | None]:
    """Wrapper applying instant threshold + morphological filter on top of cached Top-3 Ensemble prob_map."""
    patch_sig = compute_patch_signature(raw_img_14ch)
    prob_acc, member_areas, err = compute_ensemble_prob_map_cached(
        patch_sig=patch_sig, _raw_img=raw_img_14ch, tta_mode=tta_mode
    )
    if err or prob_acc is None:
        return None, err or "Gagal menjalankan Soft-Voting Ensemble."
    res = apply_threshold_and_morph(prob_acc, threshold=threshold, min_component_pixels=min_component_pixels)
    res["member_areas"] = member_areas
    return res, None


def read_h5_image_and_mask(img_source, mask_source=None):
    with h5py.File(img_source, "r") as hf:
        key = "img" if "img" in hf else list(hf.keys())[0]
        raw_img = np.array(hf[key], dtype=np.float32)
        inline_mask = np.array(hf["mask"], dtype=np.float32) if "mask" in hf else None

    if raw_img.ndim != 3:
        raise ValueError(f"Format citra HDF5 harus 3D (H, W, C), ditemukan bentuk {raw_img.shape}.")
    if raw_img.shape[0] in (12, 14, 17) and raw_img.shape[-1] not in (12, 14, 17):
        raw_img = np.transpose(raw_img, (1, 2, 0))
    if raw_img.shape[-1] < 12:
        raise ValueError(
            f"Patch satelit membutuhkan minimal 12 band Sentinel-2 (ideal 14ch + Slope/DEM), ditemukan {raw_img.shape[-1]} channel."
        )
    if raw_img.shape[0] < 32 or raw_img.shape[1] < 32:
        raise ValueError(f"Dimensi spasial patch terlalu kecil: {raw_img.shape[:2]}. Minimal 32x32 (standar 128x128).")

    gt_mask = None
    if mask_source is not None:
        with h5py.File(mask_source, "r") as hf:
            mkey = "mask" if "mask" in hf else list(hf.keys())[0]
            gt_mask = np.squeeze(np.array(hf[mkey], dtype=np.float32))
    elif inline_mask is not None:
        gt_mask = np.squeeze(inline_mask)

    if gt_mask is not None:
        if gt_mask.ndim != 2 or gt_mask.shape != raw_img.shape[:2]:
            raise ValueError(
                f"Dimensi Ground Truth mask {gt_mask.shape} tidak cocok dengan dimensi citra {raw_img.shape[:2]}."
            )
        gt_mask = (np.nan_to_num(gt_mask, nan=0.0) > 0.5).astype(np.float32)

    return np.nan_to_num(raw_img, nan=0.0, posinf=0.0, neginf=0.0), gt_mask


def build_plain_interpretation(area_info: dict, pm: dict | None = None) -> tuple[str, str]:
    ha = area_info["area_hectares"]
    if ha < 0.05:
        extent = "Tidak Ada Longsor Terdeteksi (<0.05 Ha)"
    elif ha < 1.0:
        extent = f"Longsor Kecil Terlokalisasi ({ha:.2f} Ha)"
    elif ha < 5.0:
        extent = f"Longsor Skala Menengah ({ha:.2f} Ha)"
    else:
        extent = f"Kejadian Longsor Besar ({ha:.2f} Ha)"

    if pm is None:
        return extent, (
            f"Estimasi luas terdampak adalah {ha:.2f} Ha ({area_info['landslide_pixels']:,} piksel pada resolusi 10m). "
            "Unggah ground truth mask (opsional) untuk menghitung F1, IoU, dan peta error TP/FP/FN."
        )

    fp, fn = pm["fp"], pm["fn"]
    if pm["f1"] >= 0.75:
        quality = "Kesesuaian spasial sangat kuat terhadap ground truth."
    elif pm["f1"] >= 0.50:
        quality = "Tumpang tindih moderat dengan batas ground truth."
    else:
        quality = "Tumpang tindih rendah pada patch yang menantang ini."

    if fp > max(10, int(fn * 1.5)):
        behavior = (
            f"Model menandai sedikit area ekstra di sekitarnya ({fp:,} FP vs {fn:,} FN). "
            "Menaikkan Confidence Threshold atau Noise Filter dapat merapikan batas prediksi."
        )
    elif fn > max(10, int(fp * 1.5)):
        behavior = (
            f"Model melewatkan sebagian bekas longsor ({fn:,} FN vs {fp:,} FP). "
            "Menurunkan Confidence Threshold dapat membantu menangkap piksel yang terlewat."
        )
    else:
        behavior = f"False alarm ({fp:,} FP) dan piksel terlewat ({fn:,} FN) berada dalam kondisi seimbang."

    return extent, f"{quality} {behavior}"


def run_sequential_hero_figure(
    exp_keys: list[str],
    ckpt_map: dict[str, str],
    raw_img: np.ndarray,
    gt_mask,
    title: str,
    tta_mode: str,
    min_pixels: int,
    max_cols: int = 6,
) -> tuple[bytes, pd.DataFrame]:
    from app.ui.registry import RECORD_BY_EXP

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        load_model_cached.clear()
        gc.collect()
    preds = []
    rows = []
    ens_probs: dict[str, np.ndarray] = {}
    prog = st.progress(0.0, text="Menjalankan evaluasi model secara berurutan...")

    valid_keys = [k for k in exp_keys if k in ckpt_map]
    for i, ek in enumerate(valid_keys):
        rec = RECORD_BY_EXP[ek]
        prog.progress(i / max(1, len(valid_keys)), text=f"Mengevaluasi {rec['Code']}: {rec['Model']} ({i+1}/{len(valid_keys)})...")
        m_obj, m_meta = load_model_from_checkpoint(ckpt_map[ek], device=device)
        thr_u = float(m_meta.get("optimal_threshold", rec["Threshold"]) or rec["Threshold"])
        out = predict_single_patch(
            model=m_obj,
            raw_img_14ch=raw_img,
            device=device,
            band_mode=m_meta["band_mode"],
            stats_dict=m_meta.get("stats"),
            threshold=thr_u,
            tta_mode=tta_mode,
            min_component_pixels=min_pixels,
        )
        if ek in ENSEMBLE_WEIGHTS_TOP3:
            ens_probs[ek] = out["prob_map"].astype(np.float32)
        preds.append({"name": rec["GridLabel"], "pred_mask": out["pred_mask"], "threshold": thr_u})
        if gt_mask is not None:
            pm = calculate_patch_metrics(out["pred_mask"], gt_mask)
            rows.append({
                "Code": rec["Code"], "Model": rec["Model"], "Bands": rec["Band Mode"].split()[0],
                "t*": round(thr_u, 2), "Patch F1": round(pm["f1"], 4), "Macro F1": round(pm["macro_f1"], 4),
                "IoU": round(pm["iou"], 4), "Prec": round(pm["precision"], 4), "Recall": round(pm["recall"], 4),
                "TP": int(pm["tp"]), "FP": int(pm["fp"]), "FN": int(pm["fn"]),
                "Pred (Ha)": round(out["area_info"]["area_hectares"], 2), "GT (Ha)": round(pm["gt_area_ha"], 2),
            })
        else:
            rows.append({
                "Code": rec["Code"], "Model": rec["Model"], "Bands": rec["Band Mode"].split()[0],
                "t*": round(thr_u, 2), "Pred Pixels": out["area_info"]["landslide_pixels"],
                "Pred (Ha)": round(out["area_info"]["area_hectares"], 2),
            })
        del m_obj
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if all(k in ens_probs for k in ENSEMBLE_WEIGHTS_TOP3):
        ens_prob = sum(w * ens_probs[k] for k, w in ENSEMBLE_WEIGHTS_TOP3.items())
        ens_mask = (ens_prob >= ENSEMBLE_THRESHOLD_TOP3).astype(np.float32)
        if min_pixels > 1:
            ens_mask = remove_small_components(ens_mask, min_pixels=min_pixels)
        ens_area = compute_landslide_area(ens_mask)
        preds.append({
            "name": "ENS: Soft-Voting Top-3\n(E3+E6+E5, mixed)",
            "pred_mask": ens_mask,
            "threshold": ENSEMBLE_THRESHOLD_TOP3,
        })
        if gt_mask is not None:
            pm_e = calculate_patch_metrics(ens_mask, gt_mask)
            rows.append({
                "Code": "ENS", "Model": "Soft-Voting Top-3", "Bands": "mixed",
                "t*": ENSEMBLE_THRESHOLD_TOP3, "Patch F1": round(pm_e["f1"], 4), "Macro F1": round(pm_e["macro_f1"], 4),
                "IoU": round(pm_e["iou"], 4), "Prec": round(pm_e["precision"], 4), "Recall": round(pm_e["recall"], 4),
                "TP": int(pm_e["tp"]), "FP": int(pm_e["fp"]), "FN": int(pm_e["fn"]),
                "Pred (Ha)": round(ens_area["area_hectares"], 2), "GT (Ha)": round(pm_e["gt_area_ha"], 2),
            })
        else:
            rows.append({
                "Code": "ENS", "Model": "Soft-Voting Top-3", "Bands": "mixed",
                "t*": ENSEMBLE_THRESHOLD_TOP3, "Pred Pixels": ens_area["landslide_pixels"],
                "Pred (Ha)": round(ens_area["area_hectares"], 2),
            })

    prog.progress(1.0, text="Merender gambar perbandingan hero resolusi tinggi...")
    fig = plot_multi_model_comparison(
        raw_img_14ch=raw_img,
        gt_mask=gt_mask,
        model_predictions=preds,
        title=title,
        max_cols=max_cols,
        dpi=200,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    prog.empty()

    df_out = pd.DataFrame(rows)
    if "Patch F1" in df_out.columns:
        df_out = df_out.sort_values("Patch F1", ascending=False).reset_index(drop=True)
    return buf.getvalue(), df_out
