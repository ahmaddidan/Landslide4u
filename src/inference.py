"""
Inference Engine with Test-Time Augmentation (TTA) & Checkpoint Loading Utilities.

Supports:
- TTA modes:
  * 'none'  : Standard single forward pass
  * 'd4_4x' : 4-way TTA (identity, horizontal flip, vertical flip, 90-deg rotation)
  * 'd4_8x' : Full 8-way Dihedral D4 group TTA (all 4 rotations x original/flipped)
- Exact inverse spatial transformations before averaging sigmoid probabilities.
- Unified checkpoint loading (auto-reads model architecture, band_mode, and stats from checkpoint).
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Tuple

from src.dataset import extract_features, get_num_channels_for_mode
from src.models import get_model
from src.metrics import compute_landslide_area


def _forward_probs(model: nn.Module, x: torch.Tensor, use_amp: bool = False) -> torch.Tensor:
    if use_amp and x.device.type == "cuda":
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(x)
    else:
        logits = model(x)
    return torch.sigmoid(logits.float())


def predict_with_tta(
    model: nn.Module,
    images: torch.Tensor,
    tta_mode: str = "d4_4x",
    use_amp: bool = False,
) -> torch.Tensor:
    """
    Runs inference on a batch tensor `(B, C, H, W)` and returns probability maps `(B, 1, H, W)`
    in `[0, 1]` averaged across spatial Test-Time Augmentation views.
    """
    mode = (tta_mode or "none").lower()

    with torch.no_grad():
        if mode in ("none", "off", "false", "1x"):
            return _forward_probs(model, images, use_amp=use_amp)

        if mode in ("d4_4x", "4x"):
            p0 = _forward_probs(model, images, use_amp=use_amp)

            # Horizontal flip (W axis = -1)
            p1 = _forward_probs(model, torch.flip(images, dims=[-1]), use_amp=use_amp)
            p1 = torch.flip(p1, dims=[-1])

            # Vertical flip (H axis = -2)
            p2 = _forward_probs(model, torch.flip(images, dims=[-2]), use_amp=use_amp)
            p2 = torch.flip(p2, dims=[-2])

            # 90-degree CCW rotation, inverted by -1 (270-deg CCW)
            p3 = _forward_probs(model, torch.rot90(images, k=1, dims=[-2, -1]), use_amp=use_amp)
            p3 = torch.rot90(p3, k=-1, dims=[-2, -1])

            return (p0 + p1 + p2 + p3) / 4.0

        if mode in ("d4_8x", "8x"):
            prob_sum = None
            for flip_flag in (False, True):
                base = torch.flip(images, dims=[-1]) if flip_flag else images
                for k in range(4):
                    aug = torch.rot90(base, k=k, dims=[-2, -1]) if k > 0 else base
                    p = _forward_probs(model, aug, use_amp=use_amp)
                    if k > 0:
                        p = torch.rot90(p, k=-k, dims=[-2, -1])
                    if flip_flag:
                        p = torch.flip(p, dims=[-1])
                    prob_sum = p if prob_sum is None else (prob_sum + p)
            return prob_sum / 8.0

        raise ValueError(f"Unknown tta_mode: '{tta_mode}'. Supported: ['none', 'd4_4x', 'd4_8x']")


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    fallback_model_cfg: Optional[Dict[str, Any]] = None,
    fallback_band_mode: str = "all14",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Reconstructs model architecture from checkpoint metadata and loads trained weights.
    Forces `pretrained=False` / `encoder_weights=None` during instantiation so offline
    inference does not re-download ImageNet/TorchGeo backbones before loading saved weights.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    model_cfg = dict(config.get("model", fallback_model_cfg or {"name": "resunet"}))
    ds_cfg = config.get("dataset", {})

    band_mode = ds_cfg.get("band_mode", fallback_band_mode)
    in_channels = ds_cfg.get("channels", model_cfg.get("in_channels", get_num_channels_for_mode(band_mode)))

    # Avoid unnecessary network fetches when restoring saved weights
    model_kwargs = {
        k: v
        for k, v in model_cfg.items()
        if k not in ("name", "in_channels", "out_channels")
    }
    model_kwargs["band_mode"] = band_mode
    model_kwargs["pretrained"] = False
    model_kwargs["encoder_weights"] = None

    model = get_model(
        name=model_cfg.get("name", "resunet"),
        in_channels=in_channels,
        out_channels=model_cfg.get("out_channels", 1),
        **model_kwargs,
    ).to(device)

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    meta = {
        "config": config,
        "model_name": model_cfg.get("name", "resunet"),
        "band_mode": band_mode,
        "in_channels": in_channels,
        "best_f1": checkpoint.get("best_f1"),
        "epoch": checkpoint.get("epoch"),
        "optimal_threshold": checkpoint.get("optimal_threshold", 0.5),
        "stats": checkpoint.get("channel_stats"),
    }
    return model, meta


def remove_small_components(binary_mask: np.ndarray, min_pixels: int = 4) -> np.ndarray:
    """
    Removes isolated connected foreground components smaller than `min_pixels`
    (8-connectivity) to eliminate isolated false-positive pixel noise.
    At Sentinel-2 10m resolution, 4 pixels = 400 m^2 (0.04 Ha).

    Uses a zero-dependency flood fill over positive pixels to avoid loading
    heavy `scipy.ndimage` / `_arpack` native libraries on low-RAM environments.
    """
    mask_bool = np.asarray(binary_mask >= 0.5, dtype=bool)
    min_px = int(min_pixels)
    if min_px <= 1:
        return mask_bool.astype(np.float32)

    if not mask_bool.any():
        return np.zeros(mask_bool.shape, dtype=np.float32)

    h, w = mask_bool.shape
    visited = np.zeros((h, w), dtype=bool)
    keep = np.zeros((h, w), dtype=np.float32)
    ys, xs = np.nonzero(mask_bool)

    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        comp = []
        while stack:
            cy, cx = stack.pop()
            comp.append((cy, cx))
            y0 = cy - 1 if cy > 0 else 0
            y1 = cy + 1 if cy + 1 < h else h - 1
            x0 = cx - 1 if cx > 0 else 0
            x1 = cx + 1 if cx + 1 < w else w - 1
            for ny in range(y0, y1 + 1):
                for nx in range(x0, x1 + 1):
                    if mask_bool[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        if len(comp) >= min_px:
            for cy, cx in comp:
                keep[cy, cx] = 1.0

    return keep


def predict_single_patch(
    model: nn.Module,
    raw_img_14ch: np.ndarray,
    device: torch.device,
    band_mode: str = "all14",
    stats_dict: Optional[Dict[str, Any]] = None,
    threshold: float = 0.5,
    tta_mode: str = "d4_4x",
    use_outlier_clip: bool = True,
    pixel_size_m: float = 10.0,
    min_component_pixels: int = 0,
) -> Dict[str, Any]:
    """
    End-to-end single-patch inference for Streamlit app and error analysis scripts.
    """
    feat = extract_features(raw_img_14ch, band_mode=band_mode)
    in_ch = feat.shape[-1]

    if stats_dict is not None and len(stats_dict.get("mean", [])) >= in_ch:
        mean = np.array(stats_dict["mean"][:in_ch], dtype=np.float32)
        std = np.array(stats_dict["std"][:in_ch], dtype=np.float32)
        if use_outlier_clip and stats_dict.get("clip_low") is not None and stats_dict.get("clip_high") is not None:
            c_lo = np.array(stats_dict["clip_low"][:in_ch], dtype=np.float32)
            c_hi = np.array(stats_dict["clip_high"][:in_ch], dtype=np.float32)
            feat = np.clip(feat, c_lo, c_hi)
        feat = (feat - mean) / (std + 1e-6)

    tensor = torch.from_numpy(feat.transpose(2, 0, 1).copy()).unsqueeze(0).float().to(device)
    probs = predict_with_tta(model, tensor, tta_mode=tta_mode, use_amp=(device.type == "cuda"))
    prob_map = probs[0, 0].detach().cpu().numpy()
    pred_mask = (prob_map >= threshold).astype(np.float32)
    if min_component_pixels and int(min_component_pixels) > 1:
        pred_mask = remove_small_components(pred_mask, min_pixels=int(min_component_pixels))
    area_info = compute_landslide_area(pred_mask, pixel_size_m=pixel_size_m)

    return {
        "prob_map": prob_map,
        "pred_mask": pred_mask,
        "area_info": area_info,
    }
