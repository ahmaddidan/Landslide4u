"""
Landslide4Sense Dataset, Spectral Index Engineering, Input Cleaning & Quality Audit.

Supports:
- Standard Landslide4Sense 14-channel patches (12 Sentinel-2 optical bands B1-B12 + Slope + DEM).
- Multiple band configurations for comparative experiments:
  * 'all14'          : All 14 channels (B1-B12, Slope, DEM)
  * 'optical12'      : 12 Sentinel-2 optical bands only (Ablation A1: no DEM/Slope)
  * 'core11'         : 11 core channels (B2-B8, B11-B12, Slope, DEM; drops 60m B1, B9, B10)
  * 'spectral17'     : All 14 channels + 3 engineered spectral indices (NDVI, NDWI, BSI)
  * 'core_spectral14': 11 core channels + 3 spectral indices (NDVI, NDWI, BSI)
- Leak-free per-channel standardization & optional percentile outlier clipping computed strictly on TrainData.
- Both local (`data/TrainData`) and Colab (`.../train/TrainData`) directory layouts.
- Unlabeled TestData (gracefully handles missing mask folder).
- Spatial-only augmentation (horizontal/vertical flips & 90-degree rotations) preserving physical values.
- Dataset cloud/NaN quality audit & Sentinel-2 SCL cloud masking utility for raw GeoTIFF inference.
"""

import os
import glob
import json
import random
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List, Tuple, Optional, Dict, Any

BAND_NAMES_14 = [
    "B1_CoastalAerosol",
    "B2_Blue",
    "B3_Green",
    "B4_Red",
    "B5_RedEdge1",
    "B6_RedEdge2",
    "B7_RedEdge3",
    "B8_NIR",
    "B9_WaterVapor",
    "B10_Cirrus",
    "B11_SWIR1",
    "B12_SWIR2",
    "B13_Slope",
    "B14_DEM",
]

SPECTRAL_INDEX_NAMES = ["NDVI", "NDWI", "BSI"]

CORE_INDICES_11 = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13]

BAND_MODE_CHANNELS: Dict[str, int] = {
    "all14": 14,
    "optical12": 12,
    "core11": 11,
    "spectral17": 17,
    "core_spectral14": 14,
}


def get_num_channels_for_mode(band_mode: str) -> int:
    if band_mode not in BAND_MODE_CHANNELS:
        raise ValueError(
            f"Unknown band_mode '{band_mode}'. Supported: {list(BAND_MODE_CHANNELS.keys())}"
        )
    return BAND_MODE_CHANNELS[band_mode]


def get_channel_names_for_mode(band_mode: str) -> List[str]:
    if band_mode == "all14":
        return list(BAND_NAMES_14)
    elif band_mode == "optical12":
        return list(BAND_NAMES_14[:12])
    elif band_mode == "core11":
        return [BAND_NAMES_14[i] for i in CORE_INDICES_11]
    elif band_mode == "spectral17":
        return list(BAND_NAMES_14) + list(SPECTRAL_INDEX_NAMES)
    elif band_mode == "core_spectral14":
        return [BAND_NAMES_14[i] for i in CORE_INDICES_11] + list(SPECTRAL_INDEX_NAMES)
    raise ValueError(f"Unknown band_mode '{band_mode}'")


def compute_spectral_indices(img_14ch: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Computes 3 landslide-relevant spectral indices from 14-channel Landslide4Sense imagery:
      - NDVI = (B8 - B4) / (|B8| + |B4| + eps)              : Vegetation loss / bare scar
      - NDWI = (B3 - B8) / (|B3| + |B8| + eps)              : Water/river separation
      - BSI  = ((B11 + B4) - (B8 + B2)) / (|B11+B4| + |B8+B2| + eps) : Exposed bare soil/rock
    Returns float32 array of shape (H, W, 3) clipped to [-1.0, 1.0].
    """
    b2 = img_14ch[:, :, 1].astype(np.float32)   # Blue
    b3 = img_14ch[:, :, 2].astype(np.float32)   # Green
    b4 = img_14ch[:, :, 3].astype(np.float32)   # Red
    b8 = img_14ch[:, :, 7].astype(np.float32)   # NIR
    b11 = img_14ch[:, :, 10].astype(np.float32) # SWIR-1

    ndvi = (b8 - b4) / (np.abs(b8) + np.abs(b4) + eps)
    ndwi = (b3 - b8) / (np.abs(b3) + np.abs(b8) + eps)
    bsi_num = (b11 + b4) - (b8 + b2)
    bsi_den = np.abs(b11 + b4) + np.abs(b8 + b2) + eps
    bsi = bsi_num / bsi_den

    indices = np.stack([ndvi, ndwi, bsi], axis=-1)
    return np.clip(np.nan_to_num(indices, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0).astype(np.float32)


def extract_features(raw_img: np.ndarray, band_mode: str = "all14") -> np.ndarray:
    """
    Cleans NaN/Inf values and constructs feature channels according to `band_mode`.
    Shared between training, evaluation, and Streamlit web inference to guarantee zero skew.
    """
    img = np.nan_to_num(raw_img.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    if band_mode == "all14":
        return img[:, :, :14]
    elif band_mode == "optical12":
        return img[:, :, :12]
    elif band_mode == "core11":
        return img[:, :, CORE_INDICES_11]
    elif band_mode == "spectral17":
        spec = compute_spectral_indices(img)
        return np.concatenate([img[:, :, :14], spec], axis=-1)
    elif band_mode == "core_spectral14":
        spec = compute_spectral_indices(img)
        return np.concatenate([img[:, :, CORE_INDICES_11], spec], axis=-1)
    else:
        raise ValueError(f"Unsupported band_mode: {band_mode}")


def apply_sentinel2_scl_cloud_mask(
    img: np.ndarray,
    scl_band: np.ndarray,
    cloud_classes: Tuple[int, ...] = (3, 8, 9, 10),
    fill_value: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies Sentinel-2 L2A Scene Classification Layer (SCL) cloud & cloud-shadow masking
    for raw Sentinel-2 uploads outside Landslide4Sense.
    Default masked SCL classes:
      3 = Cloud Shadows, 8 = Cloud Medium Prob., 9 = Cloud High Prob., 10 = Thin Cirrus.
    Returns (cleaned_img, cloud_mask_bool).
    """
    cloud_mask = np.isin(scl_band, cloud_classes)
    cleaned = img.copy()
    cleaned[cloud_mask] = fill_value
    return cleaned, cloud_mask


def resolve_split_path(data_dir: str, split: str) -> str:
    """
    Automatically resolves both local layout (`data/TrainData`) and
    Colab Zenodo-extracted layout (`data/train/TrainData`).
    """
    split_map = {
        "train": "TrainData",
        "valid": "ValidData",
        "val": "ValidData",
        "test": "TestData",
        "TrainData": "TrainData",
        "ValidData": "ValidData",
        "TestData": "TestData",
    }
    sub_map = {
        "TrainData": "train",
        "ValidData": "valid",
        "TestData": "test",
    }
    canonical = split_map.get(split, split)
    candidates = [
        os.path.join(data_dir, canonical),
        os.path.join(data_dir, sub_map.get(canonical, split.lower()), canonical),
        os.path.join(data_dir, split),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def load_or_compute_stats(
    data_dir: str,
    train_split: str,
    band_mode: str,
    stats_file: str,
    clip_percentiles: Optional[Tuple[float, float]] = (0.5, 99.5),
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Loads cached channel statistics from `stats_file` if compatible with `band_mode`,
    otherwise computes per-channel mean, std, and optional outlier clip bounds
    strictly from the training split.
    """
    expected_ch = get_num_channels_for_mode(band_mode)

    if stats_file and os.path.exists(stats_file):
        try:
            with open(stats_file, "r", encoding="utf-8") as f:
                stats = json.load(f)
            if stats.get("band_mode") == band_mode and len(stats.get("mean", [])) == expected_ch:
                return stats
        except Exception as e:
            print(f"[Warning] Could not reuse stats file {stats_file}: {e}")

    split_path = resolve_split_path(data_dir, train_split)
    img_dir = os.path.join(split_path, "img")
    img_files = sorted(glob.glob(os.path.join(img_dir, "*.h5"))) if os.path.exists(img_dir) else sorted(glob.glob(os.path.join(split_path, "*.h5")))
    if not img_files:
        raise ValueError(f"No .h5 images found in {split_path} to compute stats.")

    if max_samples is not None:
        img_files = img_files[:max_samples]

    # Step 1: Optional percentile outlier bounds using deterministic subsample (fast & low RAM)
    clip_low = None
    clip_high = None
    if clip_percentiles is not None:
        p_lo, p_hi = clip_percentiles
        rng = np.random.RandomState(42)
        sample_idx = rng.choice(len(img_files), size=min(len(img_files), 400), replace=False)
        sampled_pixels = []
        for idx in sample_idx:
            with h5py.File(img_files[idx], "r") as hf:
                key = "img" if "img" in hf else list(hf.keys())[0]
                feat = extract_features(np.array(hf[key]), band_mode=band_mode)
            # Stride subsample pixels (4x4 -> 1024 pixels/patch) for compact percentile estimation
            sampled_pixels.append(feat[::4, ::4, :].reshape(-1, expected_ch))
        stacked = np.concatenate(sampled_pixels, axis=0)
        clip_low = np.percentile(stacked, p_lo, axis=0).astype(np.float64)
        clip_high = np.percentile(stacked, p_hi, axis=0).astype(np.float64)
        # Keep spectral indices untouched within [-1, 1]
        if band_mode in ("spectral17", "core_spectral14"):
            clip_low[-3:] = -1.0
            clip_high[-3:] = 1.0

    # Step 2: Exact mean & std across all training images (after optional clipping)
    ch_sums = np.zeros(expected_ch, dtype=np.float64)
    ch_sq_sums = np.zeros(expected_ch, dtype=np.float64)
    total_pixels = 0

    print(f"[*] Computing channel stats ({band_mode}, {expected_ch} ch) across {len(img_files)} training patches...")
    for fpath in img_files:
        with h5py.File(fpath, "r") as hf:
            key = "img" if "img" in hf else list(hf.keys())[0]
            feat = extract_features(np.array(hf[key]), band_mode=band_mode)
        if clip_low is not None and clip_high is not None:
            feat = np.clip(feat, clip_low, clip_high)
        flat = feat.reshape(-1, expected_ch).astype(np.float64)
        total_pixels += flat.shape[0]
        ch_sums += flat.sum(axis=0)
        ch_sq_sums += (flat ** 2).sum(axis=0)

    mean = ch_sums / max(1, total_pixels)
    var = np.maximum((ch_sq_sums / max(1, total_pixels)) - (mean ** 2), 1e-6)
    std = np.sqrt(var)

    stats = {
        "band_mode": band_mode,
        "channels": expected_ch,
        "channel_names": get_channel_names_for_mode(band_mode),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "clip_low": clip_low.tolist() if clip_low is not None else None,
        "clip_high": clip_high.tolist() if clip_high is not None else None,
        "num_samples_analyzed": len(img_files),
    }

    if stats_file:
        os.makedirs(os.path.dirname(os.path.abspath(stats_file)), exist_ok=True)
        with open(stats_file, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        print(f"[*] Saved channel stats to {stats_file}")

    return stats


def audit_dataset_quality(data_dir: str, split: str = "TrainData", max_samples: Optional[int] = None) -> Dict[str, Any]:
    """
    Audits HDF5 dataset quality: NaN/Inf pixel counts, landslide positive pixel ratio,
    empty-mask patch fraction, and potentially hazy/cloudy patches flagged via B10 (Cirrus) + B2 (Blue).
    """
    split_path = resolve_split_path(data_dir, split)
    img_dir = os.path.join(split_path, "img")
    mask_dir = os.path.join(split_path, "mask")
    img_files = sorted(glob.glob(os.path.join(img_dir, "*.h5"))) if os.path.exists(img_dir) else []
    if max_samples is not None:
        img_files = img_files[:max_samples]

    nan_patches = 0
    inf_patches = 0
    total_pixels = 0
    pos_pixels = 0
    empty_masks = 0
    labeled_count = 0
    b10_means = []
    b2_means = []

    for img_path in img_files:
        with h5py.File(img_path, "r") as hf:
            raw = np.array(hf["img" if "img" in hf else list(hf.keys())[0]], dtype=np.float32)
        if np.isnan(raw).any():
            nan_patches += 1
        if np.isinf(raw).any():
            inf_patches += 1
        clean = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        b2_means.append(float(clean[:, :, 1].mean()))
        b10_means.append(float(clean[:, :, 9].mean()))

        mask_name = os.path.basename(img_path).replace("image_", "mask_")
        mask_path = os.path.join(mask_dir, mask_name)
        if os.path.exists(mask_path):
            labeled_count += 1
            with h5py.File(mask_path, "r") as hf:
                m = np.array(hf["mask" if "mask" in hf else list(hf.keys())[0]], dtype=np.float32)
            m_bin = (np.nan_to_num(m, nan=0.0) > 0.5)
            total_pixels += m_bin.size
            p = int(m_bin.sum())
            pos_pixels += p
            if p == 0:
                empty_masks += 1

    # Flag potential high-cirrus/cloudy outliers (> mean + 2.5*std on both B10 and B2)
    cloudy_suspects = 0
    if len(b10_means) > 5:
        b10_arr = np.array(b10_means)
        b2_arr = np.array(b2_means)
        b10_thr = b10_arr.mean() + 2.5 * b10_arr.std()
        b2_thr = b2_arr.mean() + 2.5 * b2_arr.std()
        cloudy_suspects = int(((b10_arr > b10_thr) & (b2_arr > b2_thr)).sum())

    return {
        "split": split,
        "num_images": len(img_files),
        "num_labeled": labeled_count,
        "nan_patches": nan_patches,
        "inf_patches": inf_patches,
        "empty_mask_patches": empty_masks,
        "positive_pixel_pct": (pos_pixels / total_pixels * 100.0) if total_pixels > 0 else None,
        "potential_cloudy_patches": cloudy_suspects,
    }


class LandslideDataset(Dataset):
    """
    Unified Landslide4Sense PyTorch Dataset supporting multiple band configurations,
    engineered spectral indices (NDVI, NDWI, BSI), outlier clipping, leak-free
    channel standardization, spatial-only augmentations, and unlabeled TestData.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "TrainData",
        band_mode: str = "all14",
        in_channels: Optional[int] = None,
        is_train: bool = True,
        stats_file: Optional[str] = None,
        stats_dict: Optional[Dict[str, Any]] = None,
        use_outlier_clip: bool = True,
        return_metadata: bool = False,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.split = split

        # Backward compatibility: allow legacy `in_channels=12` calls
        if in_channels is not None and band_mode == "all14" and in_channels == 12:
            band_mode = "optical12"

        self.band_mode = band_mode
        self.in_channels = get_num_channels_for_mode(band_mode)
        self.is_train = is_train
        self.use_outlier_clip = use_outlier_clip
        self.return_metadata = return_metadata

        self.split_path = resolve_split_path(data_dir, split)
        self.samples, self.has_masks = self._discover_samples(self.split_path)
        if len(self.samples) == 0:
            print(f"[Warning] No samples discovered in {self.split_path}")

        self.mean, self.std, self.clip_low, self.clip_high = self._resolve_stats(
            stats_file=stats_file,
            stats_dict=stats_dict,
        )

    def _discover_samples(self, split_path: str) -> Tuple[List[Dict[str, Optional[str]]], bool]:
        samples = []
        img_dir = os.path.join(split_path, "img")
        mask_dir = os.path.join(split_path, "mask")
        has_any_mask = False

        if os.path.exists(img_dir):
            img_files = sorted(glob.glob(os.path.join(img_dir, "*.h5")))
            # Sort numerically by ID when possible (image_1.h5, image_2.h5, ...)
            def _sort_key(p: str):
                base = os.path.basename(p).replace("image_", "").replace(".h5", "")
                return (0, int(base)) if base.isdigit() else (1, base)

            img_files = sorted(img_files, key=_sort_key)
            for img_path in img_files:
                base_name = os.path.basename(img_path)
                mask_name = base_name.replace("image_", "mask_")
                mask_path = os.path.join(mask_dir, mask_name)
                if not os.path.exists(mask_path):
                    alt_mask = os.path.join(mask_dir, base_name)
                    mask_path = alt_mask if os.path.exists(alt_mask) else None
                if mask_path is not None:
                    has_any_mask = True
                samples.append({
                    "id": base_name.replace("image_", "").replace(".h5", ""),
                    "img": img_path,
                    "mask": mask_path,
                })
        else:
            direct_h5 = sorted(glob.glob(os.path.join(split_path, "*.h5")))
            for fpath in direct_h5:
                with h5py.File(fpath, "r") as hf:
                    has_m = "mask" in hf
                if has_m:
                    has_any_mask = True
                samples.append({
                    "id": os.path.splitext(os.path.basename(fpath))[0],
                    "img": fpath,
                    "mask": fpath if has_m else None,
                })

        return samples, has_any_mask

    def _resolve_stats(
        self,
        stats_file: Optional[str],
        stats_dict: Optional[Dict[str, Any]],
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        data = stats_dict
        if data is None and stats_file and os.path.exists(stats_file):
            try:
                with open(stats_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                print(f"[Warning] Failed loading stats from {stats_file}: {e}")

        if data is not None and len(data.get("mean", [])) >= self.in_channels:
            mean = np.array(data["mean"][:self.in_channels], dtype=np.float32)
            std = np.array(data["std"][:self.in_channels], dtype=np.float32)
            c_low = (
                np.array(data["clip_low"][:self.in_channels], dtype=np.float32)
                if data.get("clip_low") is not None
                else None
            )
            c_high = (
                np.array(data["clip_high"][:self.in_channels], dtype=np.float32)
                if data.get("clip_high") is not None
                else None
            )
            return mean, std, c_low, c_high

        return (
            np.zeros(self.in_channels, dtype=np.float32),
            np.ones(self.in_channels, dtype=np.float32),
            None,
            None,
        )

    def _augment_spatial(self, img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Pure-NumPy spatial-only augmentations (D4 dihedral group: HFlip, VFlip, Rotate90).
        Works seamlessly on any channel count (11, 12, 14, 17) with zero spectral distortion.
        """
        if random.random() < 0.5:
            img = np.fliplr(img)
            mask = np.fliplr(mask)
        if random.random() < 0.5:
            img = np.flipud(img)
            mask = np.flipud(mask)
        k = random.randint(0, 3)
        if k > 0:
            img = np.rot90(img, k=k, axes=(0, 1))
            mask = np.rot90(mask, k=k, axes=(0, 1))
        return img.copy(), mask.copy()

    def preprocess_patch(self, raw_img: np.ndarray) -> np.ndarray:
        """
        Applies feature extraction, optional percentile clipping, and per-channel standardization.
        Returns float32 array of shape (H, W, C).
        """
        img = extract_features(raw_img, band_mode=self.band_mode)
        if self.use_outlier_clip and self.clip_low is not None and self.clip_high is not None:
            img = np.clip(img, self.clip_low, self.clip_high)
        img = (img - self.mean) / (self.std + 1e-6)
        return img.astype(np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        info = self.samples[idx]
        with h5py.File(info["img"], "r") as hf:
            key = "img" if "img" in hf else list(hf.keys())[0]
            raw_img = np.array(hf[key], dtype=np.float32)

        img = extract_features(raw_img, band_mode=self.band_mode)
        if self.use_outlier_clip and self.clip_low is not None and self.clip_high is not None:
            img = np.clip(img, self.clip_low, self.clip_high)

        if info["mask"] is not None and os.path.exists(info["mask"]):
            with h5py.File(info["mask"], "r") as hf:
                key = "mask" if "mask" in hf else list(hf.keys())[0]
                mask = np.array(hf[key], dtype=np.float32)
            mask = (np.nan_to_num(mask, nan=0.0) > 0.5).astype(np.float32)
        else:
            mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.float32)

        if self.is_train:
            img, mask = self._augment_spatial(img, mask)

        img = (img - self.mean) / (self.std + 1e-6)

        img_tensor = torch.from_numpy(img.transpose(2, 0, 1).copy()).float()
        mask_tensor = torch.from_numpy(mask.copy()).unsqueeze(0).float()

        if self.return_metadata:
            return img_tensor, mask_tensor, info["id"]
        return img_tensor, mask_tensor
