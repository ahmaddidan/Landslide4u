"""
Synthetic Landslide4Sense Data Generator
Creates mock TrainData, ValidData, and TestData adhering strictly to the official
Landslide4Sense structure (img/image_*.h5 and mask/mask_*.h5) with realistic
Sentinel-2 multispectral values and ~1.8% positive landslide class imbalance.
"""

import os
import argparse
import h5py
import numpy as np

def generate_patch(patch_id: int, rng: np.random.RandomState, is_labeled: bool = True):
    # 128 x 128 patch
    H, W = 128, 128

    # 14 channels:
    # 0..11: 12 Sentinel-2 optical bands (reflectance approx 200..3500)
    # 12: ALOS PALSAR Slope (0..60 deg)
    # 13: ALOS PALSAR DEM (Elevation 200..3000 m)
    img = np.zeros((H, W, 14), dtype=np.float32)

    # Base elevation and slope
    x = np.linspace(0, 1, W)
    y = np.linspace(0, 1, H)
    xx, yy = np.meshgrid(x, y)
    
    elevation = 500.0 + 1500.0 * (xx * 0.6 + yy * 0.4) + rng.normal(0, 20, (H, W))
    slope = 15.0 + 30.0 * (np.sin(xx * 5) * np.cos(yy * 5)) + rng.normal(0, 3, (H, W))
    slope = np.clip(slope, 0.0, 75.0)

    # Optical bands: Sentinel-2 surface reflectance
    base_veg = rng.uniform(500, 1500, (H, W))
    for c in range(12):
        if c in [1, 2]: # Blue, Green
            img[:, :, c] = base_veg * rng.uniform(0.6, 1.0) + rng.normal(0, 30, (H, W))
        elif c == 3:    # Red (B4)
            img[:, :, c] = base_veg * rng.uniform(0.5, 0.9) + rng.normal(0, 30, (H, W))
        elif c in [6, 7, 8]: # NIR (B7, B8, B8A) - high vegetation reflectance
            img[:, :, c] = base_veg * rng.uniform(2.0, 3.5) + rng.normal(0, 50, (H, W))
        else:
            img[:, :, c] = base_veg * rng.uniform(0.8, 2.0) + rng.normal(0, 40, (H, W))

    img[:, :, 12] = slope.astype(np.float32)
    img[:, :, 13] = elevation.astype(np.float32)

    mask = np.zeros((H, W), dtype=np.float32)
    # Emulate severe class imbalance: ~40% of patches have a small landslide scar (~1.8% of pixels)
    has_landslide = rng.rand() < 0.45
    if is_labeled and has_landslide:
        num_scars = rng.randint(1, 3)
        for _ in range(num_scars):
            cy = rng.randint(20, H - 20)
            cx = rng.randint(20, W - 20)
            ry = rng.randint(4, 12)
            rx = rng.randint(4, 12)
            y_indices, x_indices = np.ogrid[:H, :W]
            dist = ((y_indices - cy) / ry) ** 2 + ((x_indices - cx) / rx) ** 2
            scar_pixels = dist <= 1.0
            mask[scar_pixels] = 1.0
            
            # Scars have disturbed soil: higher red/SWIR reflectance, lower NIR
            img[scar_pixels, 3] *= 1.4      # Red increases
            img[scar_pixels, 7] *= 0.5      # NIR drops

    return img, mask

def create_dataset_split(split_name: str, base_dir: str, num_samples: int, rng: np.random.RandomState, is_labeled: bool = True):
    split_dir = os.path.join(base_dir, split_name)
    img_dir = os.path.join(split_dir, "img")
    mask_dir = os.path.join(split_dir, "mask")

    os.makedirs(img_dir, exist_ok=True)
    if is_labeled:
        os.makedirs(mask_dir, exist_ok=True)

    print(f"Generating {num_samples} patches for {split_name}...")
    total_pixels = 0
    positive_pixels = 0

    for i in range(1, num_samples + 1):
        img, mask = generate_patch(i, rng, is_labeled=is_labeled)
        img_path = os.path.join(img_dir, f"image_{i}.h5")
        with h5py.File(img_path, "w") as hf:
            hf.create_dataset("img", data=img, compression="gzip")

        if is_labeled:
            mask_path = os.path.join(mask_dir, f"mask_{i}.h5")
            with h5py.File(mask_path, "w") as hf:
                hf.create_dataset("mask", data=mask, compression="gzip")

            total_pixels += mask.size
            positive_pixels += int(mask.sum())

    if is_labeled and total_pixels > 0:
        pct = (positive_pixels / total_pixels) * 100.0
        print(f"[{split_name}] Completed: {positive_pixels}/{total_pixels} landslide pixels ({pct:.2f}% positive ratio).")

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic Landslide4Sense dataset for testing pipeline.")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data folder")
    parser.add_argument("--num-train", type=int, default=50, help="Number of train patches")
    parser.add_argument("--num-val", type=int, default=16, help="Number of validation patches")
    parser.add_argument("--num-test", type=int, default=8, help="Number of test patches")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    create_dataset_split("TrainData", args.data_dir, args.num_train, rng, is_labeled=True)
    create_dataset_split("ValidData", args.data_dir, args.num_val, rng, is_labeled=True)
    create_dataset_split("TestData", args.data_dir, args.num_test, rng, is_labeled=False)
    print("All mock datasets successfully created.")

if __name__ == "__main__":
    main()
