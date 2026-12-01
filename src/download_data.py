"""
Landslide4Sense Dataset Downloader & Guide
Provides automated download hooks and instructions based on IARAI Landslide4Sense-2022.
"""

import os
import argparse
import urllib.request
import zipfile
import tarfile

ZENODO_RECORD_URL = "https://zenodo.org/record/10463239"
KAGGLE_DATASET = "iarai/landslide4sense"
HUGGINGFACE_DATASET = "ibm-nasa-geospatial/Landslide4sense"
GITHUB_REPO = "https://github.com/iarai/Landslide4Sense-2022"

def print_dataset_instructions():
    print("=" * 70)
    print("Landslide4Sense 2022 Dataset Download Information")
    print("=" * 70)
    print("1. Official Zenodo Archive:")
    print(f"   URL: {ZENODO_RECORD_URL}")
    print("   Download: TrainData.tar.gz, ValidData.tar.gz, TestData.tar.gz")
    print()
    print("2. Kaggle Mirror:")
    print(f"   kaggle datasets download -d {KAGGLE_DATASET}")
    print()
    print("3. Hugging Face Datasets:")
    print(f"   Repository: {HUGGINGFACE_DATASET}")
    print()
    print("Target directory structure:")
    print("   data/")
    print("   ├── TrainData/")
    print("   │   ├── img/image_*.h5   (shape: 128x128x14, key: 'img')")
    print("   │   └── mask/mask_*.h5   (shape: 128x128, key: 'mask')")
    print("   ├── ValidData/")
    print("   │   ├── img/image_*.h5")
    print("   │   └── mask/mask_*.h5")
    print("   └── TestData/")
    print("       └── img/image_*.h5")
    print("=" * 70)

def extract_archive(archive_path: str, target_dir: str):
    print(f"Extracting {archive_path} to {target_dir}...")
    if archive_path.endswith(".zip"):
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(target_dir)
    elif archive_path.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive_path, 'r:*') as tar_ref:
            tar_ref.extractall(target_dir)
    print("Extraction completed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Landslide4Sense Dataset Guide & Extractor")
    parser.add_argument("--archive", type=str, default=None, help="Path to downloaded zip/tar archive")
    parser.add_argument("--target-dir", type=str, default="data", help="Target extraction directory")
    args = parser.parse_args()

    print_dataset_instructions()
    if args.archive and os.path.exists(args.archive):
        os.makedirs(args.target_dir, exist_ok=True)
        extract_archive(args.archive, args.target_dir)
