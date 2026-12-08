# Landslide4Sense — Multi-Model Deep Learning & Transfer Learning Project

Proyek Tugas Besar Deep Learning untuk **Segmentasi Semantik Citra Satelit Deteksi Tanah Longsor (*Landslide Detection*)** berbasis dataset benchmark **Landslide4Sense** (*Ghorbanzadeh et al., 2022, IEEE TGRS — Scopus Q1*).

- **Live Web App (Streamlit Community Cloud):** https://landslide4u.streamlit.app
- **Bobot Model Terlatih (Hugging Face Model Hub):** https://huggingface.co/ahmaddidan/landslide4u-models
- **Dataset Resmi (Zenodo):** https://zenodo.org/records/10463239 (`3.799` Train / `245` Valid / `800` Test, masing-masing berpasangan `128×128×14`)

Proyek ini dirancang dengan **arsitektur Hybrid Modular** (`src/` + `configs/` + `notebooks/Train_Colab.ipynb` + `app/streamlit_app.py`) sehingga pipeline training di Google Colab T4 dan aplikasi web Streamlit berbagi arsitektur model serta preprocessing yang 100% identik (*zero training-serving skew*).

---

## Hasil Benchmark Resmi (`TestData`, 800 Patch, TTA `d4_4x`, Seed 42)

Seluruh **8 eksperimen utama & studi ablasi** telah selesai dilatih di Google Colab GPU T4 (`patience: null`, 60–80 epochs / 14.280–19.040 iterasi) dengan evaluasi *leak-free* menggunakan *optimal threshold* yang dikunci pada `ValidData`:

| Rank | Eksperimen | Model & Kanal | Params (M) | Latency (ms/patch) | **Landslide F1** | **Macro F1** | **Pixel Acc** | **IoU** | Precision | Recall |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`e3_smp_segformer_mitb2`** | SMP SegFormer MiT-B2 (`all14`) | 24,76 | 36,23 | **`0.6865`** | **`0.8401`** | **`98.75%`** | **`0.5227`** | `0.6536` | **`0.7229`** |
| **2** | **`e6_smp_segformer_mitb2_spectral17`** | SMP SegFormer MiT-B2 (`spectral17`) | 24,77 | 31,15 | **`0.6657`** | **`0.8296`** | `98.72%` | **`0.4989`** | `0.6572` | `0.6744` |
| **3** | **`e5_resunet_spectral17`** | ResU-Net + NDVI/NDWI/BSI (`spectral17`) | 8,12 | 6,11 | **`0.6559`** | **`0.8248`** | **`98.75%`** | `0.4880` | **`0.6859`** | `0.6285` |
| **4** | `e2_resunet` | ResU-Net Scratch (`all14`) | 8,12 | 7,45 | `0.6538` | `0.8232` | `98.56%` | `0.4857` | `0.6002` | `0.7179` |
| **5** | `a2_resunet_bce` | ResU-Net Ablasi: *BCE-only* (`all14`) | 8,12 | 6,11 | `0.6463` | `0.8198` | `98.66%` | `0.4774` | `0.6452` | `0.6474` |
| **6** | `e4_torchgeo_ssl4eo_unet` | TorchGeo SSL4EO-S12 ResNet50 (`all14`) | 32,57 | 11,72 | `0.6322` | `0.8126` | `98.62%` | `0.4622` | `0.6369` | `0.6276` |
| **7** | `a1_resunet_12ch` | ResU-Net Ablasi: *tanpa DEM/Slope* (`optical12`) | 8,12 | 6,01 | `0.6180` | `0.8054` | `98.59%` | `0.4472` | `0.6320` | `0.6047` |
| **8** | `e1_unet` | U-Net Baseline Scratch (`all14`) | **7,77** | **4,49** | `0.6170` | `0.8049` | `98.57%` | `0.4461` | `0.6253` | `0.6089` |

**Temuan Utama:**
- **Transfer Learning Vision Transformer (`E3 SegFormer MiT-B2`)** unggul **+6,95% F1** di atas baseline U-Net (`0.6170 → 0.6865`), dengan `Macro F1 = 0.8401` dan `Pixel Accuracy = 98.75%`.
- **Ablasi Topografi (`A1` vs `E2`):** menghapus data **DEM & Slope ALOS PALSAR** menurunkan F1 sebesar **-3,58%** (`0.6538 → 0.6180`, *Wilcoxon* `p = 0.000000`).
- **Ablasi Loss (`A2` vs `E2`):** menghapus *Batch Dice Loss* menurunkan **Recall sebesar -7,05%** (`0.7179 → 0.6474`).
- **Indeks Spektral 17 Kanal (`E5` vs `E2`):** pada CNN *from-scratch* (`ResU-Net`), penambahan **NDVI, NDWI, & BSI** menaikkan F1 dan memangkas *False Positive* hampir 40% (`Precision = 0.6859`, tertinggi).

---

## Perbandingan Kualitatif Semua Model (`Hero Comparison 2×5`)

![All-8 Models Qualitative Hero Comparison on TestData Patch #636](assets/comparisons/hero_all8_test_636_best.png)

*Seluruh 7 gambar perbandingan resolusi tinggi (4 grid `2×5` lintas kasus + 3 grid 1-baris per kelompok riset) tersimpan di [`assets/comparisons/`](assets/comparisons/) dan dapat dihasilkan ulang lewat `src/generate_hero_comparisons.py`.*

### Kerangka Perbandingan 4-Tingkat (Laporan & Presentasi)

| Tingkat | Kelompok Eksperimen | Tujuan Ilmiah | File Figur |
|---|---|---|---|
| **1. Arsitektur (`14 ch`)** | `E1` vs `E2` vs `E3` vs `E4` | Scratch CNN vs Residual CNN vs ImageNet ViT vs SSL4EO Geospatial | `hero_group_arch_14ch_test636.png` |
| **2. Fitur Spektral (`14` vs `17 ch`)** | `E2` vs `E5` dan `E3` vs `E6` | Dampak penambahan `NDVI`, `NDWI`, `BSI` pada CNN vs Transformer | `hero_group_spectral_17ch_test636.png` |
| **3. Studi Ablasi** | `E2` vs `A1` vs `A2` | Bukti kontribusi topografi (`DEM + Slope`) dan *Batch Dice Loss* | `hero_group_ablation_test636.png` |
| **4. Multi-Kasus `All-8 (2×5)`** | Semua 8 model pada 4 patch nyata | Evaluasi jujur: *Clear Scar* (`#636`), *Large* (`#165`), *Moderate* (`#3`), *Hard Failure* (`#788`) | `hero_all8_*.png` |

---

## Fitur & Arsitektur Utama

1. **4 Keluarga Model Segmentasi (`src/models/`):**
   - **U-Net (Scratch):** 4-level `[32, 64, 128, 256]` + bottleneck `512`.
   - **ResU-Net (Scratch):** Blok konvolusi diganti *Residual Blocks*.
   - **SMP Transfer Learning (`SegFormer MiT-B2`, opsi `U-Net++ ResNet-34`):** Pretrained ImageNet ([`smp-hub/mit_b2.imagenet`](https://huggingface.co/smp-hub/mit_b2.imagenet)).
   - **TorchGeo Geospatial Transfer Learning (`SSL4EO-S12 ResNet-50` + U-Net):** Pretrained Sentinel-2 MoCo v2 ([`torchgeo/resnet50_sentinel2_all_moco`](https://huggingface.co/torchgeo/resnet50_sentinel2_all_moco)) dengan pemetaan `conv1` sesuai panjang gelombang.
2. **Konfigurasi Band & Indeks Spektral (`src/dataset.py`):** `all14`, `spectral17` (+ NDVI, NDWI, BSI), `optical12`, `core11`, *outlier percentile clipping* `[0.5%, 99.5%]`, `nan_to_num`, audit awan `B10/B2`, serta utilitas *Sentinel-2 SCL Cloud Masking*.
3. **Training Tahan Gangguan & Deterministik (`src/train.py`):** `AdamW`, *differential LR*, **Linear LR Warmup → Cosine Annealing**, *deterministic worker seeding*, **Auto-Resume** aman (tanpa lonjakan LR saat resume legacy), dan **atomic checkpoint saving** (`.tmp` → `os.replace`) anti-korup untuk Google Drive.
4. **Evaluasi Lanjut, Ensemble & Statistik (`src/evaluate.py`, `src/ensemble.py`, `src/analysis.py`):**
   - **TTA** (`d4_4x` / `d4_8x`), *Validation-Locked Threshold Tuning*, dan **Morphological Small-Noise Filter** (`remove_small_components`).
   - **Soft-Voting Multi-Model Ensemble (`src/ensemble.py`):** menggabungkan probabilitas model lintas konfigurasi kanal (`E3` 14ch + `E6` 17ch + `E5` 17ch) tanpa training ulang.
   - **Pixel-Level & Patch-Level Confusion Matrix (300 DPI)**, **Macro F1**, **Pixel Accuracy**, **Paired Wilcoxon Signed-Rank Test**, **Best-Case vs Failure-Case Analysis**, dan **Multi-Model Qualitative Hero Figure**.
5. **Aplikasi Web Streamlit (`app/streamlit_app.py`):**
   - Desain editorial *obsidian & warm cream*, **khusus 8 model resmi hasil training** (tanpa menu upload `.pt` dan tanpa model dummy acak), auto-sync bobot dari Hugging Face Hub (default otomatis memilih juara #1 **`E3: SegFormer MiT-B2 (14ch, TL)`** dengan threshold optimal `t*` otomatis per model).
   - **Tab 1 (`Segmentation & Diagnostics`):** *5-mode Inspection View* + *Diagnostic Rail*, **6 patch asli Landslide4Sense** (`3 ValidData + 3 TestData`) atau upload `.h5`, kartu interpretasi, dan unduh laporan PNG 5-panel 1-klik.
   - **Tab 2 (`Hero Model Comparison`):** 3 mode perbandingan terintegrasi: **`All 8 Models (2x5 Hero)`** (instan tanpa beban RAM + opsi *live sequential*), **`Research Groups`** (*Architecture*, *Spectral 17ch*, *Ablation*), dan **`Head-to-Head (2 Models)`** dengan metrik delta (`Δ F1`, `Δ IoU`, `Δ FP`, `Δ FN`).
   - **Tab 3 (`Benchmark & Significance`):** *highlight strip* 4 kartu, tabel lengkap 8 model, grafik *F1 & IoU Ranking* + *Accuracy vs Speed (ms)*, *Confusion Matrix* (*Pixel-Level* & *Patch-Level*), serta tabel **Paired Wilcoxon** terverifikasi (`N = 536` patch positif).
   - **Tab 4 (`Methodology & References`):** kerangka perbandingan 4-tingkat, tautan bobot pretrained, konfigurasi training, dan spesifikasi 17 kanal satelit.

---

## Struktur Proyek

```text
Landslide4u/
├── .streamlit/
│   └── config.toml                            # Tema editorial obsidian & warm cream
├── app/
│   └── streamlit_app.py                       # Web App interaktif (8 model resmi + Hero Comparison)
├── assets/
│   └── comparisons/                           # 7 figur PNG Hero Comparison (2×5 & per grup riset) + JSON
├── configs/
│   ├── e1_unet.yaml                           # U-Net (14 ch, 80 epochs)
│   ├── e2_resunet.yaml                        # ResU-Net (14 ch, 80 epochs)
│   ├── e3_smp_segformer_mitb2.yaml            # SMP SegFormer MiT-B2 (14 ch, 60 epochs) [Best]
│   ├── e4_torchgeo_ssl4eo_unet.yaml           # TorchGeo SSL4EO-S12 ResNet50 (14 ch, 60 epochs)
│   ├── e5_resunet_spectral17.yaml             # ResU-Net + NDVI/NDWI/BSI (17 ch, 80 epochs)
│   ├── e6_smp_segformer_mitb2_spectral17.yaml # SMP SegFormer MiT-B2 + 17 ch (60 epochs)
│   ├── e7_torchgeo_ssl4eo_spectral17.yaml     # [Opsional] TorchGeo SSL4EO + 17 ch
│   ├── a1_resunet_12ch.yaml                   # Ablasi 1: 12 kanal optik tanpa DEM & Slope
│   └── a2_resunet_bce.yaml                    # Ablasi 2: 14 kanal BCE-only tanpa Dice Loss
├── notebooks/
│   └── Train_Colab.ipynb                      # Notebook Colab (Cell 1-10: train, eval, HF upload, ensemble)
├── samples/                                   # 6 patch asli Landslide4Sense (.h5): 3 Valid + 3 Test
├── src/
│   ├── models/
│   │   ├── __init__.py                        # Factory 4 keluarga model
│   │   ├── unet.py                            # U-Net 4-level
│   │   ├── resunet.py                         # ResU-Net 4-level
│   │   └── transfer.py                        # SMP & TorchGeo SSL4EO-S12 ResNet50-UNet
│   ├── dataset.py                             # Loader .h5, spectral17, cleaning, cloud audit
│   ├── losses.py                              # BCE+BatchDice & Focal+BatchDice
│   ├── metrics.py                             # Global TP/FP/FN, Macro F1, Patch Det F1, area Ha
│   ├── inference.py                           # TTA (4x/8x), morphological filter & loader
│   ├── analysis.py                            # Error Map, Confusion Matrix, Heatmaps, Hero Figure
│   ├── train.py                               # Trainer (AMP, Warmup, Auto-Resume, Atomic Save)
│   ├── evaluate.py                            # Evaluator (TTA, Tuning, Latency, Per-Patch CSV)
│   ├── ensemble.py                            # Soft-Voting Multi-Model Ensemble (mixed channels)
│   ├── generate_hero_comparisons.py           # Generator 7 figur Hero Comparison semua 8 model
│   └── run_experiments.py                     # Multi-model benchmark runner + Wilcoxon test
├── tests/
│   └── sanity_check.py                        # 7 rangkaian uji verifikasi lengkap
├── requirements.txt                           # Dependensi ringan CPU untuk Streamlit Cloud
├── requirements-train.txt                     # Dependensi lengkap untuk training (termasuk TorchGeo)
└── README.md
```

---

## Cara Menjalankan

### 1. Verifikasi Teknis Lokal
```bash
py -3.10 tests/sanity_check.py
```

### 2. Training, Re-Evaluasi, & Ensemble di Google Colab (GPU T4)
1. Buka **[colab.research.google.com](https://colab.research.google.com)** → tab **GitHub** → **`ahmaddidan/Landslide4u`** → `notebooks/Train_Colab.ipynb`.
2. Aktifkan **Runtime → Change runtime type → T4 GPU**.
3. Jalankan **Cell 1–8** (model yang sudah selesai otomatis di-*skip* training-nya oleh *Auto-Resume*).
4. Jalankan **Cell 10** untuk mengevaluasi **Soft-Voting Ensemble (`E3 + E6 + E5`)** tanpa training ulang, atau melalui CLI:
   ```bash
   py -3.10 src/ensemble.py \
     --checkpoints weights/e3_smp_segformer_mitb2_s42_best.pt weights/e6_smp_segformer_mitb2_spectral17_s42_best.pt weights/e5_resunet_spectral17_s42_best.pt \
     --weights 0.45 0.30 0.25 \
     --data-dir data \
     --tta d4_4x
   ```

### 3. Generate Ulang 7 Figur Hero Comparison (`All-8` & Per Kelompok Riset)
```bash
py -3.10 src/generate_hero_comparisons.py --weights-dir weights --output-dir assets/comparisons --tta d4_4x --min-pixels 4 --dpi 200
```

### 4. Menjalankan Web App Streamlit Lokal
```bash
py -3.10 -m streamlit run app/streamlit_app.py
```
Bobot model terlatih otomatis diunduh 1 kali dari Hugging Face Model Hub (`ahmaddidan/landslide4u-models`) ke folder lokal `weights/`.

### 5. Deploy Gratis ke Streamlit Community Cloud
1. Buka **[share.streamlit.io](https://share.streamlit.io)** → **Create app** → Repository **`ahmaddidan/Landslide4u`**, Branch **`main`**, Main file **`app/streamlit_app.py`**.
2. *(Opsional)* Atur `HF_MODEL_REPO = "ahmaddidan/landslide4u-models"` pada **Advanced settings → Secrets** (sudah menjadi default otomatis).
3. Klik **Deploy** *(setelah update modul `src/`, klik **Manage app → ⋮ → Reboot app** agar cache modul termuat ulang bersih)*.
