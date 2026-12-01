# 🛰️ Landslide4Sense — Multi-Model Deep Learning & Transfer Learning Project

Proyek Tugas Besar Deep Learning untuk **Segmentasi Semantik Citra Satelit Deteksi Tanah Longsor (*Landslide Detection*)** berbasis dataset benchmark **Landslide4Sense** (*Ghorbanzadeh et al., 2022, IEEE TGRS — Scopus Q1*).

Proyek ini dirancang dengan **arsitektur Hybrid Modular** (`src/` + `configs/` + `notebooks/Train_Colab.ipynb` + `app/streamlit_app.py`) sehingga kode training di Google Colab T4 dan aplikasi web di **Streamlit Community Cloud** berbagi pipeline model dan preprocessing yang 100% identik.

---

## ✨ Fitur & Arsitektur Utama

1. **4 Keluarga Model Segmentasi (`src/models/`)**:
   - **E1 — U-Net (From Scratch)**: 4-level `[32, 64, 128, 256]` + bottleneck `512` (`configs/e1_unet.yaml`, 80 epochs).
   - **E2 — ResU-Net (From Scratch)**: Blok konvolusi diganti *Residual Blocks* (`configs/e2_resunet.yaml`, 80 epochs).
   - **E3 — Transfer Learning via SMP (`Segformer` + `MiT-B2`)**: Encoder Mix Transformer (*SegFormer*) pretrained (`configs/e3_smp_segformer_mitb2.yaml`, 60 epochs, *differential LR*; juga mendukung `UnetPlusPlus + ResNet34`).
   - **E4 — Geospatial Transfer Learning via TorchGeo (`ResNet50 SSL4EO-S12` + U-Net)**: Encoder ResNet-50 pretrained langsung pada jutaan citra **Sentinel-2 multispektral** (*MoCo v2*), dilengkapi pemetaan kanal konvolusi pertama sesuai panjang gelombang Sentinel-2 (`configs/e4_torchgeo_ssl4eo_unet.yaml`, 60 epochs).
2. **Perbandingan Konfigurasi Band & Indeks Spektral (`src/dataset.py`)**:
   - `all14`: 12 band Sentinel-2 (`B1–B12`) + ALOS PALSAR `Slope` & `DEM`.
   - `spectral17`: `all14` + **NDVI**, **NDWI**, dan **BSI (*Bare Soil Index*)** (`configs/e5_*`, `e6_*`, `e7_*`).
   - `core11`: Membuang band atmosfer 60m (`B1, B9, B10`), menyisakan 11 band inti + topografi.
   - `optical12`: Ablasi tanpa DEM & Slope (`configs/a1_resunet_12ch.yaml`).
   - Dilengkapi *outlier percentile clipping* (0.5%–99.5% dari `TrainData`), `nan_to_num`, audit kualitas/awan `B10/B2`, serta utilitas *Sentinel-2 SCL Cloud Masking*.
3. **Training Tahan Gangguan, Deterministik & Tanpa Early Stopping (`src/train.py`)**:
   - `patience: null` (menjalankan 60–80 epochs penuh = ~14.000–19.000+ iterasi, melampaui 1.000 iterasi).
   - **Linear LR Warmup** (3 epoch untuk model *scratch*, 5 epoch untuk Transfer Learning) sebelum *Cosine Annealing*, ditambah *deterministic DataLoader worker seeding* agar eksperimen multi-seed 100% dapat direproduksi.
   - **Auto-Resume** dari `latest_checkpoint.pt` + penyimpanan permanen `best_model.pt`, `history.csv`, dan `channel_stats_*.json` ke Google Drive setiap epoch.
   - Cache `.zip` Zenodo **1 kali saja** di Google Drive, diekstrak cepat ke SSD lokal `/content/Landslide4Sense/`.
4. **Evaluasi Lanjut & Post-Processing (`src/inference.py`, `src/evaluate.py`, `src/analysis.py`)**:
   - **Test-Time Augmentation (TTA)**: `d4_4x` & `d4_8x` dihedral ensemble + **Morphological Small-Noise Filter** (`remove_small_components`) untuk menyaring *isolated false-positive pixels*.
   - **Threshold Tuning** pada `ValidData` (dikunci saat menguji `TestData` 800 patch).
   - **Best-Case vs Failure-Case Analysis** otomatis (**TP = Hijau, FP = Merah, FN = Kuning**), **Multi-Model Qualitative Hero Figure** (`hero_4model_comparison.png`), **Probability Heatmap**, **Diagnostik Multi-Band 6-Panel**, dan **Kurva Sensitivitas Threshold**.
5. **Aplikasi Web Streamlit (`app/streamlit_app.py`)**:
   - UI observasi bumi bebas AI-slop dengan proteksi memori (`@st.cache_resource(max_entries=2)` + `gc.collect()`), banner peringatan mode demo saat bobot belum dimuat, slider filter noise morfologis, 3 patch **asli Landslide4Sense** bawaan (`samples/`), inferensi multi-model, toggle TTA, estimasi luas longsor otomatis ($\text{m}^2$ & Hektare), mode perbandingan 2 model berdampingan, dan galeri benchmark.

---

## 📂 Struktur Proyek

```text
Landslide4u/
├── .streamlit/
│   └── config.toml                         # Tema UI Streamlit
├── app/
│   └── streamlit_app.py                    # Web App interaktif (siap Streamlit Cloud)
├── configs/
│   ├── e1_unet.yaml                        # U-Net (14 ch, 80 epochs)
│   ├── e2_resunet.yaml                     # ResU-Net (14 ch, 80 epochs)
│   ├── e3_smp_segformer_mitb2.yaml         # SMP Transfer Learning SegFormer MiT-B2 (14 ch, 60 epochs)
│   ├── e4_torchgeo_ssl4eo_unet.yaml        # TorchGeo SSL4EO-S12 ResNet50-UNet (14 ch, 60 epochs)
│   ├── e5_resunet_spectral17.yaml          # ResU-Net + NDVI/NDWI/BSI (17 ch, 80 epochs)
│   ├── e6_smp_segformer_mitb2_spectral17.yaml # SMP Transfer Learning + 17 ch (60 epochs)
│   ├── e7_torchgeo_ssl4eo_spectral17.yaml  # TorchGeo SSL4EO + 17 ch (60 epochs)
│   ├── a1_resunet_12ch.yaml                # Ablasi: 12 kanal optik tanpa DEM & Slope
│   └── a2_resunet_bce.yaml                 # Ablasi: 14 kanal BCE-only tanpa Dice Loss
├── notebooks/
│   └── Train_Colab.ipynb                   # Notebook Colab (auto-clone GitHub + Drive cache & auto-resume)
├── samples/                                # 3 patch asli Landslide4Sense (.h5) bawaan untuk Streamlit Cloud
├── src/
│   ├── models/
│   │   ├── __init__.py                     # Factory 4 keluarga model
│   │   ├── unet.py                         # U-Net 4-level
│   │   ├── resunet.py                      # ResU-Net 4-level
│   │   └── transfer.py                     # SMP & TorchGeo SSL4EO-S12 ResNet50-UNet
│   ├── dataset.py                          # Loader .h5, spectral17, cleaning, cloud audit
│   ├── losses.py                           # BCE+BatchDice & Focal+BatchDice
│   ├── metrics.py                          # Global TP/FP/FN, area calculator, threshold tuning
│   ├── inference.py                        # TTA (4x/8x) & checkpoint loader
│   ├── analysis.py                         # Spatial Error Map (TP/FP/FN), Heatmaps, Charts
│   ├── train.py                            # Trainer (AMP, Auto-Resume, Differential LR)
│   ├── evaluate.py                         # Evaluator (TTA, Threshold Tuning, Visual Export)
│   └── run_experiments.py                  # Multi-model & multi-seed benchmark runner
├── tests/
│   └── sanity_check.py                     # 7 rangkaian uji verifikasi lengkap
├── requirements.txt                        # Dependensi ringan CPU untuk Streamlit Community Cloud
├── requirements-train.txt                  # Dependensi lengkap untuk training (termasuk TorchGeo)
└── README.md
```

---

## 🚀 Cara Menjalankan

### 1. Verifikasi Teknis Lokal
```bash
py -3.10 tests/sanity_check.py
```

### 2. Training Penuh di Google Colab (GPU T4 + Google Drive Permanen)
1. Buka **[colab.research.google.com](https://colab.research.google.com)** → tab **GitHub** → masukkan **`ahmaddidan/Landslide4u`** → buka `notebooks/Train_Colab.ipynb`.
2. Aktifkan **Runtime → Change runtime type → T4 GPU**.
3. Jalankan sel 1–8 secara berurutan. Kode otomatis ditarik dari GitHub, dataset `.zip` hanya diunduh 1 kali ke `MyDrive/Landslide4Sense_Project/zips/`, dan seluruh checkpoint (`best_model.pt`, `latest_checkpoint.pt`), `history.csv`, grafik, serta peta error tersimpan otomatis di `MyDrive/Landslide4Sense_Project/outputs/`.

### 3. Menjalankan Web App Streamlit Lokal
```bash
py -3.10 -m streamlit run app/streamlit_app.py
```

### 4. Deploy Gratis ke Streamlit Community Cloud
1. Buka **[share.streamlit.io](https://share.streamlit.io)** dan login dengan akun GitHub Anda.
2. Klik **Create app**, pilih Repository **`ahmaddidan/Landslide4u`**, Branch **`main`**, Main file path **`app/streamlit_app.py`**.
3. *(Opsional)* Untuk memuat bobot `.pt` otomatis dari Hugging Face Model Hub, tambahkan `HF_MODEL_REPO = "username/repo-model"` pada menu **Advanced settings → Secrets**.
4. Klik **Deploy**.
