# Landsense4u Technical Guidebook (v3.1)

> Panduan operasional, teknis, dan pengembangan lengkap untuk **Landsense4u** (Multi-Spectral Landslide Semantic Segmentation berbasis Sentinel-2 & ALOS PALSAR, 9 konfigurasi x 3 seed = 27 verified runs, 100% bebas sidebar, Dual-Theme *Obsidian Geo-AI Dark* & *Scientific Paper Light*).
>
> Versi PDF siap cetak juga tersedia di [`docs/Landslide4Sense_Technical_Guidebook.pdf`](Landslide4Sense_Technical_Guidebook.pdf).

| Ringkasan Proyek | Nilai Terverifikasi |
|---|---|
| **Live Web App** | [landslide4u.streamlit.app](https://landslide4u.streamlit.app) |
| **Model Hub (Weights)** | [huggingface.co/ahmaddidan/landslide4u-models](https://huggingface.co/ahmaddidan/landslide4u-models) |
| **Cakupan Eksperimen** | 4 Keluarga Arsitektur · 9 Konfigurasi YAML (`E1`–`E7`, `A1`, `A2`) x 3 Seed (`42, 123, 2024`) = **27 Run** |
| **Model Tunggal Terbaik** | `E3` SMP SegFormer MiT-B2 (14ch) · Mean Test F1 **`0.6637 ± 0.0208`** (Peak `s42`: `0.6877`) |
| **Soft-Voting Ensemble Top-3** | `0.45 E3 + 0.30 E6 + 0.25 E5` (`t* = 0.40`, Morph `>=4 px`) · Test F1 **`0.6896`** · IoU **`0.5263`** |
| **Runtime & Stack** | Python `3.10+` · PyTorch `2.2+` · Streamlit `>=1.57.0,<1.62.0` · Plotly · `h5py` · `segmentation-models-pytorch` |

---

## Daftar Isi

1. [Arsitektur Sistem & Peta Modul](#1-arsitektur-sistem--peta-modul)
2. [Akses Cepat, Instalasi & Konfigurasi Hugging Face](#2-akses-cepat-instalasi--konfigurasi-hugging-face)
3. [Skema Data HDF5 (`.h5`), Band Sentinel-2 & Indeks Spektral](#3-skema-data-hdf5-h5-band-sentinel-2--indeks-spektral)
4. [Panduan 5 Halaman Aplikasi Web (100% Sidebar-Free)](#4-panduan-5-halaman-aplikasi-web-100-sidebar-free)
5. [Referensi 4 Keluarga Arsitektur & 9 Konfigurasi YAML](#5-referensi-4-keluarga-arsitektur--9-konfigurasi-yaml)
6. [Skema Checkpoint `.pt`, Resep CLI & Google Colab](#6-skema-checkpoint-pt-resep-cli--google-colab)
7. [Pengujian Otomatis, CI & Runbook Demo 3 Menit](#7-pengujian-otomatis-ci--runbook-demo-3-menit)
8. [Matriks 12 Troubleshooting Teknis](#8-matriks-12-troubleshooting-teknis)

---

## 1. Arsitektur Sistem & Peta Modul

Landsense4u memisahkan **core ML pipeline** ([`src/`](../src)) dari **antarmuka web** ([`app/`](../app)) secara tegas (*Separation of Concerns*), sehingga fungsi preprocessing, normalisasi, arsitektur PyTorch, D4 TTA, filter morfologi, dan evaluasi metrik yang berjalan saat training di Google Colab identik 100% dengan inferensi di Streamlit Cloud (nol *training-serving skew*).

Di sisi UI, graf dependensi dirancang **asiklik (zero circular imports)** dengan [`app/ui/registry.py`](../app/ui/registry.py) sebagai katalog data murni tanpa dependensi PyTorch.

```mermaid
flowchart LR
    subgraph CORE["src/ (Core ML Pipeline)"]
        DS["dataset.py\nHDF5 + NDVI/NDWI/BSI + Clip"]
        MD["models/\nunet · resunet · transfer"]
        TR["train.py · losses.py\nAMP fp16 + Diff LR"]
        INF["inference.py · metrics.py\nD4 TTA + Morph + t*"]
        EV["evaluate.py · ensemble.py\nanalysis.py"]
        DS --> MD --> TR --> INF --> EV
    end

    subgraph APP["app/ (Streamlit Web App - Sidebar-Free)"]
        REG["ui/registry.py\n27-Run Catalog + Arch Specs"]
        CH["ui/charts.py\nDual-Theme Plotly + 4-Family"]
        RIO["ui/runtime_io.py\nHF Sync + prob_map Cache"]
        ENTRY["streamlit_app.py\n5-Page Router + Dual-Theme CSS"]
        P1["landing_page.py\nHome (16s Seamless Video)"]
        P2["benchmark_view.py\nBenchmark + Wilcoxon"]
        P3["model_explorer.py\nModels + 3-Seed Audit"]
        P4["architecture_tree.py\nForward Flow SVG+JS"]
        P5["live_lab.py\nHero + Single + H2H + ENS"]

        REG --> RIO
        INF --> RIO
        EV --> RIO
        ENTRY --> P1 & P2 & P3 & P4 & P5
        REG --> P1 & P2 & P3 & P4 & P5
        CH --> P2 & P3 & P4 & P5
        RIO --> P2 & P3 & P5
    end
```

### Inventaris Modul Kode Sumber (Pasca-Pembersihan v3.1)

| Layer | Berkas | Baris | Tanggung Jawab Utama |
|---|---:|---:|---|
| **Web Entry** | [`app/streamlit_app.py`](../app/streamlit_app.py) | 89 | Inisialisasi state kanonik, injeksi Dual-Theme CSS, splash 1x/sesi, navbar, router 5 halaman, & footer. |
| **Data Catalog** | [`app/ui/registry.py`](../app/ui/registry.py) | 983 | Single source of truth 27 run, Ensemble, Wilcoxon (`N=536`), & spesifikasi layer/tensor 9 arsitektur (0 MB RAM PyTorch). |
| **Runtime I/O** | [`app/ui/runtime_io.py`](../app/ui/runtime_io.py) | 455 | Unduh checkpoint HF on-demand, validasi HDF5 (`CHW->HWC`), cache `prob_map` (`<50 ms`), & pengaman RAM CPU Cloud. |
| **Charts** | [`app/ui/charts.py`](../app/ui/charts.py) | 232 | Palet kategorikal 4 famili model, layout Plotly Obsidian/Paper, Confusion Matrix terpadu, & Pixel Agreement Map. |
| **UI Pages** | [`app/ui/landing_page.py`](../app/ui/landing_page.py) | 506 | Portal `Home` dengan video topografi 3D looping 16s seamless *C-infinity* berbasis Blob URL + fallback poster. |
| | [`app/ui/benchmark_view.py`](../app/ui/benchmark_view.py) | 488 | Podium Top-3, 4 Category Champions, 4 mode tabel audit, grafik 4-Family & Pareto, Ensemble, & Wilcoxon. |
| | [`app/ui/model_explorer.py`](../app/ui/model_explorer.py) | 455 | Quick switcher 9 model, blueprint arsitektur & protokol training, audit 3 seed, & galeri 6 tingkat kesulitan medan. |
| | [`app/ui/architecture_tree.py`](../app/ui/architecture_tree.py) | 1,136 | Komponen native CCv2 SVG+JS: grafik `Forward Flow` kiri-ke-kanan + Skip Connections + Inspector klik + mode `Stage Tree`. |
| | [`app/ui/live_lab.py`](../app/ui/live_lab.py) | 1,186 | 4 mode lab (`All-9 Hero`, `Multi-Patch Gallery`, `Single-Model Live`, `Head-to-Head`), Inline Control Bar, Upload `.h5`, `Bands`, & 4 Presets. |
| | [`app/ui/navbar.py`](../app/ui/navbar.py) · [`loading_screen.py`](../app/ui/loading_screen.py) · [`footer.py`](../app/ui/footer.py) | 211 | Floating Pill Navbar + Dual-Theme switch, splash/transition veil non-blocking, & kartu kredit akademik. |
| **Theme CSS** | [`app/assets/styles.css`](../app/assets/styles.css) · [`light_overrides.css`](../app/assets/light_overrides.css) | 1,969 | Dual-Theme WCAG 2.1 AA (*Obsidian Geo-AI Dark* & *Scientific Paper Light*), 100% kelas aktif (0 dead CSS). |
| **ML Core** | [`src/dataset.py`](../src/dataset.py) · [`losses.py`](../src/losses.py) · [`metrics.py`](../src/metrics.py) | 879 | Loader HDF5, `NDVI/NDWI/BSI`, clip `[0.5, 99.5]`, `BatchDiceLoss`+`BCE`, Micro/Macro F1, IoU, Patch Det F1, & tuning `t*`. |
| | [`src/models/`](../src/models) (`unet`, `resunet`, `transfer`, `__init__`) | 483 | 4 keluarga model (From Scratch & Transfer Learning), adaptasi 13->14/17ch Sentinel-2 skip `B8A`, & factory `get_model()`. |
| | [`src/train.py`](../src/train.py) · [`evaluate.py`](../src/evaluate.py) · [`run_experiments.py`](../src/run_experiments.py) | 1,524 | Training AMP fp16, Differential LR, Warmup->Cosine, auto-resume atomik, blind TestData eval, & orkestrasi multi-seed. |
| | [`src/inference.py`](../src/inference.py) · [`ensemble.py`](../src/ensemble.py) · [`analysis.py`](../src/analysis.py) · [`generate_hero_comparisons.py`](../src/generate_hero_comparisons.py) | 1,466 | D4 TTA (`none/4x/8x`), flood-fill morfologi 8-connected, Soft-Voting Ensemble, peta Cyan/Amber/Magenta, & generator Hero PNG. |
| **Tests & CI** | [`tests/sanity_check.py`](../tests/sanity_check.py) · [`tests/test_core.py`](../tests/test_core.py) · [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | 511 | 7 suite verifikasi end-to-end (termasuk overfit 1-batch) + 6 pytest unit & Dual-Theme Streamlit AppTest di CI. |

---

## 2. Akses Cepat, Instalasi & Konfigurasi Hugging Face

### A. Akses Live Cloud (Tanpa Instalasi)
Buka langsung **[landslide4u.streamlit.app](https://landslide4u.streamlit.app)** melalui browser desktop atau tablet. Halaman `Home`, `Benchmark`, `Models`, `Architecture`, serta tab `All-9 Hero & Charts` dan `Multi-Patch Gallery` terbuka **instan (<50 ms, 0 MB RAM PyTorch)** karena seluruh metrik 27 run dan 16 figur Hero sudah terpaket secara lokal di repositori.

### B. Instalasi & Menjalankan Secara Lokal

```bash
git clone https://github.com/ahmaddidan/Landslide4u.git
cd Landslide4u

# 1. Buat virtual environment (disarankan Python 3.10+)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 2. Instal dependensi Web App (CPU)
pip install -r requirements.txt

# (Opsional) Jika ingin training penuh di GPU / TorchGeo SSL4EO-S12:
# pip install -r requirements-train.txt

# 3. Jalankan aplikasi web Landsense4u
streamlit run app/streamlit_app.py
```

Aplikasi berjalan di `http://localhost:8501`.

### C. Integrasi Checkpoint On-Demand & Token Hugging Face (`HF_TOKEN`)

Folder `weights/` tidak di-commit ke GitHub (menjaga ukuran repo di bawah batas 100 MB). Saat pengguna menjalankan inferensi live di `Live Lab` (`Single-Model Live` atau `Head-to-Head`), `ensure_model_checkpoint()` di [`app/ui/runtime_io.py`](../app/ui/runtime_io.py) mengecek `weights/<exp>_s<seed>_best.pt`; jika belum ada, bobot diunduh satu kali otomatis dari `ahmaddidan/landslide4u-models`.

> [!IMPORTANT]
> Jika repositori model Hugging Face mengaktifkan **Gated access** atau berstatus private, tambahkan token **Read-only** (`hf_...`) tanpa menyimpannya ke Git:
> - **Lokal:** buat file `.streamlit/secrets.toml` (sudah diabaikan oleh `.gitignore`):
>   ```toml
>   HF_MODEL_REPO = "ahmaddidan/landslide4u-models"
>   HF_TOKEN = "hf_TOKEN_READ_ONLY_ANDA"
>   ```
> - **Streamlit Community Cloud:** buka *Manage app -> Settings -> Secrets*, tempel konfigurasi di atas, lalu klik **Save** dan **Reboot app**.
> - **Alternatif Environment Variable (PowerShell):** `$env:HF_TOKEN = "hf_TOKEN_READ_ONLY_ANDA"`

---

## 3. Skema Data HDF5 (`.h5`), Band Sentinel-2 & Indeks Spektral

Dataset **Landslide4Sense** (Ghorbanzadeh et al., IEEE TGRS 2022) menggunakan resolusi spasial **10 m/piksel** dengan ukuran patch **`128 x 128` piksel** (`1,28 km x 1,28 km`, luas total `163,84 Ha` per patch; 1 piksel = `100 m²` = `0,01 Ha`). Distribusi kelas sangat timpang (**52:1**, hanya `1,89%` piksel longsor pada 800 patch TestData).

### Susunan 14 Band Asli + 3 Indeks Spektral (`spectral17`)

| Indeks | Kanal / Fitur | Sumber Sensor | Fungsi Fisik dalam Deteksi Longsor |
|---:|---|---|---|
| `0` | `B1` (Coastal Aerosol, 443 nm) | Sentinel-2 | Koreksi hamburan atmosfer & kabut tipis |
| `1` | `B2` (Blue, 490 nm) | Sentinel-2 | Komposit True-Color RGB; membedakan bayangan lereng & awan |
| `2` | `B3` (Green, 560 nm) | Sentinel-2 | Komposit RGB & pembilang **NDWI** |
| `3` | `B4` (Red, 665 nm) | Sentinel-2 | Diserap klorofil; tanah longsor terbuka memantulkan Red tinggi |
| `4–6` | `B5, B6, B7` (Red Edge 1–3) | Sentinel-2 | Sensitif terhadap kesehatan vegetasi tepi bekas longsor |
| `7` | `B8` (NIR, 842 nm) | Sentinel-2 | Pantulan sangat tinggi pada hutan utuh, anjlok tajam di tubuh longsor |
| `8` | `B9` (Water Vapor, 945 nm) | Sentinel-2 | Indikator uap air atmosfer *(catatan: band `B8A` tidak ada di Landslide4Sense)* |
| `9` | `B10` (SWIR Cirrus, 1375 nm) | Sentinel-2 | Deteksi awan cirrus tipis dataran tinggi |
| `10` | `B11` (SWIR 1, 1610 nm) | Sentinel-2 | Sangat peka terhadap kelembapan tanah & mineral batuan tersingkap |
| `11` | `B12` (SWIR 2, 2190 nm) | Sentinel-2 | Diskriminasi tanah gundul, batuan lapuk, & material debris |
| `12` | **`Slope`** (Kemiringan Lereng) | ALOS PALSAR | Kritis secara geofisika: membedakan tanah gundul di lereng curam vs lembah datar |
| `13` | **`DEM`** (Elevasi Digital) | ALOS PALSAR | Konteks geomorfologi punggungan, lembah, dan elevasi lereng |
| `14` | **`NDVI`** `= (B8 - B4) / (B8 + B4 + 1e-6)` | *Derived (17ch)* | Indeks vegetasi: nilai turun drastis saat tutupan hutan terkelupas longsor |
| `15` | **`NDWI`** `= (B3 - B8) / (B3 + B8 + 1e-6)` | *Derived (17ch)* | Indeks air: memisahkan tubuh sungai/danau dari bekas longsor memanjang |
| `16` | **`BSI`** `= ((B11+B4)-(B8+B2))/((B11+B4)+(B8+B2)+1e-6)` | *Derived (17ch)* | *Bare Soil Index*: menyorot tanah dan batuan gundul secara langsung |

### Kontrak File Unggahan `.h5` di `Live Lab`
Fungsi `read_h5_image_and_mask()` di [`app/ui/runtime_io.py`](../app/ui/runtime_io.py) memvalidasi setiap file unggahan:
- **Dataset key:** membaca kunci `"img"` (atau kunci pertama yang tersedia) untuk citra, dan opsional `"mask"` untuk Ground Truth biner `{0, 1}`.
- **Dimensi & Layout:** harus 3D `(H, W, C)` dengan `H, W >= 32` (standar `128x128`) dan minimal `C >= 12` kanal. Jika file berbentuk `CHW` `(14, 128, 128)`, transposisi ke `HWC` dilakukan otomatis.
- **6 Sampel Asli Terbawa di `samples/`:** 3 ValidData (`image_3.h5`, `image_4.h5`, `image_6.h5`) dan 3 TestData (`image_test_165.h5`, `image_test_636.h5`, `image_test_788.h5`) beserta pasangan mask di `samples/mask/`.

---

## 4. Panduan 5 Halaman Aplikasi Web (100% Sidebar-Free)

Seluruh kontrol diletakkan langsung pada kanvas utama (**0 `st.sidebar`**) dengan bilah navigasi **Top Floating Pill Navbar** yang konsisten di setiap halaman:
- **Kiri:** Logo 3D **Landsense4u** + status cache lokal (`9/9 Cached`).
- **Tengah:** 5 tombol halaman (`Home | Benchmark | Models | Architecture | Live Lab`).
- **Kanan-Tengah:** Toggle taktil **Obsidian Geo-AI Dark** (`#0B0F17`) <-> **Scientific Paper Light** (`#F8FAFC`), keduanya terverifikasi kontras **WCAG 2.1 AA** (`>= 5.18:1` hingga `15.8:1`).
- **Kanan:** Tombol CTA kontekstual (`Open Live Lab`, berubah menjadi `View Benchmark` saat di Live Lab).

### 4.1 Halaman `Home` (Standalone Portal)
Menampilkan headline dual-tone *Landsense4u: Segmentasi Longsor Multi-Spektral Citra Satelit*, video latar topografi 3D **16 detik seamless *C-infinity* loop** (`app/static/landing_hero_loop.mp4`, selisih seam `MAD = 1.55`, diputar via *in-memory Blob URL* agar pengulangan `16s -> 0s` bebas kedipan, lengkap dengan tombol `Pause Loop / Play Loop`), pita ringkasan 27 run, dan 4 kartu pintasan keluarga arsitektur.

### 4.2 Halaman `Benchmark` (27-Run Audit, Pareto, Ensemble & Wilcoxon)
Menyajikan evaluasi blind **800 patch TestData (`13.107.200` piksel, `TTA = d4_8x`, threshold terkunci dari ValidData)**:
- **Best Models Ranking Podium:** Top-3 keseluruhan (`#1 E3 0.6637`, `#2 E6 0.6554`, `#3 E2 0.6522`) + 4 Category Champions (`Best Overall Ensemble 0.6896`, `Best Patch Det & Stability E4`, `Best Precision E5`, `Fastest Baseline E1`).
- **4 Mode Tabel Interaktif:** `Top 9 Configs (3-Seed Mean)`, `Best Seed per Config`, `Top 9 Individual Runs`, dan `All 27 Individual Runs`.
- **Grafik Plotly 4-Family & Diagnostik:** `3-Seed Ranking` (warna kategorikal 4 famili), `Speed vs F1 Pareto`, `Ablation & 17ch Deltas`, berdampingan dengan pemilih `Confusion Matrix (Pixel 13.1M / Patch 800p)` dan `27-Run Seed Heatmap`.
- **Soft-Voting Ensemble & Uji Wilcoxon:** Ringkasan 5 KPI Ensemble (`F1 0.6896`, `IoU 0.5263`, `Macro F1 0.8413`, `Recall 0.7769`, `Patch Det 0.8819`) serta tabel & plot **Paired Wilcoxon Signed-Rank Test (`N = 536` patch positif, semua `p < 0.001`)**.

### 4.3 Halaman `Models` (Model Explorer)
Dilengkapi switcher cepat 9 model (`E3` sampai `A1`) dan tombol pintas `Test E* in Live Lab`:
- 4 kartu KPI (`3-Seed Mean Test F1`, `Mean IoU / Macro F1`, `Parameters & Weight Size`, `GPU Latency / Patch Det F1`).
- 4 sub-tab: `Overview & Hyperparameters` (Architecture Blueprint, Training Protocol, & tabel 3-seed individual), `Architecture Tree`, `Charts & Evaluation` (grouped bar 3-seed, profil 6 patch, & kurva belajar 27 run), dan `Visual Results Gallery`.

![Kurva Pembelajaran 27 Run](../assets/comparisons/all_models_learning_curves.png)

### 4.4 Halaman `Architecture` (Neural Architecture Lab)
Menyediakan grafik interaktif **Forward Flow** kiri-ke-kanan berbasis piramida resolusi (komponen Streamlit v2 SVG+JS) dengan:
- Panah **Skip Connections horizontal** (untuk U-Net / ResU-Net / SSL4EO-S12) atau **All-MLP Multi-Scale Fusion** (untuk SegFormer MiT-B2).
- **Interactive Inspector:** klik blok mana saja untuk melihat dimensi tensor `(B, C, H, W)`, persentase parameter, normalisasi/aktivasi, dan analisis desain; tombol zoom `+ / 100% / -`, toggle `Stage Tree`, serta tabel **`Side-by-Side Architecture Diff`**.

### 4.5 Halaman `Live Lab` (Live Segmentation & Multi-Model Comparison)
Memiliki 4 mode yang memakai palet **Colorblind-Safe** (*Crameri et al., Nature Communications 2020* & *Okabe-Ito*):
- **Electric Cyan (`#00E5FF`) = True Positive (TP)** · **Vivid Amber (`#FFB703`) = False Positive (FP)** · **Hot Magenta (`#FF2A6D`) = False Negative (FN)**.
- **Terrain Colormaps:** `Inferno` (Probability Heatmap), `Magma` (ALOS Slope), `Cividis` (ALOS DEM), `RdYlGn` (NDVI), `BrBG_r` (BSI).

![Perbandingan 12 Panel Hero TestData #636](../assets/comparisons/hero_all9_test_636_best.png)

1. **`All-9 Hero & Charts`:** 16 figur Hero pra-render instan (0 MB RAM ekstra), 3 grafik Plotly per patch, Research Groups lintas 3 medan (`Architecture 14ch`, `Spectral17`, `Ablation`), dan generator Hero live.
2. **`Multi-Patch Gallery`:** Heatmap konsistensi lintas 6 medan (`10 model x 6 patch`), rata-rata F1 & Area MAE, serta galeri visual 2-kolom penuh.
3. **`Single-Model Live`:**
   - **Inline Demo Control Bar** tepat di atas citra: dropdown seluruh 9 model + **`ENS: Soft-Voting Top-3`**, dropdown 6 sampel bawaan + **`Upload Custom Patch (.h5)...`** (membuka uploader lebar penuh), popover **`Settings`** (TTA `none / d4_4x / d4_8x`, Noise Filter `0-25 px`, & spesifikasi model), serta slider **`Confidence Threshold`** + tombol **`Reset t*`**.
   - **Instant `<50 ms` `prob_map` Cache:** mengubah threshold atau berpindah 7 tab tampilan (`4-Panel | Error Map | Overlay | Heatmap | Bands | Matrix | Threshold Curve`) tidak menjalankan ulang PyTorch forward pass.
   - Ekspor 1-klik **PNG 5-Panel** (RGB, GT, Probabilitas, Error Map, & Masker).
4. **`Head-to-Head (2 Models)`:**
   - **4 tombol `1-Click Demo Presets`:** `Juara vs Baseline (E3 vs E1)`, `Bukti DEM+Slope (E2 vs A1)`, `Efek Spectral17 (E7 vs E4)`, dan `Single vs Ensemble (E3 vs ENS)`.
   - Menampilkan duel metrik (F1, IoU, FP, FN), **Pixel Agreement Map (`Overlap IoU`)**, dan grafik perbandingan Plotly.

![Studi Ablasi E2 vs A1 vs A2 pada TestData #636](../assets/comparisons/hero_group_ablation_test636.png)

---

## 5. Referensi 4 Keluarga Arsitektur & 9 Konfigurasi YAML

### A. Ringkasan 4 Keluarga Arsitektur

| Keluarga | File Sumber | Paradigma | Encoder -> Bottleneck -> Decoder | Adaptasi Multi-Kanal |
|---|---|---|---|---|
| **Baseline U-Net** | [`src/models/unet.py`](../src/models/unet.py) | From Scratch | `[32,64,128,256]` (`DoubleConv`) -> `512 (8x8)` -> `[256,128,64,32]` (`ConvT2d + Skip`) | Native `in_channels` |
| **ResU-Net** | [`src/models/resunet.py`](../src/models/resunet.py) | From Scratch | `[32,64,128,256]` (`ResBlock 3x3+1x1`) -> `512 (8x8)` -> `[256,128,64,32]` (`ConvT2d + Skip`) | Native `in_channels` |
| **SMP SegFormer MiT-B2** | [`src/models/transfer.py`](../src/models/transfer.py) | Transfer Learning (`ImageNet-1K`) | ViT `[64,128,320,512]` depths `[3,4,6,3]` -> `512 (4x4)` -> All-MLP Fuse `256` -> `Up4x` | Replikasi siklis SMP `3 -> 14/17ch` |
| **TorchGeo SSL4EO-S12** | [`src/models/transfer.py`](../src/models/transfer.py) | Transfer Learning (`Sentinel-2 MoCo v2`) | ResNet-50 `[64,256,512,1024,2048]` -> `2048 (4x4)` -> 5-Stage U-Net `[256..32]` | Wavelength-aligned `[0..7, 9..12]` (skip `B8A`) + scale `13/C` |

### B. Matriks 9 Konfigurasi YAML + Ensemble (TestData 800 Patch, `TTA = d4_8x`)

| Rank | Kode & Config YAML | Band Mode | Params (M) | Epochs / LR (Enc Mult) | Loss | Test F1 (Mean ± Std) | Peak (Seed / `t*`) | IoU (Mean) | Patch Det F1 | GPU ms/p |
|---:|---|---|---:|---|---|---:|---|---:|---:|---:|
| **ENS** | **Soft-Voting Top-3** (`0.45 E3 + 0.30 E6 + 0.25 E5`) | Mixed `14+17ch` | 3 Models | Inference-only | Blend Sigmoid | **`0.6896`** *(Morph >=4px)* | `t* = 0.40` | **`0.5263`** | `0.8819` | ~65.0 |
| **1** | [`e3_smp_segformer_mitb2.yaml`](../configs/e3_smp_segformer_mitb2.yaml) | `all14` (14ch) | 24.76 | 60 ep · `4e-4` (`0.25x`) | BCE+BatchDice | **`0.6637 ± 0.0208`** | `0.6877` (`s42` / `0.70`) | **`0.4970`** | `0.8714` | 28.03 |
| **2** | [`e6_smp_segformer_mitb2_spectral17.yaml`](../configs/e6_smp_segformer_mitb2_spectral17.yaml) | `spectral17` (17ch) | 24.77 | 60 ep · `4e-4` (`0.25x`) | BCE+BatchDice | `0.6554 ± 0.0155` | `0.6682` (`s42` / `0.65`) | `0.4876` | `0.8807` | 30.90 |
| **3** | [`e2_resunet.yaml`](../configs/e2_resunet.yaml) | `all14` (14ch) | 8.12 | 80 ep · `5e-4` (`1.00x`) | BCE+BatchDice | `0.6522 ± 0.0160` | `0.6672` (`s2024` / `0.85`) | `0.4841` | `0.8837` | 6.92 |
| **4** | [`a2_resunet_bce.yaml`](../configs/a2_resunet_bce.yaml) | `all14` (14ch) | 8.12 | 80 ep · `5e-4` (`1.00x`) | BCE-only (`dice=0`) | `0.6508 ± 0.0053` | `0.6567` (`s2024` / `0.55`) | `0.4823` | `0.8856` | 7.22 |
| **5** | [`e7_torchgeo_ssl4eo_spectral17.yaml`](../configs/e7_torchgeo_ssl4eo_spectral17.yaml) | `spectral17` (17ch) | 32.58 | 60 ep · `4e-4` (`0.20x`) | BCE+BatchDice | `0.6484 ± 0.0100` | `0.6598` (`s42` / `0.50`) | `0.4797` | `0.8916` | 13.68 |
| **6** | [`e5_resunet_spectral17.yaml`](../configs/e5_resunet_spectral17.yaml) | `spectral17` (17ch) | 8.12 | 80 ep · `5e-4` (`1.00x`) | BCE+BatchDice | `0.6427 ± 0.0247` | `0.6611` (`s123` / `0.70`) | `0.4738` | `0.8918` | 6.00 |
| **7** | [`e4_torchgeo_ssl4eo_unet.yaml`](../configs/e4_torchgeo_ssl4eo_unet.yaml) | `all14` (14ch) | 32.57 | 60 ep · `4e-4` (`0.20x`) | BCE+BatchDice | `0.6336 ± 0.0044` | `0.6385` (`s2024` / `0.45`) | `0.4637` | **`0.8948`** | 14.32 |
| **8** | [`e1_unet.yaml`](../configs/e1_unet.yaml) | `all14` (14ch) | 7.77 | 80 ep · `5e-4` (`1.00x`) | BCE+BatchDice | `0.6233 ± 0.0056` | `0.6288` (`s123` / `0.85`) | `0.4527` | `0.8866` | **4.24** |
| **9** | [`a1_resunet_12ch.yaml`](../configs/a1_resunet_12ch.yaml) | `optical12` (12ch) | 8.12 | 80 ep · `5e-4` (`1.00x`) | BCE+BatchDice | `0.6121 ± 0.0310` | `0.6391` (`s123` / `0.25`) | `0.4415` | `0.8214` | 6.85 |

---

## 6. Skema Checkpoint `.pt`, Resep CLI & Google Colab

### Skema Checkpoint Mandiri (`.pt`)
Setiap berkas `best_model.pt` disimpan secara atomik (`_atomic_torch_save`) dengan 9 kunci sehingga dapat langsung dipakai inferensi tanpa perlu file YAML terpisah:

```python
{
    "epoch": int,                     # Epoch penyimpanan bobot terbaik
    "best_epoch": int,                # Epoch puncak Val F1
    "model_state_dict": OrderedDict,  # Bobot PyTorch model terlatih
    "best_f1": float,                 # Skor Val F1 terbaik saat training
    "metrics": dict,                  # Snapshot metrik validasi (loss, f1, iou, precision, recall, macro_f1, accuracy)
    "config": dict,                   # Salinan penuh konfigurasi YAML (model, dataset, training, paths)
    "channel_stats": dict,            # mean, std, clip_low, clip_high eksklusif dari TrainData
    "seed": int,                      # Random seed training (42 | 123 | 2024)
    "optimal_threshold": float,       # Threshold t* terkunci dari ValidData (anti-leakage)
}
```

### Resep CLI Lengkap

```bash
# 1. Training satu konfigurasi dengan satu seed
python src/train.py --config configs/e3_smp_segformer_mitb2.yaml --data-dir data --output-dir outputs --seed 42

# 2. Benchmark penuh 9 konfigurasi x 3 seed (27 run) + Wilcoxon + Hero Comparison
python src/run_experiments.py --data-dir data --output-dir outputs --seeds 42 123 2024 --tta d4_8x

# 3. Evaluasi blind TestData dari 1 checkpoint (ValidData lock t* -> TestData)
python src/evaluate.py --checkpoint weights/e3_smp_segformer_mitb2_s42_best.pt --data-dir data --tta d4_8x

# 4. Evaluasi Soft-Voting Ensemble Top-3 (tanpa training ulang)
python src/ensemble.py \
  --checkpoints weights/e3_smp_segformer_mitb2_s42_best.pt \
                weights/e6_smp_segformer_mitb2_spectral17_s42_best.pt \
                weights/e5_resunet_spectral17_s123_best.pt \
  --weights 0.45 0.30 0.25 --data-dir data --tta d4_8x

# 5. Regenerasi seluruh 15 figur Hero Comparison & hero_metrics_summary.json
python src/generate_hero_comparisons.py --weights-dir weights --output-dir assets/comparisons --tta d4_8x
```

> [!TIP]
> Untuk eksekusi berbasis GPU cloud gratis, buka [`notebooks/Train_Colab.ipynb`](../notebooks/Train_Colab.ipynb) di Google Colab (runtime **T4 GPU**). Skrip mendukung **auto-resume** otomatis jika sesi Colab terputus.

---

## 7. Pengujian Otomatis, CI & Runbook Demo 3 Menit

### Verifikasi Lokal & GitHub Actions CI
Setiap push ke branch `main` memicu workflow [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) yang menjalankan pemeriksaan sintaks & keamanan, lalu mengeksekusi suite uji:

```bash
# 7 Suite Pipeline Verification (4 famili model, 6 patch asli, TorchGeo 13->14/17ch,
# D4 TTA + morfologi, Warmup/Loss/t*, Wilcoxon/Ensemble, & Overfit 1-Batch F1 >= 0.90)
python tests/sanity_check.py

# 6 Pytest Unit + Dual-Theme 5-Page Streamlit AppTest (sidebar-free & Live Lab)
pytest -v tests/test_core.py
```

### Runbook Demo Cepat 3 Menit
1. **0:00–0:40 (`Home` & `Benchmark`):** Tampilkan video 3D looping seamless di `Home`, pindah ke `Benchmark` untuk menunjukkan Podium Top-3 (`E3 0.6637`, `E6 0.6554`, `E2 0.6522`), Soft-Voting Ensemble (`0.6896`), grafik 4-Family, & uji Wilcoxon (`p < 0.001`).
2. **0:40–1:20 (`Architecture`):** Tampilkan `E2 ResU-Net` (piramida-U + 4 Skip Connections horizontal) lalu `E3 SegFormer` (All-MLP Multi-Scale Fusion); klik blok `Bottleneck` untuk memperlihatkan tensor & porsi parameter di Inspector.
3. **1:20–2:15 (`Live Lab -> Single-Model Live`):** Buka Patch `#636`, geser slider `Confidence Threshold` (terbukti instan `<50 ms`), tekan `Reset t*`, buka tab `Bands` (NDVI, Magma Slope, Cividis DEM), lalu ganti model ke `ENS: Soft-Voting Top-3` (`F1 0.9437`).
4. **2:15–3:00 (`Head-to-Head` & `Light Mode`):** Klik preset 1-klik `Bukti DEM+Slope (E2 vs A1)` untuk melihat lonjakan false alarm Amber tanpa topografi, lalu klik tombol switch **Light Mode** di navbar.

---

## 8. Matriks 12 Troubleshooting Teknis

| # | Gejala / Pesan Error | Akar Penyebab | Solusi Terverifikasi |
|---:|---|---|---|
| 1 | `GatedRepoError` / `HTTP 401` saat memuat model | Repo HF `landslide4u-models` mengaktifkan *Gated access* dan `HF_TOKEN` belum diset | Pasang token read-only di `.streamlit/secrets.toml` atau Streamlit Cloud Secrets (`HF_TOKEN = "hf_..."`), lalu klik `Coba Unduh Ulang Checkpoint`. |
| 2 | App Cloud restart saat memilih `ENS` atau `All-9 Live` | Batas RAM ~1 GB pada Streamlit Community Cloud | Sudah ditangani otomatis di [`app/ui/runtime_io.py`](../app/ui/runtime_io.py): memanggil `load_model_cached.clear(); gc.collect()` di CPU sebelum memuat anggota ensemble secara berurutan. |
| 3 | Perubahan kode di `app/ui/*.py` belum tampil setelah edit | Python men-cache submodul di `sys.modules` pada proses server yang sedang berjalan | Restart server lokal (`Ctrl+C` lalu `streamlit run app/streamlit_app.py`) atau klik *Manage app -> Reboot app* di Streamlit Cloud. |
| 4 | `ValueError: minimal 12 band` saat unggah `.h5` | Berkas `.h5` bukan patch multispektral 12/14/17 channel (mis. RGB 3 channel) | Pastikan kunci `img` berbentuk `(128, 128, 14)` atau `(14, 128, 128)`; uji dulu memakai berkas contoh di `samples/img/`. |
| 5 | `ValueError: Dimensi Ground Truth tidak cocok` | Ukuran spasial `mask_*.h5` tidak sama dengan `image_*.h5` | Pastikan pasangan citra dan mask berasal dari patch yang sama (`128x128`). |
| 6 | Video latar di `Home` tidak berputar otomatis | Mode *Reduced Motion* aktif di OS atau `enableStaticServing` mati | Pastikan `.streamlit/config.toml` memiliki `enableStaticServing = true` dan berkas `app/static/landing_hero_loop.mp4` ada; klik `Play Loop` jika terjeda. |
| 7 | `KeyError: 'macro_f1'` di sesi Colab lama | Versi lama `src/metrics.py` masih ter-cache di runtime Colab | Jalankan `git pull origin main` lalu *Restart session* di Colab sebelum mengeksekusi evaluasi. |
| 8 | Tampilan Light Mode berubah setelah upgrade Streamlit | Selector DOM internal Streamlit berubah di rilis mayor baru | Pertahankan rentang versi terpin di `requirements.txt`: `streamlit>=1.57.0,<1.62.0`. |
| 9 | Muncul titik-titik noise 1–3 piksel pada prediksi | Filter morfologi dimatikan (`Min Pixels = 0`) atau threshold terlalu rendah | Buka popover `Settings`, atur `Noise Filter = 4` (`400 m²`), dan klik `Reset t*`. |
| 10 | `pytest` gagal pada environment tanpa folder `weights/` | Runner CI publik tidak membawa bobot `.pt` | Sudah ditangani di [`tests/test_core.py`](../tests/test_core.py): mendeteksi `resolve_project_checkpoints()` secara dinamis. |
| 11 | Perbedaan tanda delta pada Wilcoxon vs F1 global | Wilcoxon menguji rata-rata *macro per-patch* (`N=536`), sedangkan F1 utama bersifat *micro pixel-level* | Keduanya valid: `E3` unggul pada batas longsor menengah-besar (micro F1 #1), sedangkan CNN/SSL4EO kuat menangkap bekas sangat kecil. |
| 12 | File `.pptx` tidak ikut terunggah ke GitHub | Aturan `*.pptx` di `.gitignore` sengaja menahan berkas presentasi biner besar | Perilaku yang diinginkan agar repositori GitHub tetap ringan; file presentasi tetap aman di lokal. |

---

**Penulis:** Ahmad Didane Setyawan Putra (`NIM 123120094`) · Program Studi Teknik Geofisika, Institut Teknologi Sumatera (ITERA) · `ahmad.123120094@student.itera.ac.id`
