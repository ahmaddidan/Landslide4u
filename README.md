# Landsense4u: Segmentasi Longsor Multi-Spektral Citra Satelit

[![Live Demo](https://img.shields.io/badge/Streamlit-Live_App-111111?style=flat-square&logo=streamlit&logoColor=white)](https://landslide4u.streamlit.app)
[![Model Hub](https://img.shields.io/badge/Hugging_Face-27_Checkpoints-B84A27?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/ahmaddidan/landslide4u-models)
[![Dataset](https://img.shields.io/badge/Zenodo-Landslide4Sense-2563EB?style=flat-square)](https://zenodo.org/records/10463239)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)

**Landsense4u** adalah sistem segmentasi semantik tingkat piksel (*semantic segmentation*) untuk deteksi area tanah longsor pada citra satelit multispektral **Sentinel-2** dan topografi **ALOS PALSAR** menggunakan benchmark **Landslide4Sense** (*Ghorbanzadeh et al., 2022, IEEE TGRS*).

Proyek ini dikembangkan sebagai **Tugas Akhir Mata Kuliah Deep Learning** di Program Studi **Teknik Geofisika, Institut Teknologi Sumatera (ITERA)** oleh **Ahmad Didane Setyawan Putra** (`NIM 123120094`). Seluruh eksperimen dijalankan penuh pada **9 konfigurasi × 3 seed (`42, 123, 2024`) = 27 model terlatih** ditambah **Soft-Voting Ensemble Top-3**.

- **Web App:** https://landslide4u.streamlit.app
- **Model Hub:** https://huggingface.co/ahmaddidan/landslide4u-models *(27 checkpoint `.pt` via Git LFS, total 1,86 GB)*
- **Dataset:** https://zenodo.org/records/10463239 *(`3.799` Train / `245` Valid / `800` Test, patch `128×128×14`, resolusi `10 m/px`, ~`1,89%` piksel positif pada `TestData`)*

---

## Ringkasan Benchmark & Top 9 Model Terbaik (`TestData`, 800 Patch)

Dievaluasi secara *leak-free* pada **800 patch `TestData`** (`13.107.200` piksel; `247.531` piksel positif; `536` patch positif) menggunakan **`TTA = d4_8x`** (8 simetri grup dihedral `D4`) dan *threshold* optimal `t*` yang dikunci dari `ValidData`. Agregasi dihitung across **3 seed (`42, 123, 2024`)** sebagai **`Mean ± Std`** (*sample standard deviation*, `ddof = 1`), disinkronkan dari `outputs/benchmark_runs_raw.csv`, `outputs/statistical_significance.csv`, dan `outputs/ensemble_top3/ensemble_report.json`.

### Top 9 Konfigurasi Eksperimen (Peringkat Berdasarkan Mean Test F1, 3 Seed)

| Rank | Kode | Eksperimen | Kanal | Params | Latensi (T4) | **Mean F1 ± Std** | **Macro F1** | **Pixel Acc** | **Mean IoU ± Std** | Precision ± Std | Recall ± Std | **Patch Det F1** | Best Seed (`Test F1`) |
|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **★** | **ENS** | **Soft-Voting Top-3** (`E3 0.45 + E6 0.30 + E5 0.25`)\* | `14+17` | 57,64M | ~65,0 | **`0.6893`** (`+Morph` **`0.6896`**) | **`0.8413`** | `98.68%` | **`0.5259`** | `0.6195` | **`0.7769`** | `0.8819` | `s42`, `t* = 0.40` |
| **1** | **E3** | `e3_smp_segformer_mitb2` | `14ch` | 24,76M | 28,03 ms | **`0.6637 ± 0.0208`** | **`0.8286`** | **`98.72%`** | **`0.4970 ± 0.0235`** | `0.6597 ± 0.0102` | `0.6691 ± 0.0459` | `0.8714` | **`s42` (`0.6877`)** |
| **2** | **E6** | `e6_smp_segformer_mitb2_spectral17` | `17ch` | 24,77M | 30,90 ms | `0.6554 ± 0.0155` | `0.8244` | **`98.72%`** | `0.4876 ± 0.0171` | `0.6645 ± 0.0149` | `0.6470 ± 0.0251` | `0.8807` | `s42` (`0.6682`) |
| **3** | **E2** | `e2_resunet` | `14ch` | 8,12M | 6,92 ms | `0.6522 ± 0.0160` | `0.8226` | `98.62%` | `0.4841 ± 0.0176` | `0.6216 ± 0.0200` | **`0.6872 ± 0.0342`** | `0.8837` | `s2024` (`0.6672`) |
| **4** | **A2** | `a2_resunet_bce` *(Ablasi: BCE-only)* | `14ch` | 8,12M | 7,22 ms | `0.6508 ± 0.0053` | `0.8221` | `98.71%` | `0.4823 ± 0.0059` | `0.6651 ± 0.0163` | `0.6373 ± 0.0101` | `0.8856` | `s2024` (`0.6567`) |
| **5** | **E7** | `e7_torchgeo_ssl4eo_spectral17` | `17ch` | 32,58M | 13,68 ms | `0.6484 ± 0.0100` | `0.8208` | `98.68%` | `0.4797 ± 0.0110` | `0.6545 ± 0.0143` | `0.6434 ± 0.0325` | `0.8916` | `s42` (`0.6598`) |
| **6** | **E5** | `e5_resunet_spectral17` | `17ch` | 8,12M | 6,00 ms | `0.6427 ± 0.0247` | `0.8180` | `98.70%` | `0.4738 ± 0.0266` | **`0.6682 ± 0.0353`** | `0.6208 ± 0.0424` | `0.8918` | `s123` (`0.6611`) |
| **7** | **E4** | `e4_torchgeo_ssl4eo_unet` | `14ch` | 32,57M | 14,32 ms | `0.6336 ± 0.0044` | `0.8134` | `98.64%` | `0.4637 ± 0.0047` | `0.6452 ± 0.0130` | `0.6226 ± 0.0052` | **`0.8948`** | `s2024` (`0.6385`) |
| **8** | **E1** | `e1_unet` *(Baseline)* | `14ch` | **7,77M** | **4,24 ms** | `0.6233 ± 0.0056` | `0.8080` | `98.59%` | `0.4527 ± 0.0059` | `0.6303 ± 0.0150` | `0.6167 ± 0.0113` | `0.8866` | `s123` (`0.6288`) |
| **9** | **A1** | `a1_resunet_12ch` *(Ablasi: tanpa DEM/Slope)* | `12ch` | 8,12M | 6,85 ms | `0.6121 ± 0.0310` | `0.8019` | `98.39%` | `0.4415 ± 0.0320` | `0.5711 ± 0.0690` | `0.6688 ± 0.0644` | `0.8214` | `s123` (`0.6396`) |

*\*Detail **Soft-Voting Ensemble Top-3** (`ensemble_report.json`, `TTA = d4_8x`, `t* = 0.40`, tanpa training ulang): anggota `e3_smp_segformer_mitb2_s42 (0.45) + e6_smp_segformer_mitb2_spectral17_s42 (0.30) + e5_resunet_spectral17_s42 (0.25)` → `Valid TTA F1 = 0.6936` (`+Morph 0.6939`), `Test TTA F1 = 0.6893` (`+Morph >= 4px: 0.6896`, `Macro F1 = 0.8414`, `IoU = 0.5263`, `Pixel Acc = 98.68%`), confusion matrix piksel `TP: 192.296 | FP: 118.091 | FN: 55.235 | TN: 12.741.578`, dan `Patch Det (800p)` `F1 = 0.8819` (`Acc = 83.50%`, `Recall = 91.98%`, `TP: 493 | FP: 89 | FN: 43 | TN: 175`).*

### Top 9 Checkpoint Individual Terbaik (dari Seluruh 27 Run)

Urutan **9 checkpoint tunggal** dengan skor `TestData F1` tertinggi di seluruh 27 file model:

| Rank | Checkpoint (`.pt` di Hugging Face) | Kode | Kanal | Seed | `t*` | Val TTA F1 | **Test F1** | **Macro F1** | **Pixel Acc** | **IoU** | Precision | Recall | **Patch Det F1** |
|---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | `e3_smp_segformer_mitb2_s42_best.pt` | **E3** | `14ch` | `42` | `0.70` | `0.6993` | **`0.6877`** | **`0.8407`** | `98.76%` | **`0.5240`** | `0.6570` | **`0.7214`** | `0.8767` |
| **2** | `e6_smp_segformer_mitb2_spectral17_s42_best.pt` | **E6** | `17ch` | `42` | `0.65` | `0.6737` | `0.6682` | `0.8309` | `98.73%` | `0.5017` | `0.6618` | `0.6746` | `0.8793` |
| **3** | `e2_resunet_s2024_best.pt` | **E2** | `14ch` | `2024` | `0.85` | `0.6738` | `0.6672` | `0.8303` | `98.69%` | `0.5006` | `0.6416` | `0.6950` | `0.8869` |
| **4** | `e5_resunet_spectral17_s123_best.pt` | **E5** | `17ch` | `123` | `0.70` | `0.6847` | `0.6611` | `0.8272` | `98.70%` | `0.4938` | `0.6534` | `0.6690` | **`0.8976`** |
| **5** | `e6_smp_segformer_mitb2_spectral17_s123_best.pt` | **E6** | `17ch` | `123` | `0.80` | `0.6787` | `0.6600` | `0.8268` | **`98.75%`** | `0.4925` | **`0.6805`** | `0.6406` | `0.8787` |
| **6** | `e7_torchgeo_ssl4eo_spectral17_s42_best.pt` | **E7** | `17ch` | `42` | `0.50` | `0.6715` | `0.6598` | `0.8265` | `98.68%` | `0.4924` | `0.6405` | `0.6804` | `0.8790` |
| **7** | `a2_resunet_bce_s2024_best.pt` | **A2** | `14ch` | `2024` | `0.55` | `0.6825` | `0.6567` | `0.8251` | `98.74%` | `0.4888` | `0.6752` | `0.6391` | `0.8916` |
| **8** | `e2_resunet_s42_best.pt` | **E2** | `14ch` | `42` | `0.85` | **`0.7055`** | `0.6541` | `0.8234` | `98.57%` | `0.4860` | `0.6016` | `0.7168` | `0.8799` |
| **9** | `e3_smp_segformer_mitb2_s123_best.pt` | **E3** | `14ch` | `123` | `0.55` | `0.6686` | `0.6528` | `0.8232` | `98.72%` | `0.4846` | `0.6710` | `0.6356` | `0.8751` |

> **Juara berdasarkan kriteria lain:**
> - **Best Single-Model Pixel F1:** `E3 s42` (`0.6877`, `IoU = 0.5240`, `Macro F1 = 0.8407`)
> - **Best Scratch CNN (Mean & Single):** `E2 ResU-Net` (`0.6522 ± 0.0160`; `s2024 = 0.6672`)
> - **Paling Stabil Antar-Seed:** `E4 TorchGeo SSL4EO 14ch` (`std = ±0.0044`), diikuti `A2 BCE-only` (`std = ±0.0053`)
> - **Best Patch-Level Detection (800 ubin):** `E4` untuk rata-rata 3 seed (`0.8948 ± 0.0040`), dan `E7 s2024` untuk run tunggal (`0.9012`)
> - **Highest Precision (Single Run):** `E5 s42` (`0.7085`, `Pixel Acc = 98.78%`)
> - **Tercepat & Paling Ringan:** `E1 U-Net` (`7,77M` params, `4,24 ms/patch` pada T4 GPU)

### Dokumentasi Lengkap Seluruh 27 Run Terlatih (`TTA = d4_8x`)

<details>
<summary>Buka tabel lengkap seluruh 27 run (9 konfigurasi × 3 seed: <code>42, 123, 2024</code>)</summary>

| # | Kode | Eksperimen | Seed | Kanal | `t*` | Val No-TTA F1 | Val TTA F1 | **Test F1** | **Macro F1** | **Pixel Acc** | **IoU** | Precision | Recall | **Patch Det F1** | Latensi (ms) |
|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **E3** | `e3_smp_segformer_mitb2` | `42` | `14ch` | `0.70` | `0.6916` | `0.6993` | **`0.6877`** | **`0.8407`** | `98.76%` | **`0.5240`** | `0.6570` | `0.7214` | `0.8767` | `27.21` |
| 2 | **E6** | `e6_smp_segformer_mitb2_spectral17` | `42` | `17ch` | `0.65` | `0.6705` | `0.6737` | `0.6682` | `0.8309` | `98.73%` | `0.5017` | `0.6618` | `0.6746` | `0.8793` | `28.59` |
| 3 | **E2** | `e2_resunet` | `2024` | `14ch` | `0.85` | `0.6571` | `0.6738` | `0.6672` | `0.8303` | `98.69%` | `0.5006` | `0.6416` | `0.6950` | `0.8869` | `6.40` |
| 4 | **E5** | `e5_resunet_spectral17` | `123` | `17ch` | `0.70` | `0.6820` | `0.6847` | `0.6611` | `0.8272` | `98.70%` | `0.4938` | `0.6534` | `0.6690` | `0.8976` | `6.24` |
| 5 | **E6** | `e6_smp_segformer_mitb2_spectral17` | `123` | `17ch` | `0.80` | `0.6649` | `0.6787` | `0.6600` | `0.8268` | `98.75%` | `0.4925` | `0.6805` | `0.6406` | `0.8787` | `26.58` |
| 6 | **E7** | `e7_torchgeo_ssl4eo_spectral17` | `42` | `17ch` | `0.50` | `0.6691` | `0.6715` | `0.6598` | `0.8265` | `98.68%` | `0.4924` | `0.6405` | `0.6804` | `0.8790` | `12.39` |
| 7 | **A2** | `a2_resunet_bce` | `2024` | `14ch` | `0.55` | `0.6792` | `0.6825` | `0.6567` | `0.8251` | `98.74%` | `0.4888` | `0.6752` | `0.6391` | `0.8916` | `8.78` |
| 8 | **E2** | `e2_resunet` | `42` | `14ch` | `0.85` | `0.6853` | **`0.7055`** | `0.6541` | `0.8234` | `98.57%` | `0.4860` | `0.6016` | `0.7168` | `0.8799` | `6.24` |
| 9 | **E3** | `e3_smp_segformer_mitb2` | `123` | `14ch` | `0.55` | `0.6713` | `0.6686` | `0.6528` | `0.8232` | `98.72%` | `0.4846` | `0.6710` | `0.6356` | `0.8751` | `28.86` |
| 10 | **E5** | `e5_resunet_spectral17` | `42` | `17ch` | `0.85` | `0.6819` | `0.6825` | `0.6524` | `0.8231` | **`98.78%`** | `0.4841` | **`0.7085`** | `0.6046` | `0.8918` | `5.82` |
| 11 | **E3** | `e3_smp_segformer_mitb2` | `2024` | `14ch` | `0.75` | `0.6604` | `0.6706` | `0.6507` | `0.8220` | `98.68%` | `0.4823` | `0.6511` | `0.6504` | `0.8622` | `28.01` |
| 12 | **A2** | `a2_resunet_bce` | `123` | `14ch` | `0.50` | `0.6700` | `0.6707` | `0.6493` | `0.8214` | `98.72%` | `0.4807` | `0.6739` | `0.6265` | `0.8911` | `6.31` |
| 13 | **A2** | `a2_resunet_bce` | `42` | `14ch` | `0.50` | `0.6733` | `0.6747` | `0.6463` | `0.8198` | `98.66%` | `0.4775` | `0.6463` | `0.6464` | `0.8742` | `6.57` |
| 14 | **E7** | `e7_torchgeo_ssl4eo_spectral17` | `2024` | `17ch` | `0.75` | `0.6658` | `0.6825` | `0.6435` | `0.8184` | `98.70%` | `0.4744` | `0.6691` | `0.6198` | **`0.9012`** | `12.51` |
| 15 | **E7** | `e7_torchgeo_ssl4eo_spectral17` | `123` | `17ch` | `0.70` | `0.6626` | `0.6735` | `0.6418` | `0.8175` | `98.67%` | `0.4725` | `0.6540` | `0.6300` | `0.8946` | `16.14` |
| 16 | **A1** | `a1_resunet_12ch` | `123` | `12ch` | `0.25` | `0.6417` | `0.6415` | `0.6396` | `0.8159` | `98.46%` | `0.4702` | `0.5727` | **`0.7243`** | `0.8080` | `6.15` |
| 17 | **E4** | `e4_torchgeo_ssl4eo_unet` | `2024` | `14ch` | `0.45` | `0.6653` | `0.6845` | `0.6385` | `0.8159` | `98.68%` | `0.4690` | `0.6602` | `0.6182` | `0.8927` | `11.92` |
| 18 | **E6** | `e6_smp_segformer_mitb2_spectral17` | `2024` | `17ch` | `0.60` | `0.6602` | `0.6600` | `0.6382` | `0.8157` | `98.66%` | `0.4686` | `0.6512` | `0.6256` | `0.8841` | `37.52` |
| 19 | **E2** | `e2_resunet` | `123` | `14ch` | `0.55` | `0.6663` | `0.6686` | `0.6354` | `0.8141` | `98.59%` | `0.4656` | `0.6216` | `0.6498` | `0.8843` | `8.11` |
| 20 | **E4** | `e4_torchgeo_ssl4eo_unet` | `42` | `14ch` | `0.30` | `0.6583` | `0.6641` | `0.6323` | `0.8127` | `98.62%` | `0.4623` | `0.6363` | `0.6284` | `0.8995` | `15.37` |
| 21 | **E4** | `e4_torchgeo_ssl4eo_unet` | `123` | `14ch` | `0.60` | `0.6554` | `0.6672` | `0.6301` | `0.8115` | `98.62%` | `0.4599` | `0.6392` | `0.6212` | `0.8924` | `15.67` |
| 22 | **E1** | `e1_unet` | `123` | `14ch` | `0.85` | `0.6548` | `0.6641` | `0.6288` | `0.8109` | `98.64%` | `0.4586` | `0.6467` | `0.6119` | `0.8891` | **`4.17`** |
| 23 | **E1** | `e1_unet` | `2024` | `14ch` | `0.40` | `0.6580` | `0.6572` | `0.6234` | `0.8080` | `98.56%` | `0.4528` | `0.6174` | `0.6295` | `0.8836` | `4.26` |
| 24 | **A1** | `a1_resunet_12ch` | `42` | `12ch` | `0.35` | `0.6399` | `0.6455` | `0.6181` | `0.8055` | `98.60%` | `0.4473` | `0.6393` | `0.5982` | `0.7996` | `7.97` |
| 25 | **E1** | `e1_unet` | `42` | `14ch` | `0.60` | `0.6536` | `0.6548` | `0.6176` | `0.8052` | `98.58%` | `0.4467` | `0.6268` | `0.6086` | `0.8872` | `4.29` |
| 26 | **E5** | `e5_resunet_spectral17` | `2024` | `17ch` | `0.65` | `0.6675` | `0.6661` | `0.6146` | `0.8038` | `98.61%` | `0.4436` | `0.6426` | `0.5889` | `0.8861` | `5.93` |
| 27 | **A1** | `a1_resunet_12ch` | `2024` | `12ch` | `0.55` | `0.6722` | `0.6731` | `0.5785` | `0.7844` | `98.12%` | `0.4070` | `0.5014` | `0.6837` | `0.8566` | `6.43` |

</details>

### Temuan Utama
- **Perbandingan Arsitektur (`all14`, rata-rata 3 seed):** Transfer learning Vision Transformer **`E3` (`SegFormer MiT-B2`)** memimpin dengan **Mean F1 `0.6637 ± 0.0208`** (`+0.0404` di atas baseline `E1 U-Net` `0.6233 ± 0.0056`; puncak `s42 = 0.6877`). Di kelompok *from scratch*, residual connection pada **`E2` (`ResU-Net`)** mendongkrak Mean F1 sebesar **`+0.0289`** (`0.6233 → 0.6522`) hanya dengan tambahan `0,35M` parameter.
- **Soft-Voting Ensemble (`ENS`):** Menggabungkan probabilitas lintas kanal `E3 s42 (0.45) + E6 s42 (0.30) + E5 s42 (0.25)` tanpa training ulang mencetak skor tertinggi **F1 `0.6893`** (**`0.6896`** dengan filter morfologi `≥ 4 px`), **`Macro F1 = 0.8414`**, **`IoU = 0.5263`**, dan **Recall `0.7769`** (`+0.0555` dibanding `E3 s42`).
- **Efek Indeks Spektral `spectral17` (`NDVI`, `NDWI`, `BSI`):**
  - Pada **`TorchGeo SSL4EO-S12` (`E4 → E7`)**, indeks spektral memberi peningkatan konsisten **`+0.0148` Mean F1** (`0.6336 → 0.6484`) dan **`+0.0160` Mean IoU** (`0.4637 → 0.4797`).
  - Pada **`ResU-Net` (`E2 → E5`)** dan **`SegFormer` (`E3 → E6`)**, rata-rata F1 piksel sedikit turun (`-0.0095` dan `-0.0083`), tetapi **`Patch Det F1` keduanya naik** (`0.8837 → 0.8918` pada `E5`; `0.8714 → 0.8807` pada `E6`), **Precision `E5` naik tajam** (`0.6216 → 0.6682`), dan varians `E6` lebih stabil (`std 0.0208 → 0.0155`).
- **Ablasi Topografi (`A1` vs `E2`):** Menghapus `DEM & Slope` (`optical12`) menurunkan Mean F1 **`-0.0401`** (`0.6522 → 0.6121`), memperlebar varians (`std 0.0310`, tertinggi dari semua model), dan menjatuhkan `Patch Det F1` sebesar **`-0.0623`** (`0.8837 → 0.8214`), membuktikan bahwa informasi topografi bersifat esensial.
- **Ablasi Fungsi Loss (`A2` vs `E2`):** `BCE-only` (`0.6508 ± 0.0053`) hampir menyamai `BCE + BatchDice` (`0.6522 ± 0.0160`) dengan kestabilan 3× lebih ketat dan **Precision lebih tinggi** (`0.6651` vs `0.6216`), sementara `BCE + BatchDice` unggul jelas di **Recall** (`0.6872` vs `0.6373`) untuk menekan area longsor yang terlewat (*False Negative*).

### Uji Signifikansi Statistik (Paired Wilcoxon, `N = 536` Patch Positif `TestData`)

Membandingkan seed terbaik model referensi (`E3 s42`, global micro-pixel `F1 = 0.6877`) terhadap seed terbaik dari 8 konfigurasi lain (`statistical_significance.csv`, `TTA = d4_8x`):

| Referensi (Best Pixel F1) | Model Pembanding (Best Seed) | `N` | `Δ Mean Patch F1` (`Ref - Cmp`) | `p-value` | Signifikan (`p < 0.05`) |
|---|---|---:|---:|---:|:---:|
| `E3` (`e3_smp_segformer_mitb2`, `s42`) | `E6` (`e6_smp_segformer_mitb2_spectral17`, `s42`) | `536` | `-0.0103` | `0.000002` | Ya |
| `E3` (`e3_smp_segformer_mitb2`, `s42`) | `E2` (`e2_resunet`, `s2024`) | `536` | `-0.0307` | `0.000001` | Ya |
| `E3` (`e3_smp_segformer_mitb2`, `s42`) | `E5` (`e5_resunet_spectral17`, `s123`) | `536` | `-0.0188` | `0.000394` | Ya |
| `E3` (`e3_smp_segformer_mitb2`, `s42`) | `E7` (`e7_torchgeo_ssl4eo_spectral17`, `s42`) | `536` | `-0.0413` | `0.000036` | Ya |
| `E3` (`e3_smp_segformer_mitb2`, `s42`) | `A2` (`a2_resunet_bce`, `s2024`) | `536` | `-0.0429` | `<0.000001` | Ya |
| `E3` (`e3_smp_segformer_mitb2`, `s42`) | `A1` (`a1_resunet_12ch`, `s123`) | `536` | **`+0.0531`** | `0.000006` | Ya |
| `E3` (`e3_smp_segformer_mitb2`, `s42`) | `E4` (`e4_torchgeo_ssl4eo_unet`, `s2024`) | `536` | `-0.0300` | `0.000001` | Ya |
| `E3` (`e3_smp_segformer_mitb2`, `s42`) | `E1` (`e1_unet`, `s123`) | `536` | `+0.0002` | `0.025091` | Ya |

> *Interpretasi:* **Global/Micro Pixel F1** memberi bobot proporsional terhadap luas piksel longsor; di sini `E3 s42` unggul jauh (`0.6877`) karena batas segmentasinya paling tajam pada scar longsor besar. Sebaliknya, **Mean Patch F1** pada uji Wilcoxon memberi bobot setara per patch (`536` patch positif); arsitektur CNN/`SSL4EO` dengan *skip-connection* resolusi penuh memiliki `Patch Det F1` lebih tinggi pada longsor berukuran kecil (lebih sedikit patch bernilai `0.0`), sehingga menghasilkan `Δ` bertanda negatif terhadap `E3`.

---

## Arsitektur & Konfigurasi Model (9 Eksperimen)

Seluruh eksperimen mencakup **4 keluarga arsitektur** (2 *from scratch*, 2 *transfer learning*) yang dibagi menjadi **9 konfigurasi** (`E1–E4` perbandingan arsitektur, `E5–E7` rekayasa fitur `spectral17`, dan `A1–A2` studi ablasi):

| Kode | Tipe | Arsitektur | Input (`Band Mode`) | Encoder & Stages | Bottleneck | Decoder & Head | Pretraining | Loss | Schedule (`AdamW`, `bs=16`) | Params Eksak (MiB) |
|:---:|---|---|---|---|---:|---|---|---|---|---:|
| **E1** | Scratch | **U-Net** (`DoubleConv 3×3 + BN + ReLU`) | `all14` (14ch) | 4-level `[32, 64, 128, 256]`, `MaxPool 2×2` | **512 ch** (`8×8`), `Dropout2d 0.1` | `[256, 128, 64, 32]`, `ConvT2d 2×2` + skip, `Conv1×1` | Tidak | `BCE + BatchDice` (1:1) | 80 ep × 3 seed, `lr=5e-4`, warmup 3 ep | `7.766.209` (29,7) |
| **E2** | Scratch | **ResU-Net** (`ResBlock 3×3 + 1×1 shortcut`) | `all14` (14ch) | 4-level `[32, 64, 128, 256]`, `MaxPool 2×2` | **512 ch** (`8×8`), `Dropout2d 0.1` | `[256, 128, 64, 32]`, `ConvT2d 2×2` + skip, `Conv1×1` | Tidak | `BCE + BatchDice` (1:1) | 80 ep × 3 seed, `lr=5e-4`, warmup 3 ep | `8.117.761` (31,1) |
| **E3** | TL | **SMP SegFormer** (`MiT-B2`, 16 ViT blks) | `all14` (14ch) | `[64, 128, 320, 512]`, depths `[3,4,6,3]` | **512 ch** (`4×4`, stride 32) | All-MLP fuse `256ch`, `Conv1×1` + Bilinear `4×` | `ImageNet-1K` ([`mit_b2`](https://huggingface.co/smp-hub/mit_b2.imagenet)) | `BCE + BatchDice` (1:1) | 60 ep × 3 seed, `lr=4e-4` (`0.25×` enc), warmup 5 ep | `24.756.865` (94,6) |
| **E4** | TL | **TorchGeo ResNet-50 + U-Net** | `all14` (14ch) | 5-stage `[64, 256, 512, 1024, 2048]` | **2048 ch** (`4×4`), `Dropout2d 0.1` | `[256, 128, 64, 32, 32]`, Bilinear `2×` + skip, `Conv1×1` | `SSL4EO-S12` S2 MoCo v2 ([link](https://huggingface.co/torchgeo/resnet50_sentinel2_all_moco)) | `BCE + BatchDice` (1:1) | 60 ep × 3 seed, `lr=4e-4` (`0.20×` enc), warmup 5 ep | `32.567.073` (124,6) |
| **E5** | Scratch | **ResU-Net + Spectral17** | `spectral17` (17ch) | Identik `E2` + stem 17 kanal | **512 ch** (`8×8`), `Dropout2d 0.1` | Identik `E2` | Tidak | `BCE + BatchDice` (1:1) | 80 ep × 3 seed, `lr=5e-4`, warmup 3 ep | `8.118.721` (31,1) |
| **E6** | TL | **SMP SegFormer + Spectral17** | `spectral17` (17ch) | Identik `E3` + stem 17 kanal | **512 ch** (`4×4`, stride 32) | Identik `E3` | `ImageNet-1K` | `BCE + BatchDice` (1:1) | 60 ep × 3 seed, `lr=4e-4` (`0.25×` enc), warmup 5 ep | `24.766.273` (94,6) |
| **E7** | TL | **TorchGeo ResNet-50 + Spectral17** | `spectral17` (17ch) | Identik `E4` + `conv1` 17 kanal | **2048 ch** (`4×4`), `Dropout2d 0.1` | Identik `E4` | `SSL4EO-S12` S2 MoCo v2 | `BCE + BatchDice` (1:1) | 60 ep × 3 seed, `lr=4e-4` (`0.20×` enc), warmup 5 ep | `32.576.481` (124,6) |
| **A1** | Scratch | **ResU-Net** *(Ablasi Topografi)* | `optical12` (12ch) | Identik `E2`, hanya `B1–B12` | **512 ch** (`8×8`), `Dropout2d 0.1` | Identik `E2` | Tidak | `BCE + BatchDice` (1:1) | 80 ep × 3 seed, `lr=5e-4`, warmup 3 ep | `8.117.121` (31,1) |
| **A2** | Scratch | **ResU-Net** *(Ablasi Loss)* | `all14` (14ch) | Identik `E2` | **512 ch** (`8×8`), `Dropout2d 0.1` | Identik `E2` | Tidak | **`BCE-only`** (`dice=0`) | 80 ep × 3 seed, `lr=5e-4`, warmup 3 ep | `8.117.761` (31,1) |

**Konfigurasi kanal & prapemrosesan:**
- **`optical12` (`12ch`):** 12 band optik Sentinel-2 (`B1–B12`).
- **`all14` (`14ch`):** `optical12` + 2 topografi ALOS PALSAR (`Slope`, `DEM`).
- **`spectral17` (`17ch`):** `all14` + `NDVI = (B8−B4)/(|B8|+|B4|+ε)`, `NDWI = (B3−B8)/(|B3|+|B8|+ε)`, dan `BSI = ((B11+B4)−(B8+B2))/(|B11+B4|+|B8+B2|+ε)`.
- **Adaptasi `conv1` (`E4` & `E7`):** Bobot pretrained 13-band Sentinel-2 dipetakan berdasarkan panjang gelombang (`[0..7, 9..12]`), sedangkan kanal tambahan (`Slope`, `DEM`, indeks spektral) diinisialisasi dari rata-rata filter dan diskalakan `13 / C_target` untuk menjaga varians aktivasi.
- **Training protocol:** *Outlier clipping* `[0.5%, 99.5%]`, standardisasi per kanal strictly dari `TrainData`, augmentasi grup dihedral `D4`, `AMP fp16`, *gradient clipping* `1.0`, dan *Cosine Annealing LR* (`min_lr = 5e-6`, `weight_decay = 1e-4`, `patience = null`).

---

## Perbandingan Kualitatif & Grafik Benchmark

![3-Seed Mean Multi-Model Benchmark Comparison (9 Experiments, TTA=d4_8x)](assets/comparisons/benchmark_comparison_9model.png)

![All-9 Models Qualitative Hero Comparison on TestData Patch #636 (TTA=d4_8x)](assets/comparisons/hero_all9_test_636_best.png)

Figur PNG resolusi tinggi beserta metadata JSON tersimpan di [`assets/comparisons/`](assets/comparisons/) mengikuti **kerangka perbandingan 4 tingkat**:

| Tingkat | Kelompok | Fokus Analisis | File Figur |
|---|---|---|---|
| **1. Arsitektur (`14ch`)** | `E1` vs `E2` vs `E3` vs `E4` | Scratch CNN vs Residual CNN vs ImageNet ViT vs SSL4EO pada 3 medan (`#636`, `#165`, `#4`) | `hero_group_arch_14ch_*.png` |
| **2. Fitur Spektral** | `E2` vs `E5`, `E3` vs `E6`, `E4` vs `E7` | Efek `NDVI/NDWI/BSI` (`17ch`) pada CNN, ViT, & SSL4EO lintas 3 medan | `hero_group_spectral_17ch_*.png` |
| **3. Studi Ablasi** | `E2` vs `A1` vs `A2` | Kontribusi `DEM/Slope` dan *Batch Dice Loss* lintas 3 medan | `hero_group_ablation_*.png` |
| **4. Multi-Kasus `All-9 + Ensemble` & Grafik** | 12 panel simetris (`2×6`: RGB + GT + 9 model + Top-3 Ensemble) pada **seluruh 6 patch** (`#636`, `#165`, `#3`, `#6`, `#4`, `#788`) + `#799` (*Cloudy*) | Perbandingan kualitatif penuh dan stabilitas pelatihan 27 run | `hero_all9_*.png`, `hero_9model_colab_d4_8x.png`, `benchmark_comparison_9model.png`, `all_models_learning_curves.png` |

---

## Fitur Aplikasi Web Streamlit (**Landsense4u**)

Aplikasi web dibangun dengan **Obsidian Geo-AI Dark & Scientific Paper Light Dual-Theme** (terverifikasi kontras WCAG 2.1 AA), antarmuka **100% bebas sidebar** (seluruh kontrol langsung di layar utama agar siap demo), palet visualisasi **ramah buta warna** (*Electric Cyan TP / Vivid Amber FP / Hot Magenta FN*, colormap `inferno`/`magma`/`cividis` sesuai *Crameri et al. 2020*, dan palet kategorikal 4 keluarga model), serta 5 halaman utama (`Home | Benchmark | Models | Architecture | Live Lab`):

- **`Home` (Standalone Portal):** Video looping HD *seamless* (`C-infinity` cosine-eased 16 detik, zero-stutter Blob streaming), logo 3D kustom, metrik terverifikasi 27 run, dan pintasan 4 keluarga arsitektur.
- **`Benchmark`:** **Best Models Ranking Podium** (`#1 E3`, `#2 E6`, `#3 E2`) + 4 Category Champions, tabel 4 mode (Top 9 Mean, Best Seed, Top 9 Individual, All 27 Runs), grafik Plotly interaktif (`3-Seed Ranking`, `Speed vs F1 Pareto`, `Ablation & 17ch Deltas`), Confusion Matrix Pixel/Patch, Soft-Voting Ensemble (`0.6896`), dan tabel **Paired Wilcoxon Signed-Rank** (`N = 536`).
- **`Models` (Model Explorer):** Switcher cepat 9 model resmi, blueprint arsitektur & protokol training, audit 3-seed individual, grafik performa lintas 6 patch, dan galeri visual 6 tingkat kesulitan medan.
- **`Architecture` (Neural Architecture Lab):** Visualisasi interaktif **Forward Flow Graph** kiri-ke-kanan berbasis piramida resolusi (`Input -> Encoder -> Bottleneck -> Decoder -> Output` + panah *Skip Connections* horizontal / *All-MLP Multi-Scale Fusion* & mode opsional `Stage Tree`) lengkap dengan inspector dimensi tensor PyTorch `(B, C, H, W)` serta `Side-by-Side Architecture Diff`.
- **`Live Lab` (Live Segmentation & Multi-Model Comparison Lab):**
  - **`All-9 Hero & Charts`:** 16 foto Hero pra-render instan (0 MB RAM ekstra), 3 grafik Plotly per patch (`F1/IoU/Prec/Rec`, `Area vs GT`, `TP/FP/FN`), Research Groups lintas 3 medan, dan generator Hero live.
  - **`Multi-Patch Gallery`:** Cross-Patch Landslide F1 Heatmap (`10 model × 6 patch`), 6-Patch Mean F1 & Area MAE, serta galeri visual 2-kolom penuh.
  - **`Single-Model Live`:** **Inline Demo Control Bar** langsung di layar utama (dropdown seluruh 9 model + **Live Soft-Voting Top-3 Ensemble**, dropdown 6 sampel bawaan + unggah `.h5` kustom lebar penuh dengan validasi otomatis, popover `Settings` untuk TTA / Noise Filter / kartu spesifikasi model, serta slider `Confidence Threshold` + tombol 1-klik `Reset t*` dengan **cache `prob_map` instan <50 ms**). Dilengkapi tab **`Bands` inline** (RGB, False-Color, NDVI, BSI, Slope, DEM), Dual-Theme Plotly Confusion Matrix, **Live Threshold Sensitivity Curve (`0.10–0.90`)**, dan ekspor PNG 5-panel.
  - **`Head-to-Head (2 Models)`:** **4 tombol `1-Click Demo Presets`** (`Juara vs Baseline`, `Bukti DEM+Slope`, `Efek Spectral17`, `Single vs Ensemble`), duel 2 model berdampingan (mendukung `ENS Top-3`), **Pixel Agreement Map** (`Overlap IoU`), dan grafik metrik Plotly.

---

## Dokumentasi Teknis (`docs/`)

Panduan lengkap operasional, arsitektur sistem, resep CLI, dan troubleshooting tersedia langsung di folder [`docs/`](docs/) (dibangun dari hasil terverifikasi 27 run `TTA = d4_8x` dan kode sumber aktual):

| Berkas | Format | Cakupan Utama |
|---|---:|---|
| [`GUIDEBOOK.md`](docs/GUIDEBOOK.md) | Markdown (v3.1) | **Panduan Teknis Native GitHub** (langsung terbaca di browser): diagram arsitektur Mermaid asiklik, inventaris modul pasca-pembersihan, instalasi & `HF_TOKEN`, skema HDF5 `.h5`, panduan 5 halaman bebas sidebar, matriks 9 YAML + Ensemble, skema `.pt`, resep CLI terverifikasi, & 12 troubleshooting. |
| [`Landslide4Sense_Technical_Guidebook.pdf`](docs/Landslide4Sense_Technical_Guidebook.pdf) | 13 hal. · PDF (v3.1) | Edisi cetak **Technical Guidebook v3.1** bergambar lengkap (tangkapan layar `1440x900` Obsidian Geo-AI Dark & Scientific Paper Light, 5 halaman bebas sidebar, *Inline Demo Control Bar*, *Forward Flow*, resep CLI terverifikasi, runbook demo 3 menit, & 12 troubleshooting). |

---

## Struktur Repositori

```text
Landslide4u/
├── .github/workflows/ci.yml      # CI otomatis: pytest unit + AppTest + syntax/hygiene check
├── .streamlit/config.toml        # Konfigurasi tema Streamlit & enableStaticServing
├── app/
│   ├── streamlit_app.py          # Entry point Landsense4u (Dark/Light Dual-Theme, lazy PyTorch load)
│   ├── assets/                   # styles.css, light_overrides.css, brand_logo_mark.png, favicon.png, landing_bg_hero.jpg
│   ├── static/                   # landing_hero_loop.mp4 (video HD seamless C-infinity 16s)
│   └── ui/                       # Modul UI terpisah: registry.py, runtime_io.py, charts.py, navbar.py,
│                                 # landing_page.py, benchmark_view.py, model_explorer.py,
│                                 # architecture_tree.py, live_lab.py, loading_screen.py, footer.py
├── assets/comparisons/           # 16 figur Hero Comparison PNG + hero_metrics_summary.json
├── configs/                      # 9 konfigurasi YAML eksperimen (e1–e7, a1, a2)
├── docs/                         # GUIDEBOOK.md (GitHub) & Landslide4Sense_Technical_Guidebook.pdf (v3.1)
├── notebooks/Train_Colab.ipynb   # Pipeline training, evaluasi, upload HF & ensemble (Colab T4)
├── samples/                      # 6 patch asli Landslide4Sense (.h5): 3 Valid + 3 Test
├── src/                          # Core ML pipeline: models/, dataset.py, losses.py, metrics.py, inference.py,
│                                 # analysis.py, train.py, evaluate.py, ensemble.py, generate_hero_comparisons.py
├── tests/                        # sanity_check.py + test_core.py (pytest unit & Streamlit AppTest)
├── requirements.txt              # Dependensi Web App CPU (pinned streamlit>=1.57.0,<1.62.0)
└── requirements-train.txt        # Dependensi training penuh (GPU / TorchGeo)
```

---

## Cara Menjalankan

### Instalasi
```bash
git clone https://github.com/ahmaddidan/Landslide4u.git
cd Landslide4u
pip install -r requirements.txt          # Untuk Web App Streamlit
# pip install -r requirements-train.txt  # Untuk training & evaluasi penuh (GPU / TorchGeo)
```

### 1. Web App Streamlit (Lokal)
```bash
streamlit run app/streamlit_app.py
```
*Checkpoint best-seed diunduh otomatis saat model dipilih dari `ahmaddidan/landslide4u-models` ke `weights/`. Jika repo Hugging Face diset gated/private, set variabel lingkungan `HF_TOKEN` (read-only).*

### 2. Training & Benchmark 9 Model (Colab / CLI)

#### A. Google Colab (`T4 GPU`) via [`notebooks/Train_Colab.ipynb`](notebooks/Train_Colab.ipynb)
Buka notebook melalui tab **GitHub** di Google Colab, pilih runtime **T4 GPU**, lalu jalankan sel secara berurutan:
1. **Setup, Dataset & Audit (Sel 1–4):** Mount Google Drive (`MyDrive/Landslide4Sense_Project`), sinkronkan kode terbaru dari GitHub, instal dependensi training (`SMP`, `timm`, `TorchGeo`), unduh dataset Zenodo (`TrainData`, `ValidData`, `TestData`) **1x** ke Drive lalu ekstrak ke SSD lokal `/content` agar I/O cepat, serta jalankan audit kualitas data.
2. **Konfigurasi & Training Auto-Resume (Sel 5–6):** Tentukan eksperimen pada `SELECTED_CONFIGS` (`e1`–`e7`, `a1`, `a2`), atur `SEEDS` (`[42]` untuk uji cepat atau `[42, 123, 2024]` untuk benchmark penuh 27 run) dan `TTA_MODE` (`d4_4x` atau `d4_8x`), lalu jalankan `run_benchmark()`. Checkpoint (`best_model.pt`, `latest_checkpoint.pt`) dan `history.csv` tersimpan atomik ke Drive tiap epoch sehingga **aman dilanjutkan otomatis (*auto-resume*)** bila sesi Colab terputus.
3. **Visualisasi, Upload HF & Ensemble (Sel 7–10):** Menghasilkan kurva belajar semua model, tabel uji Wilcoxon, peta error spasial + kurva threshold, opsi unggah bobot `.pt` ke Hugging Face Model Hub (memakai token *Write*), serta evaluasi **Soft-Voting Ensemble Top-3 (`E3 + E6 + E5`)** tanpa training ulang.

#### B. CLI Lokal
```bash
python src/run_experiments.py --data-dir data --output-dir outputs --seeds 42 123 2024 --tta d4_8x
```

### 3. Soft-Voting Ensemble & Figur Hero Comparison
```bash
# Evaluasi Soft-Voting Ensemble Top-3 (tanpa training ulang)
python src/ensemble.py \
  --checkpoints weights/e3_smp_segformer_mitb2_s42_best.pt weights/e6_smp_segformer_mitb2_spectral17_s42_best.pt weights/e5_resunet_spectral17_s123_best.pt \
  --weights 0.45 0.30 0.25 --data-dir data --tta d4_8x

# Generate ulang figur Hero Comparison untuk seluruh 9 best-seed model
python src/generate_hero_comparisons.py --weights-dir weights --output-dir assets/comparisons --tta d4_8x
```

### 4. Uji Verifikasi & CI
```bash
python tests/sanity_check.py
pytest -q tests/test_core.py
```

---

## Author & Kredit Akademik

- **Penulis:** Ahmad Didane Setyawan Putra (`NIM 123120094`)
- **Institusi:** Program Studi Teknik Geofisika, Institut Teknologi Sumatera (ITERA)
- **Mata Kuliah:** Tugas Akhir Deep Learning
- **Kontak:** `ahmad.123120094@student.itera.ac.id`

---

## Referensi

```bibtex
@article{ghorbanzadeh2022landslide4sense,
  title   = {Landslide4Sense: Reference Benchmark Data and Deep Learning Models for Landslide Detection},
  author  = {Ghorbanzadeh, Omid and Xu, Yonghao and Ghamisi, Pedram and Kopp, Michael and Kreil, David},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  volume  = {60},
  pages   = {1--17},
  year    = {2022}
}
```
- **SegFormer (`MiT-B2`):** Xie et al. (2021), *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*, NeurIPS ([arXiv:2105.15203](https://arxiv.org/abs/2105.15203)).
- **SSL4EO-S12:** Wang et al. (2023), *SSL4EO-S12: A Large-Scale Multimodal, Multitemporal Dataset for Self-Supervised Learning in Earth Observation*, IEEE GRSM ([arXiv:2211.07044](https://arxiv.org/abs/2211.07044)).
