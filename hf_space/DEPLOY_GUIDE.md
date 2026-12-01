# Panduan Deploy Web App Streamlit ke Hugging Face Spaces (Gratis 16 GB RAM)

Hugging Face Spaces (SDK: **Streamlit**) sangat direkomendasikan dibanding Streamlit Community Cloud karena memberikan **16 GB RAM & 2 vCPU gratis**, sehingga aman untuk memuat PyTorch + 4 model segmentasi sekaligus.

---

## Langkah 1 — Buat Space Baru di Hugging Face
1. Login ke [huggingface.co](https://huggingface.co) lalu buka **Spaces → Create new Space**.
2. Isi pengaturan:
   - **Space name**: `landslide4sense-detection`
   - **License**: `mit`
   - **Select the Space SDK**: pilih **Streamlit**
   - **Hardware**: **CPU basic (2 vCPU · 16 GB RAM · Free)**
   - **Visibility**: Public (agar dosen bisa langsung membuka URL-nya)
3. Klik **Create Space**.

---

## Langkah 2 — Siapkan Struktur File untuk Diunggah ke Space
Salin file/folder berikut ke dalam repositori Space Anda (bisa lewat *Git* atau tombol **Files → Add file → Upload files** di browser):

```text
<root-space-anda>/
├── README.md               <-- Salin dari hf_space/README.md (wajib ada header YAML sdk: streamlit!)
├── requirements.txt        <-- Salin dari hf_space/requirements.txt
├── .streamlit/
│   └── config.toml         <-- Salin dari .streamlit/config.toml
├── app/
│   └── streamlit_app.py    <-- Salin dari app/streamlit_app.py
├── src/                    <-- Salin seluruh folder src/
├── data/
│   └── ValidData/          <-- (Opsional) Masukkan 5–10 file sampel .h5 agar langsung bisa dicoba demo!
└── weights/                <-- Masukkan file best_model.pt hasil training Colab (e1, e2, e3, e4)
```

---

## Langkah 3 — (Opsional) Jika File `.pt` > 50 MB, Gunakan Hugging Face Model Hub
1. Jalankan **Sel 9** di `notebooks/Train_Colab.ipynb` untuk mengunggah semua file `*_best.pt` ke repo model Anda (misal `username-anda/landslide4sense-models`).
2. Di halaman Space Anda, buka tab **Settings → Variables and secrets → New variable**:
   - Name: `HF_MODEL_REPO`
   - Value: `username-anda/landslide4sense-models`
3. Aplikasi `app/streamlit_app.py` akan **otomatis mengunduh seluruh checkpoint `.pt`** dari Model Hub saat Space dinyalakan!

---

## Langkah 4 — Akses & Bagikan URL Demo
Setelah proses *Building* selesai (~2–3 menit), web app Anda akan aktif permanen di:
`https://huggingface.co/spaces/<username-anda>/landslide4sense-detection`
