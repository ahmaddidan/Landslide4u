# Panduan Deploy Web App Marimo ke Hugging Face Spaces

> **Penting (Gratis vs Berbayar di Hugging Face Spaces):**
> - Pada Hugging Face Spaces, **Docker SDK dengan Hardware `CPU basic (2 vCPU · 16 GB RAM)` adalah GRATIS (\$0/jam)**. Yang berbayar hanya jika memilih akselerator GPU (T4 / L4 / A10G) atau CPU upgrade.
> - Mengapa harus **Docker SDK** dan bukan **Static SDK**? Karena *Static Marimo (WASM/Pyodide)* berjalan di browser tanpa PyTorch/h5py native, sedangkan proyek ini menjalankan inferensi PyTorch multi-kanal (`ResU-Net`, `SMP SegFormer`, `TorchGeo SSL4EO-S12`).

---

## Langkah 1 — Buat / Atur Space di Hugging Face
1. Buka **[huggingface.co/new-space](https://huggingface.co/new-space)** (atau hapus Space `static` lama di Settings lalu buat ulang dengan nama `landslide4u`).
2. Pilih konfigurasi:
   - **Space name**: `landslide4u`
   - **Select the Space SDK**: **Docker** (pilih *Blank* template)
   - **Space hardware**: **CPU basic · 2 vCPU · 16 GB RAM · FREE**
   - **Visibility**: **Public**

---

## Langkah 2 — Login Hugging Face di Terminal Lokal (Jika Ingin Auto-Deploy)
1. Buat token bertipe **Write** di **[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)**.
2. Login dari PowerShell:
   ```powershell
   py -3.10 -c "from huggingface_hub import login; login()"
   ```

---

## Langkah 3 — Susunan File di Space
```text
<root-space>/
├── Dockerfile              <-- Salin dari hf_space/Dockerfile
├── README.md               <-- Salin dari hf_space/README.md (header sdk: docker, app_port: 7860)
├── requirements.txt        <-- Salin dari hf_space/requirements.txt
├── app/
│   └── marimo_app.py       <-- Salin dari app/marimo_app.py
├── src/                    <-- Salin seluruh folder src/
├── data/
│   └── ValidData/          <-- (Opsional) Sampel .h5 untuk demo langsung
└── weights/                <-- Bobot best_model.pt hasil training Colab (atau gunakan env HF_MODEL_REPO)
```

---

## Langkah 4 — Menjalankan Marimo Secara Lokal
```powershell
py -3.10 -m marimo run app/marimo_app.py --host 127.0.0.1 --port 7860
```
Untuk mode editor interaktif:
```powershell
py -3.10 -m marimo edit app/marimo_app.py
```
