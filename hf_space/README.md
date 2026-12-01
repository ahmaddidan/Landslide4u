---
title: Landslide4Sense Semantic Segmentation
emoji: 🛰️
colorFrom: teal
colorTo: blue
sdk: streamlit
sdk_version: 1.41.1
app_file: app/streamlit_app.py
pinned: false
license: mit
---

# 🛰️ Landslide4Sense — Satellite Landslide Detection AI

Interactive semantic segmentation web app for pixel-level landslide detection from multi-channel satellite imagery (**Sentinel-2 + ALOS PALSAR Slope & DEM**), built with PyTorch & Streamlit.

### Supported Models
1. **U-Net** (4-level baseline from scratch)
2. **ResU-Net** (4-level Residual U-Net from scratch)
3. **SMP Transfer Learning** (`SegFormer` + `MiT-B2` Mix Transformer, plus `UnetPlusPlus + ResNet34`)
4. **TorchGeo Geospatial Transfer Learning** (`ResNet50 SSL4EO-S12` Sentinel-2 pretrained encoder + U-Net decoder)

### Key Features
- Multi-band spectral & topographic inspection (RGB, False Color NIR-R-G, NDVI, BSI, DEM, Slope)
- **Test-Time Augmentation (TTA)** (`4x` / `8x` D4 dihedral ensemble)
- **Probability Heatmap** & **Spatial Error Analysis Map (TP=Green, FP=Red, FN=Yellow)**
- Automatic **Affected Landslide Area Calculator** ($\text{m}^2$ & Hectares)
- **Side-by-Side 2-Model Comparison**
