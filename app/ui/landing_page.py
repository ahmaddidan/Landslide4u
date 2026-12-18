"""Standalone Landsense4u Landing Page with Endless-Looping HD Neural Terrain Video & Dual-Theme polish."""
from __future__ import annotations

import streamlit as st

from app.ui.charts import get_theme
from app.ui.navbar import navigate_to
from app.ui.registry import RECORD_BY_EXP
from app.ui.runtime_io import load_asset_data_uri

_HERO_VIDEO_HTML = """
<div class="hero-pano-shell" role="region" aria-label="Video looping panorama medan topografi wireframe dan deteksi longsor neural Landsense4u">
  <div class="hero-pano-frame">
    <video id="lsHeroVideo" class="hero-pano-video" autoplay loop muted playsinline preload="auto" aria-hidden="true"></video>
    <div class="hero-pano-vignette" aria-hidden="true"></div>
    <div class="hero-pano-pills" aria-hidden="true">
      <span>S2-OPT 12B</span>
      <span>ALOS-DEM &amp; SLOPE</span>
      <span>D4-TTA 8X</span>
      <span>SEGFORMER MIT-B2</span>
      <span>SSL4EO-S12</span>
    </div>
  </div>
  <div class="hero-pano-bar">
    <div class="hero-pano-left">
      <span class="hero-live-dot" id="lsLoopDot" aria-hidden="true"></span>
      <span class="hero-pano-cap">SENTINEL-2 MULTISPECTRAL (12B) + ALOS PALSAR TOPOGRAPHY -&gt; NEURAL SEGMENTATION CORE</span>
    </div>
    <div class="hero-pano-right">
      <span class="hero-pano-tag">LANDSLIDE4SENSE · 10M/PX</span>
      <button id="lsLoopToggle" type="button" class="hero-loop-btn" aria-pressed="false" aria-label="Jeda atau lanjutkan video latar">Pause Loop</button>
    </div>
  </div>
</div>
"""

_HERO_VIDEO_CSS = """
* { box-sizing: border-box; }
.hero-pano-shell {
  width: 100%;
  border-radius: 18px;
  overflow: hidden;
  border: 1px solid rgba(139, 92, 246, 0.30);
  background: #05060A;
  box-shadow: 0 16px 48px rgba(0, 0, 0, 0.55), 0 0 36px rgba(139, 92, 246, 0.14);
}
.hero-pano-frame {
  position: relative;
  width: 100%;
  height: clamp(235px, 32vw, 405px);
  overflow: hidden;
  background: #05060A;
}
.hero-pano-video {
  width: 100%;
  height: 100%;
  object-fit: cover;
  object-position: center 74%;
  display: block;
}
.hero-pano-vignette {
  position: absolute;
  inset: 0;
  background:
    linear-gradient(180deg, rgba(3, 3, 5, 0.34) 0%, rgba(3, 3, 5, 0.0) 24%, rgba(3, 3, 5, 0.0) 76%, rgba(5, 6, 10, 0.72) 100%),
    linear-gradient(90deg, rgba(3, 3, 5, 0.30) 0%, transparent 12%, transparent 88%, rgba(3, 3, 5, 0.30) 100%);
  pointer-events: none;
}
.hero-pano-pills {
  position: absolute;
  left: 16px;
  right: 16px;
  bottom: 14px;
  display: flex;
  justify-content: center;
  flex-wrap: wrap;
  gap: 8px;
  pointer-events: none;
}
.hero-pano-pills span {
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 10px;
  letter-spacing: 0.08em;
  color: #E2E2F0;
  background: rgba(10, 10, 18, 0.72);
  border: 1px solid rgba(167, 139, 250, 0.34);
  backdrop-filter: blur(6px);
  -webkit-backdrop-filter: blur(6px);
  padding: 4px 10px;
  border-radius: 999px;
}
.hero-pano-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  padding: 9px 15px;
  background: #08090F;
  border-top: 1px solid #1C1D2B;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 10.5px;
  letter-spacing: 0.04em;
  color: #9696A8;
}
.hero-pano-left,
.hero-pano-right {
  display: flex;
  align-items: center;
  gap: 9px;
  min-width: 0;
}
.hero-live-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #34D399;
  box-shadow: 0 0 8px rgba(52, 211, 153, 0.75);
  flex-shrink: 0;
}
.hero-live-dot.paused {
  background: #64748B;
  box-shadow: none;
}
.hero-pano-cap {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.hero-pano-tag {
  color: #FF8A65;
  font-weight: 600;
  white-space: nowrap;
}
.hero-loop-btn {
  cursor: pointer;
  background: #14141E;
  color: #F5F5F7;
  border: 1px solid #303044;
  border-radius: 6px;
  padding: 4px 10px;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 10px;
  min-height: 28px;
  white-space: nowrap;
  transition: border-color 140ms ease, background-color 140ms ease;
}
.hero-loop-btn:hover {
  border-color: #A78BFA;
  background: #1E1E2E;
}
.hero-loop-btn:focus-visible {
  outline: 2px solid #A78BFA;
  outline-offset: 2px;
}

/* Light ("White Studio") Mode */
.hero-pano-shell.light-mode {
  border-color: #D5DCE8;
  box-shadow: 0 12px 32px rgba(15, 17, 23, 0.10);
}
.hero-pano-shell.light-mode .hero-pano-bar {
  background: #F8F9FC;
  border-top-color: #E2E5EE;
  color: #52586A;
}
.hero-pano-shell.light-mode .hero-pano-tag {
  color: #C2410C;
}
.hero-pano-shell.light-mode .hero-loop-btn {
  background: #FFFFFF;
  color: #0F1117;
  border-color: #CBD2E0;
}
.hero-pano-shell.light-mode .hero-loop-btn:hover {
  border-color: #6D28D9;
  background: #F3F0FF;
}
@media (max-width: 680px) {
  .hero-pano-frame { height: 225px; }
  .hero-pano-cap { font-size: 9.5px; white-space: normal; }
  .hero-pano-pills { bottom: 10px; gap: 5px; }
  .hero-pano-pills span { font-size: 9px; padding: 3px 8px; }
}
"""

_HERO_VIDEO_JS = """
export default function (component) {
  const { data, parentElement } = component;
  const shell = parentElement.querySelector(".hero-pano-shell");
  const vid = parentElement.querySelector("#lsHeroVideo");
  const btn = parentElement.querySelector("#lsLoopToggle");
  const dot = parentElement.querySelector("#lsLoopDot");
  if (!vid || !btn) return;

  const isLight = Boolean(data && data.theme === "light");
  if (shell) shell.classList.toggle("light-mode", isLight);

  if (data && data.poster) {
    vid.poster = data.poster;
  }

  const relPath = (data && data.videoPath) ? data.videoPath : "app/static/landing_hero_loop.mp4?v=seamless2";
  const resolvedUrl = new URL(relPath, window.location.href).href;
  let blobUrl = null;
  let disposed = false;

  const setVideoSrc = (url) => {
    if (vid.getAttribute("data-src") !== url) {
      vid.setAttribute("data-src", url);
      vid.src = url;
    }
  };

  // Start streaming immediately for fast first paint, then swap seamlessly to in-memory Blob
  // so 16s -> 0s endless looping has 0ms HTTP re-request blink or stutter.
  setVideoSrc(resolvedUrl);
  fetch(resolvedUrl)
    .then((res) => (res.ok ? res.blob() : null))
    .then((blob) => {
      if (!blob || disposed) return;
      blobUrl = URL.createObjectURL(blob);
      const tCur = vid.currentTime || 0;
      const wasPlaying = !vid.paused;
      setVideoSrc(blobUrl);
      const restore = () => {
        try {
          if (tCur > 0 && tCur < (vid.duration || 15.5)) vid.currentTime = tCur;
        } catch (_) {}
        if (wasPlaying && !userPaused) tryPlay();
      };
      vid.addEventListener("loadedmetadata", restore, { once: true });
    })
    .catch(() => {});

  vid.muted = true;
  vid.loop = true;
  vid.playsInline = true;
  vid.setAttribute("muted", "");
  vid.setAttribute("playsinline", "");
  vid.setAttribute("loop", "");

  const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let userPaused = reduceMotion;

  const syncUi = () => {
    const isPaused = vid.paused || userPaused;
    btn.textContent = isPaused ? "Play Loop" : "Pause Loop";
    btn.setAttribute("aria-pressed", isPaused ? "true" : "false");
    if (dot) dot.classList.toggle("paused", isPaused);
  };

  const tryPlay = () => {
    if (userPaused) return;
    vid.muted = true;
    const p = vid.play();
    if (p && typeof p.then === "function") {
      p.then(syncUi).catch(syncUi);
    } else {
      syncUi();
    }
  };

  const onEnded = () => {
    if (!userPaused) {
      vid.currentTime = 0;
      tryPlay();
    }
  };

  const onVisibility = () => {
    if (!document.hidden && !userPaused && vid.paused) {
      tryPlay();
    }
  };

  const onToggle = () => {
    if (vid.paused) {
      userPaused = false;
      tryPlay();
    } else {
      userPaused = true;
      vid.pause();
      syncUi();
    }
  };

  vid.addEventListener("ended", onEnded);
  vid.addEventListener("play", syncUi);
  vid.addEventListener("pause", syncUi);
  btn.addEventListener("click", onToggle);
  document.addEventListener("visibilitychange", onVisibility);

  if (!userPaused) {
    tryPlay();
  } else {
    vid.pause();
    syncUi();
  }

  return () => {
    disposed = true;
    vid.removeEventListener("ended", onEnded);
    vid.removeEventListener("play", syncUi);
    vid.removeEventListener("pause", syncUi);
    btn.removeEventListener("click", onToggle);
    document.removeEventListener("visibilitychange", onVisibility);
    if (blobUrl) URL.revokeObjectURL(blobUrl);
  };
}
"""

_HERO_VIDEO_COMPONENT = (
    st.components.v2.component(
        "landsense4u_hero_video_loop",
        html=_HERO_VIDEO_HTML,
        css=_HERO_VIDEO_CSS,
        js=_HERO_VIDEO_JS,
    )
    if hasattr(st, "components") and hasattr(st.components, "v2")
    else None
)


def render_landing_page() -> None:
    theme = get_theme()
    is_light = theme == "light"
    land_bg = "#FFFFFF" if is_light else "#05070B"
    bg_uri = load_asset_data_uri("landing_bg_hero.jpg")

    # Standalone Landing Page: hides workspace sidebar & header chrome cleanly on Home.
    # In Dark Mode, softly blends the matching Neural Terrain backdrop behind the Hero title.
    dark_bg_rule = (
        f"""
        [data-testid="stMain"] {{
            background-color: transparent !important;
        }}
        [data-testid="stAppViewContainer"]::before {{
            content: "";
            position: fixed;
            inset: 0 0 auto 0;
            height: 760px;
            background-image:
                linear-gradient(180deg, rgba(5, 7, 11, 0.78) 0%, rgba(5, 7, 11, 0.54) 44%, rgba(5, 7, 11, 0.92) 82%, #05070B 100%),
                url("{bg_uri}");
            background-size: cover;
            background-position: center 42%;
            background-repeat: no-repeat;
            opacity: 0.42;
            pointer-events: none;
            z-index: 0;
        }}
        [data-testid="stAppViewContainer"] > * {{
            position: relative;
            z-index: 1;
        }}
        """
        if (not is_light and bg_uri)
        else ""
    )

    st.html(
        f"""
        <style>
            html, body, [data-testid="stAppViewContainer"], .stApp {{
                background-color: {land_bg} !important;
            }}
            {"" if (not is_light and bg_uri) else f'[data-testid="stMain"] {{ background-color: {land_bg} !important; }}'}
            {dark_bg_rule}
            header[data-testid="stHeader"],
            section[data-testid="stSidebar"],
            [data-testid="collapsedControl"],
            [data-testid="stSidebarCollapsedControl"],
            [data-testid="stExpandSidebarButton"],
            [data-testid="stSidebarExpandButton"],
            [data-testid="stSidebarCollapseButton"] {{
                display: none !important;
                visibility: hidden !important;
                pointer-events: none !important;
            }}
            .block-container {{
                padding-top: 1.75rem !important;
            }}
        </style>
        """
    )

    st.html(
        """
        <div class="ls-landing-hero">
            <h1 class="ls-hero-h1">
                Landsense4u<br/>
                <span class="muted">Segmentasi Longsor Multi-Spektral Citra Satelit</span>
            </h1>
            <p class="ls-hero-sub">
                fusi citra optik sentinel-2 (12 band) dan topografi alos palsar (slope &amp; dem)<br/>
                benchmark 9 konfigurasi x 3 seed (27 verified runs) pada u-net, resu-net, segformer &amp; ssl4eo-s12
            </p>
        </div>
        """
    )

    # Centered dual CTA row
    _, cta1, cta2, _ = st.columns([0.9, 1.6, 1.6, 0.9], gap="small")
    with cta1:
        st.button(
            "Open Live Lab ->",
            key="hero_cta_primary",
            width="stretch",
            on_click=navigate_to,
            args=("Live Lab",),
        )
    with cta2:
        st.button(
            "Explore 27-Run Benchmark",
            key="hero_cta_secondary",
            width="stretch",
            on_click=navigate_to,
            args=("Benchmark",),
        )

    # Endless-Looping HD Neural Landslide Terrain Video Showcase (with instant poster fallback)
    if _HERO_VIDEO_COMPONENT is not None:
        _HERO_VIDEO_COMPONENT(
            key=f"hero_video_loop_{theme}",
            data={
                "theme": theme,
                "videoPath": "app/static/landing_hero_loop.mp4?v=seamless2",
                "poster": bg_uri,
            },
        )
    elif bg_uri:
        st.html(
            f"""
            <div class="ls-hero-panorama">
                <div class="ls-hero-pano-frame">
                    <img class="ls-hero-pano-img" src="{bg_uri}" alt="Landsense4u Multi-Spectral Satellite Landslide Segmentation Terrain" />
                </div>
            </div>
            """
        )

    # 4 Verified real metrics ticker
    st.html(
        """
        <div class="ls-ticker-grid">
            <div class="ls-ticker-cell">
                <div class="ls-ticker-k">Verified Training Runs</div>
                <div class="ls-ticker-v">27 Runs</div>
                <div class="ls-ticker-sub">9 konfigurasi x 3 seed (42, 123, 2024)</div>
            </div>
            <div class="ls-ticker-cell">
                <div class="ls-ticker-k">Top Single Model (E3)</div>
                <div class="ls-ticker-v accent-violet">0.6637</div>
                <div class="ls-ticker-sub">+/- 0.0208 mean · peak s42: 0.6877</div>
            </div>
            <div class="ls-ticker-cell">
                <div class="ls-ticker-k">Soft-Voting Ensemble</div>
                <div class="ls-ticker-v accent-peach">0.6896</div>
                <div class="ls-ticker-sub">Top-3 mixed 14+17ch · Recall 0.7769</div>
            </div>
            <div class="ls-ticker-cell">
                <div class="ls-ticker-k">Blind TestData Footprint</div>
                <div class="ls-ticker-v">13.11M px</div>
                <div class="ls-ticker-sub">800 patch uji · 10m/px · rasio 52:1</div>
            </div>
        </div>
        """
    )

    # 4 Architecture Families launcher
    st.html(
        """
        <div class="ls-section-head">
            <h2>4 Architecture Families · Landslide4Sense Benchmark</h2>
            <span>Pilih arsitektur untuk meninjau Layer Tree, stabilitas 3-seed, dan prediksi visual</span>
        </div>
        """
    )

    families = [
        ("e3_smp_segformer_mitb2", "Transfer Learning · ImageNet-1K", "SegFormer MiT-B2 (E3 / E6)", "Mean F1 0.6637 · 24.76M · 28.03 ms", "16 blok Mix Transformer dengan Efficient Self-Attention (R=[8,4,2,1]) dan All-MLP decoder. Peringkat #1 Pixel F1."),
        ("e2_resunet", "From Scratch CNN · Pareto Sweet Spot", "ResU-Net (E2 / E5 / A1 / A2)", "Mean F1 0.6522 · 8.12M · 6.92 ms", "Residual encoder-decoder 4-tahap dengan 1x1 shortcut dan Dropout2d(0.1). 4.05x lebih cepat dari E3 dengan Mean Recall tertinggi."),
        ("e7_torchgeo_ssl4eo_spectral17", "Transfer Learning · Geospatial SSL", "TorchGeo SSL4EO-S12 (E4 / E7)", "Patch F1 0.8948 · 32.58M · 13.68 ms", "ResNet-50 pretrained MoCo v2 pada ~3 juta citra Sentinel-2 (skip B8A). Cross-seed variance paling ketat (+/-0.0044)."),
        ("e1_unet", "From Scratch CNN · Fastest Baseline", "Baseline U-Net (E1)", "Mean F1 0.6233 · 7.77M · 4.24 ms", "Baseline simetris 4-tahap DoubleConv(3x3) (29.7 MiB) sebagai acuan kontribusi residual & Transfer Learning."),
    ]
    cols = st.columns(4, gap="small")
    for col, (ek, kicker, title, meta, desc) in zip(cols, families):
        with col:
            st.html(
                f"""
                <div class="ls-fam-card">
                    <div class="ls-fam-kicker">{kicker}</div>
                    <div class="ls-fam-title">{title}</div>
                    <div class="ls-fam-meta">{meta}</div>
                    <p class="ls-fam-desc">{desc}</p>
                </div>
                """
            )
            st.button(
                f"Inspect {RECORD_BY_EXP[ek]['Code']} Model",
                key=f"landing_open_{ek}",
                width="stretch",
                on_click=navigate_to,
                args=("Model Explorer", ek),
            )
