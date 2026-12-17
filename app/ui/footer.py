"""Reusable Author & Academic Project Credits footer (ITERA Teknik Geofisika)."""
from __future__ import annotations

import streamlit as st


def render_author_footer() -> None:
    """Renders the academic project credits and author contact card at the bottom of every page."""
    st.html(
        """
        <div class="ls-footer" role="contentinfo" aria-label="Author and Academic Project Details">
            <div class="ls-footer-top">
                <div class="ls-footer-id">
                    <div class="ls-footer-kicker">AUTHOR &amp; ACADEMIC PROJECT CREDITS</div>
                    <div class="ls-footer-name">Ahmad Didane Setyawan Putra</div>
                    <div class="ls-footer-meta">
                        <span class="ls-footer-chip">NIM 123120094</span>
                        <span class="ls-footer-chip accent">Teknik Geofisika · ITERA</span>
                        <span class="ls-footer-chip">Deep Learning Final Project</span>
                    </div>
                    <p class="ls-footer-desc">
                        Proyek <strong>Landsense4u</strong> ini dikembangkan sebagai Tugas Akhir Mata Kuliah
                        <strong>Deep Learning</strong> di Program Studi <strong>Teknik Geofisika, Institut Teknologi Sumatera (ITERA)</strong>.
                        Fokus riset mencakup segmentasi semantik area tanah longsor berbasis citra multispektral Sentinel-2
                        dan topografi ALOS PALSAR melalui benchmark 9 konfigurasi x 3 seed (27 run terverifikasi)
                        dengan evaluasi blind TestData bebas kebocoran data.
                    </p>
                </div>
                <div class="ls-footer-contact">
                    <div class="ls-footer-ck">CONTACT &amp; REPOSITORY</div>
                    <a class="ls-footer-link primary" href="mailto:ahmad.123120094@student.itera.ac.id">
                        <span class="ls-fl-lbl">Email</span>
                        <span class="ls-fl-val">ahmad.123120094@student.itera.ac.id</span>
                    </a>
                    <a class="ls-footer-link" href="https://github.com/ahmaddidan/Landslide4u" target="_blank" rel="noopener noreferrer">
                        <span class="ls-fl-lbl">GitHub</span>
                        <span class="ls-fl-val">ahmaddidan/Landslide4u</span>
                    </a>
                    <a class="ls-footer-link" href="https://huggingface.co/ahmaddidan/landslide4u-models" target="_blank" rel="noopener noreferrer">
                        <span class="ls-fl-lbl">Model Hub</span>
                        <span class="ls-fl-val">ahmaddidan/landslide4u-models</span>
                    </a>
                </div>
            </div>
            <div class="ls-footer-bottom">
                <span>Landsense4u · Multi-Spectral Satellite Landslide Segmentation Workbench</span>
                <span>Institut Teknologi Sumatera (ITERA) · Teknik Geofisika · Landslide4Sense Benchmark (IEEE TGRS 2022)</span>
            </div>
        </div>
        """
    )
