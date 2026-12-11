"""Halaman 1: Dashboard Cardiovascular — KPI, SHAP Global, Donut Deteksi, & Riwayat."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.charts import (
    buat_html_donut_deteksi,
    buat_html_pill_bar_shap,
    buat_html_ringkasan_sesi,
    buat_html_riwayat_skrining,
    buat_kartu_kpi_dashboard,
    rapikan_html,
)
from src.layout import (
    SVG_CTA_PULSE,
    SVG_KPI_PULSE,
    SVG_KPI_SHIELD,
    SVG_KPI_TREND,
    SVG_KPI_USERS,
    ambil_metrik_skrining_medis,
)
from src.predictor import muat_csv_evaluasi
from src.state import navigasi_ke


def render_halaman_dashboard(
    df_eval: pd.DataFrame | None,
    metadata: dict[str, Any] | None,
) -> None:
    """Halaman 1: Baris KPI Full-Width Berikon Pastel + Grid 2 Kolom Seimbang."""
    metrik = ambil_metrik_skrining_medis(df_eval, metadata)
    riwayat = st.session_state["riwayat_skrining"]

    # Baris 1: 4 Kartu KPI Full-Width Berikon Lingkaran Pastel (Utuh Tanpa Terpotong)
    k1, k2, k3, k4 = st.columns(4, gap="small")
    kartu_kpi = [
        (f"{metrik['auc']:.4f}", "AUC-ROC Uji", "#FEF3C7", "#D97706", SVG_KPI_PULSE),
        (
            f"{metrik['recall'] * 100:.2f}%",
            "Recall Skrining (t=0.37)",
            "#DBEAFE",
            "#1A56F0",
            SVG_KPI_SHIELD,
        ),
        (f"{metrik['brier']:.4f}", "Brier Score", "#D1FAE5", "#059669", SVG_KPI_TREND),
        ("49,203", "Data Uji (20%)", "#FFE4E6", "#E11D48", SVG_KPI_USERS),
    ]
    for kol, (nilai, label, bg_ic, wrn_ic, svg_ic) in zip(
        (k1, k2, k3, k4), kartu_kpi, strict=True
    ):
        with kol:
            st.markdown(
                buat_kartu_kpi_dashboard(nilai, label, bg_ic, wrn_ic, svg_ic),
                unsafe_allow_html=True,
            )

    # Baris 2: Grid 2 Kolom Seimbang ([1.65, 1])
    col_kiri, col_kanan = st.columns([1.65, 1], gap="medium")

    with col_kiri:
        # Kartu Grafik Faktor Risiko Global (SHAP) — MLP Tuned
        with st.container(border=True):
            st.markdown(
                rapikan_html(
                    """
                    <div class="card-header-clean" style="margin-bottom:4px;">
                      <div>
                        <div class="card-title">Faktor Risiko Global (SHAP) — MLP Tuned</div>
                        <div class="card-sub">
                          Top 12 fitur paling berpengaruh berdasarkan Mean |SHAP| pada 1.000 sampel uji
                        </div>
                      </div>
                      <span class="pill-meta">MLP Tuned</span>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            df_shap_mlp = muat_csv_evaluasi("shap_importance_mlp.csv")
            if df_shap_mlp is not None and len(df_shap_mlp) > 0:
                st.markdown(
                    buat_html_pill_bar_shap(df_shap_mlp, jumlah_fitur=12),
                    unsafe_allow_html=True,
                )
            else:
                st.warning(
                    "File `outputs/logs/shap_importance_mlp.csv` tidak ditemukan."
                )

        # Kartu Rincian & Riwayat Hasil Skrining Pasien (Stretch penuh sejajar kolom kanan)
        with st.container(border=False, height="stretch"):
            st.markdown(
                buat_html_riwayat_skrining(riwayat),
                unsafe_allow_html=True,
            )

    with col_kanan:
        # Kartu 1: Performa Skrining Medis (t = 0.37)
        st.markdown(
            buat_html_donut_deteksi(
                metrik, judul="Performa Skrining Medis (Threshold = 0.37)"
            ),
            unsafe_allow_html=True,
        )

        # Kartu 2: CTA Biru (#1A56F0) + Tombol Putih Penuh
        with st.container(key="cta_biru_card"):
            st.markdown(
                rapikan_html(
                    f"""
                    <div style="margin-bottom:0;">
                      <div style="width:34px; height:34px; border-radius:9px;
                                  background:rgba(255,255,255,0.16); display:flex;
                                  align-items:center; justify-content:center; margin-bottom:10px;">
                        {SVG_CTA_PULSE}
                      </div>
                      <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:15.5px;
                                  font-weight:700; line-height:1.3; color:#FFFFFF; margin-bottom:4px;">
                        Mulai Skrining Pasien
                      </div>
                      <div style="font-size:12.5px; color:rgba(255,255,255,0.86); line-height:1.5;">
                        Evaluasi profil 38 fitur klinis CDC 2022 beserta penjelasan SHAP lokal.
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            st.button(
                "Buka Halaman Skrining",
                key="cta_buka_skrining",
                width="stretch",
                on_click=navigasi_ke,
                args=("Skrining Pasien",),
            )

        # Kartu 3: Ringkasan Sesi Skrining (Stretch penuh sejajar tepi bawah kolom kiri)
        with st.container(border=False, height="stretch"):
            st.markdown(
                buat_html_ringkasan_sesi(riwayat),
                unsafe_allow_html=True,
            )
