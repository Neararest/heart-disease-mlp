"""Halaman 1: Ringkasan SHAP global, cakupan deteksi skrining, CTA, dan riwayat sesi."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.charts import (
    buat_html_donut_deteksi,
    buat_html_ringkasan_sesi,
    buat_html_riwayat_skrining,
    buat_html_shap_bars,
    rapikan_html,
)
from src.layout import ambil_metrik_skrining_medis
from src.predictor import muat_csv_evaluasi
from src.state import bersihkan_riwayat_skrining, navigasi_ke


def render_halaman_dashboard(
    df_eval: pd.DataFrame | None,
    metadata: dict[str, Any] | None,
) -> None:
    """Merender halaman Ringkasan terstruktur langsung di bawah sticky KPI + tabs."""
    metrik = ambil_metrik_skrining_medis(df_eval, metadata)
    riwayat = st.session_state["riwayat_skrining"]

    col_kiri, col_kanan = st.columns([1.45, 1], gap="medium")

    with col_kiri:
        with st.container(border=True):
            st.markdown(
                rapikan_html(
                    """
                    <div class="cs-panel-head">
                      <div>
                        <div class="cs-title">Sepuluh Faktor Risiko Terkuat</div>
                        <div class="cs-sub">
                          Peringkat Mean |SHAP| MLP Tuned pada 1.000 sampel uji terstratifikasi
                        </div>
                      </div>
                      <span class="cs-chip">GradientExplainer</span>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            df_shap_mlp = muat_csv_evaluasi("shap_importance_mlp.csv")
            if df_shap_mlp is not None and len(df_shap_mlp) > 0:
                st.markdown(
                    buat_html_shap_bars(df_shap_mlp, jumlah=10, ambang_dominan=0.020),
                    unsafe_allow_html=True,
                )
            else:
                st.warning("Data peringkat SHAP global belum ditemukan.")

        st.markdown(buat_html_riwayat_skrining(riwayat), unsafe_allow_html=True)
        if riwayat:
            st.button(
                "Bersihkan Riwayat Sesi",
                key="btn_bersihkan_riwayat",
                type="secondary",
                on_click=bersihkan_riwayat_skrining,
            )

    with col_kanan:
        with st.container(border=True):
            st.markdown(
                rapikan_html(
                    """
                    <div class="cs-panel-head" style="margin-bottom:10px;">
                      <div>
                        <div class="cs-title">Skrining Profil Pasien</div>
                        <div class="cs-sub">
                          38 indikator klinis CDC 2022 · 3 profil uji cepat tersedia
                        </div>
                      </div>
                      <span class="cs-chip">MLP Tuned</span>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            st.button(
                "Mulai Skrining Pasien",
                key="cta_buka_skrining",
                type="primary",
                width="stretch",
                on_click=navigasi_ke,
                args=("Skrining Pasien",),
            )

        st.markdown(
            buat_html_donut_deteksi(metrik, judul="Cakupan Deteksi Ambang 0.37"),
            unsafe_allow_html=True,
        )
        st.markdown(buat_html_ringkasan_sesi(riwayat), unsafe_allow_html=True)
