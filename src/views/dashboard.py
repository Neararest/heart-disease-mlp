"""Halaman 1: Ringkasan performa model, SHAP global, deteksi skrining, dan riwayat sesi."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.charts import (
    buat_html_donut_deteksi,
    buat_html_ringkasan_sesi,
    buat_html_riwayat_skrining,
    buat_html_shap_global_bar,
    buat_strip_kpi,
    rapikan_html,
)
from src.layout import ambil_metrik_skrining_medis
from src.predictor import muat_csv_evaluasi
from src.state import navigasi_ke


def render_halaman_dashboard(
    df_eval: pd.DataFrame | None,
    metadata: dict[str, Any] | None,
) -> None:
    """Merender halaman Ringkasan dengan KPI Strip datar dan grid 2 kolom."""
    metrik = ambil_metrik_skrining_medis(df_eval, metadata)
    riwayat = st.session_state["riwayat_skrining"]

    st.markdown(
        buat_strip_kpi(
            [
                ("AUC-ROC Data Uji", f"{metrik['auc']:.4f}", "MLP Tuned (Focal Loss)"),
                (
                    "Recall Skrining (t = 0.37)",
                    f"{metrik['recall'] * 100:.2f}%",
                    f"{metrik['tp']:,} dari {metrik['tp'] + metrik['fn']:,} kasus",
                ),
                (
                    "Brier Score",
                    f"{metrik['brier']:.4f}",
                    f"Random Forest: {metrik['brier_rf']:.4f}",
                ),
                ("Observasi Uji (20%)", "49,203", "Prevalensi positif 5.46%"),
            ]
        ),
        unsafe_allow_html=True,
    )

    col_kiri, col_kanan = st.columns([1.45, 1], gap="medium")

    with col_kiri:
        with st.container(border=True):
            st.markdown(
                rapikan_html(
                    """
                    <div class="cs-card-head">
                      <div>
                        <div class="cs-card-title">Faktor Risiko Global (SHAP MLP Tuned)</div>
                        <div class="cs-card-sub">
                          Top 10 fitur berdasarkan Mean |SHAP| pada 1.000 sampel uji terstratifikasi
                        </div>
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            df_shap_mlp = muat_csv_evaluasi("shap_importance_mlp.csv")
            if df_shap_mlp is not None and len(df_shap_mlp) > 0:
                st.markdown(
                    buat_html_shap_global_bar(df_shap_mlp, jumlah_fitur=10),
                    unsafe_allow_html=True,
                )
            else:
                st.warning("Data peringkat SHAP global belum ditemukan.")

        st.markdown(buat_html_riwayat_skrining(riwayat), unsafe_allow_html=True)

    with col_kanan:
        st.markdown(
            buat_html_donut_deteksi(
                metrik, judul="Deteksi Skrining Medis (t = 0.37)"
            ),
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown(
                rapikan_html(
                    """
                    <div style="margin-bottom:8px;">
                      <div class="cs-card-title">Skrining Profil Pasien</div>
                      <div class="cs-card-sub">
                        Masukkan 38 fitur klinis CDC 2022 untuk menghitung indeks risiko
                        dan kontribusi faktor SHAP lokal.
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            st.button(
                "Buka Formulir Skrining",
                key="cta_buka_skrining",
                type="primary",
                width="stretch",
                on_click=navigasi_ke,
                args=("Skrining Pasien",),
            )

        st.markdown(buat_html_ringkasan_sesi(riwayat), unsafe_allow_html=True)
