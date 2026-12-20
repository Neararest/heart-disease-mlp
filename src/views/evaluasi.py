"""Halaman 3: Evaluasi Model pada 20 persen data uji murni dan galeri grafik."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.charts import (
    buat_html_ringkasan_kalibrasi,
    buat_tabel_html_publikasi,
    rapikan_html,
)
from src.layout import (
    CM_EVALUASI_3_TITIK,
    ambil_metrik_skrining_medis,
    tampilkan_gambar_aman,
)
from src.predictor import FIGURES_DIR


def render_halaman_evaluasi(
    df_eval: pd.DataFrame | None,
    metadata: dict[str, Any] | None,
) -> None:
    """Merender halaman Evaluasi Model pada 49,203 observasi uji hold-out."""
    metrik = ambil_metrik_skrining_medis(df_eval, metadata)

    with st.container(border=True):
        st.markdown(
            rapikan_html(
                f"""
                <div class="cs-panel-head">
                  <div>
                    <div class="cs-title">Perbandingan Evaluasi pada Data Uji Hold-out</div>
                    <div class="cs-sub">
                      Ambang dari 5-Fold OOF CV data latih; baris sorotan adalah mode Skrining Medis ambang 0.37
                    </div>
                  </div>
                  <span class="cs-chip">PR-AUC {metrik['pr_auc']:.4f}</span>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        if df_eval is not None and len(df_eval) > 0:
            df_tampil = df_eval.rename(
                columns={"Model_Skenario": "Skenario Model", "Brier_Score": "Brier Score"}
            )
            kolom_angka = [
                "Threshold", "Accuracy", "Precision", "Recall",
                "F1-Score", "AUC-ROC", "PR-AUC", "Brier Score",
            ]
            indeks_sorot = {
                i
                for i, nama in enumerate(df_tampil["Skenario Model"])
                if "MLP Tuned" in str(nama) and "Skrining Medis" in str(nama)
            }
            st.markdown(
                buat_tabel_html_publikasi(
                    df_tampil,
                    kolom_angka=kolom_angka,
                    indeks_sorotan=indeks_sorot,
                    format_desimal={"Threshold": "{:.2f}"},
                ),
                unsafe_allow_html=True,
            )
        else:
            st.warning("Data tabel evaluasi akhir belum tersedia.")

    g1, g2 = st.columns(2, gap="medium")
    with g1:
        with st.container(border=True, height="stretch"):
            st.markdown(
                '<div class="cs-panel-head"><div class="cs-title">Learning Curve MLP Tuned</div>'
                '<span class="cs-chip">Focal Loss</span></div>',
                unsafe_allow_html=True,
            )
            tampilkan_gambar_aman(
                FIGURES_DIR / "13_mlp_final_learning_curve.png",
                "Kurva Focal Loss dan AUC-ROC pada pembagian internal 90:10 dengan EarlyStopping.",
            )
    with g2:
        with st.container(border=True, height="stretch"):
            st.markdown(
                '<div class="cs-panel-head"><div class="cs-title">Kurva ROC dan Precision-Recall</div>'
                '<span class="cs-chip">MLP vs RF</span></div>',
                unsafe_allow_html=True,
            )
            tampilkan_gambar_aman(
                FIGURES_DIR / "14_final_roc_pr_curves.png",
                "Daya diskriminasi global dan kinerja kelas minoritas antara MLP Tuned dan Random Forest.",
            )

    with st.container(border=True):
        st.markdown(
            rapikan_html(
                """
                <div class="cs-panel-head">
                  <div>
                    <div class="cs-title">Confusion Matrix pada Tiga Titik Operasi</div>
                    <div class="cs-sub">
                      TN, FP, FN, dan TP pada 49,203 data uji untuk ambang 0.49, 0.37, dan 0.70
                    </div>
                  </div>
                  <span class="cs-chip">49,203 data uji</span>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        tampilkan_gambar_aman(
            FIGURES_DIR / "15_final_confusion_matrices.png",
            "Perbandingan sensitivitas deteksi kasus positif terhadap alarm positif semu pada 20 persen data uji.",
        )

    g3_kiri, g3_kanan = st.columns([0.95, 1.05], gap="medium")
    with g3_kiri:
        with st.container(border=True, height="stretch"):
            st.markdown(
                rapikan_html(
                    """
                    <div class="cs-panel-head">
                      <div>
                        <div class="cs-title">Kurva Kalibrasi Probabilitas</div>
                        <div class="cs-sub">Kesesuaian probabilitas prediksi MLP Tuned dan Random Forest</div>
                      </div>
                      <span class="cs-chip">Reliability</span>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            tampilkan_gambar_aman(
                FIGURES_DIR / "16_final_calibration_curve.png",
                "Kesesuaian probabilitas prediksi terhadap fraksi positif aktual.",
            )
    with g3_kanan:
        with st.container(border=True, height="stretch"):
            st.markdown(
                buat_html_ringkasan_kalibrasi(
                    metrik_kalibrasi=CM_EVALUASI_3_TITIK,
                    brier_mlp=metrik["brier"],
                    brier_rf=metrik["brier_rf"],
                ),
                unsafe_allow_html=True,
            )
