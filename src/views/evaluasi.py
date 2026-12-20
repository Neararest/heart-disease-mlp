"""Halaman 3: Evaluasi Model (metrik 20% data uji, tabel perbandingan, dan galeri grafik)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.charts import (
    buat_html_ringkasan_kalibrasi,
    buat_strip_kpi,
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
    """Merender halaman Evaluasi Model pada 20% data uji murni (49,203 observasi)."""
    metrik = ambil_metrik_skrining_medis(df_eval, metadata)
    selisih_auc = metrik["auc_opt"] - metrik["auc_rf"]

    st.markdown(
        buat_strip_kpi(
            [
                (
                    "AUC-ROC (MLP Tuned)",
                    f"{metrik['auc']:.4f}",
                    f"Selisih {selisih_auc:+.4f} vs Random Forest",
                ),
                (
                    "PR-AUC (Kelas Minoritas)",
                    f"{metrik['pr_auc']:.4f}",
                    "Prevalensi positif uji 5.46%",
                ),
                (
                    "Brier Score (Kalibrasi)",
                    f"{metrik['brier']:.4f}",
                    f"Random Forest: {metrik['brier_rf']:.4f}",
                ),
                (
                    "Recall Skrining (t = 0.37)",
                    f"{metrik['recall'] * 100:.2f}%",
                    f"{metrik['tp']:,} dari {metrik['tp'] + metrik['fn']:,} kasus terdeteksi",
                ),
            ]
        ),
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            rapikan_html(
                """
                <div class="cs-card-head">
                  <div>
                    <div class="cs-card-title">Perbandingan Evaluasi pada 20% Data Uji</div>
                    <div class="cs-card-sub">
                      Ambang batas berasal dari 5-Fold OOF CV data latih; baris disorot menunjukkan mode Skrining Medis (t = 0.37)
                    </div>
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        if df_eval is not None and len(df_eval) > 0:
            df_tampil = df_eval.rename(
                columns={
                    "Model_Skenario": "Skenario Model",
                    "Brier_Score": "Brier Score",
                }
            )
            kolom_angka = [
                "Threshold",
                "Accuracy",
                "Precision",
                "Recall",
                "F1-Score",
                "AUC-ROC",
                "PR-AUC",
                "Brier Score",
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
        with st.container(border=True):
            st.markdown(
                '<div class="cs-card-title" style="margin-bottom:8px;">'
                "Learning Curve MLP Tuned</div>",
                unsafe_allow_html=True,
            )
            tampilkan_gambar_aman(
                FIGURES_DIR / "13_mlp_final_learning_curve.png",
                "Kurva Focal Loss dan AUC-ROC pada split internal 90:10 dengan EarlyStopping.",
            )
    with g2:
        with st.container(border=True):
            st.markdown(
                '<div class="cs-card-title" style="margin-bottom:8px;">'
                "Kurva ROC dan Precision-Recall</div>",
                unsafe_allow_html=True,
            )
            tampilkan_gambar_aman(
                FIGURES_DIR / "14_final_roc_pr_curves.png",
                "Daya diskriminasi global (ROC) dan kelas minoritas (PR) MLP Tuned vs Random Forest.",
            )

    with st.container(border=True):
        st.markdown(
            rapikan_html(
                """
                <div class="cs-card-head">
                  <div>
                    <div class="cs-card-title">Confusion Matrix pada 3 Titik Operasi (49,203 Data Uji)</div>
                    <div class="cs-card-sub">
                      Perbandingan TN, FP, FN, dan TP pada ambang Optimal F1 (0.49), Skrining Medis (0.37), dan Random Forest (0.70)
                    </div>
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        tampilkan_gambar_aman(
            FIGURES_DIR / "15_final_confusion_matrices.png",
            "Sensitivitas deteksi kasus positif (TP) terhadap alarm palsu (FP) pada 20% data uji.",
        )

    g3_kiri, g3_kanan = st.columns([0.95, 1.05], gap="medium")
    with g3_kiri:
        with st.container(border=True):
            st.markdown(
                rapikan_html(
                    """
                    <div class="cs-card-head">
                      <div>
                        <div class="cs-card-title">Reliability Diagram (Kalibrasi Probabilitas)</div>
                        <div class="cs-card-sub">
                          Perbandingan kalibrasi MLP Tuned vs Random Forest pada 20% data uji
                        </div>
                      </div>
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
        with st.container(border=True):
            st.markdown(
                buat_html_ringkasan_kalibrasi(
                    metrik_kalibrasi=CM_EVALUASI_3_TITIK,
                    brier_mlp=metrik["brier"],
                    brier_rf=metrik["brier_rf"],
                ),
                unsafe_allow_html=True,
            )
