"""Halaman 3: Evaluasi Model — KPI, Tabel 20% Data Uji, & Galeri 3 Baris Simetris."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.charts import (
    buat_html_ringkasan_kalibrasi,
    buat_kartu_kpi_dashboard,
    buat_tabel_html_publikasi,
    rapikan_html,
)
from src.layout import (
    CM_EVALUASI_3_TITIK,
    SVG_KPI_PULSE,
    SVG_KPI_SHIELD,
    SVG_KPI_TARGET,
    SVG_KPI_TREND,
    ambil_metrik_skrining_medis,
    tampilkan_gambar_aman,
)
from src.predictor import FIGURES_DIR


def render_halaman_evaluasi(
    df_eval: pd.DataFrame | None,
    metadata: dict[str, Any] | None,
) -> None:
    """Halaman 3: 4 KPI Berikon Pastel, Tabel Bersih, & Galeri 3 Baris Simetris."""
    metrik = ambil_metrik_skrining_medis(df_eval, metadata)
    selisih_auc = metrik["auc_opt"] - metrik["auc_rf"]

    # Baris 1: 4 Kartu KPI Berikon Lingkaran Pastel (seragam dengan Dashboard)
    k1, k2, k3, k4 = st.columns(4, gap="small")
    kartu_eval = [
        (
            f"{metrik['auc']:.4f}",
            "AUC-ROC (MLP Tuned)",
            "#FEF3C7",
            "#D97706",
            SVG_KPI_PULSE,
            f"Selisih {selisih_auc:+.4f} vs Random Forest",
        ),
        (
            f"{metrik['pr_auc']:.4f}",
            "PR-AUC (Kelas Minoritas)",
            "#EEF2FF",
            "#4F46E5",
            SVG_KPI_TARGET,
            "Prevalensi positif uji: 5.46%",
        ),
        (
            f"{metrik['brier']:.4f}",
            "Brier Score (Kalibrasi)",
            "#D1FAE5",
            "#059669",
            SVG_KPI_TREND,
            f"Random Forest pembanding: {metrik['brier_rf']:.4f}",
        ),
        (
            f"{metrik['recall'] * 100:.2f}%",
            "Recall Skrining (t = 0.37)",
            "#DBEAFE",
            "#1A56F0",
            SVG_KPI_SHIELD,
            f"{metrik['tp']:,} dari {metrik['tp'] + metrik['fn']:,} kasus terdeteksi",
        ),
    ]
    for kol, (angka, judul, bg_ic, wrn_ic, svg_ic, ket) in zip(
        (k1, k2, k3, k4), kartu_eval, strict=True
    ):
        with kol:
            st.markdown(
                buat_kartu_kpi_dashboard(
                    angka, judul, bg_ic, wrn_ic, svg_ic, keterangan=ket
                ),
                unsafe_allow_html=True,
            )

    # Baris 2: Tabel Perbandingan Evaluasi Data Uji (Full Width, header bersih)
    with st.container(border=True):
        st.markdown(
            rapikan_html(
                """
                <div class="card-header-clean" style="margin-bottom:4px;">
                  <div>
                    <div class="card-title">Tabel Perbandingan Evaluasi 20% Data Uji</div>
                    <div class="card-sub">
                      Seluruh ambang batas dikunci dari 5-Fold OOF CV; mode Skrining Medis (t = 0.37)
                    </div>
                  </div>
                  <span class="pill-meta">final_test_evaluation.csv</span>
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
            st.warning("File `outputs/logs/final_test_evaluation.csv` tidak ditemukan.")

    # Galeri Grafik 3 Baris 100% Simetris & Proporsional:
    # Baris 1 (2 kolom rasio aspek serupa, equal height)
    g1, g2 = st.columns(2, gap="small")
    with g1:
        with st.container(border=True, height="stretch"):
            st.markdown(
                '<div class="card-title" style="font-size:14.5px; margin-bottom:4px;">'
                "Learning Curve Pelatihan MLP Tuned</div>",
                unsafe_allow_html=True,
            )
            tampilkan_gambar_aman(
                FIGURES_DIR / "13_mlp_final_learning_curve.png",
                "Kurva loss dan AUC-ROC pada split internal terstratifikasi 90:10 dengan EarlyStopping terkunci.",
            )
    with g2:
        with st.container(border=True, height="stretch"):
            st.markdown(
                '<div class="card-title" style="font-size:14.5px; margin-bottom:4px;">'
                "Perbandingan Kurva ROC dan Precision-Recall</div>",
                unsafe_allow_html=True,
            )
            tampilkan_gambar_aman(
                FIGURES_DIR / "14_final_roc_pr_curves.png",
                "Evaluasi daya diskriminasi global (ROC) dan kelas minoritas (PR) MLP Tuned vs Random Forest.",
            )

    # Baris 2 (Full-Width dengan pembatas lebar 960px terpusat agar tajam di monitor lebar)
    with st.container(border=True):
        st.markdown(
            rapikan_html(
                """
                <div class="card-header-clean" style="margin-bottom:4px;">
                  <div>
                    <div class="card-title" style="font-size:14.5px;">
                      Confusion Matrix 3 Titik Operasi Terkunci
                    </div>
                    <div class="card-sub">
                      Distribusi TN, FP, FN, dan TP pada ambang Optimal F1 (0.49), Skrining Medis (0.37), dan Random Forest (0.70)
                    </div>
                  </div>
                  <span class="pill-meta">49,203 Observasi</span>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        tampilkan_gambar_aman(
            FIGURES_DIR / "15_final_confusion_matrices.png",
            "Perbandingan sensitivitas deteksi kasus positif (TP) terhadap false positive (FP) di 20% data uji.",
            container_key="img_cm_wrap",
        )

    # Baris 3 (Reliability Diagram proporsional di kiri + Ringkasan Kalibrasi sejajar tepi bawah di kanan)
    g3_kiri, g3_kanan = st.columns([0.92, 1], gap="small")
    with g3_kiri:
        with st.container(border=True, height="stretch"):
            st.markdown(
                rapikan_html(
                    """
                    <div class="card-header-clean" style="margin-bottom:4px;">
                      <div>
                        <div class="card-title" style="font-size:14.5px;">
                          Reliability Diagram (Kalibrasi Probabilitas)
                        </div>
                        <div class="card-sub">
                          Perbandingan kalibrasi probabilitas MLP Tuned vs Random Forest pada 20% data uji
                        </div>
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            tampilkan_gambar_aman(
                FIGURES_DIR / "16_final_calibration_curve.png",
                "Kesesuaian probabilitas prediksi terhadap fraksi positif aktual pada 20% data uji.",
                container_key="img_cal_wrap",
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
