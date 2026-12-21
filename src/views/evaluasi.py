"""Halaman 3: Evaluasi Model, metrik hold-out 20 persen, tabel, dan galeri grafik."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.charts import (
    buat_altair_confusion_matrix,
    buat_altair_evaluasi_metrik,
    buat_html_ringkasan_kalibrasi,
    buat_tabel_html_publikasi,
    rapikan_html,
)
from src.layout import (
    CM_EVALUASI_3_TITIK,
    ambil_metrik_skrining_medis,
    render_page_header,
    tampilkan_gambar_aman,
)
from src.predictor import FIGURES_DIR


def render_halaman_evaluasi(
    df_eval: pd.DataFrame | None,
    metadata: dict[str, Any] | None,
) -> None:
    """Merender halaman Evaluasi Model pada 49,203 observasi uji hold-out."""
    metrik = ambil_metrik_skrining_medis(df_eval, metadata)
    selisih_auc = metrik["auc_opt"] - metrik["auc_rf"]

    render_page_header(
        "Evaluasi Model Hold-out",
        "Kinerja akhir MLP Tuned dibanding Random Forest pada 49,203 observasi uji murni tanpa SMOTE.",
        tag="20% Data Uji",
    )

    st.markdown(
        rapikan_html(
            f"""
            <div class="cs-metric-grid">
              <div class="cs-metric-card">
                <div class="cs-metric-k">AUC-ROC MLP Tuned</div>
                <div class="cs-metric-v">{metrik['auc']:.4f}</div>
                <div class="cs-metric-m">Selisih {selisih_auc:+.4f} vs Random Forest</div>
              </div>
              <div class="cs-metric-card">
                <div class="cs-metric-k">PR-AUC Kelas Minoritas</div>
                <div class="cs-metric-v">{metrik['pr_auc']:.4f}</div>
                <div class="cs-metric-m">Prevalensi positif uji 5.46%</div>
              </div>
              <div class="cs-metric-card">
                <div class="cs-metric-k">Brier Score Kalibrasi</div>
                <div class="cs-metric-v">{metrik['brier']:.4f}</div>
                <div class="cs-metric-m">Random Forest di angka {metrik['brier_rf']:.4f}</div>
              </div>
              <div class="cs-metric-card" style="background:#ECFDF5; border-color:#A7F3D0;">
                <div class="cs-metric-k" style="color:#065F46;">Recall Ambang 0.37</div>
                <div class="cs-metric-v" style="color:#065F46;">{metrik['recall'] * 100:.2f}%</div>
                <div class="cs-metric-m" style="color:#065F46;">{metrik['tp']:,} dari {metrik['tp'] + metrik['fn']:,} kasus terdeteksi</div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            rapikan_html(
                """
                <div class="cs-card-head">
                  <div>
                    <div class="cs-title">Perbandingan Evaluasi Lima Skenario</div>
                    <div class="cs-sub">
                      Ambang berasal dari 5-Fold OOF CV data latih; baris disorot menandai mode Skrining Medis ambang 0.37
                    </div>
                  </div>
                  <span class="cs-tag">49,203 uji</span>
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
            st.markdown('<div style="height:14px;"></div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="cs-sub" style="margin-bottom:6px;">'
                "Grafik interaktif perbandingan metrik: arahkan kursor untuk angka pasti, gulir untuk zoom, geser untuk pan."
                "</div>",
                unsafe_allow_html=True,
            )
            st.altair_chart(buat_altair_evaluasi_metrik(df_eval), use_container_width=True)
        else:
            st.warning("Data tabel evaluasi akhir belum tersedia.")

    g1, g2 = st.columns(2, gap="medium")
    with g1:
        with st.container(border=True, height="stretch"):
            st.markdown(
                '<div class="cs-card-head"><div class="cs-title">Learning Curve MLP Tuned</div>'
                '<span class="cs-tag">Focal Loss</span></div>',
                unsafe_allow_html=True,
            )
            tampilkan_gambar_aman(
                FIGURES_DIR / "13_mlp_final_learning_curve.png",
                "Kurva Focal Loss dan AUC-ROC pada pembagian internal 90:10 dengan EarlyStopping.",
            )
    with g2:
        with st.container(border=True, height="stretch"):
            st.markdown(
                '<div class="cs-card-head"><div class="cs-title">Kurva ROC dan Precision-Recall</div>'
                '<span class="cs-tag">MLP vs RF</span></div>',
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
                <div class="cs-card-head">
                  <div>
                    <div class="cs-title">Confusion Matrix Interaktif pada Tiga Titik Operasi</div>
                    <div class="cs-sub">Pilih titik operasi lalu arahkan kursor ke tiap sel untuk melihat jumlah dan proporsi kasus</div>
                  </div>
                  <span class="cs-tag">Interaktif</span>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        tab_cm_int, tab_cm_all = st.tabs(["Heatmap Interaktif", "Perbandingan 3 Panel"])
        with tab_cm_int:
            pilihan_cm = st.selectbox(
                "Pilih titik operasi",
                options=range(len(CM_EVALUASI_3_TITIK)),
                index=1,
                format_func=lambda i: CM_EVALUASI_3_TITIK[i]["skenario"],
                key="eval_cm_selector",
            )
            st.altair_chart(
                buat_altair_confusion_matrix(CM_EVALUASI_3_TITIK[pilihan_cm]),
                use_container_width=True,
            )
        with tab_cm_all:
            tampilkan_gambar_aman(
                FIGURES_DIR / "15_final_confusion_matrices.png",
                "Sensitivitas deteksi kasus positif terhadap alarm positif semu pada 20 persen data uji.",
            )

    g3_kiri, g3_kanan = st.columns([0.95, 1.05], gap="medium")
    with g3_kiri:
        with st.container(border=True, height="stretch"):
            st.markdown(
                rapikan_html(
                    """
                    <div class="cs-card-head">
                      <div>
                        <div class="cs-title">Kurva Kalibrasi Probabilitas</div>
                        <div class="cs-sub">Kesesuaian probabilitas MLP Tuned dan Random Forest</div>
                      </div>
                      <span class="cs-tag">Reliability</span>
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
