"""Halaman 2: Skrining Pasien (formulir 38 fitur CDC 2022 dan kontribusi SHAP lokal)."""

from __future__ import annotations

import html
import io
from typing import Any

import matplotlib.pyplot as plt
import streamlit as st

from src.charts import (
    buat_grafik_shap_lokal,
    buat_html_kartu_skor_risiko,
    buat_html_ringkasan_faktor_shap,
    rapikan_html,
)
from src.form_schema import (
    FITUR_MEDIS_TAMBAHAN,
    FITUR_MEDIS_UTAMA,
    LABEL_FITUR_ID,
    OPSI_DIABETES_HAMIL,
    OPSI_KATEGORIKAL,
    ambil_label_opsi,
    hitung_bmi,
    ringkas_profil_pasien,
)
from src.predictor import prediksi_dan_jelaskan
from src.state import (
    kumpulkan_input_pengguna,
    simpan_ke_riwayat,
    sinkronkan_widget_formulir,
)


def _format_label_opsi_form(nama_kolom: str, kode: str) -> str:
    """Mengubah kode CDC 2022 menjadi label Indonesia yang jelas di formulir."""
    if nama_kolom == "HadDiabetes" and kode == OPSI_DIABETES_HAMIL:
        return "Ya, hanya saat kehamilan (perempuan)"
    return ambil_label_opsi(nama_kolom, kode)


def render_selectbox_kategorikal(nama_kolom: str) -> None:
    """Merender dropdown berlabel Indonesia yang menyimpan kode CDC 2022."""
    opsi = OPSI_KATEGORIKAL[nama_kolom]
    daftar_kode = [kode for kode, _ in opsi]
    st.selectbox(
        LABEL_FITUR_ID[nama_kolom],
        options=daftar_kode,
        format_func=lambda kode, kol=nama_kolom: _format_label_opsi_form(kol, kode),
        key=f"input_{nama_kolom}",
    )


def _render_grid_kategorikal_2_kolom(daftar_fitur: list[str]) -> None:
    """Merender daftar fitur kategorikal dalam grid 2 kolom agar teks opsi tidak terpotong."""
    for idx in range(0, len(daftar_fitur), 2):
        baris = daftar_fitur[idx : idx + 2]
        kolom_ui = st.columns(2, gap="medium")
        for kol_ui, nama_fitur in zip(kolom_ui, baris, strict=False):
            with kol_ui:
                render_selectbox_kategorikal(nama_fitur)


def render_halaman_skrining(
    bundel_model: dict[str, Any] | None,
    error_model: str | None,
    metadata: dict[str, Any] | None,
) -> None:
    """Merender formulir 38 fitur klinis dan panel hasil skor risiko serta SHAP lokal."""
    diabetes_disesuaikan = sinkronkan_widget_formulir()
    col_form, col_hasil = st.columns([1.3, 1], gap="medium")

    with col_form:
        with st.form("form_skrining_pasien", border=False):
            with st.container(border=True):
                st.markdown(
                    '<div class="cs-card-title" style="margin-bottom:8px;">'
                    "Data Fisik dan Demografi</div>",
                    unsafe_allow_html=True,
                )
                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    render_selectbox_kategorikal("Sex")
                    render_selectbox_kategorikal("RaceEthnicityCategory")
                    st.number_input(
                        "Tinggi Badan (cm)",
                        min_value=100.0,
                        max_value=240.0,
                        step=1.0,
                        format="%.1f",
                        key="input_tinggi_cm",
                    )
                with c2:
                    render_selectbox_kategorikal("AgeCategory")
                    render_selectbox_kategorikal("GeneralHealth")
                    st.number_input(
                        "Berat Badan (kg)",
                        min_value=30.0,
                        max_value=250.0,
                        step=0.5,
                        format="%.1f",
                        key="input_berat_kg",
                    )

                data_form_aktif = st.session_state["data_formulir"]
                tinggi_aktif = float(
                    st.session_state.get("input_tinggi_cm", data_form_aktif["tinggi_cm"])
                )
                berat_aktif = float(
                    st.session_state.get("input_berat_kg", data_form_aktif["berat_kg"])
                )
                bmi_live, kat_bmi_live, _ = hitung_bmi(tinggi_aktif, berat_aktif)
                st.markdown(
                    rapikan_html(
                        f"""
                        <div class="cs-bmi-bar">
                          <span>Indeks Massa Tubuh (BMI)</span>
                          <span class="num-val" style="color:#09090B; font-weight:600;">
                            {bmi_live:.2f} kg/m&sup2; ({html.escape(kat_bmi_live)})
                          </span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

                st.slider(
                    LABEL_FITUR_ID["SleepHours"],
                    min_value=1,
                    max_value=24,
                    key="input_SleepHours",
                )
                cs1, cs2 = st.columns(2, gap="medium")
                with cs1:
                    st.slider(
                        LABEL_FITUR_ID["PhysicalHealthDays"],
                        min_value=0,
                        max_value=30,
                        key="input_PhysicalHealthDays",
                    )
                with cs2:
                    st.slider(
                        LABEL_FITUR_ID["MentalHealthDays"],
                        min_value=0,
                        max_value=30,
                        key="input_MentalHealthDays",
                    )

            with st.container(border=True):
                st.markdown(
                    '<div class="cs-card-title" style="margin-bottom:8px;">'
                    "Riwayat Medis dan Pemeriksaan Utama</div>",
                    unsafe_allow_html=True,
                )
                _render_grid_kategorikal_2_kolom(FITUR_MEDIS_UTAMA)

                with st.expander(
                    "Riwayat Medis Tambahan (15 fitur opsional terisi default)",
                    expanded=False,
                ):
                    _render_grid_kategorikal_2_kolom(FITUR_MEDIS_TAMBAHAN)

            with st.container(border=True):
                st.markdown(
                    '<div class="cs-card-title" style="margin-bottom:8px;">'
                    "Gaya Hidup</div>",
                    unsafe_allow_html=True,
                )
                _render_grid_kategorikal_2_kolom(
                    [
                        "SmokerStatus",
                        "ECigaretteUsage",
                        "AlcoholDrinkers",
                        "PhysicalActivities",
                    ]
                )

            tombol_analisis = st.form_submit_button(
                "Hitung Skor Risiko",
                type="primary",
                width="stretch",
            )

    tampilkan_info_diabetes = False
    if tombol_analisis:
        data_input = kumpulkan_input_pengguna()
        if (
            str(data_input.get("Sex")) == "Male"
            and str(data_input.get("HadDiabetes")) == OPSI_DIABETES_HAMIL
        ):
            data_input["HadDiabetes"] = "No"
            st.session_state["data_formulir"]["HadDiabetes"] = "No"
            diabetes_disesuaikan = True
        tampilkan_info_diabetes = diabetes_disesuaikan

        if bundel_model is None:
            st.session_state["hasil_skrining"] = None
        else:
            profil_ringkas = ringkas_profil_pasien(data_input)
            with st.spinner("Menghitung skor risiko MLP Tuned dan kontribusi SHAP..."):
                hasil_baru = prediksi_dan_jelaskan(
                    data_input=data_input,
                    bundel_model=bundel_model,
                    metadata=metadata,
                    top_n_shap=10,
                )
            hasil_baru["profil_chip"] = profil_ringkas["chip_teks"]
            hasil_baru["snapshot_input"] = dict(data_input)

            df_shap_baru = hasil_baru.get("df_shap_top")
            if df_shap_baru is not None and len(df_shap_baru) > 0:
                fig_shap = buat_grafik_shap_lokal(df_shap_baru)
                buf = io.BytesIO()
                fig_shap.savefig(buf, format="png", dpi=160, bbox_inches="tight")
                plt.close(fig_shap)
                hasil_baru["shap_png_bytes"] = buf.getvalue()
            else:
                hasil_baru["shap_png_bytes"] = None

            st.session_state["hasil_skrining"] = hasil_baru
            simpan_ke_riwayat(hasil_baru, profil_ringkas)

    with col_hasil:
        if tampilkan_info_diabetes:
            st.info(
                "Opsi diabetes kehamilan otomatis disesuaikan ke 'Tidak' untuk profil Laki-laki."
            )

        if error_model is not None:
            st.error(
                f"Model belum dapat dimuat: {error_model.rstrip('.')}. "
                "Pastikan artefak di folder `models/` lengkap."
            )
            return

        hasil = st.session_state.get("hasil_skrining")
        if hasil is None:
            risiko_cfg = (metadata or {}).get("risk_categories_oof", {})
            thr_sedang = float(risiko_cfg.get("threshold_sedang", 0.37))
            thr_tinggi = float(risiko_cfg.get("threshold_tinggi", 0.49))
            st.markdown(
                rapikan_html(
                    f"""
                    <div class="cs-card">
                      <div class="cs-card-title" style="margin-bottom:6px;">
                        Hasil Analisis Belum Dijalankan
                      </div>
                      <p style="font-size:13px; color:#52525B; line-height:1.55; margin:0 0 14px 0;">
                        Lengkapi profil pasien di sisi kiri lalu tekan
                        <strong style="color:#09090B;">Hitung Skor Risiko</strong> untuk melihat
                        skor indeks risiko MLP Tuned beserta 10 kontributor SHAP lokal.
                      </p>
                      <div style="background:#F4F4F5; border:1px solid #E4E4E7; border-radius:8px;
                                  padding:12px 14px;">
                        <div style="font-size:12px; font-weight:600; color:#09090B; margin-bottom:6px;">
                          Referensi 3 Zona Ambang OOF
                        </div>
                        <div style="font-size:12.5px; color:#52525B; line-height:1.7;">
                          <span class="num-val" style="color:#065F46; font-weight:600;">&lt; {thr_sedang:.2f}</span>
                          : Risiko Rendah<br/>
                          <span class="num-val" style="color:#92400E; font-weight:600;">{thr_sedang:.2f} sampai &lt;{thr_tinggi:.2f}</span>
                          : Risiko Sedang (Skrining Medis)<br/>
                          <span class="num-val" style="color:#991B1B; font-weight:600;">&gt;= {thr_tinggi:.2f}</span>
                          : Risiko Tinggi (Optimal F1)
                        </div>
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            return

        st.markdown(
            buat_html_kartu_skor_risiko(
                hasil["skor_risiko"],
                hasil["zona_risiko"],
                profil_chip=str(hasil.get("profil_chip", "")),
            ),
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown(
                rapikan_html(
                    """
                    <div style="margin-bottom:8px;">
                      <div class="cs-card-title" style="font-size:14.5px;">
                        Kontribusi SHAP Lokal (Top 10 Fitur)
                      </div>
                      <div class="cs-card-sub">
                        Agregasi nilai SHAP dari 78 fitur encoded ke 38 fitur asli
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            if hasil["peringatan_shap"]:
                st.warning(hasil["peringatan_shap"])

            shap_png_bytes = hasil.get("shap_png_bytes")
            if shap_png_bytes:
                st.image(shap_png_bytes, width="stretch")
            else:
                df_shap_top = hasil.get("df_shap_top")
                if df_shap_top is not None and len(df_shap_top) > 0:
                    fig_shap = buat_grafik_shap_lokal(df_shap_top)
                    st.pyplot(fig_shap)
                    plt.close(fig_shap)

        st.markdown(
            buat_html_ringkasan_faktor_shap(
                pendorong=hasil.get("faktor_pendorong", []),
                protektif=hasil.get("faktor_protektif", []),
                durasi_ms=float(hasil["durasi_ms"]),
            ),
            unsafe_allow_html=True,
        )
