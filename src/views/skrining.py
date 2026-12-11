"""Halaman 2: Skrining Pasien — Formulir 38 Fitur CDC 2022 & Kontribusi SHAP Lokal."""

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
    """Mengubah kode CDC 2022 menjadi label Indonesia yang jelas di dalam form."""
    if nama_kolom == "HadDiabetes" and kode == OPSI_DIABETES_HAMIL:
        return "Ya, hanya saat kehamilan (khusus perempuan)"
    return ambil_label_opsi(nama_kolom, kode)


def render_selectbox_kategorikal(nama_kolom: str) -> None:
    """Merender dropdown berlabel Indonesia yang menyimpan kode string CDC 2022."""
    opsi = OPSI_KATEGORIKAL[nama_kolom]
    daftar_kode = [kode for kode, _ in opsi]
    st.selectbox(
        LABEL_FITUR_ID[nama_kolom],
        options=daftar_kode,
        format_func=lambda kode, kol=nama_kolom: _format_label_opsi_form(kol, kode),
        key=f"input_{nama_kolom}",
    )


def render_halaman_skrining(
    bundel_model: dict[str, Any] | None,
    error_model: str | None,
    metadata: dict[str, Any] | None,
) -> None:
    """Halaman 2: Formulir 38 Fitur (st.form tanpa rerun parsial) & Panel Hasil SHAP."""
    diabetes_disesuaikan = sinkronkan_widget_formulir()
    col_form, col_hasil = st.columns([1.35, 1], gap="small")

    with col_form:
        with st.form("form_skrining_pasien", border=False):
            # Bagian A — Data Fisik & Demografi
            with st.container(border=True):
                st.markdown(
                    rapikan_html(
                        """
                        <div class="card-header-clean" style="margin-bottom:4px;">
                          <div class="card-title" style="font-size:14.5px;">
                            Data Fisik dan Demografi
                          </div>
                          <span class="pill-meta">Antropometri</span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                c_a1, c_a2, c_a3 = st.columns(3, gap="small")
                with c_a1:
                    render_selectbox_kategorikal("Sex")
                with c_a2:
                    render_selectbox_kategorikal("AgeCategory")
                with c_a3:
                    render_selectbox_kategorikal("RaceEthnicityCategory")

                c_fisik1, c_fisik2 = st.columns(2, gap="small")
                with c_fisik1:
                    st.number_input(
                        "Tinggi Badan (cm)",
                        min_value=100.0,
                        max_value=240.0,
                        step=1.0,
                        format="%.1f",
                        key="input_tinggi_cm",
                    )
                with c_fisik2:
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
                    st.session_state.get(
                        "input_tinggi_cm", data_form_aktif["tinggi_cm"]
                    )
                )
                berat_aktif = float(
                    st.session_state.get("input_berat_kg", data_form_aktif["berat_kg"])
                )
                bmi_live, kat_bmi_live, _ = hitung_bmi(tinggi_aktif, berat_aktif)
                st.markdown(
                    rapikan_html(
                        f"""
                        <div class="bmi-banner">
                          <div>
                            <div style="font-weight:500;">Indeks Massa Tubuh (BMI) Profil Aktif</div>
                            <div style="font-size:11.5px; color:#64748B; margin-top:2px;">
                              BMI dihitung otomatis saat analisis dijalankan
                            </div>
                          </div>
                          <span class="num-val" style="color:#0F172A; font-weight:600; font-size:13px; white-space:nowrap;">
                            {bmi_live:.2f} kg/m&sup2; &middot; {html.escape(kat_bmi_live)}
                          </span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

                # Baris 1 terpisah: GeneralHealth & SleepHours (jarak medium agar lega)
                c_b1_kiri, c_b1_kanan = st.columns(2, gap="medium")
                with c_b1_kiri:
                    render_selectbox_kategorikal("GeneralHealth")
                with c_b1_kanan:
                    with st.container(key="slider_tidur_align"):
                        st.slider(
                            LABEL_FITUR_ID["SleepHours"],
                            min_value=1,
                            max_value=24,
                            key="input_SleepHours",
                        )

                # Baris 2 terpisah: PhysicalHealthDays & MentalHealthDays (jarak medium agar angka 30 & 0 terpisah)
                c_b2_kiri, c_b2_kanan = st.columns(2, gap="medium")
                with c_b2_kiri:
                    st.slider(
                        LABEL_FITUR_ID["PhysicalHealthDays"],
                        min_value=0,
                        max_value=30,
                        key="input_PhysicalHealthDays",
                    )
                with c_b2_kanan:
                    st.slider(
                        LABEL_FITUR_ID["MentalHealthDays"],
                        min_value=0,
                        max_value=30,
                        key="input_MentalHealthDays",
                    )

            # Bagian B — Riwayat Medis & Pemeriksaan Utama
            with st.container(border=True):
                st.markdown(
                    rapikan_html(
                        """
                        <div class="card-header-clean" style="margin-bottom:4px;">
                          <div class="card-title" style="font-size:14.5px;">
                            Riwayat Medis dan Pemeriksaan Utama
                          </div>
                          <span class="pill-meta">9 Fitur Inti</span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                for idx_mulai in range(0, len(FITUR_MEDIS_UTAMA), 3):
                    baris_fitur = FITUR_MEDIS_UTAMA[idx_mulai : idx_mulai + 3]
                    kolom_ui = st.columns(len(baris_fitur), gap="small")
                    for kol_ui, nama_fitur in zip(kolom_ui, baris_fitur, strict=True):
                        with kol_ui:
                            render_selectbox_kategorikal(nama_fitur)

                with st.expander(
                    "Riwayat Medis Tambahan — 15 Fitur Opsional Terisi Default",
                    expanded=False,
                ):
                    for idx_mulai in range(0, len(FITUR_MEDIS_TAMBAHAN), 3):
                        baris_fitur = FITUR_MEDIS_TAMBAHAN[idx_mulai : idx_mulai + 3]
                        kolom_ui = st.columns(len(baris_fitur), gap="small")
                        for kol_ui, nama_fitur in zip(
                            kolom_ui, baris_fitur, strict=True
                        ):
                            with kol_ui:
                                render_selectbox_kategorikal(nama_fitur)

            # Bagian C — Gaya Hidup
            with st.container(border=True):
                st.markdown(
                    rapikan_html(
                        """
                        <div class="card-header-clean" style="margin-bottom:4px;">
                          <div class="card-title" style="font-size:14.5px;">
                            Gaya Hidup
                          </div>
                          <span class="pill-meta">Faktor Perilaku</span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                c_g1, c_g2 = st.columns(2, gap="small")
                with c_g1:
                    render_selectbox_kategorikal("SmokerStatus")
                    render_selectbox_kategorikal("AlcoholDrinkers")
                with c_g2:
                    render_selectbox_kategorikal("ECigaretteUsage")
                    render_selectbox_kategorikal("PhysicalActivities")

            tombol_analisis = st.form_submit_button(
                "Analisis Risiko Sekarang",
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
                "Pastikan Notebook 04 telah dijalankan dan artefak di folder `models/` lengkap."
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
                    <div class="clinical-card" style="padding:20px 22px;">
                      <span class="pill-meta">Menunggu Analisis</span>
                      <div class="card-title" style="font-size:15.5px; margin:12px 0 8px 0;">
                        Siap Menghitung Skor Risiko &amp; SHAP Lokal
                      </div>
                      <p style="font-size:13px; color:#475569; line-height:1.6; margin:0 0 14px 0;">
                        Lengkapi profil kesehatan pasien pada panel kiri, lalu klik
                        <strong style="color:#0F172A;">Analisis Risiko Sekarang</strong> untuk
                        menjalankan prediksi MLP Tuned beserta penjelasan kontribusi 10 fitur utama.
                      </p>
                      <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px;
                                  padding:12px 14px;">
                        <div style="font-size:12px; font-weight:600; color:#0F172A; margin-bottom:8px;">
                          Referensi 3 Zona Ambang OOF Terkunci
                        </div>
                        <div style="font-size:12.5px; color:#475569; line-height:1.75;">
                          <span class="num-val" style="color:#0F172A; font-weight:600;">
                            &lt; {thr_sedang:.2f}
                          </span> — Risiko Rendah<br/>
                          <span class="num-val" style="color:#0F172A; font-weight:600;">
                            {thr_sedang:.2f} – &lt;{thr_tinggi:.2f}
                          </span> — Risiko Sedang (Skrining Medis, Recall 76.11%)<br/>
                          <span class="num-val" style="color:#0F172A; font-weight:600;">
                            &gt;= {thr_tinggi:.2f}
                          </span> — Risiko Tinggi (Optimal F1)
                        </div>
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            return

        # Kartu 1: Skor Risiko + Chip Profil Pasien + Ring + Linear Threshold Track
        st.markdown(
            buat_html_kartu_skor_risiko(
                hasil["skor_risiko"],
                hasil["zona_risiko"],
                profil_chip=str(hasil.get("profil_chip", "")),
            ),
            unsafe_allow_html=True,
        )

        # Kartu 2: Grafik Kontribusi SHAP Lokal (dirender dari PNG bytes tersimpan)
        with st.container(border=True):
            st.markdown(
                rapikan_html(
                    """
                    <div style="margin-bottom:8px;">
                      <div class="card-title" style="font-size:14.5px;">
                        Kontribusi SHAP Lokal
                      </div>
                      <div class="card-sub">
                        Agregasi nilai SHAP
                      </div>
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center;
                                font-size:11.5px; font-weight:500; color:#64748B; margin-bottom:0;">
                      <span style="display:inline-flex; align-items:center; gap:6px;">
                        <span style="width:9px; height:9px; border-radius:2px; background:#1A56F0;"></span>
                        Protektif (-)
                      </span>
                      <span style="display:inline-flex; align-items:center; gap:6px;">
                        Pendorong Risiko (+)
                        <span style="width:9px; height:9px; border-radius:2px; background:#DC2626;"></span>
                      </span>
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

        # Kartu 3: Stacked Vertikal Top 3 Pendorong & Top 3 Protektif (Anti-Overflow)
        st.markdown(
            buat_html_ringkasan_faktor_shap(
                pendorong=hasil.get("faktor_pendorong", []),
                protektif=hasil.get("faktor_protektif", []),
                durasi_ms=float(hasil["durasi_ms"]),
            ),
            unsafe_allow_html=True,
        )
