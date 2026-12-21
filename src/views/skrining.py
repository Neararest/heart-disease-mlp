"""Halaman 1 (Utama): Skrining Pasien, formulir 3 tab live, preset 1-klik, dan Radial Gauge."""

from __future__ import annotations

import html
import io
from typing import Any

import matplotlib.pyplot as plt
import streamlit as st

from src.charts import (
    buat_altair_shap_lokal,
    buat_grafik_shap_lokal,
    buat_html_indikator_profil,
    buat_html_radial_risk_gauge,
    buat_html_ringkasan_faktor_shap,
    buat_ringkasan_indikator_aktif,
    buat_teks_laporan_skrining,
    rapikan_html,
)
from src.form_schema import (
    FITUR_MEDIS_TAMBAHAN,
    FITUR_MEDIS_UTAMA,
    LABEL_FITUR_ID,
    NILAI_DEFAULT,
    OPSI_DIABETES_HAMIL,
    PRESET_RISIKO_RENDAH,
    PRESET_RISIKO_SEDANG,
    PRESET_RISIKO_TINGGI,
    ambil_label_opsi,
    ambil_opsi_kategorikal_dinamis,
    hitung_bmi,
    ringkas_profil_pasien,
)
from src.layout import render_page_header
from src.predictor import prediksi_dan_jelaskan
from src.state import (
    kumpulkan_input_pengguna,
    simpan_field_formulir,
    simpan_ke_riwayat,
    sinkronkan_widget_formulir,
    terapkan_preset_formulir,
)


def _format_label_opsi_form(nama_kolom: str, kode: str) -> str:
    if nama_kolom == "HadDiabetes" and kode == OPSI_DIABETES_HAMIL:
        return "Ya, hanya saat kehamilan"
    return ambil_label_opsi(nama_kolom, kode)


def _render_selectbox_live(nama_kolom: str) -> None:
    """Dropdown live dengan validasi dinamis Jenis Kelamin -> Diabetes Kehamilan."""
    sex_aktif = str(st.session_state.get("input_Sex", st.session_state["data_formulir"]["Sex"]))
    opsi = ambil_opsi_kategorikal_dinamis(nama_kolom, sex_aktif)
    daftar_kode = [kode for kode, _ in opsi]
    kunci_widget = f"input_{nama_kolom}"
    if st.session_state.get(kunci_widget) not in daftar_kode:
        st.session_state[kunci_widget] = daftar_kode[0]
        st.session_state["data_formulir"][nama_kolom] = daftar_kode[0]

    st.selectbox(
        LABEL_FITUR_ID[nama_kolom],
        options=daftar_kode,
        format_func=lambda kode, kol=nama_kolom: _format_label_opsi_form(kol, kode),
        key=kunci_widget,
        on_change=simpan_field_formulir,
        args=(nama_kolom,),
    )


def _render_grid_2_kolom(daftar_fitur: list[str]) -> None:
    for idx in range(0, len(daftar_fitur), 2):
        kolom_ui = st.columns(2, gap="medium")
        for kol_ui, nama_fitur in zip(kolom_ui, daftar_fitur[idx : idx + 2], strict=False):
            with kol_ui:
                _render_selectbox_live(nama_fitur)


def _jalankan_inferensi(
    bundel_model: dict[str, Any],
    metadata: dict[str, Any] | None,
) -> None:
    data_input = kumpulkan_input_pengguna()
    if (
        str(data_input.get("Sex")) == "Male"
        and str(data_input.get("HadDiabetes")) == OPSI_DIABETES_HAMIL
    ):
        data_input["HadDiabetes"] = "No"
        st.session_state["data_formulir"]["HadDiabetes"] = "No"

    profil_ringkas = ringkas_profil_pasien(data_input)
    with st.spinner("Menghitung skor risiko MLP Tuned..."):
        hasil_baru = prediksi_dan_jelaskan(
            data_input=data_input,
            bundel_model=bundel_model,
            metadata=metadata,
            top_n_shap=10,
        )
    hasil_baru["profil_chip"] = profil_ringkas["chip_teks"].replace(" (", " · ").replace(")", "")
    hasil_baru["snapshot_input"] = dict(data_input)
    p_akt, _ = buat_ringkasan_indikator_aktif(data_input)
    hasil_baru["faktor_aktif_utama"] = p_akt[0] if p_akt else "Profil klinis terkendali"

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


def render_halaman_skrining(
    bundel_model: dict[str, Any] | None,
    error_model: str | None,
    metadata: dict[str, Any] | None,
) -> None:
    """Merender workspace Skrining Pasien dengan form 3 tab live dan Radial Risk Gauge."""
    sinkronkan_widget_formulir()
    render_page_header(
        "Skrining Risiko Pasien",
        "Lengkapi profil klinis di sebelah kiri atau pilih contoh profil untuk uji cepat 1-klik.",
        tag="Model: MLP Tuned · AUC 0.8893",
    )

    if st.session_state.get("auto_hitung_preset") and bundel_model is not None:
        st.session_state["auto_hitung_preset"] = False
        _jalankan_inferensi(bundel_model, metadata)

    col_form, col_hasil = st.columns([1.32, 1], gap="medium")

    with col_form:
        st.markdown(
            '<div class="cs-sub" style="margin:0 0 6px 0; font-weight:600;">'
            "Simulasi cepat contoh profil uji (otomatis mengisi formulir dan menghitung skor):"
            "</div>",
            unsafe_allow_html=True,
        )
        p1, p2, p3, p4 = st.columns(4, gap="small")
        with p1:
            st.button(
                "Rendah",
                key="preset_rendah",
                type="secondary",
                width="stretch",
                help="Muat contoh pasien risiko rendah dari data uji lalu hitung skor otomatis.",
                on_click=terapkan_preset_formulir,
                args=(PRESET_RISIKO_RENDAH, True),
            )
        with p2:
            st.button(
                "Sedang",
                key="preset_sedang",
                type="secondary",
                width="stretch",
                help="Muat contoh pasien risiko sedang dari data uji lalu hitung skor otomatis.",
                on_click=terapkan_preset_formulir,
                args=(PRESET_RISIKO_SEDANG, True),
            )
        with p3:
            st.button(
                "Tinggi",
                key="preset_tinggi",
                type="secondary",
                width="stretch",
                help="Muat contoh pasien risiko tinggi dari data uji lalu hitung skor otomatis.",
                on_click=terapkan_preset_formulir,
                args=(PRESET_RISIKO_TINGGI, True),
            )
        with p4:
            st.button(
                "Reset",
                key="preset_reset",
                type="secondary",
                width="stretch",
                help="Kembalikan seluruh 38 indikator formulir ke nilai awal.",
                on_click=terapkan_preset_formulir,
                args=(NILAI_DEFAULT, False),
            )

        with st.container(border=True):
            tab_fisik, tab_medis, tab_gaya = st.tabs(
                ["Fisik", "Riwayat Medis", "Gaya Hidup"]
            )

            with tab_fisik:
                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    _render_selectbox_live("Sex")
                    _render_selectbox_live("RaceEthnicityCategory")
                    st.number_input(
                        "Tinggi Badan, cm",
                        min_value=100.0,
                        max_value=240.0,
                        step=1.0,
                        format="%.1f",
                        key="input_tinggi_cm",
                        on_change=simpan_field_formulir,
                        args=("tinggi_cm",),
                    )
                with c2:
                    _render_selectbox_live("AgeCategory")
                    _render_selectbox_live("GeneralHealth")
                    st.number_input(
                        "Berat Badan, kg",
                        min_value=30.0,
                        max_value=250.0,
                        step=0.5,
                        format="%.1f",
                        key="input_berat_kg",
                        on_change=simpan_field_formulir,
                        args=("berat_kg",),
                    )

                tinggi_val = float(st.session_state["input_tinggi_cm"])
                berat_val = float(st.session_state["input_berat_kg"])
                bmi_live, kat_bmi_live, _ = hitung_bmi(tinggi_val, berat_val)
                st.markdown(
                    rapikan_html(
                        f"""
                        <div class="cs-bmi-strip">
                          <span>Indeks Massa Tubuh · otomatis</span>
                          <span class="num-val" style="color:#0F1F22; font-weight:700;">
                            {bmi_live:.2f} kg/m&sup2; &middot; {html.escape(kat_bmi_live)}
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
                    on_change=simpan_field_formulir,
                    args=("SleepHours",),
                )
                cs1, cs2 = st.columns(2, gap="medium")
                with cs1:
                    st.slider(
                        "Hari sakit fisik dalam 30 hari terakhir",
                        min_value=0,
                        max_value=30,
                        key="input_PhysicalHealthDays",
                        on_change=simpan_field_formulir,
                        args=("PhysicalHealthDays",),
                    )
                with cs2:
                    st.slider(
                        "Hari masalah mental dalam 30 hari terakhir",
                        min_value=0,
                        max_value=30,
                        key="input_MentalHealthDays",
                        on_change=simpan_field_formulir,
                        args=("MentalHealthDays",),
                    )

            with tab_medis:
                _render_grid_2_kolom(FITUR_MEDIS_UTAMA)
                with st.expander(
                    "Indikator medis tambahan · 15 fitur opsional terisi bawaan",
                    expanded=False,
                ):
                    _render_grid_2_kolom(FITUR_MEDIS_TAMBAHAN)

            with tab_gaya:
                _render_grid_2_kolom(
                    ["SmokerStatus", "ECigaretteUsage", "AlcoholDrinkers", "PhysicalActivities"]
                )

            st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)
            tombol_analisis = st.button(
                "Hitung Skor Risiko",
                key="btn_hitung_risiko",
                type="primary",
                width="stretch",
                disabled=bundel_model is None,
            )

    if tombol_analisis and bundel_model is not None:
        _jalankan_inferensi(bundel_model, metadata)

    with col_hasil:
        with st.container(key="sticky_result_col"):
            if error_model is not None:
                st.error(
                    f"Model belum dapat dimuat: {error_model.rstrip('.')}. "
                    "Pastikan artefak di folder `models/` lengkap."
                )
                return

            hasil = st.session_state.get("hasil_skrining")
            if hasil is None:
                risiko_cfg = (metadata or {}).get("risk_categories_oof", {})
                thr_s = float(risiko_cfg.get("threshold_sedang", 0.37))
                thr_t = float(risiko_cfg.get("threshold_tinggi", 0.49))
                st.markdown(
                    rapikan_html(
                        f"""
                        <div class="cs-surface">
                          <div class="cs-card-head">
                            <div class="cs-title">Panel Hasil Skrining</div>
                            <span class="cs-tag">Siap Hitung</span>
                          </div>
                          <p style="font-size:0.88rem; color:#465A5E; line-height:1.55; margin:0 0 12px 0;">
                            Klik salah satu tombol contoh di kiri atas untuk uji cepat 1-klik,
                            atau lengkapi 3 tab profil lalu tekan
                            <strong style="color:#0F1F22;">Hitung Skor Risiko</strong>.
                          </p>
                          <div class="cs-muted">
                            <div style="font-weight:700; color:#0F1F22; margin-bottom:6px;">
                              Acuan Tiga Zona Risiko
                            </div>
                            <div class="cs-ledger-row" style="padding:5px 0;">
                              <span>Risiko Rendah</span>
                              <span class="num-val" style="font-weight:700; color:#065F46;">&lt; {thr_s:.2f}</span>
                            </div>
                            <div class="cs-ledger-row" style="padding:5px 0;">
                              <span>Risiko Sedang &middot; Skrining Medis</span>
                              <span class="num-val" style="font-weight:700; color:#92400E;">{thr_s:.2f} hingga &lt;{thr_t:.2f}</span>
                            </div>
                            <div class="cs-ledger-row" style="padding:5px 0;">
                              <span>Risiko Tinggi &middot; Optimal F1</span>
                              <span class="num-val" style="font-weight:700; color:#9F1239;">&gt;= {thr_t:.2f}</span>
                            </div>
                          </div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                return

            st.markdown(
                buat_html_radial_risk_gauge(
                    hasil["skor_risiko"],
                    hasil["zona_risiko"],
                    profil_chip=str(hasil.get("profil_chip", "")),
                ),
                unsafe_allow_html=True,
            )

            df_shap_top = hasil.get("df_shap_top")
            if df_shap_top is not None and len(df_shap_top) > 0:
                with st.container(border=True):
                    st.markdown(
                        rapikan_html(
                            """
                            <div class="cs-card-head">
                              <div>
                                <div class="cs-title">Sepuluh Kontributor SHAP Lokal</div>
                                <div class="cs-sub">Arahkan kursor untuk nilai pasti; gulir untuk zoom</div>
                              </div>
                            </div>
                            """
                        ),
                        unsafe_allow_html=True,
                    )
                    st.altair_chart(buat_altair_shap_lokal(df_shap_top), use_container_width=True)

                st.markdown(
                    buat_html_ringkasan_faktor_shap(
                        pendorong=hasil.get("faktor_pendorong", []),
                        protektif=hasil.get("faktor_protektif", []),
                        durasi_ms=float(hasil["durasi_ms"]),
                    ),
                    unsafe_allow_html=True,
                )
            else:
                p_akt, pr_akt = buat_ringkasan_indikator_aktif(
                    hasil.get("snapshot_input", st.session_state["data_formulir"])
                )
                catatan = (
                    "Grafik bar SHAP eksak akan tampil otomatis pada lingkungan deploy yang memasang pustaka shap."
                    if hasil.get("peringatan_shap")
                    else ""
                )
                st.markdown(
                    buat_html_indikator_profil(
                        pendorong=p_akt,
                        protektif=pr_akt,
                        durasi_ms=float(hasil["durasi_ms"]),
                        catatan_shap=catatan,
                    ),
                    unsafe_allow_html=True,
                )

            st.download_button(
                "Unduh Ringkasan Laporan (.txt)",
                data=buat_teks_laporan_skrining(hasil).encode("utf-8"),
                file_name="ringkasan_skrining_risiko.txt",
                mime="text/plain",
                width="stretch",
            )
