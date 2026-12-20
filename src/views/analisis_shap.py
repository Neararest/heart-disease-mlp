"""Halaman 4: Analisis SHAP global, distribusi beeswarm, studi kasus, dan catatan klinis."""

from __future__ import annotations

import html

import streamlit as st

from src.charts import WARNA_AKSEN, WARNA_PROTEKTIF, WARNA_SLATE, buat_html_shap_bars, rapikan_html
from src.layout import tampilkan_gambar_aman
from src.predictor import FIGURES_DIR, muat_csv_evaluasi


def _kartu_panduan_shap(
    judul: str,
    cara_baca: str,
    temuan: list[tuple[str, str]],
    konteks: str,
    legenda: list[tuple[str, str]],
) -> str:
    items_html = "".join(
        f'<li style="margin-bottom:6px;"><strong style="color:#0F172A;">{html.escape(k)}:</strong> '
        f"{html.escape(v)}</li>"
        for k, v in temuan
    )
    legenda_html = "".join(
        '<span style="display:inline-flex; align-items:center; gap:6px; font-weight:500;">'
        f'<span style="width:9px; height:9px; border-radius:2px; background:{w}; display:inline-block;"></span>'
        f"{html.escape(lbl)}</span>"
        for w, lbl in legenda
    )
    return rapikan_html(
        f"""
        <div class="cs-panel-muted" style="display:flex; flex-direction:column; gap:12px;">
          <div class="cs-title">{html.escape(judul)}</div>
          <div>
            <strong style="color:#0F172A; display:block; margin-bottom:2px;">Cara Membaca Plot</strong>
            {html.escape(cara_baca)}
          </div>
          <div>
            <strong style="color:#0F172A; display:block; margin-bottom:4px;">Tiga Temuan Terkuat</strong>
            <ul style="margin:0; padding-left:18px;">{items_html}</ul>
          </div>
          <div style="display:flex; flex-wrap:wrap; gap:10px 18px; padding:8px 12px;
                      border-radius:6px; background:#FFFFFF; border:1px solid #CBD5E1; font-size:0.78rem;">
            {legenda_html}
          </div>
          <div style="font-size:0.78rem; border-top:1px solid #CBD5E1; padding-top:8px;">
            <strong style="color:#0F172A;">Konteks Sampel:</strong> {html.escape(konteks)}
          </div>
        </div>
        """
    )


def render_halaman_shap() -> None:
    """Merender halaman Analisis SHAP global, distribusi beeswarm, dan catatan klinis."""
    df_imp_mlp = muat_csv_evaluasi("shap_importance_mlp.csv")
    df_imp_rf = muat_csv_evaluasi("shap_importance_rf.csv")

    c_judul, c_pilih = st.columns([2.8, 1.2], gap="medium", vertical_alignment="center")
    with c_judul:
        st.markdown(
            rapikan_html(
                """
                <div class="cs-sec-head" style="margin-bottom:4px;">
                  <div class="cs-title">Peringkat Pengaruh Global Mean |SHAP|</div>
                  <div class="cs-sub">
                    Perbandingan bobot fitur utama MLP Tuned dan Random Forest pada 1.000 sampel uji
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    with c_pilih:
        jumlah_baris = st.selectbox(
            "Jumlah fitur ditampilkan",
            options=[10, 15, 30, 78],
            index=0,
            format_func=lambda n: f"Top {n} Fitur" if n < 78 else "Seluruh 78 Fitur",
            label_visibility="collapsed",
            key="shap_jumlah_fitur",
        )

    if df_imp_mlp is not None and df_imp_rf is not None:
        s1, s2 = st.columns(2, gap="medium")
        with s1:
            with st.container(border=True):
                st.markdown(
                    rapikan_html(
                        f"""
                        <div class="cs-sec-head">
                          <div class="cs-title">Top {jumlah_baris} MLP Tuned</div>
                          <div class="cs-sub">GradientExplainer, 200 sampel latar latih dan 1.000 sampel uji</div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    buat_html_shap_bars(df_imp_mlp, jumlah=jumlah_baris, warna_batang=WARNA_AKSEN),
                    unsafe_allow_html=True,
                )
        with s2:
            with st.container(border=True):
                st.markdown(
                    rapikan_html(
                        f"""
                        <div class="cs-sec-head">
                          <div class="cs-title">Top {jumlah_baris} Random Forest</div>
                          <div class="cs-sub">TreeExplainer pada 1.000 sampel uji yang sama</div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    buat_html_shap_bars(df_imp_rf, jumlah=jumlah_baris, warna_batang=WARNA_SLATE),
                    unsafe_allow_html=True,
                )
    else:
        st.warning("Data peringkat SHAP global belum ditemukan di outputs/logs/.")

    with st.container(border=True):
        st.markdown(
            rapikan_html(
                """
                <div class="cs-sec-head">
                  <div class="cs-title">Konsistensi Faktor Risiko Antar-Algoritma</div>
                  <div class="cs-sub">Perbandingan 15 fitur teratas MLP Tuned melawan Random Forest</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        tampilkan_gambar_aman(
            FIGURES_DIR / "19_shap_importance_comparison.png",
            "Perbandingan 15 fitur teratas berdasarkan Mean |SHAP| antara MLP Tuned dan Random Forest.",
        )

    with st.container(border=True):
        st.markdown(
            '<div class="cs-title" style="margin-bottom:10px;">Distribusi Dampak Fitur dan Studi Kasus Lokal</div>',
            unsafe_allow_html=True,
        )
        sub_b1, sub_b2, sub_b3 = st.tabs(
            ["Beeswarm MLP Tuned", "Beeswarm Random Forest", "Studi Kasus Pasien Uji"]
        )
        legenda_beeswarm = [(WARNA_AKSEN, "Nilai fitur tinggi atau Ya"), (WARNA_PROTEKTIF, "Nilai fitur rendah atau Tidak")]

        with sub_b1:
            p_kiri, p_kanan = st.columns([1.08, 1], gap="medium")
            with p_kiri:
                tampilkan_gambar_aman(
                    FIGURES_DIR / "17_shap_beeswarm_mlp.png",
                    "SHAP Beeswarm 15 fitur teratas untuk MLP Tuned menggunakan GradientExplainer pada 1.000 sampel.",
                )
            with p_kanan:
                st.markdown(
                    _kartu_panduan_shap(
                        judul="Panduan Beeswarm MLP Tuned",
                        cara_baca=(
                            "Sumbu mendatar menunjukkan arah dampak SHAP terhadap skor risiko: ke kanan "
                            "menaikkan risiko dan ke kiri menurunkan risiko. Titik merah menandai nilai "
                            "fitur aktif sedangkan titik biru menandai nilai tidak aktif."
                        ),
                        temuan=[
                            ("Sex_Male, 0.0255", "Titik aktif terkumpul di sisi kanan, menandakan profil laki-laki menaikkan risiko dasar."),
                            ("ChestScan_Yes, 0.0250", "Riwayat pemindaian dada menjadi sinyal klinis terkuat kedua di kohort uji."),
                            ("HadAngina_Yes, 0.0218", "Menghasilkan ekor SHAP positif terpanjang bagi responden dengan riwayat gejala koroner."),
                        ],
                        konteks="GradientExplainer dengan 200 sampel latar data latih pada 1.000 sampel uji.",
                        legenda=legenda_beeswarm,
                    ),
                    unsafe_allow_html=True,
                )
        with sub_b2:
            p_kiri, p_kanan = st.columns([1.08, 1], gap="medium")
            with p_kiri:
                tampilkan_gambar_aman(
                    FIGURES_DIR / "18_shap_beeswarm_rf.png",
                    "SHAP Beeswarm 15 fitur teratas untuk Random Forest menggunakan TreeExplainer pada 1.000 sampel.",
                )
            with p_kanan:
                st.markdown(
                    _kartu_panduan_shap(
                        judul="Panduan Beeswarm Random Forest",
                        cara_baca=(
                            "Sumbu mendatar menampilkan kontribusi eksak TreeExplainer terhadap probabilitas "
                            "kelas positif. Pemisahan tegas antara sisi kiri dan kanan menandakan aturan "
                            "pemecahan pohon yang konsisten."
                        ),
                        temuan=[
                            ("HadAngina_Yes, 0.1101", "Prediktor nomor satu dengan lonjakan risiko positif paling dominan."),
                            ("ChestScan_Yes, 0.0643", "Mengonfirmasi temuan MLP bahwa riwayat pemindaian dada merupakan indikator kunci."),
                            ("RemovedTeeth_None & Sex_Male", "Gigi utuh menahan risiko ke kiri, sementara faktor demografi tetap di enam besar."),
                        ],
                        konteks="Dievaluasi pada 1.000 sampel uji yang sama dengan MLP Tuned.",
                        legenda=legenda_beeswarm,
                    ),
                    unsafe_allow_html=True,
                )
        with sub_b3:
            p_kiri, p_kanan = st.columns([1.35, 1], gap="medium")
            with p_kiri:
                tampilkan_gambar_aman(
                    FIGURES_DIR / "20_shap_local_explanations.png",
                    "Kontribusi SHAP lokal sepuluh fitur teratas pada satu kasus risiko tinggi TP #44917 dan satu kasus risiko rendah TN #22440.",
                )
            with p_kanan:
                st.markdown(
                    _kartu_panduan_shap(
                        judul="Panduan Penjelasan Lokal",
                        cara_baca=(
                            "Batang ke kanan menambah skor risiko individu, sedangkan batang ke kiri "
                            "bekerja sebagai faktor protektif yang menahan skor tetap rendah."
                        ),
                        temuan=[
                            ("Kasus Risiko Tinggi, TP #44917", "Kombinasi HadAngina, HadStroke, ChestScan, dan kesehatan umum buruk mendorong skor melewati ambang 0.49."),
                            ("Kasus Risiko Rendah, TN #22440", "Usia 30-34 tahun, kesehatan umum sangat baik, dan tidak ada riwayat angina menahan skor di bawah 0.37."),
                            ("Kesesuaian Klinis", "Arah kontribusi setiap indikator selaras dengan kondisi kesehatan aktual responden."),
                        ],
                        konteks="Dua sampel nyata dari 20 persen data uji hold-out pada MLP Tuned.",
                        legenda=[(WARNA_AKSEN, "Menaikkan risiko"), (WARNA_PROTEKTIF, "Menurunkan risiko")],
                    ),
                    unsafe_allow_html=True,
                )

    st.markdown(
        rapikan_html(
            """
            <div class="cs-surface">
              <div class="cs-panel-head">
                <div class="cs-title">Catatan Klinis dan Metodologis</div>
                <span class="cs-chip">CDC BRFSS 2022</span>
              </div>
              <div class="cs-grid-3">
                <div class="cs-panel-muted">
                  <strong style="color:#0F172A; display:block; margin-bottom:4px;">
                    Konsistensi Prediktor Utama
                  </strong>
                  MLP Tuned dan Random Forest sama-sama menempatkan <code>HadAngina</code>,
                  <code>ChestScan</code>, <code>Sex_Male</code>, <code>RemovedTeeth</code>,
                  <code>GeneralHealth</code>, <code>AgeCategory</code>, dan <code>HadStroke</code>
                  sebagai pendorong utama risiko serangan jantung.
                </div>
                <div class="cs-panel-muted">
                  <strong style="color:#0F172A; display:block; margin-bottom:4px;">
                    Reverse Causality pada Alkohol
                  </strong>
                  Pada survei potong lintang CDC BRFSS 2022, <code>AlcoholDrinkers</code> tampak
                  sedikit menurunkan skor risiko. Pola ini merupakan <em>sick-quitter effect</em>
                  karena pasien jantung cenderung berhenti minum alkohol setelah didiagnosis, bukan
                  efek protektif medis.
                </div>
                <div class="cs-panel-muted">
                  <strong style="color:#0F172A; display:block; margin-bottom:4px;">
                    Potensi Post-Event Bias
                  </strong>
                  Besarnya pengaruh <code>HadAngina</code> dan <code>ChestScan</code> sebagian
                  mencerminkan gejala atau pemeriksaan yang muncul bersamaan maupun sesudah kejadian
                  kardiovaskular, bukan semata prediktor sebelum kejadian.
                </div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
