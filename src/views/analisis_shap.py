"""Halaman 4: Analisis SHAP (peringkat global, beeswarm, penjelasan lokal, dan catatan klinis)."""

from __future__ import annotations

import html

import streamlit as st

from src.charts import WARNA_AKSEN, buat_html_shap_ranking_bars, rapikan_html
from src.layout import tampilkan_gambar_aman
from src.predictor import FIGURES_DIR, muat_csv_evaluasi


def buat_kartu_panduan_shap(
    judul: str,
    cara_baca: str,
    temuan: list[tuple[str, str]],
    konteks: str,
    legenda_items: list[tuple[str, str]] | None = None,
) -> str:
    """Merender panel panduan baca dan 3 temuan utama di samping plot SHAP."""
    items_html = "".join(
        '<li style="margin-bottom:6px;">'
        f'<strong style="color:#09090B;">{html.escape(kepala)}:</strong> '
        f"{html.escape(isi)}</li>"
        for kepala, isi in temuan
    )
    blok_legenda = ""
    if legenda_items:
        item_leg = "".join(
            '<span style="display:inline-flex; align-items:center; gap:6px; font-weight:500;">'
            f'<span style="width:10px; height:10px; border-radius:2px; background:{warna}; '
            'display:inline-block; flex-shrink:0;"></span>'
            f"<span>{html.escape(label)}</span></span>"
            for warna, label in legenda_items
        )
        blok_legenda = (
            '<div style="display:flex; flex-wrap:wrap; align-items:center; gap:8px 16px; '
            "padding:8px 12px; border-radius:6px; background:#FFFFFF; "
            'border:1px solid #E4E4E7; font-size:11.5px; color:#52525B;">'
            f"{item_leg}</div>"
        )
    return rapikan_html(
        f"""
        <div style="background:#F4F4F5; border:1px solid #E4E4E7; border-radius:8px;
                    padding:16px 18px; display:flex; flex-direction:column; gap:12px;">
          <div class="cs-card-title" style="font-size:14px;">{html.escape(judul)}</div>
          <div style="font-size:12.5px; color:#52525B; line-height:1.55;">
            <strong style="color:#09090B; display:block; margin-bottom:2px;">Cara Membaca Plot</strong>
            {html.escape(cara_baca)}
          </div>
          <div style="font-size:12.5px; color:#52525B; line-height:1.52;">
            <strong style="color:#09090B; display:block; margin-bottom:4px;">3 Temuan Terkuat</strong>
            <ul style="margin:0; padding-left:17px;">{items_html}</ul>
          </div>
          {blok_legenda}
          <div style="padding:9px 11px; border-radius:6px; background:#FFFFFF;
                      border:1px solid #E4E4E7; font-size:11.5px; color:#52525B; line-height:1.5;">
            <strong style="color:#09090B;">Konteks Sampel:</strong> {html.escape(konteks)}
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
                <div>
                  <div class="cs-card-title" style="font-size:15.5px;">
                    Peringkat Pengaruh Global Mean |SHAP|
                  </div>
                  <div class="cs-card-sub">
                    Perbandingan bobot fitur utama MLP Tuned vs Random Forest pada 1.000 sampel uji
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
            format_func=lambda n: f"Top {n} Fitur" if n < 78 else "Semua (78 Fitur)",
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
                        <div class="cs-card-head">
                          <div>
                            <div class="cs-card-title">Top {jumlah_baris} Mean |SHAP|: MLP Tuned</div>
                            <div class="cs-card-sub">GradientExplainer (200 latar latih, n=1.000 uji)</div>
                          </div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    buat_html_shap_ranking_bars(
                        df_imp_mlp, warna_batang=WARNA_AKSEN, jumlah=jumlah_baris
                    ),
                    unsafe_allow_html=True,
                )
        with s2:
            with st.container(border=True):
                st.markdown(
                    rapikan_html(
                        f"""
                        <div class="cs-card-head">
                          <div>
                            <div class="cs-card-title">Top {jumlah_baris} Mean |SHAP|: Random Forest</div>
                            <div class="cs-card-sub">TreeExplainer (n=1.000 sampel uji yang sama)</div>
                          </div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    buat_html_shap_ranking_bars(
                        df_imp_rf, warna_batang="#52525B", jumlah=jumlah_baris
                    ),
                    unsafe_allow_html=True,
                )
    else:
        st.warning("Data peringkat SHAP global belum ditemukan di outputs/logs/.")

    with st.container(border=True):
        st.markdown(
            rapikan_html(
                """
                <div class="cs-card-head">
                  <div>
                    <div class="cs-card-title">Validasi Konsistensi Faktor Risiko Antar-Algoritma</div>
                    <div class="cs-card-sub">Perbandingan Top 15 Mean |SHAP| MLP Tuned vs Random Forest</div>
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        tampilkan_gambar_aman(
            FIGURES_DIR / "19_shap_importance_comparison.png",
            "Perbandingan Top 15 Mean |SHAP value| antara MLP Tuned dan Random Forest pada 1.000 sampel uji terstratifikasi.",
        )

    with st.container(border=True):
        st.markdown(
            '<div class="cs-card-title" style="margin-bottom:8px;">'
            "Distribusi Dampak Fitur (Beeswarm dan Penjelasan Lokal)</div>",
            unsafe_allow_html=True,
        )
        sub_b1, sub_b2, sub_b3 = st.tabs(
            [
                "Beeswarm: MLP Tuned",
                "Beeswarm: Random Forest",
                "Penjelasan SHAP Lokal",
            ]
        )
        with sub_b1:
            p_kiri, p_kanan = st.columns([1.08, 1], gap="medium")
            with p_kiri:
                tampilkan_gambar_aman(
                    FIGURES_DIR / "17_shap_beeswarm_mlp.png",
                    "SHAP Beeswarm Summary Plot Top 15 Fitur: MLP Tuned (GradientExplainer, n=1.000).",
                )
            with p_kanan:
                st.markdown(
                    buat_kartu_panduan_shap(
                        judul="Panduan Beeswarm: MLP Tuned",
                        cara_baca=(
                            "Sumbu X menampilkan arah dampak SHAP terhadap skor risiko "
                            "(kanan > 0 menaikkan risiko, kiri < 0 menurunkan risiko). "
                            "Titik merah menandakan nilai fitur tinggi/aktif (Ya = 1) dan "
                            "titik biru menandakan nilai rendah/tidak aktif (Tidak = 0)."
                        ),
                        temuan=[
                            (
                                "Sex_Male (0.0255)",
                                "Titik merah terkumpul di sisi kanan, menandakan profil laki-laki meningkatkan risiko dasar.",
                            ),
                            (
                                "ChestScan_Yes (0.0250)",
                                "Riwayat pemeriksaan CT/Chest Scan menjadi sinyal klinis terkuat kedua di kohort uji.",
                            ),
                            (
                                "HadAngina_Yes (0.0218)",
                                "Menghasilkan ekor SHAP positif terpanjang bagi responden dengan gejala koroner.",
                            ),
                        ],
                        konteks="Dihitung dengan GradientExplainer (200 sampel latar latih) pada n = 1.000 sampel uji.",
                        legenda_items=[
                            ("#9F1239", "Nilai Fitur Tinggi / Ya"),
                            ("#0F766E", "Nilai Fitur Rendah / Tidak"),
                        ],
                    ),
                    unsafe_allow_html=True,
                )
        with sub_b2:
            p_kiri, p_kanan = st.columns([1.08, 1], gap="medium")
            with p_kiri:
                tampilkan_gambar_aman(
                    FIGURES_DIR / "18_shap_beeswarm_rf.png",
                    "SHAP Beeswarm Summary Plot Top 15 Fitur: Random Forest (TreeExplainer, n=1.000).",
                )
            with p_kanan:
                st.markdown(
                    buat_kartu_panduan_shap(
                        judul="Panduan Beeswarm: Random Forest",
                        cara_baca=(
                            "Sumbu X menampilkan kontribusi eksak TreeExplainer terhadap probabilitas "
                            "kelas positif. Pemisahan tegas antara titik merah dan biru menandakan "
                            "aturan pemecahan pohon yang konsisten."
                        ),
                        temuan=[
                            (
                                "HadAngina_Yes (0.1101)",
                                "Prediktor nomor satu dengan lonjakan risiko positif paling dominan.",
                            ),
                            (
                                "ChestScan_Yes (0.0643)",
                                "Mengonfirmasi temuan MLP bahwa riwayat pemindaian dada adalah indikator kunci.",
                            ),
                            (
                                "RemovedTeeth_None (0.0404) & Sex_Male (0.0297)",
                                "Kesehatan gigi utuh menekan risiko ke kiri, sementara faktor demografi tetap di Top 6.",
                            ),
                        ],
                        konteks="Dievaluasi pada n = 1.000 sampel uji yang sama dengan MLP Tuned.",
                        legenda_items=[
                            ("#9F1239", "Nilai Fitur Tinggi / Ya"),
                            ("#0F766E", "Nilai Fitur Rendah / Tidak"),
                        ],
                    ),
                    unsafe_allow_html=True,
                )
        with sub_b3:
            p_kiri, p_kanan = st.columns([1.35, 1], gap="medium")
            with p_kiri:
                tampilkan_gambar_aman(
                    FIGURES_DIR / "20_shap_local_explanations.png",
                    "Kontribusi SHAP lokal Top 10: Pasien Risiko Tinggi (TP #44917) vs Risiko Rendah (TN #22440).",
                )
            with p_kanan:
                st.markdown(
                    buat_kartu_panduan_shap(
                        judul="Panduan Penjelasan Lokal (Data Uji)",
                        cara_baca=(
                            "Batang merah ke kanan menambah skor risiko individu, sedangkan "
                            "batang ke kiri bertindak sebagai faktor protektif yang menahan skor."
                        ),
                        temuan=[
                            (
                                "Risiko Tinggi (TP #44917)",
                                "Kombinasi HadAngina, HadStroke, ChestScan, dan GeneralHealth Poor mendorong skor melewati ambang 0.49.",
                            ),
                            (
                                "Risiko Rendah (TN #22440)",
                                "Usia 30-34 tahun, GeneralHealth Excellent, dan ketiadaan riwayat angina menahan skor di bawah 0.37.",
                            ),
                            (
                                "Kesesuaian Klinis",
                                "Arah kontribusi tiap fitur selaras dengan kondisi kesehatan aktual responden.",
                            ),
                        ],
                        konteks="Dua sampel nyata dari 20% data uji hold-out pada MLP Tuned.",
                        legenda_items=[
                            ("#9F1239", "Menaikkan Risiko (+)"),
                            ("#0F766E", "Menurunkan Risiko (-)"),
                        ],
                    ),
                    unsafe_allow_html=True,
                )

    st.markdown(
        rapikan_html(
            """
            <div class="cs-card">
              <div class="cs-card-title" style="margin-bottom:12px;">
                Catatan Klinis dan Metodologis
              </div>
              <div class="cs-notes-grid">
                <div style="padding:14px 16px; border-radius:8px; background:#F4F4F5;
                            border:1px solid #E4E4E7;">
                  <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:13.5px;
                              font-weight:600; color:#09090B; margin-bottom:6px;">
                    Konsistensi Prediktor Kardiovaskular Utama
                  </div>
                  Baik MLP Tuned maupun Random Forest secara konsisten menempatkan indikator
                  klinis inti (<code>HadAngina</code>, <code>ChestScan</code>,
                  <code>Sex_Male</code>, <code>RemovedTeeth</code>,
                  <code>GeneralHealth</code>, <code>AgeCategory</code>, dan
                  <code>HadStroke</code>) sebagai kontributor paling dominan terhadap prediksi
                  risiko serangan jantung.
                </div>
                <div style="padding:14px 16px; border-radius:8px; background:#F4F4F5;
                            border:1px solid #E4E4E7;">
                  <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:13.5px;
                              font-weight:600; color:#09090B; margin-bottom:6px;">
                    Reverse Causality pada AlcoholDrinkers
                  </div>
                  Pada data survei potong lintang (<em>cross-sectional</em>) CDC BRFSS 2022,
                  fitur <code>AlcoholDrinkers</code> tampak sedikit menurunkan skor risiko.
                  Fenomena ini adalah <em>sick-quitter effect</em> (pasien jantung cenderung
                  berhenti minum alkohol setelah didiagnosis), bukan efek protektif medis.
                </div>
                <div style="padding:14px 16px; border-radius:8px; background:#F4F4F5;
                            border:1px solid #E4E4E7;">
                  <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:13.5px;
                              font-weight:600; color:#09090B; margin-bottom:6px;">
                    Potensi Post-Event / Proxy Predictors
                  </div>
                  Pada data survei potong lintang CDC BRFSS 2022, tingginya pengaruh
                  <code>HadAngina</code> dan <code>ChestScan</code> sebagian mencerminkan
                  gejala atau pemeriksaan yang dilakukan bersamaan maupun setelah kejadian
                  kardiovaskular (<em>post-event bias</em>), bukan semata prediktor prospektif.
                </div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
