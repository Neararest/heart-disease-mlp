"""Halaman 4: Analisis SHAP — Perbandingan Mean |SHAP|, Beeswarm, & Catatan Klinis."""

from __future__ import annotations

import html

import streamlit as st

from src.charts import buat_html_shap_ranking_bars, rapikan_html
from src.layout import tampilkan_gambar_aman
from src.predictor import FIGURES_DIR, muat_csv_evaluasi


def buat_kartu_panduan_shap(
    judul: str,
    cara_baca: str,
    temuan: list[tuple[str, str]],
    konteks: str,
    legenda_items: list[tuple[str, str]] | None = None,
) -> str:
    """Merender kartu panduan baca & sorotan temuan ringkas sejajar penuh dengan plot."""
    items_html = "".join(
        '<li style="margin-bottom:7px;">'
        f'<strong style="color:#0F172A;">{html.escape(kepala)}:</strong> '
        f"{html.escape(isi)}</li>"
        for kepala, isi in temuan
    )
    blok_legenda = ""
    if legenda_items:
        item_leg = "".join(
            '<span style="display:inline-flex; align-items:center; gap:6px; font-weight:500;">'
            f'<span style="width:10px; height:10px; border-radius:3px; background:{warna}; '
            'display:inline-block; flex-shrink:0;"></span>'
            f"<span>{html.escape(label)}</span></span>"
            for warna, label in legenda_items
        )
        blok_legenda = (
            '<div style="display:flex; flex-wrap:wrap; align-items:center; gap:8px 16px; '
            "padding:8px 12px; border-radius:8px; background:#FFFFFF; "
            'border:1px solid #E2E8F0; font-size:11.5px; color:#475569;">'
            f"{item_leg}</div>"
        )
    return rapikan_html(
        f"""
        <div class="shap-guide-stretch" style="background:#F8FAFC; border:1px solid #E2E8F0;
                    border-radius:10px; padding:16px 18px; flex:1 1 auto; height:100%;
                    box-sizing:border-box; display:flex; flex-direction:column;
                    justify-content:space-between; gap:12px;">
          <div>
            <div class="card-title" style="font-size:14px; margin-bottom:8px;">
              {html.escape(judul)}
            </div>
            <div style="font-size:12.5px; color:#475569; line-height:1.55; margin-bottom:12px;">
              <strong style="color:#0F172A; display:block; margin-bottom:3px;">
                Cara Membaca Plot
              </strong>
              {html.escape(cara_baca)}
            </div>
            <div style="font-size:12.5px; color:#475569; line-height:1.52;">
              <strong style="color:#0F172A; display:block; margin-bottom:5px;">
                3 Temuan Terkuat
              </strong>
              <ul style="margin:0; padding-left:17px;">
                {items_html}
              </ul>
            </div>
          </div>
          <div style="display:flex; flex-direction:column; gap:8px;">
            {blok_legenda}
            <div style="padding:10px 12px; border-radius:8px; background:#FFFFFF;
                        border:1px solid #E2E8F0; font-size:11.5px; color:#64748B; line-height:1.5;">
              <strong style="color:#0F172A;">Konteks Sampel:</strong> {html.escape(konteks)}
            </div>
          </div>
        </div>
        """
    )


def render_halaman_shap() -> None:
    """Halaman 4: Perbandingan Mean |SHAP|, Beeswarm Proporsional, & Catatan Klinis."""
    df_imp_mlp = muat_csv_evaluasi("shap_importance_mlp.csv")
    df_imp_rf = muat_csv_evaluasi("shap_importance_rf.csv")

    c_judul_shap, c_pilih = st.columns(
        [3.6, 1.2], gap="small", vertical_alignment="center"
    )
    with c_judul_shap:
        st.markdown(
            rapikan_html(
                """
                <div>
                  <div class="card-title" style="font-size:15.5px;">
                    Peringkat Pengaruh Global Mean SHAP
                  </div>
                  <div class="card-sub">
                    Perbandingan bobot kontribusi fitur utama MLP Tuned vs Random Forest pada 1.000 sampel uji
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
            format_func=lambda n: f"Tampilkan Top {n} Fitur",
            label_visibility="collapsed",
            key="shap_jumlah_fitur",
        )

    if df_imp_mlp is not None and df_imp_rf is not None:
        s1, s2 = st.columns(2, gap="small")
        with s1:
            with st.container(border=True, height="stretch"):
                st.markdown(
                    rapikan_html(
                        f"""
                        <div class="card-header-clean" style="margin-bottom:4px;">
                          <div>
                            <div class="card-title">Top {jumlah_baris} Mean |SHAP| — MLP Tuned</div>
                            <div class="card-sub">GradientExplainer (bg=200, n=1.000 sampel uji)</div>
                          </div>
                          <span class="pill-meta">Model Utama</span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    buat_html_shap_ranking_bars(
                        df_imp_mlp, warna_batang="#1A56F0", jumlah=jumlah_baris
                    ),
                    unsafe_allow_html=True,
                )
        with s2:
            with st.container(border=True, height="stretch"):
                st.markdown(
                    rapikan_html(
                        f"""
                        <div class="card-header-clean" style="margin-bottom:4px;">
                          <div>
                            <div class="card-title">Top {jumlah_baris} Mean |SHAP| — Random Forest</div>
                            <div class="card-sub">TreeExplainer (n=1.000 sampel uji)</div>
                          </div>
                          <span class="pill-meta">Pembanding</span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    buat_html_shap_ranking_bars(
                        df_imp_rf, warna_batang="#64748B", jumlah=jumlah_baris
                    ),
                    unsafe_allow_html=True,
                )
    else:
        st.warning(
            "File peringkat SHAP (`shap_importance_mlp.csv` / `shap_importance_rf.csv`) "
            "tidak ditemukan di `outputs/logs/`."
        )

    with st.container(border=True):
        st.markdown(
            rapikan_html(
                """
                <div class="card-header-clean" style="margin-bottom:4px;">
                  <div>
                    <div class="card-title">Validasi Konsistensi Faktor Risiko Antar-Algoritma</div>
                    <div class="card-sub">Grafik perbandingan Mean |SHAP| MLP Tuned vs Random Forest</div>
                  </div>
                  <span class="pill-meta">19_shap_importance_comparison.png</span>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        tampilkan_gambar_aman(
            FIGURES_DIR / "19_shap_importance_comparison.png",
            "Perbandingan Top 15 Mean |SHAP value| antara MLP Tuned dan Random Forest pada 1.000 sampel uji terstratifikasi.",
            container_key="shap_cmp_wrap",
        )

    with st.container(border=True):
        st.markdown(
            rapikan_html(
                """
                <div class="card-header-clean" style="margin-bottom:4px;">
                  <div class="card-title">Distribusi Dampak Fitur (SHAP Beeswarm dan SHAP Lokal)</div>
                  <span class="pill-meta">Visualisasi Detail</span>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        sub_b1, sub_b2, sub_b3 = st.tabs(
            [
                "Beeswarm — MLP Tuned",
                "Beeswarm — Random Forest",
                "Penjelasan SHAP Lokal",
            ]
        )
        with sub_b1:
            p_kiri, p_kanan = st.columns([1.05, 1], gap="small")
            with p_kiri:
                tampilkan_gambar_aman(
                    FIGURES_DIR / "17_shap_beeswarm_mlp.png",
                    "SHAP Beeswarm Summary Plot Top 15 Fitur — MLP Tuned (GradientExplainer, n=1.000).",
                    container_key="shap_plot_mlp",
                )
            with p_kanan:
                st.markdown(
                    buat_kartu_panduan_shap(
                        judul="Panduan Beeswarm — MLP Tuned",
                        cara_baca=(
                            "Sumbu X menampilkan arah dampak SHAP terhadap skor indeks risiko "
                            "(kanan > 0 menaikkan risiko, kiri < 0 menurunkan risiko). Titik merah "
                            "menandakan nilai fitur aktif/tinggi (Ya = 1) dan titik biru menandakan "
                            "nilai rendah/tidak aktif (Tidak = 0)."
                        ),
                        temuan=[
                            (
                                "Sex_Male (0.0255)",
                                "Titik merah konsisten terkumpul di sisi kanan, menandakan profil laki-laki meningkatkan risiko dasar.",
                            ),
                            (
                                "ChestScan_Yes (0.0250)",
                                "Riwayat pemeriksaan CT/Chest Scan menjadi sinyal klinis paling kuat kedua di seluruh kohort uji.",
                            ),
                            (
                                "HadAngina_Yes (0.0218)",
                                "Menghasilkan ekor SHAP positif paling panjang dan tajam bagi responden dengan gejala koroner.",
                            ),
                        ],
                        konteks=(
                            "Dihitung memakai GradientExplainer (200 sampel latar data latih) pada "
                            "n = 1.000 observasi uji terstratifikasi tanpa data leakage."
                        ),
                        legenda_items=[
                            ("#E11D48", "Nilai Fitur Tinggi / Ya"),
                            ("#1A56F0", "Nilai Fitur Rendah / Tidak"),
                        ],
                    ),
                    unsafe_allow_html=True,
                )
        with sub_b2:
            p_kiri, p_kanan = st.columns([1.05, 1], gap="small")
            with p_kiri:
                tampilkan_gambar_aman(
                    FIGURES_DIR / "18_shap_beeswarm_rf.png",
                    "SHAP Beeswarm Summary Plot Top 15 Fitur — Random Forest (TreeExplainer, n=1.000).",
                    container_key="shap_plot_rf",
                )
            with p_kanan:
                st.markdown(
                    buat_kartu_panduan_shap(
                        judul="Panduan Beeswarm — Random Forest",
                        cara_baca=(
                            "Sumbu X menampilkan kontribusi eksak TreeExplainer pada probabilitas "
                            "prediksi kelas positif. Pemisahan titik merah (aktif) dan biru (tidak aktif) "
                            "yang tegas mengindikasikan aturan pemecahan pohon yang konsisten."
                        ),
                        temuan=[
                            (
                                "HadAngina_Yes (0.1101)",
                                "Prediktor nomor satu dengan lonjakan risiko positif paling dominan pada seluruh ensemble pohon.",
                            ),
                            (
                                "ChestScan_Yes (0.0643)",
                                "Memperkuat temuan MLP bahwa riwayat pemindaian dada merupakan indikator risiko kardiovaskular kunci.",
                            ),
                            (
                                "RemovedTeeth_None (0.0404) & Sex_Male (0.0297)",
                                "Kesehatan gigi utuh menekan risiko ke kiri, sementara indikator demografi & mobilitas konsisten di Top 6.",
                            ),
                        ],
                        konteks=(
                            "Dievaluasi pada n = 1.000 sampel uji yang persis sama dengan MLP Tuned "
                            "untuk validasi konsistensi prediktor lintas algoritma."
                        ),
                        legenda_items=[
                            ("#E11D48", "Nilai Fitur Tinggi / Ya"),
                            ("#1A56F0", "Nilai Fitur Rendah / Tidak"),
                        ],
                    ),
                    unsafe_allow_html=True,
                )
        with sub_b3:
            p_kiri, p_kanan = st.columns([1.45, 1], gap="small")
            with p_kiri:
                tampilkan_gambar_aman(
                    FIGURES_DIR / "20_shap_local_explanations.png",
                    "Contoh Kontribusi SHAP Lokal Top 10: Pasien Risiko Tinggi (TP #44917) vs Risiko Rendah (TN #22440).",
                    container_key="shap_plot_lokal",
                )
            with p_kanan:
                st.markdown(
                    buat_kartu_panduan_shap(
                        judul="Panduan Penjelasan Lokal (Data Uji)",
                        cara_baca=(
                            "Batang merah ke arah kanan menambah skor risiko individu, sedangkan "
                            "batang biru ke arah kiri bertindak sebagai faktor protektif yang menahan "
                            "skor indeks risiko agar tetap rendah."
                        ),
                        temuan=[
                            (
                                "Kasus Risiko Tinggi (TP #44917)",
                                "Kombinasi HadAngina, HadStroke, ChestScan, dan GeneralHealth Poor mendorong skor melewati ambang 0.49.",
                            ),
                            (
                                "Kasus Risiko Rendah (TN #22440)",
                                "Usia 30–34 tahun, GeneralHealth Excellent, dan tidak adanya riwayat angina/chest scan menahan skor di bawah 0.37.",
                            ),
                            (
                                "Kesesuaian Klinis",
                                "Penjelasan lokal memperlihatkan arah pengaruh tiap faktor secara transparan dan selaras dengan kondisi medis pasien.",
                            ),
                        ],
                        konteks=(
                            "Dua sampel nyata dari 20% data uji hold-out (TP #44917 vs TN #22440) "
                            "yang dievaluasi langsung oleh MLP Tuned."
                        ),
                        legenda_items=[
                            ("#DC2626", "Menaikkan Risiko (+)"),
                            ("#1A56F0", "Menurunkan Risiko (-)"),
                        ],
                    ),
                    unsafe_allow_html=True,
                )

    # Catatan Klinis & Metodologis — Grid Responsif Bersih
    st.markdown(
        rapikan_html(
            """
            <div class="clinical-card" style="padding:18px 20px;">
              <div class="card-title" style="margin-bottom:12px;">
                Catatan Klinis dan Metodologis
              </div>
              <div class="shap-notes-grid">
                <div style="padding:14px 16px; border-radius:10px; background:#F8FAFC;
                            border:1px solid #E2E8F0;">
                  <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:13.5px;
                              font-weight:600; color:#0F172A; margin-bottom:6px;">
                    Konsistensi Prediktor Kardiovaskular Utama
                  </div>
                  Baik MLP Tuned maupun Random Forest secara konsisten menempatkan indikator
                  klinis inti—<code>HadAngina</code>, <code>ChestScan</code>,
                  <code>Sex_Male</code>, <code>RemovedTeeth</code>,
                  <code>GeneralHealth</code>, <code>AgeCategory</code>, dan
                  <code>HadStroke</code>—sebagai kontributor paling dominan terhadap prediksi
                  risiko serangan jantung.
                </div>
                <div style="padding:14px 16px; border-radius:10px; background:#F8FAFC;
                            border:1px solid #E2E8F0;">
                  <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:13.5px;
                              font-weight:600; color:#0F172A; margin-bottom:6px;">
                    Reverse Causality pada AlcoholDrinkers
                  </div>
                  Pada data survei potong lintang (<em>cross-sectional</em>) CDC BRFSS 2022,
                  fitur <code>AlcoholDrinkers</code> tampak sedikit menurunkan skor risiko.
                  Fenomena ini merupakan <em>sick-quitter effect</em> (pasien jantung cenderung
                  berhenti minum alkohol setelah didiagnosis), bukan efek protektif medis.
                </div>
                <div style="padding:14px 16px; border-radius:10px; background:#F8FAFC;
                            border:1px solid #E2E8F0;">
                  <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:13.5px;
                              font-weight:600; color:#0F172A; margin-bottom:6px;">
                    Potensi Post-Event / Proxy Predictors
                  </div>
                  Pada data survei potong lintang (<em>cross-sectional</em>) CDC BRFSS 2022,
                  tingginya pengaruh <code>HadAngina</code> dan <code>ChestScan</code> sebagian
                  dapat mencerminkan gejala atau prosedur pemeriksaan yang dilakukan bersamaan
                  maupun setelah kejadian kardiovaskular (<em>post-event bias</em>), bukan
                  semata prediktor kausal prospektif.
                </div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
