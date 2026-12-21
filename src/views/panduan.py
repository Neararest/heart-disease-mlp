"""Halaman 5: Panduan & Etika, spesifikasi model, alur pakai, privasi, dan disclaimer."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from src.charts import rapikan_html
from src.layout import render_page_header


def render_halaman_panduan(metadata: dict[str, Any] | None) -> None:
    """Merender halaman Panduan & Etika tanpa mengulang catatan SHAP."""
    primary = (metadata or {}).get("primary_model", {})
    cfg = primary.get("config", {})
    n_params = int(primary.get("n_params", 14209))
    risiko_cfg = (metadata or {}).get("risk_categories_oof", {})
    thr_s = float(risiko_cfg.get("threshold_sedang", 0.37))
    thr_t = float(risiko_cfg.get("threshold_tinggi", 0.49))

    arsitektur = (
        f"MLP {cfg.get('hidden_layers', 3)}x{cfg.get('neurons', 64)}, "
        f"{str(cfg.get('activation', 'sigmoid')).title()}, BatchNorm, Dropout {cfg.get('dropout', 0.3)}"
    )

    render_page_header(
        "Panduan & Etika Penggunaan",
        "Spesifikasi arsitektur model, cara membaca zona risiko, privasi sesi, dan batasan klinis aplikasi.",
        tag="Dokumentasi",
    )

    st.markdown(
        rapikan_html(
            f"""
            <div class="cs-grid-2">
              <div class="cs-surface" style="margin-bottom:0;">
                <div class="cs-card-head">
                  <div class="cs-title">Spesifikasi Model</div>
                  <span class="cs-tag">MLP Tuned</span>
                </div>
                <div class="cs-ledger-row">
                  <span class="cs-ledger-k">Arsitektur jaringan</span>
                  <span class="cs-ledger-v num-val">{html.escape(arsitektur)}</span>
                </div>
                <div class="cs-ledger-row">
                  <span class="cs-ledger-k">Fungsi loss dan imbalance</span>
                  <span class="cs-ledger-v num-val">Focal Loss &middot; tanpa SMOTE</span>
                </div>
                <div class="cs-ledger-row">
                  <span class="cs-ledger-k">Dimensi fitur</span>
                  <span class="cs-ledger-v num-val">38 indikator ke 78 encoded</span>
                </div>
                <div class="cs-ledger-row">
                  <span class="cs-ledger-k">Data uji dan parameter</span>
                  <span class="cs-ledger-v num-val">49,203 uji &middot; {n_params:,} parameter</span>
                </div>
              </div>

              <div class="cs-surface" style="margin-bottom:0;">
                <div class="cs-card-head">
                  <div class="cs-title">Acuan Tiga Zona Risiko</div>
                  <span class="cs-tag">{thr_s:.2f} / {thr_t:.2f}</span>
                </div>
                <div style="display:flex; flex-direction:column; gap:8px; font-size:0.86rem;">
                  <div style="padding:10px 12px; border-radius:8px; background:#ECFDF5; border:1px solid #A7F3D0; color:#065F46;">
                    <div style="display:flex; justify-content:space-between; font-weight:700; margin-bottom:2px;">
                      <span>Risiko Rendah</span>
                      <span class="num-val">&lt; {thr_s:.2f}</span>
                    </div>
                    Pertahankan pola hidup sehat, aktivitas fisik rutin, dan pemeriksaan preventif berkala.
                  </div>
                  <div style="padding:10px 12px; border-radius:8px; background:#FFFBEB; border:1px solid #FDE68A; color:#92400E;">
                    <div style="display:flex; justify-content:space-between; font-weight:700; margin-bottom:2px;">
                      <span>Risiko Sedang &middot; Skrining Medis</span>
                      <span class="num-val">{thr_s:.2f} hingga &lt;{thr_t:.2f}</span>
                    </div>
                    Zona sensitivitas tinggi dengan Recall uji 76.11%. Evaluasi faktor gaya hidup dan jadwalkan cek medis.
                  </div>
                  <div style="padding:10px 12px; border-radius:8px; background:#FFF1F2; border:1px solid #FECDD3; color:#9F1239;">
                    <div style="display:flex; justify-content:space-between; font-weight:700; margin-bottom:2px;">
                      <span>Risiko Tinggi &middot; Optimal F1</span>
                      <span class="num-val">&gt;= {thr_t:.2f}</span>
                    </div>
                    Prioritaskan konsultasi langsung dengan dokter atau fasilitas layanan kesehatan terdekat.
                  </div>
                </div>
              </div>

              <div class="cs-surface" style="margin-bottom:0;">
                <div class="cs-card-head">
                  <div class="cs-title">Alur Penggunaan Singkat</div>
                  <span class="cs-tag">3 Langkah</span>
                </div>
                <ol style="margin:0; padding-left:18px; font-size:0.88rem; color:#465A5E; line-height:1.62; display:flex; flex-direction:column; gap:8px;">
                  <li>
                    <strong style="color:#0F1F22;">Isi Profil atau Pilih Contoh:</strong> Lengkapi 3 tab
                    pada menu <strong>Skrining Pasien</strong> (BMI terhitung otomatis) atau klik salah
                    satu tombol contoh untuk simulasi 1-klik.
                  </li>
                  <li>
                    <strong style="color:#0F1F22;">Baca Radial Gauge dan Indikator:</strong> Periksa
                    posisi skor terhadap ambang {thr_s:.2f} dan {thr_t:.2f}, lalu tinjau faktor pendorong
                    dan protektif pasien.
                  </li>
                  <li>
                    <strong style="color:#0F1F22;">Unduh atau Bandingkan Sesi:</strong> Simpan ringkasan
                    laporan teks atau pantau seluruh hasil uji pada menu <strong>Riwayat Sesi</strong>.
                  </li>
                </ol>
              </div>

              <div class="cs-surface" style="margin-bottom:0;">
                <div class="cs-card-head">
                  <div class="cs-title">Disclaimer Medis, Privasi, dan Populasi</div>
                  <span class="cs-tag">Etika Klinis</span>
                </div>
                <ul style="margin:0; padding-left:18px; font-size:0.88rem; color:#465A5E; line-height:1.6; display:flex; flex-direction:column; gap:8px;">
                  <li>
                    <strong style="color:#0F1F22;">Bukan Diagnosis Dokter:</strong> CardiovascularScreen
                    adalah alat bantu skrining awal dan edukasi faktor risiko, bukan pengganti pemeriksaan
                    klinis tenaga medis profesional.
                  </li>
                  <li>
                    <strong style="color:#0F1F22;">Indeks Relatif Focal Loss:</strong> Skor merupakan
                    indeks risiko relatif terhadap ambang OOF
                    <strong class="num-val" style="color:#0F1F22;">{thr_s:.2f} / {thr_t:.2f}</strong>,
                    bukan probabilitas klinis absolut.
                  </li>
                  <li>
                    <strong style="color:#0F1F22;">Privasi Lokal:</strong> Data formulir dan riwayat sesi
                    hanya tersimpan di sesi browser aktif dan dibersihkan otomatis saat Anda menekan
                    <strong>Keluar</strong>.
                  </li>
                  <li>
                    <strong style="color:#0F1F22;">Batasan Populasi:</strong> Model dilatih pada survei
                    Amerika Serikat CDC BRFSS 2022 sehingga perbedaan profil demografi dapat memengaruhi
                    kalibrasi pada populasi Indonesia.
                  </li>
                </ul>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
