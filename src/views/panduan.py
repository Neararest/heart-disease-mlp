"""Halaman 5: Panduan & Etika, spesifikasi model, ambang OOF, privasi, dan batasan."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from src.charts import rapikan_html


def render_halaman_panduan(metadata: dict[str, Any] | None) -> None:
    """Merender halaman Panduan & Etika dalam grid 2 kolom bergaya panel-head."""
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

    st.markdown(
        rapikan_html(
            f"""
            <div class="cs-grid-2">
              <div class="cs-surface" style="margin-bottom:0;">
                <div class="cs-panel-head">
                  <div class="cs-title">Spesifikasi Model dan Metodologi</div>
                  <span class="cs-chip">MLP Tuned</span>
                </div>
                <div class="cs-ledger-row">
                  <span class="cs-ledger-k">Arsitektur utama</span>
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
                <div class="cs-panel-head">
                  <div>
                    <div class="cs-title">Acuan Tiga Zona Skor Risiko</div>
                    <div class="cs-sub">Ambang dari probabilitas out-of-fold data latih</div>
                  </div>
                  <span class="cs-chip">{thr_s:.2f} / {thr_t:.2f}</span>
                </div>
                <div style="display:flex; flex-direction:column; gap:8px; font-size:0.84rem;">
                  <div style="padding:10px 12px; border-radius:7px; background:#CCFBF1; border:1px solid #0F766E; color:#115E59;">
                    <div style="display:flex; justify-content:space-between; font-weight:700; margin-bottom:2px;">
                      <span>Risiko Rendah</span>
                      <span class="num-val">&lt; {thr_s:.2f}</span>
                    </div>
                    Pertahankan pola hidup sehat, aktivitas fisik rutin, dan pemeriksaan preventif berkala.
                  </div>
                  <div style="padding:10px 12px; border-radius:7px; background:#FEF3C7; border:1px solid #F59E0B; color:#92400E;">
                    <div style="display:flex; justify-content:space-between; font-weight:700; margin-bottom:2px;">
                      <span>Risiko Sedang &middot; Zona Skrining Medis</span>
                      <span class="num-val">{thr_s:.2f} hingga &lt;{thr_t:.2f}</span>
                    </div>
                    Zona sensitivitas tinggi dengan Recall uji 76.11%. Evaluasi faktor risiko yang dapat diubah dan jadwalkan cek medis.
                  </div>
                  <div style="padding:10px 12px; border-radius:7px; background:#FFE4E6; border:1px solid #FDA4AF; color:#9F1239;">
                    <div style="display:flex; justify-content:space-between; font-weight:700; margin-bottom:2px;">
                      <span>Risiko Tinggi &middot; Di Atas Optimal F1</span>
                      <span class="num-val">&gt;= {thr_t:.2f}</span>
                    </div>
                    Prioritaskan konsultasi langsung dengan dokter atau fasilitas layanan kesehatan terdekat.
                  </div>
                </div>
              </div>

              <div class="cs-surface" style="margin-bottom:0; display:flex; flex-direction:column; gap:10px;">
                <div class="cs-panel-head" style="margin-bottom:2px;">
                  <div class="cs-title">Interpretabilitas SHAP dan Batasan Data</div>
                  <span class="cs-chip">GradientExplainer</span>
                </div>
                <p style="font-size:0.84rem; color:#475569; line-height:1.55; margin:0;">
                  Penjelasan memakai <strong style="color:#0F172A;">GradientExplainer</strong>
                  dengan 200 sampel latar latih untuk analisis global dan 100 sampel latar untuk
                  inferensi lokal, lalu diagregasi secara aditif dari 78 fitur encoded ke 38 indikator asli.
                </p>
                <div class="cs-panel-muted">
                  <strong style="color:#0F172A;">Reverse Causality:</strong> Pada data survei potong
                  lintang, <code>AlcoholDrinkers</code> dapat bernilai SHAP negatif akibat
                  <em>sick-quitter effect</em> karena pasien berhenti minum alkohol setelah
                  didiagnosis, bukan efek protektif medis.
                </div>
                <div class="cs-panel-muted">
                  <strong style="color:#0F172A;">Post-Event Bias:</strong> Kontribusi besar
                  <code>HadAngina</code> dan <code>ChestScan</code> sebagian mencerminkan gejala
                  atau pemeriksaan yang terjadi bersamaan maupun setelah serangan jantung.
                </div>
              </div>

              <div class="cs-surface" style="margin-bottom:0;">
                <div class="cs-panel-head">
                  <div class="cs-title">Disclaimer Medis, Privasi, dan Populasi</div>
                  <span class="cs-chip">Etika Klinis</span>
                </div>
                <ul style="margin:0; padding-left:18px; font-size:0.84rem; color:#475569; line-height:1.58; display:flex; flex-direction:column; gap:8px;">
                  <li>
                    <strong style="color:#0F172A;">Bukan Diagnosis Dokter:</strong> CardiovascularScreen
                    adalah alat bantu skrining awal dan edukasi faktor risiko, bukan pengganti
                    pemeriksaan klinis tenaga medis profesional.
                  </li>
                  <li>
                    <strong style="color:#0F172A;">Interpretasi Skor Focal Loss:</strong> Keluaran
                    model merupakan indeks risiko relatif terhadap ambang OOF
                    <strong class="num-val" style="color:#0F172A;">{thr_s:.2f} / {thr_t:.2f}</strong>,
                    bukan probabilitas klinis absolut.
                  </li>
                  <li>
                    <strong style="color:#0F172A;">Privasi Data Pasien:</strong> Isian formulir dan
                    riwayat skrining hanya tersimpan sementara pada sesi lokal browser melalui
                    <code>session_state</code> dan tidak dikirim ke server eksternal.
                  </li>
                  <li>
                    <strong style="color:#0F172A;">Batasan Populasi:</strong> Model dilatih pada data
                    survei Amerika Serikat CDC BRFSS 2022, sehingga perbedaan profil demografi dapat
                    memengaruhi kalibrasi skor pada populasi Indonesia.
                  </li>
                </ul>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
