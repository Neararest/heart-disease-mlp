"""Halaman 5: Panduan & Etika (spesifikasi metodologi, ambang OOF, privasi, dan batasan)."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from src.charts import rapikan_html


def render_halaman_panduan(metadata: dict[str, Any] | None) -> None:
    """Merender halaman Panduan & Etika dalam grid 2x2 yang responsif."""
    primary = (metadata or {}).get("primary_model", {})
    cfg = primary.get("config", {})
    n_params = int(primary.get("n_params", 14209))
    risiko_cfg = (metadata or {}).get("risk_categories_oof", {})
    thr_sedang = float(risiko_cfg.get("threshold_sedang", 0.37))
    thr_tinggi = float(risiko_cfg.get("threshold_tinggi", 0.49))

    arsitektur_txt = (
        f"MLP {cfg.get('hidden_layers', 3)}x{cfg.get('neurons', 64)} "
        f"({str(cfg.get('activation', 'sigmoid')).title()}, BN, "
        f"Dropout {cfg.get('dropout', 0.3)})"
    )

    st.markdown(
        rapikan_html(
            f"""
            <div class="cs-guide-grid">
              <div class="cs-guide-card">
                <div class="cs-card-title">Spesifikasi Model dan Metodologi</div>
                <div style="display:flex; flex-direction:column; gap:8px; font-size:13px;">
                  <div style="display:flex; justify-content:space-between; align-items:baseline;
                              gap:12px; padding:10px 12px; border-radius:8px;
                              background:#F4F4F5; border:1px solid #E4E4E7;">
                    <span style="color:#52525B; flex-shrink:0;">Arsitektur Utama</span>
                    <span class="num-val" style="font-weight:600; color:#09090B; text-align:right;">
                      {html.escape(arsitektur_txt)}
                    </span>
                  </div>
                  <div style="display:flex; justify-content:space-between; align-items:baseline;
                              gap:12px; padding:10px 12px; border-radius:8px;
                              background:#F4F4F5; border:1px solid #E4E4E7;">
                    <span style="color:#52525B; flex-shrink:0;">Loss dan Imbalance</span>
                    <span class="num-val" style="font-weight:600; color:#09090B; text-align:right;">
                      Focal Loss (a=0.75, g=2.0), tanpa SMOTE
                    </span>
                  </div>
                  <div style="display:flex; justify-content:space-between; align-items:baseline;
                              gap:12px; padding:10px 12px; border-radius:8px;
                              background:#F4F4F5; border:1px solid #E4E4E7;">
                    <span style="color:#52525B; flex-shrink:0;">Dimensi Fitur</span>
                    <span class="num-val" style="font-weight:600; color:#09090B; text-align:right;">
                      38 mentah ke 78 encoded (tanpa State)
                    </span>
                  </div>
                  <div style="display:flex; justify-content:space-between; align-items:baseline;
                              gap:12px; padding:10px 12px; border-radius:8px;
                              background:#F4F4F5; border:1px solid #E4E4E7;">
                    <span style="color:#52525B; flex-shrink:0;">Data Uji dan Parameter</span>
                    <span class="num-val" style="font-weight:600; color:#09090B; text-align:right;">
                      49,203 uji murni, {n_params:,} param (AdamW)
                    </span>
                  </div>
                </div>
              </div>

              <div class="cs-guide-card">
                <div class="cs-card-title">Panduan 3 Zona Skor Risiko (Ambang OOF)</div>
                <div style="display:flex; flex-direction:column; gap:8px; font-size:12.5px;">
                  <div style="padding:10px 12px; border-radius:8px; background:#ECFDF5;
                              border:1px solid #A7F3D0;">
                    <div style="display:flex; justify-content:space-between; gap:8px; margin-bottom:3px;">
                      <span style="font-weight:600; color:#065F46;">Risiko Rendah</span>
                      <span class="num-val" style="font-weight:600; color:#065F46;">&lt; {thr_sedang:.2f}</span>
                    </div>
                    <div style="color:#065F46; line-height:1.45;">
                      Indikasi risiko rendah. Pertahankan pola hidup sehat, aktivitas fisik
                      teratur, dan pemeriksaan preventif berkala.
                    </div>
                  </div>
                  <div style="padding:10px 12px; border-radius:8px; background:#FFFBEB;
                              border:1px solid #FDE68A;">
                    <div style="display:flex; justify-content:space-between; gap:8px; margin-bottom:3px;">
                      <span style="font-weight:600; color:#92400E;">Risiko Sedang (Skrining Medis)</span>
                      <span class="num-val" style="font-weight:600; color:#92400E;">{thr_sedang:.2f} sampai &lt;{thr_tinggi:.2f}</span>
                    </div>
                    <div style="color:#92400E; line-height:1.45;">
                      Zona sensitivitas skrining tinggi (Recall uji 76.11%). Evaluasi faktor
                      risiko yang dapat dimodifikasi dan jadwalkan cek medis.
                    </div>
                  </div>
                  <div style="padding:10px 12px; border-radius:8px; background:#FEF2F2;
                              border:1px solid #FECACA;">
                    <div style="display:flex; justify-content:space-between; gap:8px; margin-bottom:3px;">
                      <span style="font-weight:600; color:#991B1B;">Risiko Tinggi (Optimal F1)</span>
                      <span class="num-val" style="font-weight:600; color:#991B1B;">&gt;= {thr_tinggi:.2f}</span>
                    </div>
                    <div style="color:#991B1B; line-height:1.45;">
                      Melampaui ambang optimal F1 OOF. Prioritaskan konsultasi langsung dengan
                      dokter atau fasilitas layanan kesehatan.
                    </div>
                  </div>
                </div>
              </div>

              <div class="cs-guide-card">
                <div class="cs-card-title">Interpretabilitas SHAP dan Catatan Metodologis</div>
                <p style="font-size:12.5px; color:#52525B; line-height:1.58; margin:0;">
                  Penjelasan memakai <strong style="color:#09090B;">GradientExplainer</strong>
                  dengan <span class="num-val" style="color:#09090B; font-weight:600;">200</span>
                  sampel latar data latih untuk analisis global dan
                  <span class="num-val" style="color:#09090B; font-weight:600;">100</span>
                  sampel latar untuk inferensi lokal aplikasi web dengan agregasi aditif dari
                  <span class="num-val" style="color:#09090B; font-weight:600;">78</span> ke
                  <span class="num-val" style="color:#09090B; font-weight:600;">38</span> fitur asli.
                </p>
                <div style="padding:10px 12px; border-radius:8px; background:#F4F4F5;
                            border:1px solid #E4E4E7; font-size:12px; color:#52525B; line-height:1.52;">
                  <strong style="color:#09090B;">Reverse Causality:</strong> Pada data survei
                  potong lintang, <code>AlcoholDrinkers</code> dapat bernilai SHAP negatif akibat
                  <em>sick-quitter effect</em> (pasien berhenti minum alkohol setelah didiagnosis),
                  bukan efek protektif medis.
                </div>
                <div style="padding:10px 12px; border-radius:8px; background:#F4F4F5;
                            border:1px solid #E4E4E7; font-size:12px; color:#52525B; line-height:1.52;">
                  <strong style="color:#09090B;">Post-Event Bias:</strong> Tingginya kontribusi
                  <code>HadAngina</code> dan <code>ChestScan</code> sebagian mencerminkan gejala
                  atau pemeriksaan yang terjadi bersamaan maupun setelah serangan jantung.
                </div>
              </div>

              <div class="cs-guide-card">
                <div class="cs-card-title">Disclaimer Medis, Privasi, dan Batasan Populasi</div>
                <ul style="margin:0; padding-left:18px; font-size:12.5px; color:#52525B;
                           line-height:1.58; display:flex; flex-direction:column; gap:8px;">
                  <li>
                    <strong style="color:#09090B;">Bukan Diagnosis Dokter:</strong> CardiovascularScreen
                    adalah alat bantu skrining awal dan edukasi faktor risiko, bukan pengganti
                    pemeriksaan klinis tenaga medis profesional.
                  </li>
                  <li>
                    <strong style="color:#09090B;">Interpretasi Skor Focal Loss:</strong> Keluaran
                    model merupakan indeks risiko relatif terhadap ambang OOF
                    (<span class="num-val" style="color:#09090B; font-weight:600;">{thr_sedang:.2f} / {thr_tinggi:.2f}</span>),
                    bukan probabilitas absolut kejadian klinis.
                  </li>
                  <li>
                    <strong style="color:#09090B;">Privasi Data Pasien:</strong> Isian formulir
                    dan riwayat skrining hanya disimpan sementara pada sesi lokal browser
                    (<code>session_state</code>) dan tidak dikirim ke server eksternal.
                  </li>
                  <li>
                    <strong style="color:#09090B;">Batasan Populasi:</strong> Model dilatih pada
                    data survei AS (CDC BRFSS 2022), sehingga perbedaan profil demografi dapat
                    memengaruhi kalibrasi skor pada populasi Indonesia.
                  </li>
                </ul>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
