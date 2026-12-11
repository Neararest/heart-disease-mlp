"""Halaman 5: Panduan & Etika — Spesifikasi Metodologi, Ambang OOF, & Disclaimer."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from src.charts import rapikan_html


def render_halaman_panduan(metadata: dict[str, Any] | None) -> None:
    """Halaman 5: Satu CSS Grid Murni 2x2 Sejajar Piksel-demi-Piksel."""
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
            <div class="panduan-grid">
              <div class="panduan-card">
                <div class="card-header-clean" style="margin-bottom:14px;">
                  <div class="card-title">Spesifikasi Model dan Metodologi</div>
                  <span class="pill-meta">Terkunci NB 04</span>
                </div>
                <div style="display:flex; flex-direction:column; flex:1;
                            justify-content:space-between; gap:10px; font-size:13px;">
                  <div style="display:flex; justify-content:space-between; align-items:center;
                              flex-wrap:wrap; gap:8px 12px; padding:11px 13px; border-radius:8px;
                              background:#F8FAFC; border:1px solid #E2E8F0; word-wrap:break-word;">
                    <span style="color:#64748B;">Arsitektur Utama</span>
                    <span class="num-val" style="font-weight:600; color:#0F172A; text-align:right;">
                      {html.escape(arsitektur_txt)}
                    </span>
                  </div>
                  <div style="display:flex; justify-content:space-between; align-items:center;
                              flex-wrap:wrap; gap:8px 12px; padding:11px 13px; border-radius:8px;
                              background:#F8FAFC; border:1px solid #E2E8F0; word-wrap:break-word;">
                    <span style="color:#64748B;">Fungsi Loss &amp; Imbalance</span>
                    <span class="num-val" style="font-weight:600; color:#0F172A; text-align:right;">
                      Focal Loss (&alpha;=0.75, &gamma;=2.0) &middot; Tanpa SMOTE
                    </span>
                  </div>
                  <div style="display:flex; justify-content:space-between; align-items:center;
                              flex-wrap:wrap; gap:8px 12px; padding:11px 13px; border-radius:8px;
                              background:#F8FAFC; border:1px solid #E2E8F0; word-wrap:break-word;">
                    <span style="color:#64748B;">Dimensi Fitur</span>
                    <span class="num-val" style="font-weight:600; color:#0F172A; text-align:right;">
                      38 fitur mentah &rarr; 78 encoded (CDC BRFSS 2022)
                    </span>
                  </div>
                  <div style="display:flex; justify-content:space-between; align-items:center;
                              flex-wrap:wrap; gap:8px 12px; padding:11px 13px; border-radius:8px;
                              background:#F8FAFC; border:1px solid #E2E8F0; word-wrap:break-word;">
                    <span style="color:#64748B;">Data Uji &amp; Parameter</span>
                    <span class="num-val" style="font-weight:600; color:#0F172A; text-align:right;">
                      49,203 uji murni &middot; {n_params:,} param (AdamW)
                    </span>
                  </div>
                </div>
              </div>

              <div class="panduan-card">
                <div class="card-header-clean" style="margin-bottom:14px;">
                  <div class="card-title">Panduan 3 Zona Skor Risiko (Ambang OOF)</div>
                  <span class="pill-meta">{thr_sedang:.2f} / {thr_tinggi:.2f}</span>
                </div>
                <div style="display:flex; flex-direction:column; flex:1;
                            justify-content:space-between; gap:10px; font-size:12.5px;">
                  <div style="padding:10px 13px; border-radius:10px; background:#F8FAFC;
                              border:1px solid #E2E8F0; word-wrap:break-word;">
                    <div style="display:flex; justify-content:space-between; align-items:center;
                                gap:8px; margin-bottom:3px;">
                      <span style="display:inline-flex; align-items:center; gap:7px;
                                   font-weight:600; color:#0F172A;">
                        <span style="width:6px; height:6px; border-radius:9999px; background:#059669; flex-shrink:0;"></span>
                        <span>Risiko Rendah</span>
                      </span>
                      <span class="num-val" style="font-weight:600; color:#0F172A; white-space:nowrap;">&lt; {thr_sedang:.2f}</span>
                    </div>
                    <div style="color:#475569; line-height:1.45;">
                      Indikasi risiko rendah. Pertahankan pola hidup sehat, aktivitas fisik
                      teratur, dan pemeriksaan preventif berkala.
                    </div>
                  </div>
                  <div style="padding:10px 13px; border-radius:10px; background:#F8FAFC;
                              border:1px solid #E2E8F0; word-wrap:break-word;">
                    <div style="display:flex; justify-content:space-between; align-items:center;
                                gap:8px; margin-bottom:3px;">
                      <span style="display:inline-flex; align-items:center; gap:7px;
                                   font-weight:600; color:#0F172A;">
                        <span style="width:6px; height:6px; border-radius:9999px; background:#D97706; flex-shrink:0;"></span>
                        <span>Risiko Sedang (Skrining Medis)</span>
                      </span>
                      <span class="num-val" style="font-weight:600; color:#0F172A; white-space:nowrap;">{thr_sedang:.2f} – &lt; {thr_tinggi:.2f}</span>
                    </div>
                    <div style="color:#475569; line-height:1.45;">
                      Zona sensitivitas skrining tinggi (Recall uji 76.11%). Evaluasi faktor
                      risiko yang dapat dimodifikasi dan jadwalkan cek medis.
                    </div>
                  </div>
                  <div style="padding:10px 13px; border-radius:10px; background:#F8FAFC;
                              border:1px solid #E2E8F0; word-wrap:break-word;">
                    <div style="display:flex; justify-content:space-between; align-items:center;
                                gap:8px; margin-bottom:3px;">
                      <span style="display:inline-flex; align-items:center; gap:7px;
                                   font-weight:600; color:#0F172A;">
                        <span style="width:6px; height:6px; border-radius:9999px; background:#DC2626; flex-shrink:0;"></span>
                        <span>Risiko Tinggi (Optimal F1)</span>
                      </span>
                      <span class="num-val" style="font-weight:600; color:#0F172A; white-space:nowrap;">&gt;= {thr_tinggi:.2f}</span>
                    </div>
                    <div style="color:#475569; line-height:1.45;">
                      Melampaui ambang optimal F1 OOF. Prioritaskan konsultasi langsung dengan
                      dokter atau fasilitas layanan kesehatan.
                    </div>
                  </div>
                </div>
              </div>

              <div class="panduan-card">
                <div class="card-header-clean" style="margin-bottom:14px;">
                  <div class="card-title">Interpretabilitas SHAP dan Catatan Metodologis</div>
                  <span class="pill-meta">Explainable AI</span>
                </div>
                <div style="display:flex; flex-direction:column; flex:1;
                            justify-content:space-between; gap:10px;">
                  <p style="font-size:12.5px; color:#475569; line-height:1.58; margin:0;">
                    Penjelasan berbasis <strong style="color:#0F172A;">GradientExplainer</strong>
                    menggunakan <span class="num-val" style="color:#0F172A; font-weight:600;">200</span>
                    sampel latar data latih untuk evaluasi global <em>offline</em> (Notebook 04 /
                    halaman <em>Analisis SHAP</em>), sedangkan inferensi lokal <em>real-time</em> di
                    aplikasi web memakai <span class="num-val" style="color:#0F172A; font-weight:600;">100</span>
                    sampel latar (<code>shap_background.npy</code>) dengan agregasi aditif dari
                    <span class="num-val" style="color:#0F172A; font-weight:600;">78</span> ke
                    <span class="num-val" style="color:#0F172A; font-weight:600;">38</span> fitur asli.
                  </p>
                  <div style="padding:10px 13px; border-radius:10px; background:#F8FAFC;
                              border:1px solid #E2E8F0; font-size:12px; color:#475569;
                              line-height:1.52; word-wrap:break-word;">
                    <strong style="color:#0F172A;">Reverse Causality:</strong> Pada data survei
                    potong lintang (<em>cross-sectional</em>), <code>AlcoholDrinkers</code> dapat
                    bernilai SHAP negatif akibat <em>sick-quitter effect</em> (pasien berhenti minum
                    alkohol setelah didiagnosis), bukan efek protektif medis.
                  </div>
                  <div style="padding:10px 13px; border-radius:10px; background:#F8FAFC;
                              border:1px solid #E2E8F0; font-size:12px; color:#475569;
                              line-height:1.52; word-wrap:break-word;">
                    <strong style="color:#0F172A;">Post-Event Bias:</strong> Tingginya kontribusi
                    <code>HadAngina</code> dan <code>ChestScan</code> sebagian dapat mencerminkan
                    gejala atau pemeriksaan yang terjadi bersamaan/setelah serangan jantung, bukan
                    semata prediktor kausal prospektif.
                  </div>
                </div>
              </div>

              <div class="panduan-card">
                <div class="card-header-clean" style="margin-bottom:14px;">
                  <div class="card-title">Disclaimer Medis, Privasi, dan Batasan Populasi</div>
                  <span class="pill-meta">Etika Klinis</span>
                </div>
                <ul style="margin:0; padding-left:18px; font-size:12.5px; color:#475569;
                           line-height:1.58; word-wrap:break-word; display:flex;
                           flex-direction:column; flex:1; justify-content:space-between; gap:8px;">
                  <li>
                    <strong style="color:#0F172A;">Bukan Diagnosis Dokter:</strong> CardiovascularScreen
                    berfungsi sebagai alat bantu skrining awal dan edukasi faktor risiko, bukan
                    pengganti pemeriksaan klinis tenaga medis profesional.
                  </li>
                  <li>
                    <strong style="color:#0F172A;">Interpretasi Skor Focal Loss:</strong> Skor keluaran
                    model merupakan indeks risiko relatif yang dioptimalkan untuk pemeringkatan dan
                    pemisahan ambang OOF (<span class="num-val" style="color:#0F172A; font-weight:600;">{thr_sedang:.2f} / {thr_tinggi:.2f}</span>),
                    bukan probabilitas absolut kejadian klinis (selaras dengan <em>Reliability Diagram</em>).
                  </li>
                  <li>
                    <strong style="color:#0F172A;">Privasi Data Pasien:</strong> Seluruh isian
                    formulir dan riwayat skrining hanya disimpan sementara pada sesi lokal
                    browser (memori <code>session_state</code>) dan tidak pernah dikirim ke
                    database atau server eksternal.
                  </li>
                  <li>
                    <strong style="color:#0F172A;">Batasan Populasi:</strong> Model dilatih
                    menggunakan data survei AS (CDC BRFSS 2022), sehingga perbedaan profil
                    demografi dapat memengaruhi kalibrasi absolut skor pada populasi Indonesia.
                  </li>
                </ul>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
