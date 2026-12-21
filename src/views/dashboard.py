"""Halaman 2: Riwayat Sesi Skrining, ringkasan zona risiko, ekspor CSV, dan hapus sesi."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.charts import buat_altair_riwayat_sesi, buat_html_riwayat_skrining, rapikan_html
from src.layout import render_page_header
from src.state import bersihkan_riwayat_skrining, navigasi_ke


def render_halaman_dashboard(
    df_eval: pd.DataFrame | None,
    metadata: dict[str, Any] | None,
) -> None:
    """Merender halaman Riwayat Sesi khusus pelacakan & ekspor pemeriksaan aktif."""
    del df_eval, metadata
    riwayat = st.session_state["riwayat_skrining"]
    jml_r = sum(1 for r in riwayat if r["zona_kode"] == "rendah")
    jml_s = sum(1 for r in riwayat if r["zona_kode"] == "sedang")
    jml_t = sum(1 for r in riwayat if r["zona_kode"] == "tinggi")
    skor_akhir = f"{riwayat[0]['skor_risiko']:.4f}" if riwayat else "-"

    render_page_header(
        "Riwayat Sesi Skrining",
        "Catatan pemeriksaan tersimpan sementara di browser lokal dan otomatis bersih saat Anda keluar.",
        tag=f"{len(riwayat)} pasien",
    )

    st.markdown(
        rapikan_html(
            f"""
            <div class="cs-metric-grid">
              <div class="cs-metric-card">
                <div class="cs-metric-k">Total Pemeriksaan</div>
                <div class="cs-metric-v">{len(riwayat)}</div>
                <div class="cs-metric-m">Skor terakhir: {skor_akhir}</div>
              </div>
              <div class="cs-metric-card" style="background:#ECFDF5; border-color:#A7F3D0;">
                <div class="cs-metric-k" style="color:#065F46;">Risiko Rendah</div>
                <div class="cs-metric-v" style="color:#065F46;">{jml_r}</div>
                <div class="cs-metric-m" style="color:#065F46;">Di bawah ambang 0.37</div>
              </div>
              <div class="cs-metric-card" style="background:#FFFBEB; border-color:#FDE68A;">
                <div class="cs-metric-k" style="color:#92400E;">Risiko Sedang</div>
                <div class="cs-metric-v" style="color:#92400E;">{jml_s}</div>
                <div class="cs-metric-m" style="color:#92400E;">Rentang 0.37 hingga 0.49</div>
              </div>
              <div class="cs-metric-card" style="background:#FFF1F2; border-color:#FECDD3;">
                <div class="cs-metric-k" style="color:#9F1239;">Risiko Tinggi</div>
                <div class="cs-metric-v" style="color:#9F1239;">{jml_t}</div>
                <div class="cs-metric-m" style="color:#9F1239;">Ambang 0.49 ke atas</div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    if riwayat:
        with st.container(border=True):
            st.markdown(
                rapikan_html(
                    """
                    <div class="cs-card-head">
                      <div>
                        <div class="cs-title">Grafik Skor Pemeriksaan Sesi</div>
                        <div class="cs-sub">Arahkan kursor ke batang untuk detail pasien; garis putus menandai ambang 0.37 dan 0.49</div>
                      </div>
                      <span class="cs-tag">Interaktif</span>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            st.altair_chart(buat_altair_riwayat_sesi(riwayat), use_container_width=True)

    st.markdown(buat_html_riwayat_skrining(riwayat), unsafe_allow_html=True)

    c1, c2, c3, _ = st.columns([1.2, 1.2, 1.2, 2.4], gap="small")
    with c1:
        st.button(
            "Skrining Pasien Baru",
            key="cta_dari_riwayat",
            type="primary",
            width="stretch",
            on_click=navigasi_ke,
            args=("Skrining Pasien",),
        )
    if riwayat:
        df_ekspor = pd.DataFrame(
            [
                {
                    "No": item["nomor"],
                    "Jam": item["waktu"],
                    "Profil": item["profil_ringkas"],
                    "Skor_Risiko": round(float(item["skor_risiko"]), 4),
                    "Zona": item["zona_label"],
                    "Faktor_Utama": item["pendorong_utama"],
                }
                for item in riwayat
            ]
        )
        with c2:
            st.download_button(
                "Unduh CSV Sesi",
                data=df_ekspor.to_csv(index=False).encode("utf-8"),
                file_name="riwayat_skrining_sesi.csv",
                mime="text/csv",
                width="stretch",
            )
        with c3:
            st.button(
                "Bersihkan Sesi",
                key="btn_bersihkan_riwayat",
                type="secondary",
                width="stretch",
                on_click=bersihkan_riwayat_skrining,
            )
