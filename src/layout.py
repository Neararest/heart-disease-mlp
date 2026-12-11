"""Shell UI bersama: loader CSS, konstanta navigasi/SVG/CM, sidebar, topbar, & helper."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.charts import rapikan_html
from src.state import navigasi_ke

STYLE_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"

HALAMAN_NAVIGASI: list[tuple[str, str, str]] = [
    (
        "Dashboard",
        ":material/dashboard:",
        "Skrining risiko penyakit jantung",
    ),
    (
        "Skrining Pasien",
        ":material/monitor_heart:",
        "Formulir 38 fitur klinis CDC 2022 dan kontribusi SHAP lokal",
    ),
    (
        "Evaluasi Model",
        ":material/analytics:",
        "Perbandingan performa MLP Tuned vs Random Forest pada 20% data uji",
    ),
    (
        "Analisis SHAP",
        ":material/hub:",
        "Validasi konsistensi kontributor risiko global dan catatan klinis",
    ),
    (
        "Panduan & Etika",
        ":material/menu_book:",
        "Spesifikasi metodologi, ambang OOF, privasi, dan batasan etika medis",
    ),
]

# Confusion Matrix terkunci dari Notebook 04 pada 20% data uji (49.203 observasi)
CM_EVALUASI_3_TITIK: list[dict[str, Any]] = [
    {
        "skenario": "MLP Tuned — Optimal F1 (t = 0.49)",
        "tn": 44644,
        "fp": 1872,
        "fn": 1251,
        "tp": 1436,
        "aktif": False,
    },
    {
        "skenario": "MLP Tuned — Skrining Medis (t = 0.37)",
        "tn": 39406,
        "fp": 7110,
        "fn": 642,
        "tp": 2045,
        "aktif": True,
    },
    {
        "skenario": "Random Forest — Optimal F1 (t = 0.70)",
        "tn": 44790,
        "fp": 1726,
        "fn": 1303,
        "tp": 1384,
        "aktif": False,
    },
]

SVG_BRAND_PULSE = (
    '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" '
    'stroke="#1A56F0" stroke-width="2.2" stroke-linecap="round" '
    'stroke-linejoin="round">'
    '<polyline points="2 12 6 12 9 4 13 20 16 12 22 12"></polyline></svg>'
)
SVG_KPI_PULSE = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"></path></svg>'
)
SVG_KPI_SHIELD = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>'
    '<path d="M9 12l2 2 4-4"></path></svg>'
)
SVG_KPI_TREND = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round">'
    '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"></polyline>'
    '<polyline points="17 6 23 6 23 12"></polyline></svg>'
)
SVG_KPI_USERS = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round">'
    '<path d="M17 21v-2a4 4 0 00-4-4H5a4 4 0 00-4 4v2"></path>'
    '<circle cx="9" cy="7" r="4"></circle>'
    '<path d="M23 21v-2a4 4 0 00-3-3.87"></path>'
    '<path d="M16 3.13a4 4 0 010 7.75"></path></svg>'
)
SVG_KPI_TARGET = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="9"></circle>'
    '<circle cx="12" cy="12" r="5"></circle>'
    '<circle cx="12" cy="12" r="1.5"></circle></svg>'
)
SVG_CTA_PULSE = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"></path></svg>'
)


def terapkan_design_system() -> None:
    """Menginjeksikan tipografi, sticky headbar, & sistem warna klinis CardiovascularScreen."""
    css_text = STYLE_CSS_PATH.read_text(encoding="utf-8")
    st.markdown(
        rapikan_html(f"<style>\n{css_text}\n</style>"),
        unsafe_allow_html=True,
    )


def tampilkan_gambar_aman(
    path_gambar: Path,
    keterangan: str,
    container_key: str | None = None,
) -> None:
    """Menampilkan figur evaluasi dari outputs/figures/ dengan keterangan rapi."""
    if path_gambar.exists():
        if container_key is not None:
            with st.container(key=container_key):
                st.image(str(path_gambar), width="stretch")
        else:
            st.image(str(path_gambar), width="stretch")
        st.markdown(
            rapikan_html(
                f"""
                <div style="font-size:12px; color:#64748B; line-height:1.45; margin-top:4px;">
                  {html.escape(keterangan)}
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    else:
        st.warning(
            f"Berkas gambar belum tersedia: `{path_gambar.name}`. "
            "Jalankan ulang Notebook 04 untuk menghasilkan visualisasi ini."
        )


def ambil_metrik_skrining_medis(
    df_eval: pd.DataFrame | None,
    metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    """Mengambil metrik terkunci MLP Tuned — Skrining Medis (t = 0.37) & pembanding."""
    baris_list: list[dict[str, Any]] = []
    if df_eval is not None and len(df_eval) > 0:
        baris_list = df_eval.to_dict(orient="records")
    elif metadata is not None:
        baris_list = list(metadata.get("test_evaluation_summary", []))

    peta = {str(b.get("Model_Skenario", "")): b for b in baris_list}
    row_skr = peta.get("MLP Tuned — Skrining Medis (t = 0.37)", {})
    row_opt = peta.get("MLP Tuned — Optimal F1 (t = 0.49)", {})
    row_rf = peta.get("Random Forest — Optimal F1 (t = 0.70)", {})

    cm_skr = CM_EVALUASI_3_TITIK[1]
    tn, fp, fn, tp = cm_skr["tn"], cm_skr["fp"], cm_skr["fn"], cm_skr["tp"]

    return {
        "auc": float(row_skr.get("AUC-ROC", 0.8893)),
        "pr_auc": float(row_skr.get("PR-AUC", 0.4046)),
        "brier": float(row_skr.get("Brier_Score", 0.0865)),
        "recall": float(row_skr.get("Recall", tp / (tp + fn))),
        "specificity": tn / (tn + fp),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "auc_opt": float(row_opt.get("AUC-ROC", 0.8893)),
        "auc_rf": float(row_rf.get("AUC-ROC", 0.8874)),
        "brier_rf": float(row_rf.get("Brier_Score", 0.1080)),
    }


def render_sidebar(metadata: dict[str, Any] | None) -> None:
    """Merender Sidebar Cobalt Blue sejajar dengan headbar & kartu bawah."""
    risiko_cfg = (metadata or {}).get("risk_categories_oof", {})
    thr_sedang = float(risiko_cfg.get("threshold_sedang", 0.37))
    thr_tinggi = float(risiko_cfg.get("threshold_tinggi", 0.49))

    with st.sidebar:
        st.markdown(
            rapikan_html(
                f"""
                <div class="sidebar-brand-bar">
                  <div style="width:32px; height:32px; border-radius:9px; background:#FFFFFF;
                              display:flex; align-items:center; justify-content:center;
                              flex-shrink:0;">
                    {SVG_BRAND_PULSE}
                  </div>
                  <div style="min-width:0;">
                    <div class="sidebar-brand-title">CardiovascularScreen</div>
                    <div style="font-size:11px; color:rgba(255,255,255,0.78);
                                margin-top:2px; font-weight:500;">
                      MLP + SHAP
                    </div>
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        halaman_aktif = st.session_state["halaman_aktif"]
        for nama_menu, ikon_menu, _ in HALAMAN_NAVIGASI:
            tipe = "primary" if halaman_aktif == nama_menu else "secondary"
            st.button(
                nama_menu,
                key=f"nav_{nama_menu}",
                icon=ikon_menu,
                type=tipe,
                width="stretch",
                on_click=navigasi_ke,
                args=(nama_menu,),
            )

        st.markdown(
            rapikan_html(
                f"""
                <div style="border-radius:10px; background:rgba(255,255,255,0.12);
                            border:1px solid rgba(255,255,255,0.22); padding:12px 14px;
                            margin-bottom:8px;">
                  <div style="display:flex; align-items:center; justify-content:space-between;
                              margin-bottom:6px;">
                    <span style="font-size:10.5px; font-weight:600; text-transform:uppercase;
                                 letter-spacing:0.06em; color:rgba(255,255,255,0.80);">
                      MODEL AKTIF
                    </span>
                    <span style="width:7px; height:7px; border-radius:9999px;
                                 background:#34D399; display:inline-block;"></span>
                  </div>
                  <div style="font-size:12.5px; font-weight:600; color:#FFFFFF; line-height:1.35;">
                    MLP Tuned — Skrining Medis
                  </div>
                  <div class="num-val" style="font-size:11.5px; color:rgba(255,255,255,0.84);
                                              margin-top:4px; line-height:1.35;">
                    78 Fitur &bull; CDC BRFSS 2022
                  </div>
                  <div class="num-val" style="font-size:11.5px; color:rgba(255,255,255,0.84);
                                              margin-top:2px; line-height:1.35;">
                    Ambang OOF: {thr_sedang:.2f} / {thr_tinggi:.2f}
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )


def render_topbar(error_model: str | None) -> None:
    """Merender Sticky Headbar bersih (#F4F7FE) bergaris pemisah bawah di 5 halaman."""
    halaman = st.session_state["halaman_aktif"]
    peta_judul = {"Dashboard": "Dashboard Cardiovascular"}
    judul_tampil = peta_judul.get(halaman, halaman)
    peta_sub = {nama: desk for nama, _, desk in HALAMAN_NAVIGASI}
    subjudul = peta_sub.get(halaman, "")

    if error_model is None:
        dot_color = "#059669"
        status_teks = "MLP Tuned &bull; Aktif"
    else:
        dot_color = "#D97706"
        status_teks = "Model Perlu Diperiksa"

    st.markdown(
        rapikan_html(
            f"""
            <div class="sticky-headbar">
              <div>
                <h1 class="page-title">{html.escape(judul_tampil)}</h1>
                <p class="page-subtitle">{html.escape(subjudul)}</p>
              </div>
              <div style="display:inline-flex; align-items:center; gap:8px;
                          background:#FFFFFF; color:#0F172A;
                          border:1px solid #E2E8F0; border-radius:999px;
                          padding:5px 13px; font-size:12px; font-weight:500; flex-shrink:0;">
                <span style="width:7px; height:7px; border-radius:9999px;
                             background:{dot_color}; display:inline-block;"></span>
                <span style="color:#0F172A;">{status_teks}</span>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
