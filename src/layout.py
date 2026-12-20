"""Shell UI bersama bergaya EEGScope: brand header, sticky topbar KPI + tabs, dan helper."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.auth import logout_pengguna
from src.charts import rapikan_html

STYLE_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"

TAB_OPTIONS: list[str] = [
    "Ringkasan",
    "Skrining Pasien",
    "Evaluasi Model",
    "Analisis SHAP",
    "Panduan & Etika",
]

CM_EVALUASI_3_TITIK: list[dict[str, Any]] = [
    {
        "skenario": "MLP Tuned - Optimal F1, ambang 0.49",
        "tn": 44644,
        "fp": 1872,
        "fn": 1251,
        "tp": 1436,
        "aktif": False,
    },
    {
        "skenario": "MLP Tuned - Skrining Medis, ambang 0.37",
        "tn": 39406,
        "fp": 7110,
        "fn": 642,
        "tp": 2045,
        "aktif": True,
    },
    {
        "skenario": "Random Forest - Optimal F1, ambang 0.70",
        "tn": 44790,
        "fp": 1726,
        "fn": 1303,
        "tp": 1384,
        "aktif": False,
    },
]

_SVG_LOGO = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'stroke="#FFFFFF" stroke-width="2.3" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<polyline points="2 12 6 12 9 4 13 20 16 12 22 12"></polyline></svg>'
)


def terapkan_design_system() -> None:
    """Menginjeksikan stylesheet klinis modern."""
    css_text = STYLE_CSS_PATH.read_text(encoding="utf-8")
    st.markdown(rapikan_html(f"<style>\n{css_text}\n</style>"), unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _baca_bytes_gambar(path_str: str) -> bytes:
    """Membaca bytes gambar secara ter-cache agar stabil saat rerun Streamlit."""
    return Path(path_str).read_bytes()


def tampilkan_gambar_aman(path_gambar: Path, keterangan: str) -> None:
    """Menampilkan figur evaluasi dari outputs/figures/ secara penuh."""
    if path_gambar.exists():
        st.image(_baca_bytes_gambar(str(path_gambar)), width="stretch")
        st.markdown(
            f'<div class="cs-caption">{html.escape(keterangan)}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.warning(
            f"Berkas gambar belum tersedia: `{path_gambar.name}`. "
            "Jalankan ulang Notebook 04 untuk menghasilkan visualisasi ini."
        )


def _cari_baris_eval(
    baris_list: list[dict[str, Any]],
    kata_wajib: tuple[str, ...],
) -> dict[str, Any]:
    for baris in baris_list:
        nama = str(baris.get("Model_Skenario", ""))
        if all(k in nama for k in kata_wajib):
            return baris
    return {}


def ambil_metrik_skrining_medis(
    df_eval: pd.DataFrame | None,
    metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    """Mengambil metrik evaluasi uji untuk MLP Tuned dan pembanding Random Forest."""
    baris_list: list[dict[str, Any]] = []
    if df_eval is not None and len(df_eval) > 0:
        baris_list = df_eval.to_dict(orient="records")
    elif metadata is not None:
        baris_list = list(metadata.get("test_evaluation_summary", []))

    row_skr = _cari_baris_eval(baris_list, ("MLP Tuned", "Skrining Medis"))
    row_opt = _cari_baris_eval(baris_list, ("MLP Tuned", "Optimal F1"))
    row_rf = _cari_baris_eval(baris_list, ("Random Forest", "Optimal F1"))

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
        "f1_opt": float(row_opt.get("F1-Score", 0.4791)),
        "auc_rf": float(row_rf.get("AUC-ROC", 0.8874)),
        "brier_rf": float(row_rf.get("Brier_Score", 0.1080)),
    }


def render_brand_header(
    metadata: dict[str, Any] | None,
    error_model: str | None,
) -> None:
    """Merender header brand ringkas dengan logo dan tombol keluar."""
    del metadata
    email_aktif = str(st.session_state.get("auth_email", "")).strip()
    sub = "Skrining Risiko Penyakit Jantung · MLP Tuned & SHAP · CDC BRFSS 2022"
    if error_model is not None:
        sub = "Artefak model belum lengkap · periksa folder models/"
    elif email_aktif:
        sub = f"{sub} · {email_aktif}"

    col_brand, col_logout = st.columns([5.8, 1], gap="small", vertical_alignment="center")
    with col_brand:
        st.markdown(
            rapikan_html(
                f"""
                <div class="cs-brand">
                  <div class="cs-logo-box">{_SVG_LOGO}</div>
                  <div style="min-width:0;">
                    <h1 class="cs-brand-title">CardiovascularScreen</h1>
                    <p class="cs-brand-sub">{html.escape(sub)}</p>
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    with col_logout:
        st.button(
            "Keluar",
            key="btn_logout",
            type="secondary",
            width="stretch",
            on_click=logout_pengguna,
        )


def render_sticky_topbar(metrik: dict[str, Any]) -> str:
    """Merender sticky topbar berisi 4 kartu KPI ringkas + full-width shadcn/ui tabs."""
    if st.session_state.get("main_nav_tabs") not in TAB_OPTIONS:
        st.session_state["main_nav_tabs"] = st.session_state.get(
            "halaman_aktif", TAB_OPTIONS[0]
        )

    selisih_auc = metrik["auc_opt"] - metrik["auc_rf"]
    kpi_html = rapikan_html(
        f"""
        <div class="cs-kpi-grid">
          <div class="cs-kpi-card">
            <div class="cs-kpi-title">AUC-ROC Data Uji</div>
            <div class="cs-kpi-val">{metrik['auc']:.4f}</div>
            <div class="cs-kpi-desc">MLP Tuned · {selisih_auc:+.4f} vs RF</div>
          </div>
          <div class="cs-kpi-card">
            <div class="cs-kpi-title">Brier Score Kalibrasi</div>
            <div class="cs-kpi-val">{metrik['brier']:.4f}</div>
            <div class="cs-kpi-desc">Random Forest {metrik['brier_rf']:.4f}</div>
          </div>
          <div class="cs-kpi-card">
            <div class="cs-kpi-title">Observasi Hold-out</div>
            <div class="cs-kpi-val">49,203</div>
            <div class="cs-kpi-desc">Prevalensi positif 5.46%</div>
          </div>
          <div class="cs-kpi-card cs-kpi-card--mint">
            <div class="cs-kpi-title">Recall Ambang 0.37</div>
            <div class="cs-kpi-val">{metrik['recall'] * 100:.2f}%</div>
            <div class="cs-kpi-desc">{metrik['tp']:,} dari {metrik['tp'] + metrik['fn']:,} kasus terdeteksi</div>
          </div>
        </div>
        """
    )

    with st.container(key="sticky_topbar"):
        st.markdown(kpi_html, unsafe_allow_html=True)
        terpilih = st.segmented_control(
            "Navigasi Utama",
            options=TAB_OPTIONS,
            selection_mode="single",
            label_visibility="collapsed",
            key="main_nav_tabs",
            width="stretch",
        )
    halaman = terpilih if terpilih in TAB_OPTIONS else st.session_state["halaman_aktif"]
    st.session_state["halaman_aktif"] = halaman
    return halaman
