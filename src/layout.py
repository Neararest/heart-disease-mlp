"""Shell UI editorial: loader CSS, masthead, underline tabs, dan helper gambar."""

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


def terapkan_design_system() -> None:
    """Menginjeksikan stylesheet Editorial Clinical."""
    css_text = STYLE_CSS_PATH.read_text(encoding="utf-8")
    st.markdown(rapikan_html(f"<style>\n{css_text}\n</style>"), unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _baca_bytes_gambar(path_str: str) -> bytes:
    """Membaca bytes gambar secara ter-cache agar tidak putus saat rerun Streamlit."""
    return Path(path_str).read_bytes()


def tampilkan_gambar_aman(path_gambar: Path, keterangan: str) -> None:
    """Menampilkan figur evaluasi dari outputs/figures/ secara stabil."""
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
    """Merender masthead editorial bersih dengan akun penguji aktif dan tombol keluar."""
    del metadata
    email_aktif = str(st.session_state.get("auth_email", "")).strip()
    if error_model is None:
        info_model = "Model aktif: <strong>MLP Tuned</strong> &middot; 49,203 observasi uji"
    else:
        info_model = '<span class="cs-masthead-meta--warn">Artefak model perlu diperiksa</span>'

    info_akun = f" &middot; {html.escape(email_aktif)}" if email_aktif else ""
    col_brand, col_logout = st.columns([5.2, 1], gap="small", vertical_alignment="bottom")
    with col_brand:
        st.markdown(
            rapikan_html(
                f"""
                <div class="cs-masthead" style="padding-bottom:6px;">
                  <div>
                    <h1 class="cs-brand-title">CardiovascularScreen</h1>
                    <p class="cs-brand-sub">
                      Skrining risiko penyakit jantung berbasis MLP dan SHAP pada survei CDC BRFSS 2022
                    </p>
                    <div class="cs-masthead-meta" style="margin-top:4px; white-space:normal;">
                      {info_model}{info_akun}
                    </div>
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


def render_top_nav() -> str:
    """Merender navigasi underline tabs yang menempel saat gulir."""
    if st.session_state.get("main_nav_tabs") not in TAB_OPTIONS:
        st.session_state["main_nav_tabs"] = st.session_state.get(
            "halaman_aktif", TAB_OPTIONS[0]
        )

    with st.container(key="top_nav_bar"):
        terpilih = st.segmented_control(
            "Navigasi Utama",
            options=TAB_OPTIONS,
            selection_mode="single",
            label_visibility="collapsed",
            key="main_nav_tabs",
        )
    halaman = terpilih if terpilih in TAB_OPTIONS else st.session_state["halaman_aktif"]
    st.session_state["halaman_aktif"] = halaman
    return halaman
