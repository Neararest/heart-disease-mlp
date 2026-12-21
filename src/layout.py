"""Shell UI CardioPulse: loader CSS, slim Deep Petrol sidebar, header halaman, dan helper."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.auth import logout_pengguna
from src.charts import rapikan_html
from src.state import navigasi_ke

STYLE_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"

NAV_GROUPS: list[tuple[str, list[str]]] = [
    ("Klinis", ["Skrining Pasien", "Riwayat Sesi"]),
    ("Analitik Model", ["Evaluasi Model", "Analisis SHAP"]),
    ("Dokumentasi", ["Panduan & Etika"]),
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
    '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" '
    'stroke="#FFFFFF" stroke-width="2.3" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<polyline points="2 12 6 12 9 4 13 20 16 12 22 12"></polyline></svg>'
)


def terapkan_design_system() -> None:
    """Menginjeksikan stylesheet CardioPulse Precision Workspace."""
    css_text = STYLE_CSS_PATH.read_text(encoding="utf-8")
    st.markdown(rapikan_html(f"<style>\n{css_text}\n</style>"), unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _baca_bytes_gambar(path_str: str) -> bytes:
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


def render_page_header(judul: str, subjudul: str, tag: str = "") -> None:
    """Merender judul halaman bersih tanpa duplikasi header global."""
    tag_html = f'<span class="cs-tag">{html.escape(tag)}</span>' if tag else ""
    st.markdown(
        rapikan_html(
            f"""
            <div class="cs-page-head">
              <div>
                <h1 class="cs-page-title">{html.escape(judul)}</h1>
                <p class="cs-page-sub">{html.escape(subjudul)}</p>
              </div>
              {tag_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_sidebar_nav(error_model: str | None) -> str:
    """Merender slim Deep Petrol navigation rail di sidebar dengan grouping & logout."""
    halaman_aktif = str(st.session_state.get("halaman_aktif", "Skrining Pasien"))
    jml_riwayat = len(st.session_state.get("riwayat_skrining", []))
    email_aktif = str(st.session_state.get("auth_email", "")).strip()

    with st.sidebar:
        st.markdown(
            rapikan_html(
                f"""
                <div class="cs-sb-brand">
                  <div class="cs-sb-logo">{_SVG_LOGO}</div>
                  <div style="min-width:0;">
                    <div class="cs-sb-name">CardiovascularScreen</div>
                    <div class="cs-sb-tag">CDC BRFSS 2022</div>
                  </div>
                </div>
                <div class="cs-sb-model">
                  <div class="cs-sb-model-k">Model Aktif</div>
                  <div class="cs-sb-model-v">MLP Tuned &middot; 3x64</div>
                  <div class="cs-sb-model-m">Focal Loss &middot; AUC 0.8893 &middot; Recall 76.1%</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        for nama_grup, daftar_halaman in NAV_GROUPS:
            st.markdown(f'<div class="cs-sb-group">{html.escape(nama_grup)}</div>', unsafe_allow_html=True)
            for nama_hal in daftar_halaman:
                label = (
                    f"{nama_hal}  ·  {jml_riwayat}"
                    if nama_hal == "Riwayat Sesi" and jml_riwayat > 0
                    else nama_hal
                )
                aktif = halaman_aktif == nama_hal
                st.button(
                    label,
                    key=f"sb_nav_{nama_hal.lower().replace(' ', '_')}",
                    type="primary" if aktif else "secondary",
                    width="stretch",
                    on_click=navigasi_ke,
                    args=(nama_hal,),
                )

        status_model = "Model siap" if error_model is None else "Artefak model bermasalah"
        st.markdown(
            rapikan_html(
                f"""
                <div class="cs-sb-footer">
                  <div class="cs-sb-user">{html.escape(email_aktif or "Sesi Aktif")}</div>
                  <div>{html.escape(status_model)}</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        st.button(
            "Keluar",
            key="btn_logout",
            type="secondary",
            width="stretch",
            on_click=logout_pengguna,
        )

    return str(st.session_state.get("halaman_aktif", "Skrining Pasien"))
