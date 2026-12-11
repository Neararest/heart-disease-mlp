"""CardiovascularScreen — Entry point & router utama aplikasi Streamlit MLP + SHAP."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.layout import render_sidebar, render_topbar, terapkan_design_system
from src.predictor import (
    muat_bundel_model,
    muat_csv_evaluasi,
    muat_metadata_deployment,
)
from src.state import inisialisasi_state
from src.views import (
    render_halaman_dashboard,
    render_halaman_evaluasi,
    render_halaman_panduan,
    render_halaman_shap,
    render_halaman_skrining,
)


def main() -> None:
    """Entry point utama aplikasi Streamlit CardiovascularScreen."""
    st.set_page_config(
        page_title="CardiovascularScreen — Skrining Risiko Penyakit Jantung (MLP + SHAP)",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    terapkan_design_system()
    inisialisasi_state()

    metadata = muat_metadata_deployment()
    df_eval = muat_csv_evaluasi("final_test_evaluation.csv")
    render_sidebar(metadata)

    bundel_model: dict[str, Any] | None = None
    error_model: str | None = None
    try:
        bundel_model = muat_bundel_model()
    except Exception as exc:  # noqa: BLE001
        error_model = str(exc)

    render_topbar(error_model)

    halaman = st.session_state["halaman_aktif"]
    if halaman == "Dashboard":
        render_halaman_dashboard(df_eval, metadata)
    elif halaman == "Skrining Pasien":
        render_halaman_skrining(bundel_model, error_model, metadata)
    elif halaman == "Evaluasi Model":
        render_halaman_evaluasi(df_eval, metadata)
    elif halaman == "Analisis SHAP":
        render_halaman_shap()
    else:
        render_halaman_panduan(metadata)


if __name__ == "__main__":
    main()
