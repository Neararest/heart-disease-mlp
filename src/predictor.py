"""Pemuatan artefak model, inferensi MLP Tuned, zona risiko, dan SHAP lokal."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

_SHAP_IMPORT_ERROR: str | None = None
try:
    import shap
except Exception as exc:  # noqa: BLE001
    shap = None
    _SHAP_IMPORT_ERROR = str(exc)

_TF_IMPORT_ERROR: str | None = None
try:
    import tensorflow as tf
except Exception as exc:  # noqa: BLE001
    tf = None
    _TF_IMPORT_ERROR = str(exc)

from src.form_schema import (  # noqa: E402
    KOLOM_KATEGORIKAL_DEFAULT,
    KOLOM_NUMERIK_DEFAULT,
    bangun_dataframe_input,
    format_nilai_fitur_id,
    hitung_bmi,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"
LOGS_DIR = PROJECT_DIR / "outputs" / "logs"
FIGURES_DIR = PROJECT_DIR / "outputs" / "figures"

PATH_MODEL_MLP = MODELS_DIR / "best_mlp.keras"
PATH_PREPROCESSOR = MODELS_DIR / "preprocessor.joblib"
PATH_SHAP_BACKGROUND = MODELS_DIR / "shap_background.npy"
PATH_DEPLOYMENT_METADATA = MODELS_DIR / "deployment_metadata.json"


@st.cache_data(show_spinner=False)
def muat_metadata_deployment() -> dict[str, Any] | None:
    """Memuat file models/deployment_metadata.json secara ter-cache."""
    if not PATH_DEPLOYMENT_METADATA.exists():
        return None
    with PATH_DEPLOYMENT_METADATA.open("r", encoding="utf-8") as berkas:
        return json.load(berkas)


@st.cache_data(show_spinner=False)
def muat_csv_evaluasi(nama_file: str) -> pd.DataFrame | None:
    """Memuat berkas CSV hasil evaluasi atau SHAP global dari outputs/logs/."""
    path_csv = LOGS_DIR / nama_file
    if not path_csv.exists():
        return None
    return pd.read_csv(path_csv)


@st.cache_resource(show_spinner="Memuat model MLP Tuned dan SHAP explainer...")
def muat_bundel_model() -> dict[str, Any]:
    """Memuat model MLP, preprocessor, background SHAP, dan GradientExplainer."""
    if tf is None:
        pesan = (
            "TensorFlow tidak dapat dimuat pada lingkungan Python aktif "
            f"({_TF_IMPORT_ERROR}). Pastikan aplikasi dijalankan di Python 3.11 "
            "dengan TensorFlow & NumPy yang kompatibel."
        )
        raise RuntimeError(pesan)

    daftar_wajib = [PATH_MODEL_MLP, PATH_PREPROCESSOR, PATH_SHAP_BACKGROUND]
    hilang = [str(p.relative_to(PROJECT_DIR)) for p in daftar_wajib if not p.exists()]
    if hilang:
        daftar_teks = ", ".join(hilang)
        pesan = f"Artefak model tidak ditemukan: {daftar_teks}"
        raise FileNotFoundError(pesan)

    model_mlp = tf.keras.models.load_model(PATH_MODEL_MLP, compile=False)
    preprocessor = joblib.load(PATH_PREPROCESSOR)
    data_background = np.load(PATH_SHAP_BACKGROUND).astype(np.float32)

    # Bangun graf model sebelum menginisialisasi GradientExplainer (Keras 3 safe)
    _ = model_mlp(data_background[:1], training=False)

    nama_fitur_encoded = [
        nama.replace("num__", "").replace("cat__", "")
        for nama in preprocessor.get_feature_names_out().tolist()
    ]

    explainer_shap = None
    metode_shap = "GradientExplainer (100 sampel latih)"
    peringatan_shap: str | None = None
    if shap is None:
        metode_shap = "Expected Gradients TF (100 sampel latih)"
    else:
        try:
            explainer_shap = shap.GradientExplainer(model_mlp, data_background)
        except Exception:  # noqa: BLE001
            metode_shap = "Expected Gradients TF (100 sampel latih)"

    return {
        "model_mlp": model_mlp,
        "preprocessor": preprocessor,
        "data_background": data_background,
        "explainer_shap": explainer_shap,
        "metode_shap": metode_shap,
        "peringatan_shap": peringatan_shap,
        "encoded_feature_names": nama_fitur_encoded,
    }


def _hitung_expected_gradients_tf(
    model_mlp: Any,
    fitur_pasien: np.ndarray,
    data_background: np.ndarray,
    n_samples: int = 200,
    seed: int = 42,
) -> np.ndarray:
    """Menghitung Expected Gradients (ekivalen GradientExplainer) via tf.GradientTape."""
    rng = np.random.default_rng(seed)
    idx_bg = rng.integers(0, len(data_background), size=n_samples)
    bg_samp = data_background[idx_bg]
    alphas = rng.uniform(0.0, 1.0, size=(n_samples, 1)).astype(np.float32)
    selisih = fitur_pasien - bg_samp
    interp = tf.convert_to_tensor(bg_samp + alphas * selisih, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(interp)
        pred = model_mlp(interp, training=False)
    grads = tape.gradient(pred, interp).numpy()
    return np.mean(selisih * grads, axis=0).astype(np.float32)


def normalisasi_vektor_shap_1d(raw_shap: Any, jumlah_fitur: int) -> np.ndarray:
    """Menyeragamkan keluaran SHAP untuk 1 pasien menjadi vektor NumPy 1D (78,)."""
    if hasattr(raw_shap, "values"):
        raw_shap = raw_shap.values
    if isinstance(raw_shap, list):
        array_shap = np.asarray(raw_shap[1] if len(raw_shap) == 2 else raw_shap[0])
    else:
        array_shap = np.asarray(raw_shap)

    if array_shap.ndim == 3 and array_shap.shape[-1] == 2:
        array_shap = array_shap[:, :, 1]
    vektor = np.squeeze(array_shap).astype(np.float32)
    if vektor.shape != (jumlah_fitur,):
        vektor = vektor.reshape(-1)[:jumlah_fitur]
    return vektor


def petakan_zona_risiko(
    skor_risiko: float, metadata: dict[str, Any] | None
) -> dict[str, Any]:
    """Memetakan skor risiko MLP ke 3 zona OOF dengan token warna desainsistem.md."""
    risiko_cfg = (metadata or {}).get("risk_categories_oof", {})
    threshold_sedang = float(risiko_cfg.get("threshold_sedang", 0.37))
    threshold_tinggi = float(risiko_cfg.get("threshold_tinggi", 0.49))

    if skor_risiko < threshold_sedang:
        return {
            "label": "Risiko Rendah",
            "kode": "rendah",
            "warna_teks": "#065F46",
            "warna_latar": "#ECFDF5",
            "warna_border": "#A7F3D0",
            "threshold_sedang": threshold_sedang,
            "threshold_tinggi": threshold_tinggi,
            "rekomendasi": (
                f"Profil Anda menunjukkan indikasi risiko rendah (< {threshold_sedang:.2f}). "
                "Pertahankan pola hidup sehat, aktivitas fisik rutin, "
                "dan pemeriksaan preventif berkala."
            ),
        }
    if skor_risiko < threshold_tinggi:
        return {
            "label": "Risiko Sedang",
            "kode": "sedang",
            "warna_teks": "#92400E",
            "warna_latar": "#FFFBEB",
            "warna_border": "#FDE68A",
            "threshold_sedang": threshold_sedang,
            "threshold_tinggi": threshold_tinggi,
            "rekomendasi": (
                f"Profil Anda masuk zona skrining medis ({threshold_sedang:.2f} sampai "
                f"<{threshold_tinggi:.2f}; Recall uji 76.11%). "
                "Disarankan evaluasi berkala dan pengendalian faktor risiko "
                "yang dapat dimodifikasi."
            ),
        }
    return {
        "label": "Risiko Tinggi",
        "kode": "tinggi",
        "warna_teks": "#991B1B",
        "warna_latar": "#FEF2F2",
        "warna_border": "#FECACA",
        "threshold_sedang": threshold_sedang,
        "threshold_tinggi": threshold_tinggi,
        "rekomendasi": (
            f"Skor melampaui ambang optimal F1 (>= {threshold_tinggi:.2f}). Sangat disarankan segera "
            "berkonsultasi dengan dokter atau fasilitas kesehatan untuk "
            "pemeriksaan klinis lanjutan."
        ),
    }


def agregasi_shap_fitur_asli(
    vektor_shap_encoded: np.ndarray,
    encoded_feature_names: list[str],
    kolom_numerik: list[str],
    kolom_kategorikal: list[str],
    data_input: dict[str, Any],
    top_n: int | None = None,
) -> pd.DataFrame:
    """Mengagregasi 78 nilai SHAP one-hot kembali ke 38 fitur asli (aditif)."""
    set_numerik = set(kolom_numerik)
    kategorikal_terurut = sorted(kolom_kategorikal, key=len, reverse=True)
    akumulasi: dict[str, float] = {
        fitur: 0.0 for fitur in list(kolom_numerik) + list(kolom_kategorikal)
    }

    for nama_encoded, nilai_shap in zip(
        encoded_feature_names, vektor_shap_encoded, strict=True
    ):
        nilai_float = float(nilai_shap)
        if nama_encoded in set_numerik:
            akumulasi[nama_encoded] += nilai_float
            continue

        cocok = False
        for kolom_cat in kategorikal_terurut:
            if nama_encoded == kolom_cat or nama_encoded.startswith(f"{kolom_cat}_"):
                akumulasi[kolom_cat] += nilai_float
                cocok = True
                break
        if not cocok:
            akumulasi[nama_encoded] = akumulasi.get(nama_encoded, 0.0) + nilai_float

    baris_shap = [
        {
            "Fitur_Asli": fitur,
            "Label_Fitur": format_nilai_fitur_id(fitur, data_input),
            "Nilai_SHAP": nilai,
            "Abs_SHAP": abs(nilai),
            "Arah": "Pendorong Risiko" if nilai >= 0 else "Penurun Risiko",
        }
        for fitur, nilai in akumulasi.items()
    ]
    df_shap = (
        pd.DataFrame(baris_shap)
        .sort_values("Abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )
    if top_n is None:
        return df_shap
    return df_shap.head(top_n).reset_index(drop=True)


def prediksi_dan_jelaskan(
    data_input: dict[str, Any],
    bundel_model: dict[str, Any],
    metadata: dict[str, Any] | None,
    top_n_shap: int = 10,
) -> dict[str, Any]:
    """Menjalankan inferensi 1 pasien pada MLP Tuned beserta SHAP lokal deterministik."""
    waktu_mulai = time.perf_counter()

    fitur_meta = (metadata or {}).get("features", {})
    kolom_numerik = fitur_meta.get("raw_num_cols", KOLOM_NUMERIK_DEFAULT)
    kolom_kategorikal = fitur_meta.get("raw_cat_cols", KOLOM_KATEGORIKAL_DEFAULT)

    df_input = bangun_dataframe_input(data_input, kolom_numerik, kolom_kategorikal)
    fitur_pasien = bundel_model["preprocessor"].transform(df_input).astype(np.float32)

    model_mlp = bundel_model["model_mlp"]
    keluaran = model_mlp(fitur_pasien, training=False)
    skor_risiko = float(np.asarray(keluaran).ravel()[0])

    zona_risiko = petakan_zona_risiko(skor_risiko, metadata)
    bmi_nilai, kategori_bmi, warna_bmi = hitung_bmi(
        data_input["tinggi_cm"], data_input["berat_kg"]
    )

    df_shap_semua: pd.DataFrame | None = None
    df_shap_top: pd.DataFrame | None = None
    peringatan_shap = bundel_model.get("peringatan_shap")
    explainer = bundel_model.get("explainer_shap")

    if explainer is not None or tf is not None:
        try:
            if explainer is not None:
                np.random.seed(42)
                if tf is not None:
                    tf.random.set_seed(42)
                try:
                    raw_shap = explainer.shap_values(fitur_pasien, rseed=42)
                except TypeError:
                    raw_shap = explainer.shap_values(fitur_pasien)
                vektor_shap = normalisasi_vektor_shap_1d(raw_shap, fitur_pasien.shape[1])
            else:
                vektor_shap = _hitung_expected_gradients_tf(
                    model_mlp=model_mlp,
                    fitur_pasien=fitur_pasien,
                    data_background=bundel_model["data_background"],
                )
            df_shap_semua = agregasi_shap_fitur_asli(
                vektor_shap_encoded=vektor_shap,
                encoded_feature_names=bundel_model["encoded_feature_names"],
                kolom_numerik=kolom_numerik,
                kolom_kategorikal=kolom_kategorikal,
                data_input=data_input,
                top_n=None,
            )
            df_shap_top = df_shap_semua.head(top_n_shap).reset_index(drop=True)
        except Exception as exc:  # noqa: BLE001
            peringatan_shap = f"Perhitungan SHAP lokal gagal: {exc}"

    faktor_pendorong: list[dict[str, Any]] = []
    faktor_protektif: list[dict[str, Any]] = []
    if df_shap_semua is not None:
        df_pos = (
            df_shap_semua[df_shap_semua["Nilai_SHAP"] > 0]
            .sort_values("Nilai_SHAP", ascending=False)
            .head(3)
        )
        faktor_pendorong = df_pos.to_dict(orient="records")
        df_neg = (
            df_shap_semua[df_shap_semua["Nilai_SHAP"] < 0]
            .sort_values("Nilai_SHAP", ascending=True)
            .head(3)
        )
        faktor_protektif = df_neg.to_dict(orient="records")

    durasi_ms = round((time.perf_counter() - waktu_mulai) * 1000.0, 1)
    return {
        "skor_risiko": skor_risiko,
        "zona_risiko": zona_risiko,
        "bmi": bmi_nilai,
        "kategori_bmi": kategori_bmi,
        "warna_bmi": warna_bmi,
        "df_shap_top": df_shap_top,
        "faktor_pendorong": faktor_pendorong,
        "faktor_protektif": faktor_protektif,
        "peringatan_shap": peringatan_shap,
        "durasi_ms": durasi_ms,
    }
