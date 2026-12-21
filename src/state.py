"""Manajemen session_state, validasi klinis, preset 1-klik, dan riwayat sesi."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from src.form_schema import NILAI_DEFAULT, OPSI_DIABETES_HAMIL

HALAMAN_DEFAULT = "Skrining Pasien"


def inisialisasi_state() -> None:
    """Menyiapkan nilai awal navigasi, riwayat sesi, dan state permanen formulir."""
    if "halaman_aktif" not in st.session_state:
        st.session_state["halaman_aktif"] = HALAMAN_DEFAULT
    if "riwayat_skrining" not in st.session_state:
        st.session_state["riwayat_skrining"] = []
    if "hasil_skrining" not in st.session_state:
        st.session_state["hasil_skrining"] = None
    if "data_formulir" not in st.session_state:
        st.session_state["data_formulir"] = dict(NILAI_DEFAULT)
    if "auto_hitung_preset" not in st.session_state:
        st.session_state["auto_hitung_preset"] = False


def simpan_field_formulir(nama_field: str) -> None:
    """Menyalin perubahan widget ke data_formulir dengan validasi Sex/Diabetes."""
    kunci_widget = f"input_{nama_field}"
    if kunci_widget in st.session_state:
        st.session_state["data_formulir"][nama_field] = st.session_state[kunci_widget]
    data_tersimpan = st.session_state["data_formulir"]
    if (
        str(data_tersimpan.get("Sex")) == "Male"
        and str(data_tersimpan.get("HadDiabetes")) == OPSI_DIABETES_HAMIL
    ):
        data_tersimpan["HadDiabetes"] = "No"
        st.session_state["input_HadDiabetes"] = "No"


def sinkronkan_widget_formulir() -> bool:
    """Memulihkan key widget input_* dari data_formulir sebelum widget dirender."""
    diabetes_disesuaikan = False
    data_tersimpan = st.session_state["data_formulir"]
    if (
        str(data_tersimpan.get("Sex")) == "Male"
        and str(data_tersimpan.get("HadDiabetes")) == OPSI_DIABETES_HAMIL
    ):
        data_tersimpan["HadDiabetes"] = "No"
        st.session_state["input_HadDiabetes"] = "No"
        diabetes_disesuaikan = True
    for kunci, nilai_default in NILAI_DEFAULT.items():
        kunci_widget = f"input_{kunci}"
        if kunci_widget not in st.session_state:
            st.session_state[kunci_widget] = data_tersimpan.get(kunci, nilai_default)
    if (
        str(st.session_state.get("input_Sex")) == "Male"
        and str(st.session_state.get("input_HadDiabetes")) == OPSI_DIABETES_HAMIL
    ):
        data_tersimpan["HadDiabetes"] = "No"
        st.session_state["input_HadDiabetes"] = "No"
        diabetes_disesuaikan = True
    return diabetes_disesuaikan


def navigasi_ke(nama_halaman: str) -> None:
    """Berpindah ke halaman yang dipilih pada sidebar."""
    st.session_state["halaman_aktif"] = nama_halaman


def terapkan_preset_formulir(
    preset: dict[str, Any],
    langsung_hitung: bool = False,
) -> None:
    """Menerapkan profil preset atau reset ke seluruh widget formulir skrining."""
    st.session_state["data_formulir"] = dict(preset)
    for kunci, nilai in preset.items():
        st.session_state[f"input_{kunci}"] = nilai
    st.session_state["hasil_skrining"] = None
    st.session_state["auto_hitung_preset"] = langsung_hitung


def bersihkan_riwayat_skrining() -> None:
    """Menghapus catatan riwayat skrining pada sesi browser aktif."""
    st.session_state["riwayat_skrining"] = []
    st.session_state["hasil_skrining"] = None


def kumpulkan_input_pengguna() -> dict[str, Any]:
    """Mengambil seluruh nilai input aktif formulir secara sinkron."""
    data_tersimpan = st.session_state["data_formulir"]
    hasil: dict[str, Any] = {}
    for kunci, nilai_default in NILAI_DEFAULT.items():
        kunci_widget = f"input_{kunci}"
        if kunci_widget in st.session_state:
            data_tersimpan[kunci] = st.session_state[kunci_widget]
        hasil[kunci] = data_tersimpan.get(kunci, nilai_default)
    return hasil


def simpan_ke_riwayat(
    hasil: dict[str, Any],
    profil_ringkas: dict[str, Any],
) -> None:
    """Menyimpan hasil analisis terbaru ke riwayat sesi browser tanpa duplikat."""
    riwayat: list[dict[str, Any]] = st.session_state["riwayat_skrining"]
    snapshot_input = hasil.get("snapshot_input")
    waktu_sekarang = datetime.now().strftime("%H:%M")

    if (
        riwayat
        and snapshot_input is not None
        and riwayat[0].get("snapshot_input") == snapshot_input
    ):
        riwayat[0]["waktu"] = waktu_sekarang
        st.session_state["riwayat_skrining"] = riwayat
        return

    nomor_baru = len(riwayat) + 1
    zona = hasil["zona_risiko"]

    pendorong = hasil.get("faktor_pendorong", [])
    if pendorong:
        pendorong_utama = str(pendorong[0]["Label_Fitur"])
    else:
        pendorong_utama = str(hasil.get("faktor_aktif_utama", "Berdasarkan profil klinis"))

    faktor_utama_2: list[tuple[str, float]] = []
    df_shap_top = hasil.get("df_shap_top")
    if df_shap_top is not None and len(df_shap_top) > 0:
        for _, row in df_shap_top.head(2).iterrows():
            faktor_utama_2.append((str(row["Label_Fitur"]), float(row["Nilai_SHAP"])))

    entri = {
        "nomor": nomor_baru,
        "waktu": waktu_sekarang,
        "profil_ringkas": profil_ringkas["chip_teks"].replace(" (", " · ").replace(")", ""),
        "skor_risiko": float(hasil["skor_risiko"]),
        "zona_label": str(zona["label"]),
        "zona_kode": str(zona["kode"]),
        "rekomendasi": str(zona["rekomendasi"]),
        "pendorong_utama": pendorong_utama,
        "faktor_utama_2": faktor_utama_2,
        "snapshot_input": dict(snapshot_input) if snapshot_input is not None else None,
    }
    riwayat.insert(0, entri)
    st.session_state["riwayat_skrining"] = riwayat
