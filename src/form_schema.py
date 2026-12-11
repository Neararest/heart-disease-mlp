"""Skema input, pemetaan label bahasa Indonesia <-> CDC 2022, BMI, dan preset demo."""

from __future__ import annotations

from typing import Any

import pandas as pd

KOLOM_NUMERIK_DEFAULT: list[str] = [
    "PhysicalHealthDays",
    "MentalHealthDays",
    "SleepHours",
    "HeightInMeters",
    "WeightInKilograms",
    "BMI",
]

KOLOM_KATEGORIKAL_DEFAULT: list[str] = [
    "Sex",
    "GeneralHealth",
    "LastCheckupTime",
    "PhysicalActivities",
    "RemovedTeeth",
    "HadAngina",
    "HadStroke",
    "HadAsthma",
    "HadSkinCancer",
    "HadCOPD",
    "HadDepressiveDisorder",
    "HadKidneyDisease",
    "HadArthritis",
    "HadDiabetes",
    "DeafOrHardOfHearing",
    "BlindOrVisionDifficulty",
    "DifficultyConcentrating",
    "DifficultyWalking",
    "DifficultyDressingBathing",
    "DifficultyErrands",
    "SmokerStatus",
    "ECigaretteUsage",
    "ChestScan",
    "RaceEthnicityCategory",
    "AgeCategory",
    "AlcoholDrinkers",
    "HIVTesting",
    "FluVaxLast12",
    "PneumoVaxEver",
    "TetanusLast10Tdap",
    "HighRiskLastYear",
    "CovidPos",
]

LABEL_FITUR_ID: dict[str, str] = {
    "PhysicalHealthDays": "Hari Sakit Fisik (30 Hari)",
    "MentalHealthDays": "Hari Masalah Mental (30 Hari)",
    "SleepHours": "Durasi Tidur Harian",
    "HeightInMeters": "Tinggi Badan",
    "WeightInKilograms": "Berat Badan",
    "BMI": "Indeks Massa Tubuh (BMI)",
    "Sex": "Jenis Kelamin",
    "GeneralHealth": "Kondisi Kesehatan Umum",
    "LastCheckupTime": "Cek Kesehatan Terakhir",
    "PhysicalActivities": "Aktivitas Fisik Rutin",
    "RemovedTeeth": "Riwayat Cabut Gigi",
    "HadAngina": "Riwayat Angina / Koroner",
    "HadStroke": "Riwayat Stroke",
    "HadAsthma": "Riwayat Asma",
    "HadSkinCancer": "Riwayat Kanker Kulit",
    "HadCOPD": "Riwayat PPOK / COPD",
    "HadDepressiveDisorder": "Riwayat Depresi",
    "HadKidneyDisease": "Riwayat Penyakit Ginjal",
    "HadArthritis": "Riwayat Radang Sendi",
    "HadDiabetes": "Riwayat Diabetes",
    "DeafOrHardOfHearing": "Gangguan Pendengaran",
    "BlindOrVisionDifficulty": "Gangguan Penglihatan",
    "DifficultyConcentrating": "Kesulitan Konsentrasi",
    "DifficultyWalking": "Kesulitan Berjalan",
    "DifficultyDressingBathing": "Kesulitan Berpakaian",
    "DifficultyErrands": "Kesulitan Aktivitas Luar",
    "SmokerStatus": "Status Merokok",
    "ECigaretteUsage": "Penggunaan Rokok Elektrik",
    "ChestScan": "Riwayat CT / Chest Scan",
    "RaceEthnicityCategory": "Kelompok Ras / Etnis",
    "AgeCategory": "Kelompok Usia",
    "AlcoholDrinkers": "Konsumsi Alkohol",
    "HIVTesting": "Riwayat Tes HIV",
    "FluVaxLast12": "Vaksin Flu (12 Bln)",
    "PneumoVaxEver": "Vaksin Pneumonia",
    "TetanusLast10Tdap": "Vaksin Tetanus (10 Thn)",
    "HighRiskLastYear": "Risiko Infeksi Tinggi",
    "CovidPos": "Riwayat COVID-19",
}

# Label ringkas berbahasa Indonesia khusus grafik & ringkasan kontribusi SHAP lokal
LABEL_SHAP_RINGKAS: dict[str, str] = {
    "PhysicalHealthDays": "Hari Sakit Fisik",
    "MentalHealthDays": "Hari Masalah Mental",
    "SleepHours": "Durasi Tidur",
    "HeightInMeters": "Tinggi Badan",
    "WeightInKilograms": "Berat Badan",
    "BMI": "BMI",
    "Sex": "Jenis Kelamin",
    "GeneralHealth": "Kesehatan Umum",
    "LastCheckupTime": "Cek Terakhir",
    "PhysicalActivities": "Aktivitas Fisik",
    "RemovedTeeth": "Cabut Gigi",
    "HadAngina": "Angina / Koroner",
    "HadStroke": "Stroke",
    "HadAsthma": "Asma",
    "HadSkinCancer": "Kanker Kulit",
    "HadCOPD": "PPOK / COPD",
    "HadDepressiveDisorder": "Depresi",
    "HadKidneyDisease": "Penyakit Ginjal",
    "HadArthritis": "Radang Sendi",
    "HadDiabetes": "Diabetes",
    "DeafOrHardOfHearing": "Pendengaran",
    "BlindOrVisionDifficulty": "Penglihatan",
    "DifficultyConcentrating": "Sulit Konsentrasi",
    "DifficultyWalking": "Sulit Berjalan",
    "DifficultyDressingBathing": "Sulit Berpakaian",
    "DifficultyErrands": "Sulit Aktivitas Luar",
    "SmokerStatus": "Merokok",
    "ECigaretteUsage": "Rokok Elektrik",
    "ChestScan": "CT / Chest Scan",
    "RaceEthnicityCategory": "Ras / Etnis",
    "AgeCategory": "Usia",
    "AlcoholDrinkers": "Alkohol",
    "HIVTesting": "Tes HIV",
    "FluVaxLast12": "Vaksin Flu",
    "PneumoVaxEver": "Vaksin Pneumonia",
    "TetanusLast10Tdap": "Vaksin Tetanus",
    "HighRiskLastYear": "Risiko Infeksi",
    "CovidPos": "COVID-19",
}

# Nilai opsi ringkas khusus tampilan dalam kurung pada label SHAP (kode CDC tetap utuh)
_OPSI_SHAP_RINGKAS: dict[str, dict[str, str]] = {
    "GeneralHealth": {
        "Excellent": "Sangat Baik Sekali",
        "Very good": "Sangat Baik",
        "Good": "Baik",
        "Fair": "Cukup",
        "Poor": "Buruk",
    },
    "AgeCategory": {
        "Age 18 to 24": "18–24 thn",
        "Age 25 to 29": "25–29 thn",
        "Age 30 to 34": "30–34 thn",
        "Age 35 to 39": "35–39 thn",
        "Age 40 to 44": "40–44 thn",
        "Age 45 to 49": "45–49 thn",
        "Age 50 to 54": "50–54 thn",
        "Age 55 to 59": "55–59 thn",
        "Age 60 to 64": "60–64 thn",
        "Age 65 to 69": "65–69 thn",
        "Age 70 to 74": "70–74 thn",
        "Age 75 to 79": "75–79 thn",
        "Age 80 or older": "80+ thn",
    },
    "RaceEthnicityCategory": {
        "Other race only, Non-Hispanic": "Asia / Lainnya",
        "White only, Non-Hispanic": "White",
        "Black only, Non-Hispanic": "Black",
        "Hispanic": "Hispanic",
        "Multiracial, Non-Hispanic": "Multiras",
    },
    "LastCheckupTime": {
        "Within past year (anytime less than 12 months ago)": "Dalam 1 thn",
        "Within past 2 years (1 year but less than 2 years ago)": "1–2 thn lalu",
        "Within past 5 years (2 years but less than 5 years ago)": "2–5 thn lalu",
        "5 or more years ago": "5+ thn lalu",
    },
    "RemovedTeeth": {
        "None of them": "Tidak ada",
        "1 to 5": "1–5 gigi",
        "6 or more, but not all": "6+ gigi",
        "All": "Semua gigi",
    },
    "HadDiabetes": {
        "No": "Tidak",
        "No, pre-diabetes or borderline diabetes": "Pra-diabetes",
        "Yes, but only during pregnancy (female)": "Saat hamil",
        "Yes": "Ya",
    },
    "SmokerStatus": {
        "Never smoked": "Tidak pernah",
        "Former smoker": "Mantan",
        "Current smoker - now smokes some days": "Kadang",
        "Current smoker - now smokes every day": "Setiap hari",
    },
    "ECigaretteUsage": {
        "Never used e-cigarettes in my entire life": "Tidak pernah",
        "Not at all (right now)": "Saat ini tidak",
        "Use them some days": "Kadang",
        "Use them every day": "Setiap hari",
    },
    "TetanusLast10Tdap": {
        "No, did not receive any tetanus shot in the past 10 years": "Tidak",
        "Yes, received Tdap": "Ya, Tdap",
        "Yes, received tetanus shot, but not Tdap": "Ya, Non-Tdap",
        "Yes, received tetanus shot but not sure what type": "Ya, Umum",
    },
    "CovidPos": {
        "No": "Tidak",
        "Tested positive using home test without a health professional": "Ya, Mandiri",
        "Yes": "Ya, Medis",
    },
}

OPSI_YA_TIDAK: list[tuple[str, str]] = [
    ("No", "Tidak"),
    ("Yes", "Ya"),
]

OPSI_KATEGORIKAL: dict[str, list[tuple[str, str]]] = {
    "Sex": [
        ("Female", "Perempuan"),
        ("Male", "Laki-laki"),
    ],
    "GeneralHealth": [
        ("Excellent", "Sangat Baik Sekali (Excellent)"),
        ("Very good", "Sangat Baik (Very good)"),
        ("Good", "Baik (Good)"),
        ("Fair", "Cukup (Fair)"),
        ("Poor", "Buruk (Poor)"),
    ],
    "AgeCategory": [
        ("Age 18 to 24", "18 – 24 tahun"),
        ("Age 25 to 29", "25 – 29 tahun"),
        ("Age 30 to 34", "30 – 34 tahun"),
        ("Age 35 to 39", "35 – 39 tahun"),
        ("Age 40 to 44", "40 – 44 tahun"),
        ("Age 45 to 49", "45 – 49 tahun"),
        ("Age 50 to 54", "50 – 54 tahun"),
        ("Age 55 to 59", "55 – 59 tahun"),
        ("Age 60 to 64", "60 – 64 tahun"),
        ("Age 65 to 69", "65 – 69 tahun"),
        ("Age 70 to 74", "70 – 74 tahun"),
        ("Age 75 to 79", "75 – 79 tahun"),
        ("Age 80 or older", "80 tahun atau lebih"),
    ],
    "RaceEthnicityCategory": [
        ("Other race only, Non-Hispanic", "Asia / Lainnya"),
        ("White only, Non-Hispanic", "White, Non-Hispanic"),
        ("Black only, Non-Hispanic", "Black, Non-Hispanic"),
        ("Hispanic", "Hispanic"),
        ("Multiracial, Non-Hispanic", "Multiras, Non-Hispanic"),
    ],
    "LastCheckupTime": [
        (
            "Within past year (anytime less than 12 months ago)",
            "Dalam 1 tahun terakhir",
        ),
        (
            "Within past 2 years (1 year but less than 2 years ago)",
            "1 – 2 tahun yang lalu",
        ),
        (
            "Within past 5 years (2 years but less than 5 years ago)",
            "2 – 5 tahun yang lalu",
        ),
        ("5 or more years ago", "5 tahun atau lebih yang lalu"),
    ],
    "RemovedTeeth": [
        ("None of them", "Tidak ada yang dicabut"),
        ("1 to 5", "1 – 5 gigi"),
        ("6 or more, but not all", "6 atau lebih (tidak semua)"),
        ("All", "Semua gigi"),
    ],
    "HadDiabetes": [
        ("No", "Tidak"),
        (
            "No, pre-diabetes or borderline diabetes",
            "Pra-diabetes / Borderline",
        ),
        (
            "Yes, but only during pregnancy (female)",
            "Ya, hanya saat kehamilan",
        ),
        ("Yes", "Ya"),
    ],
    "SmokerStatus": [
        ("Never smoked", "Tidak pernah merokok"),
        ("Former smoker", "Mantan perokok"),
        ("Current smoker - now smokes some days", "Perokok aktif (kadang-kadang)"),
        ("Current smoker - now smokes every day", "Perokok aktif (setiap hari)"),
    ],
    "ECigaretteUsage": [
        (
            "Never used e-cigarettes in my entire life",
            "Tidak pernah menggunakan",
        ),
        ("Not at all (right now)", "Pernah, saat ini tidak"),
        ("Use them some days", "Menggunakan kadang-kadang"),
        ("Use them every day", "Menggunakan setiap hari"),
    ],
    "TetanusLast10Tdap": [
        (
            "No, did not receive any tetanus shot in the past 10 years",
            "Tidak menerima dalam 10 tahun terakhir",
        ),
        ("Yes, received Tdap", "Ya, menerima vaksin Tdap"),
        (
            "Yes, received tetanus shot, but not Tdap",
            "Ya, vaksin tetanus (bukan Tdap)",
        ),
        (
            "Yes, received tetanus shot but not sure what type",
            "Ya, tidak yakin jenisnya",
        ),
    ],
    "CovidPos": [
        ("No", "Tidak pernah"),
        (
            "Tested positive using home test without a health professional",
            "Ya (tes mandiri di rumah)",
        ),
        ("Yes", "Ya (konfirmasi tenaga medis)"),
    ],
    "PhysicalActivities": OPSI_YA_TIDAK,
    "HadAngina": OPSI_YA_TIDAK,
    "HadStroke": OPSI_YA_TIDAK,
    "HadAsthma": OPSI_YA_TIDAK,
    "HadSkinCancer": OPSI_YA_TIDAK,
    "HadCOPD": OPSI_YA_TIDAK,
    "HadDepressiveDisorder": OPSI_YA_TIDAK,
    "HadKidneyDisease": OPSI_YA_TIDAK,
    "HadArthritis": OPSI_YA_TIDAK,
    "DeafOrHardOfHearing": OPSI_YA_TIDAK,
    "BlindOrVisionDifficulty": OPSI_YA_TIDAK,
    "DifficultyConcentrating": OPSI_YA_TIDAK,
    "DifficultyWalking": OPSI_YA_TIDAK,
    "DifficultyDressingBathing": OPSI_YA_TIDAK,
    "DifficultyErrands": OPSI_YA_TIDAK,
    "ChestScan": OPSI_YA_TIDAK,
    "AlcoholDrinkers": OPSI_YA_TIDAK,
    "HIVTesting": OPSI_YA_TIDAK,
    "FluVaxLast12": OPSI_YA_TIDAK,
    "PneumoVaxEver": OPSI_YA_TIDAK,
    "HighRiskLastYear": OPSI_YA_TIDAK,
}

# Daftar fitur Riwayat Medis Utama (terlihat langsung di Bagian B)
FITUR_MEDIS_UTAMA: list[str] = [
    "HadAngina",
    "HadStroke",
    "HadDiabetes",
    "ChestScan",
    "DifficultyWalking",
    "HadCOPD",
    "HadKidneyDisease",
    "RemovedTeeth",
    "LastCheckupTime",
]

# Daftar fitur Riwayat Medis Tambahan (ditempatkan dalam expander agar form ringkas)
FITUR_MEDIS_TAMBAHAN: list[str] = [
    "HadAsthma",
    "HadSkinCancer",
    "HadDepressiveDisorder",
    "HadArthritis",
    "DeafOrHardOfHearing",
    "BlindOrVisionDifficulty",
    "DifficultyConcentrating",
    "DifficultyDressingBathing",
    "DifficultyErrands",
    "FluVaxLast12",
    "PneumoVaxEver",
    "HIVTesting",
    "TetanusLast10Tdap",
    "HighRiskLastYear",
    "CovidPos",
]

NILAI_DEFAULT: dict[str, Any] = {
    "Sex": "Male",
    "AgeCategory": "Age 35 to 39",
    "RaceEthnicityCategory": "Other race only, Non-Hispanic",
    "tinggi_cm": 170.0,
    "berat_kg": 68.0,
    "GeneralHealth": "Good",
    "PhysicalHealthDays": 0,
    "MentalHealthDays": 0,
    "SleepHours": 7,
    "LastCheckupTime": "Within past year (anytime less than 12 months ago)",
    "PhysicalActivities": "Yes",
    "RemovedTeeth": "None of them",
    "HadAngina": "No",
    "HadStroke": "No",
    "HadAsthma": "No",
    "HadSkinCancer": "No",
    "HadCOPD": "No",
    "HadDepressiveDisorder": "No",
    "HadKidneyDisease": "No",
    "HadArthritis": "No",
    "HadDiabetes": "No",
    "DeafOrHardOfHearing": "No",
    "BlindOrVisionDifficulty": "No",
    "DifficultyConcentrating": "No",
    "DifficultyWalking": "No",
    "DifficultyDressingBathing": "No",
    "DifficultyErrands": "No",
    "SmokerStatus": "Never smoked",
    "ECigaretteUsage": "Never used e-cigarettes in my entire life",
    "ChestScan": "No",
    "AlcoholDrinkers": "No",
    "HIVTesting": "No",
    "FluVaxLast12": "No",
    "PneumoVaxEver": "No",
    "TetanusLast10Tdap": "No, did not receive any tetanus shot in the past 10 years",
    "HighRiskLastYear": "No",
    "CovidPos": "No",
}

# Sampel True Negative #22440 dari 20% data uji (Skor MLP ~ 0.1157, Risiko Rendah)
PRESET_RISIKO_RENDAH: dict[str, Any] = {
    "Sex": "Female",
    "AgeCategory": "Age 30 to 34",
    "RaceEthnicityCategory": "White only, Non-Hispanic",
    "tinggi_cm": 168.0,
    "berat_kg": 65.8,
    "GeneralHealth": "Excellent",
    "PhysicalHealthDays": 0,
    "MentalHealthDays": 0,
    "SleepHours": 7,
    "LastCheckupTime": "Within past year (anytime less than 12 months ago)",
    "PhysicalActivities": "Yes",
    "RemovedTeeth": "None of them",
    "HadAngina": "No",
    "HadStroke": "No",
    "HadAsthma": "No",
    "HadSkinCancer": "No",
    "HadCOPD": "No",
    "HadDepressiveDisorder": "No",
    "HadKidneyDisease": "No",
    "HadArthritis": "No",
    "HadDiabetes": "No",
    "DeafOrHardOfHearing": "No",
    "BlindOrVisionDifficulty": "No",
    "DifficultyConcentrating": "No",
    "DifficultyWalking": "No",
    "DifficultyDressingBathing": "No",
    "DifficultyErrands": "No",
    "SmokerStatus": "Never smoked",
    "ECigaretteUsage": "Never used e-cigarettes in my entire life",
    "ChestScan": "No",
    "AlcoholDrinkers": "Yes",
    "HIVTesting": "No",
    "FluVaxLast12": "No",
    "PneumoVaxEver": "No",
    "TetanusLast10Tdap": "No, did not receive any tetanus shot in the past 10 years",
    "HighRiskLastYear": "No",
    "CovidPos": "No",
}

# Sampel Skrining #43753 dari 20% data uji (Skor MLP ~ 0.4250, Risiko Sedang)
PRESET_RISIKO_SEDANG: dict[str, Any] = {
    "Sex": "Female",
    "AgeCategory": "Age 75 to 79",
    "RaceEthnicityCategory": "White only, Non-Hispanic",
    "tinggi_cm": 163.0,
    "berat_kg": 88.5,
    "GeneralHealth": "Good",
    "PhysicalHealthDays": 10,
    "MentalHealthDays": 0,
    "SleepHours": 5,
    "LastCheckupTime": "Within past year (anytime less than 12 months ago)",
    "PhysicalActivities": "No",
    "RemovedTeeth": "All",
    "HadAngina": "No",
    "HadStroke": "No",
    "HadAsthma": "No",
    "HadSkinCancer": "No",
    "HadCOPD": "No",
    "HadDepressiveDisorder": "No",
    "HadKidneyDisease": "No",
    "HadArthritis": "Yes",
    "HadDiabetes": "Yes",
    "DeafOrHardOfHearing": "No",
    "BlindOrVisionDifficulty": "No",
    "DifficultyConcentrating": "Yes",
    "DifficultyWalking": "Yes",
    "DifficultyDressingBathing": "No",
    "DifficultyErrands": "Yes",
    "SmokerStatus": "Former smoker",
    "ECigaretteUsage": "Never used e-cigarettes in my entire life",
    "ChestScan": "Yes",
    "AlcoholDrinkers": "Yes",
    "HIVTesting": "No",
    "FluVaxLast12": "No",
    "PneumoVaxEver": "Yes",
    "TetanusLast10Tdap": "No, did not receive any tetanus shot in the past 10 years",
    "HighRiskLastYear": "No",
    "CovidPos": "No",
}

# Sampel True Positive #44917 dari 20% data uji (Skor MLP ~ 0.5722, Risiko Tinggi)
PRESET_RISIKO_TINGGI: dict[str, Any] = {
    "Sex": "Male",
    "AgeCategory": "Age 65 to 69",
    "RaceEthnicityCategory": "Hispanic",
    "tinggi_cm": 170.0,
    "berat_kg": 99.8,
    "GeneralHealth": "Poor",
    "PhysicalHealthDays": 7,
    "MentalHealthDays": 30,
    "SleepHours": 3,
    "LastCheckupTime": "Within past year (anytime less than 12 months ago)",
    "PhysicalActivities": "Yes",
    "RemovedTeeth": "1 to 5",
    "HadAngina": "Yes",
    "HadStroke": "Yes",
    "HadAsthma": "Yes",
    "HadSkinCancer": "Yes",
    "HadCOPD": "No",
    "HadDepressiveDisorder": "No",
    "HadKidneyDisease": "No",
    "HadArthritis": "No",
    "HadDiabetes": "Yes",
    "DeafOrHardOfHearing": "Yes",
    "BlindOrVisionDifficulty": "No",
    "DifficultyConcentrating": "Yes",
    "DifficultyWalking": "Yes",
    "DifficultyDressingBathing": "No",
    "DifficultyErrands": "No",
    "SmokerStatus": "Former smoker",
    "ECigaretteUsage": "Not at all (right now)",
    "ChestScan": "Yes",
    "AlcoholDrinkers": "No",
    "HIVTesting": "No",
    "FluVaxLast12": "No",
    "PneumoVaxEver": "No",
    "TetanusLast10Tdap": "Yes, received tetanus shot but not sure what type",
    "HighRiskLastYear": "No",
    "CovidPos": "Yes",
}


def hitung_bmi(tinggi_cm: float, berat_kg: float) -> tuple[float, str, str]:
    """Menghitung BMI, kategori klinis, dan warna semantik."""
    tinggi_meter = max(float(tinggi_cm) / 100.0, 0.5)
    bmi = float(berat_kg) / (tinggi_meter**2)
    if bmi < 18.5:
        return bmi, "Kurus", "#D97706"
    if bmi < 25.0:
        return bmi, "Normal", "#059669"
    if bmi < 30.0:
        return bmi, "Gemuk", "#D97706"
    return bmi, "Obesitas", "#DC2626"


OPSI_DIABETES_HAMIL = "Yes, but only during pregnancy (female)"


def ambil_opsi_kategorikal_dinamis(
    nama_kolom: str, jenis_kelamin: str
) -> list[tuple[str, str]]:
    """Mengembalikan daftar opsi kategorikal dengan validasi klinis jenis kelamin."""
    opsi = OPSI_KATEGORIKAL[nama_kolom]
    if nama_kolom == "HadDiabetes" and str(jenis_kelamin) == "Male":
        return [(kode, label) for kode, label in opsi if kode != OPSI_DIABETES_HAMIL]
    return opsi


def ambil_label_opsi(nama_kolom: str, nilai_cdc: str) -> str:
    """Mengubah nilai string asli CDC 2022 menjadi label bahasa Indonesia."""
    for kode, label in OPSI_KATEGORIKAL.get(nama_kolom, []):
        if kode == nilai_cdc:
            return label
    return str(nilai_cdc)


def format_nilai_fitur_id(nama_fitur: str, data_input: dict[str, Any]) -> str:
    """Membuat label ringkas berbahasa Indonesia + nilai pilihan pengguna untuk SHAP."""
    label_dasar = LABEL_SHAP_RINGKAS.get(
        nama_fitur, LABEL_FITUR_ID.get(nama_fitur, nama_fitur)
    )
    if nama_fitur == "BMI":
        bmi, _, _ = hitung_bmi(data_input["tinggi_cm"], data_input["berat_kg"])
        return f"{label_dasar} ({bmi:.1f})"
    if nama_fitur == "HeightInMeters":
        return f"{label_dasar} ({float(data_input['tinggi_cm']):.0f} cm)"
    if nama_fitur == "WeightInKilograms":
        return f"{label_dasar} ({float(data_input['berat_kg']):.1f} kg)"
    if nama_fitur in ("PhysicalHealthDays", "MentalHealthDays"):
        return f"{label_dasar} ({int(data_input[nama_fitur])} hari)"
    if nama_fitur == "SleepHours":
        return f"{label_dasar} ({int(data_input[nama_fitur])} jam)"
    if nama_fitur in OPSI_KATEGORIKAL:
        nilai_kode = str(data_input[nama_fitur])
        opsi_ringkas = _OPSI_SHAP_RINGKAS.get(nama_fitur, {})
        nilai_id = opsi_ringkas.get(
            nilai_kode, ambil_label_opsi(nama_fitur, nilai_kode)
        )
        return f"{label_dasar} ({nilai_id})"
    return label_dasar


def ringkas_profil_pasien(data_input: dict[str, Any]) -> dict[str, Any]:
    """Menyusun ringkasan profil pasien (gender, usia singkat, BMI, & chip 1 baris)."""
    gender_id = ambil_label_opsi("Sex", str(data_input["Sex"]))
    usia_raw = ambil_label_opsi("AgeCategory", str(data_input["AgeCategory"]))
    usia_ringkas = (
        usia_raw.replace(" tahun atau lebih", "+ thn")
        .replace(" tahun", " thn")
        .replace(" – ", "–")
    )
    bmi_val, kat_bmi, warna_bmi = hitung_bmi(
        data_input["tinggi_cm"], data_input["berat_kg"]
    )
    chip_teks = f"{gender_id} • {usia_ringkas} • BMI {bmi_val:.1f} ({kat_bmi})"
    return {
        "jenis_kelamin": gender_id,
        "usia_ringkas": usia_ringkas,
        "bmi": bmi_val,
        "kategori_bmi": kat_bmi,
        "warna_bmi": warna_bmi,
        "chip_teks": chip_teks,
    }


def bangun_dataframe_input(
    data_input: dict[str, Any],
    kolom_numerik: list[str] | None = None,
    kolom_kategorikal: list[str] | None = None,
) -> pd.DataFrame:
    """Membentuk DataFrame 1 baris sesuai skema 38 fitur preprocessor.joblib."""
    daftar_num = kolom_numerik or KOLOM_NUMERIK_DEFAULT
    daftar_cat = kolom_kategorikal or KOLOM_KATEGORIKAL_DEFAULT

    tinggi_meter = float(data_input["tinggi_cm"]) / 100.0
    berat_kg = float(data_input["berat_kg"])
    bmi = berat_kg / (tinggi_meter**2)

    baris: dict[str, Any] = {
        "PhysicalHealthDays": float(data_input["PhysicalHealthDays"]),
        "MentalHealthDays": float(data_input["MentalHealthDays"]),
        "SleepHours": float(data_input["SleepHours"]),
        "HeightInMeters": tinggi_meter,
        "WeightInKilograms": berat_kg,
        "BMI": bmi,
    }
    for kolom in daftar_cat:
        baris[kolom] = str(data_input[kolom])

    urutan_kolom = list(daftar_num) + list(daftar_cat)
    return pd.DataFrame([baris])[urutan_kolom]
