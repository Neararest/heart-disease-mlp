"""Komponen visualisasi CardioPulse (Radial Risk Gauge, SHAP bars, tabel, dan laporan)."""

from __future__ import annotations

import html
import math
from datetime import datetime
from typing import Any

import altair as alt
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.form_schema import hitung_bmi

WARNA_TEAL = "#0F6B64"
WARNA_RISIKO = "#9F1239"
WARNA_PROTEKTIF = "#0F6B64"
WARNA_SLATE = "#64748B"
WARNA_SUMBU_NOL = "#C5D3D0"
WARNA_BORDER = "#D2DFDC"
WARNA_TEKS = "#0F1F22"
WARNA_SEKUNDER = "#465A5E"

_WARNA_ZONA: dict[str, tuple[str, str, str]] = {
    "rendah": ("#065F46", "#ECFDF5", "#A7F3D0"),
    "sedang": ("#92400E", "#FFFBEB", "#FDE68A"),
    "tinggi": ("#9F1239", "#FFF1F2", "#FECDD3"),
}

_LABEL_SHAP_ID: dict[str, str] = {
    "Sex_Male": "Jenis Kelamin: Laki-laki",
    "ChestScan_Yes": "Riwayat CT atau Chest Scan: Ya",
    "HadAngina_Yes": "Riwayat Angina atau Koroner: Ya",
    "GeneralHealth_Excellent": "Kesehatan Umum: Prima",
    "GeneralHealth_Very good": "Kesehatan Umum: Sangat Baik",
    "GeneralHealth_Good": "Kesehatan Umum: Baik",
    "GeneralHealth_Fair": "Kesehatan Umum: Cukup",
    "GeneralHealth_Poor": "Kesehatan Umum: Buruk",
    "RemovedTeeth_None of them": "Cabut Gigi: Tidak Ada",
    "RemovedTeeth_1 to 5": "Cabut Gigi: 1-5 Gigi",
    "RemovedTeeth_6 or more, but not all": "Cabut Gigi: 6+ Gigi",
    "RemovedTeeth_All": "Cabut Gigi: Semua",
    "AgeCategory_Age 80 or older": "Usia: 80+ tahun",
    "AgeCategory_Age 75 to 79": "Usia: 75-79 tahun",
    "AgeCategory_Age 70 to 74": "Usia: 70-74 tahun",
    "AgeCategory_Age 65 to 69": "Usia: 65-69 tahun",
    "AgeCategory_Age 60 to 64": "Usia: 60-64 tahun",
    "AgeCategory_Age 55 to 59": "Usia: 55-59 tahun",
    "AgeCategory_Age 50 to 54": "Usia: 50-54 tahun",
    "AgeCategory_Age 45 to 49": "Usia: 45-49 tahun",
    "AgeCategory_Age 40 to 44": "Usia: 40-44 tahun",
    "AgeCategory_Age 35 to 39": "Usia: 35-39 tahun",
    "AgeCategory_Age 30 to 34": "Usia: 30-34 tahun",
    "AgeCategory_Age 25 to 29": "Usia: 25-29 tahun",
    "AgeCategory_Age 18 to 24": "Usia: 18-24 tahun",
    "SmokerStatus_Never smoked": "Status Merokok: Tidak Pernah",
    "SmokerStatus_Former smoker": "Status Merokok: Mantan Perokok",
    "HadStroke_Yes": "Riwayat Stroke: Ya",
    "AlcoholDrinkers_Yes": "Konsumsi Alkohol: Ya",
    "PneumoVaxEver_Yes": "Vaksin Pneumonia: Pernah",
    "DifficultyWalking_Yes": "Kesulitan Berjalan: Ya",
    "HadDiabetes_Yes": "Riwayat Diabetes: Ya",
    "HadDiabetes_No": "Riwayat Diabetes: Tidak",
    "HadArthritis_Yes": "Radang Sendi: Ya",
    "HadCOPD_Yes": "Riwayat PPOK atau COPD: Ya",
    "PhysicalHealthDays": "Hari Sakit Fisik 30 Hari Terakhir",
}


def rapikan_html(teks: str) -> str:
    """Menghapus indentasi dan baris kosong agar HTML dirender utuh di Streamlit."""
    return "\n".join(baris.strip() for baris in teks.splitlines() if baris.strip())


def format_nama_fitur_global(nama_fitur: str) -> str:
    """Mengubah nama fitur encoded menjadi label klinis terbaca utuh."""
    if nama_fitur in _LABEL_SHAP_ID:
        return _LABEL_SHAP_ID[nama_fitur]
    return nama_fitur.replace("_Yes", ": Ya").replace("_No", ": Tidak").replace("_", " ")


def _badge_zona(label: str, kode_zona: str) -> str:
    teks_c, bg_c, border_c = _WARNA_ZONA.get(kode_zona, (WARNA_TEKS, "#EBF1EF", WARNA_BORDER))
    return (
        f'<span class="cs-badge" style="background:{bg_c}; border:1px solid {border_c}; '
        f'color:{teks_c};">{html.escape(label)}</span>'
    )


def _titik_busur(cx: float, cy: float, r: float, fraksi: float) -> tuple[float, float]:
    sudut = math.pi * (1.0 - min(max(fraksi, 0.0), 1.0))
    return cx + r * math.cos(sudut), cy - r * math.sin(sudut)


def _path_busur(cx: float, cy: float, r: float, f0: float, f1: float) -> str:
    x0, y0 = _titik_busur(cx, cy, r, f0)
    x1, y1 = _titik_busur(cx, cy, r, f1)
    return f"M {x0:.2f} {y0:.2f} A {r:.2f} {r:.2f} 0 0 1 {x1:.2f} {y1:.2f}"


def buat_html_radial_risk_gauge(
    skor_risiko: float,
    zona: dict[str, Any],
    profil_chip: str = "",
    batas_skala_maks: float = 0.70,
) -> str:
    """Merender Semi-Circular 180° Radial Risk Gauge ala Withings & HeartFlow."""
    thr_s = float(zona["threshold_sedang"])
    thr_t = float(zona["threshold_tinggi"])
    f_s = min(max(thr_s / batas_skala_maks, 0.05), 0.90)
    f_t = min(max(thr_t / batas_skala_maks, f_s + 0.05), 0.95)
    f_skor = min(max(skor_risiko / batas_skala_maks, 0.015), 0.985)

    cx, cy, r = 130.0, 124.0, 92.0
    sx, sy = _titik_busur(cx, cy, r, f_skor)
    ix, iy = _titik_busur(cx, cy, r - 18.0, f_skor)
    kode = str(zona.get("kode", "rendah"))
    warna_teks = _WARNA_ZONA.get(kode, (WARNA_TEKS, "#EBF1EF", WARNA_BORDER))[0]
    badge = _badge_zona(str(zona["label"]), kode)

    svg_gauge = (
        '<svg viewBox="0 0 260 144" style="width:100%; max-width:270px; display:block; margin:0 auto;" '
        'aria-hidden="true">'
        f'<path d="{_path_busur(cx, cy, r, 0.0, f_s - 0.008)}" fill="none" stroke="#10B981" '
        'stroke-width="14" stroke-linecap="round"></path>'
        f'<path d="{_path_busur(cx, cy, r, f_s + 0.008, f_t - 0.008)}" fill="none" stroke="#F59E0B" '
        'stroke-width="14" stroke-linecap="butt"></path>'
        f'<path d="{_path_busur(cx, cy, r, f_t + 0.008, 1.0)}" fill="none" stroke="#BE123C" '
        'stroke-width="14" stroke-linecap="round"></path>'
        f'<line x1="{ix:.2f}" y1="{iy:.2f}" x2="{sx:.2f}" y2="{sy:.2f}" '
        f'stroke="{WARNA_TEKS}" stroke-width="2.6" stroke-linecap="round"></line>'
        f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="6.5" fill="{warna_teks}" '
        'stroke="#FFFFFF" stroke-width="2.5"></circle>'
        f'<text x="{cx:.0f}" y="102" text-anchor="middle" fill="{warna_teks}" '
        'font-family="Manrope, sans-serif" font-size="30" font-weight="800">'
        f"{skor_risiko:.4f}</text>"
        f'<text x="{cx:.0f}" y="122" text-anchor="middle" fill="{WARNA_SEKUNDER}" '
        'font-family="Source Sans 3, sans-serif" font-size="11.5" font-weight="600">'
        "Indeks Risiko Relatif</text>"
        f'<text x="26" y="140" text-anchor="start" fill="{WARNA_SEKUNDER}" font-size="10.5">0.00</text>'
        f'<text x="{cx:.0f}" y="140" text-anchor="middle" fill="{WARNA_SEKUNDER}" font-size="10.5">'
        f"Ambang {thr_s:.2f} &middot; {thr_t:.2f}</text>"
        f'<text x="234" y="140" text-anchor="end" fill="{WARNA_SEKUNDER}" font-size="10.5">'
        f"{batas_skala_maks:.2f}+</text>"
        "</svg>"
    )

    profil_html = (
        f'<div class="cs-sub" style="text-align:center; margin-bottom:6px;">{html.escape(profil_chip)}</div>'
        if profil_chip
        else ""
    )

    return rapikan_html(
        f"""
        <div class="cs-surface">
          <div class="cs-card-head">
            <div class="cs-title">Hasil Skrining Risiko</div>
            {badge}
          </div>
          {profil_html}
          {svg_gauge}
          <div class="cs-muted" style="margin-top:12px;">
            <strong style="color:{WARNA_TEKS}; display:block; margin-bottom:2px;">Rekomendasi Klinis</strong>
            {html.escape(str(zona["rekomendasi"]))}
          </div>
        </div>
        """
    )


def buat_ringkasan_indikator_aktif(
    data_input: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Menyusun indikator risiko aktif & protektif dari profil input (fallback informatif)."""
    pendorong: list[str] = []
    protektif: list[str] = []

    if data_input.get("HadAngina") == "Yes":
        pendorong.append("Riwayat angina atau penyakit koroner")
    if data_input.get("ChestScan") == "Yes":
        pendorong.append("Riwayat pemeriksaan CT atau Chest Scan")
    if data_input.get("HadStroke") == "Yes":
        pendorong.append("Riwayat stroke")
    if data_input.get("HadDiabetes") == "Yes":
        pendorong.append("Riwayat diabetes")
    if data_input.get("GeneralHealth") in ("Poor", "Fair"):
        pendorong.append("Kondisi kesehatan umum kurang optimal")
    elif data_input.get("GeneralHealth") in ("Excellent", "Very good"):
        protektif.append("Kondisi kesehatan umum baik hingga prima")

    if data_input.get("AgeCategory") in (
        "Age 65 to 69",
        "Age 70 to 74",
        "Age 75 to 79",
        "Age 80 or older",
    ):
        pendorong.append("Kelompok usia 65 tahun ke atas")
    elif data_input.get("AgeCategory") in ("Age 18 to 24", "Age 25 to 29", "Age 30 to 34"):
        protektif.append("Kelompok usia dewasa muda")

    if str(data_input.get("SmokerStatus", "")).startswith("Current") or data_input.get("SmokerStatus") == "Former smoker":
        pendorong.append("Riwayat atau kebiasaan merokok")
    elif data_input.get("SmokerStatus") == "Never smoked":
        protektif.append("Tidak pernah merokok")

    if data_input.get("DifficultyWalking") == "Yes":
        pendorong.append("Kesulitan berjalan atau naik tangga")
    if data_input.get("PhysicalActivities") == "Yes":
        protektif.append("Aktivitas fisik rutin")
    else:
        pendorong.append("Minim aktivitas fisik rutin")

    if data_input.get("RemovedTeeth") == "None of them":
        protektif.append("Kesehatan gigi utuh tanpa cabut gigi")
    elif data_input.get("RemovedTeeth") in ("6 or more, but not all", "All"):
        pendorong.append("Riwayat pencabutan gigi luas")

    bmi, kat_bmi, _ = hitung_bmi(data_input.get("tinggi_cm", 168.0), data_input.get("berat_kg", 68.0))
    if bmi >= 30.0:
        pendorong.append(f"BMI {bmi:.1f} kategori {kat_bmi}")
    elif 18.5 <= bmi < 25.0:
        protektif.append(f"BMI {bmi:.1f} kategori {kat_bmi}")

    return pendorong[:4], protektif[:4]


def buat_html_indikator_profil(
    pendorong: list[str],
    protektif: list[str],
    durasi_ms: float,
    catatan_shap: str = "",
) -> str:
    """Merender kartu indikator profil aktif saat SHAP lokal belum terpasang."""
    item_p = (
        "".join(
            f'<div class="cs-ledger-row" style="padding:5px 0;"><span>{html.escape(t)}</span>'
            f'<span style="color:{WARNA_RISIKO}; font-weight:600; font-size:0.78rem;">Risiko</span></div>'
            for t in pendorong
        )
        if pendorong
        else '<div class="cs-sub">Tidak ada indikator risiko klinis utama yang aktif.</div>'
    )
    item_pr = (
        "".join(
            f'<div class="cs-ledger-row" style="padding:5px 0;"><span>{html.escape(t)}</span>'
            f'<span style="color:{WARNA_PROTEKTIF}; font-weight:600; font-size:0.78rem;">Protektif</span></div>'
            for t in protektif
        )
        if protektif
        else '<div class="cs-sub">Belum ada indikator protektif menonjol.</div>'
    )
    nota = (
        f'<div class="cs-caption" style="margin-top:8px;">{html.escape(catatan_shap)}</div>'
        if catatan_shap
        else ""
    )
    return rapikan_html(
        f"""
        <div class="cs-surface">
          <div class="cs-card-head">
            <div class="cs-title">Ringkasan Faktor Profil Pasien</div>
            <span class="cs-tag">{durasi_ms:.1f} ms</span>
          </div>
          <div style="margin-bottom:10px;">
            <div style="font-size:0.78rem; font-weight:700; color:{WARNA_RISIKO}; margin-bottom:4px;">
              Indikator Pendorong Aktif
            </div>
            {item_p}
          </div>
          <div>
            <div style="font-size:0.78rem; font-weight:700; color:{WARNA_PROTEKTIF}; margin-bottom:4px;">
              Indikator Protektif Aktif
            </div>
            {item_pr}
          </div>
          {nota}
        </div>
        """
    )


def buat_teks_laporan_skrining(hasil: dict[str, Any]) -> str:
    """Menyusun laporan teks ringkas hasil skrining untuk diunduh penguji."""
    zona = hasil["zona_risiko"]
    garis = [
        "RINGKASAN SKRINING RISIKO PENYAKIT JANTUNG - CARDIOVASCULARSCREEN",
        f"Waktu       : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Profil      : {hasil.get('profil_chip', '-')}",
        f"Skor Risiko : {float(hasil['skor_risiko']):.4f}",
        f"Kategori    : {zona['label']} (Ambang OOF {zona['threshold_sedang']:.2f} / {zona['threshold_tinggi']:.2f})",
        f"Rekomendasi : {zona['rekomendasi']}",
        "",
    ]
    pendorong = hasil.get("faktor_pendorong", [])
    if pendorong:
        garis.append("Kontributor SHAP Teratas:")
        for item in pendorong[:5]:
            garis.append(f"- {item['Label_Fitur']}: {float(item['Nilai_SHAP']):+.4f}")
    elif hasil.get("snapshot_input"):
        p_akt, pr_akt = buat_ringkasan_indikator_aktif(hasil["snapshot_input"])
        garis.append("Indikator Risiko Aktif:")
        for t in p_akt:
            garis.append(f"- {t}")
        garis.append("Indikator Protektif Aktif:")
        for t in pr_akt:
            garis.append(f"- {t}")
    garis.extend(
        [
            "",
            "Disclaimer: Hasil ini merupakan alat bantu skrining awal berbasis survei CDC BRFSS 2022,",
            "bukan pengganti diagnosis medis oleh tenaga kesehatan profesional.",
        ]
    )
    return "\n".join(garis)


def buat_html_shap_bars(
    df_shap: pd.DataFrame,
    jumlah: int = 10,
    warna_batang: str = WARNA_TEAL,
    ambang_dominan: float | None = None,
) -> str:
    """Satu komponen bar horizontal Mean |SHAP| yang terbaca penuh."""
    df_top = df_shap.head(jumlah)
    if len(df_top) == 0:
        return '<div class="cs-sub">Data SHAP belum tersedia.</div>'

    nilai_maks = max(float(df_top["Mean_Abs_SHAP"].max()), 1e-6)
    baris: list[str] = []
    for idx, (_, row) in enumerate(df_top.iterrows(), start=1):
        nama_raw = str(row["Fitur"])
        label = html.escape(format_nama_fitur_global(nama_raw))
        nilai = float(row["Mean_Abs_SHAP"])
        lebar = min(100.0, max(2.0, (nilai / nilai_maks) * 100.0))
        dominan = ambang_dominan is None or nilai > ambang_dominan
        warna = warna_batang if dominan else WARNA_SLATE
        bobot = "600" if dominan and ambang_dominan is not None else "500"
        baris.append(
            '<div class="cs-bar-row">'
            f'<span class="num-val" style="color:{WARNA_SEKUNDER}; font-size:0.76rem;">{idx:02d}</span>'
            f'<span title="{html.escape(nama_raw)}" style="font-weight:{bobot}; overflow:hidden; '
            f'text-overflow:ellipsis; white-space:nowrap;">{label}</span>'
            '<div class="cs-bar-track">'
            f'<div class="cs-bar-fill" style="width:{lebar:.1f}%; background:{warna};"></div>'
            "</div>"
            f'<span class="num-val" style="text-align:right; font-weight:{bobot}; font-size:0.8rem;">'
            f"{nilai:.5f}</span></div>"
        )
    return rapikan_html(f"<div>{''.join(baris)}</div>")


def buat_grafik_shap_lokal(df_shap_top: pd.DataFrame) -> plt.Figure:
    """Membuat diverging horizontal bar chart SHAP lokal (Coral vs Deep Teal)."""
    df_plot = df_shap_top.iloc[::-1].copy()
    fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=160, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    nilai = df_plot["Nilai_SHAP"].to_numpy(dtype=float)
    labels = [
        (t if len(t) <= 36 else f"{t[:35].rstrip()}...")
        for t in (" ".join(str(x).split()) for x in df_plot["Label_Fitur"])
    ]
    warna = [WARNA_RISIKO if v >= 0 else WARNA_PROTEKTIF for v in nilai]
    pos_y = np.arange(len(df_plot))

    ax.barh(pos_y, nilai, height=0.55, color=warna, edgecolor="none", zorder=3)
    ax.axvline(0.0, color=WARNA_SUMBU_NOL, linewidth=1.1, zorder=4)

    maks_abs = max(float(np.max(np.abs(nilai))), 0.01)
    ax.set_xlim(-(maks_abs * 1.5), maks_abs * 1.5)
    ax.margins(y=0.06)

    for y_idx, val in enumerate(nilai):
        offset = maks_abs * 0.04
        ax.text(
            val + offset if val >= 0 else val - offset,
            y_idx,
            f"{val:+.4f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=8.2,
            fontweight="bold",
            color=WARNA_RISIKO if val >= 0 else WARNA_PROTEKTIF,
        )

    ax.set_yticks(pos_y)
    ax.set_yticklabels(labels, fontsize=8.4, color=WARNA_TEKS)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", labelsize=7.8, colors=WARNA_SEKUNDER)
    ax.grid(axis="x", linestyle="--", linewidth=0.6, color=WARNA_BORDER, zorder=0)
    for sisi in ("top", "right", "left"):
        ax.spines[sisi].set_visible(False)
    ax.spines["bottom"].set_color(WARNA_BORDER)
    ax.set_xlabel(
        "Arah kontribusi SHAP: kiri menurunkan risiko, kanan menaikkan risiko",
        fontsize=8.0,
        color=WARNA_SEKUNDER,
        labelpad=8,
    )
    fig.tight_layout(pad=1.0)
    return fig


def buat_html_ringkasan_faktor_shap(
    pendorong: list[dict[str, Any]],
    protektif: list[dict[str, Any]],
    durasi_ms: float,
) -> str:
    """Merender ringkasan 3 faktor pendorong (+) dan 3 faktor protektif (-) SHAP."""
    warna_plus = "#DC2626"
    warna_minus = "#2563EB"

    def _daftar(items: list[dict[str, Any]], warna: str, kosong: str) -> str:
        if not items:
            return f'<div class="cs-sub">{kosong}</div>'
        return "".join(
            '<div class="cs-ledger-row" style="padding:6px 0;">'
            f'<span>{html.escape(str(i["Label_Fitur"]))}</span>'
            f'<span class="num-val" style="font-weight:700; color:{warna}; white-space:nowrap;">'
            f'{float(i["Nilai_SHAP"]):+.4f}</span></div>'
            for i in items[:3]
        )

    return rapikan_html(
        f"""
        <div class="cs-surface">
          <div class="cs-card-head">
            <div class="cs-title">Kontributor Utama SHAP</div>
            <span class="cs-tag">{durasi_ms:.1f} ms</span>
          </div>
          <div style="margin-bottom:10px;">
            <div style="font-size:0.78rem; font-weight:700; color:{warna_plus}; margin-bottom:4px;">
              Pendorong Risiko (+)
            </div>
            {_daftar(pendorong, warna_plus, "Tidak ada faktor pendorong dominan.")}
          </div>
          <div>
            <div style="font-size:0.78rem; font-weight:700; color:{warna_minus}; margin-bottom:4px;">
              Faktor Protektif (-)
            </div>
            {_daftar(protektif, warna_minus, "Tidak ada faktor protektif dominan.")}
          </div>
        </div>
        """
    )


def buat_html_riwayat_skrining(riwayat: list[dict[str, Any]]) -> str:
    """Merender tabel riwayat hasil skrining pasien pada sesi aktif."""
    if not riwayat:
        return rapikan_html(
            """
            <div class="cs-surface">
              <div class="cs-card-head">
                <div class="cs-title">Daftar Pemeriksaan Sesi</div>
                <span class="cs-tag">0 pasien</span>
              </div>
              <div class="cs-muted">
                Belum ada pemeriksaan pada sesi ini. Buka menu
                <strong style="color:#0F1F22;">Skrining Pasien</strong> untuk mulai menghitung
                indeks risiko atau mencoba salah satu profil contoh.
              </div>
            </div>
            """
        )

    baris_tabel = "".join(
        "<tr>"
        f'<td class="num-val" style="color:{WARNA_SEKUNDER};">{item["nomor"]}</td>'
        f'<td class="num-val" style="color:{WARNA_SEKUNDER}; white-space:nowrap;">{html.escape(item["waktu"])}</td>'
        f'<td style="font-weight:600;">{html.escape(item["profil_ringkas"])}</td>'
        f'<td class="num-val" style="text-align:right; font-weight:700;">{item["skor_risiko"]:.4f}</td>'
        f'<td style="text-align:center;">{_badge_zona(str(item["zona_label"]), str(item["zona_kode"]))}</td>'
        f'<td style="color:{WARNA_SEKUNDER};">{html.escape(str(item["pendorong_utama"]))}</td>'
        "</tr>"
        for item in riwayat
    )
    return rapikan_html(
        f"""
        <div class="cs-surface">
          <div class="cs-card-head">
            <div>
              <div class="cs-title">Daftar Pemeriksaan Sesi</div>
              <div class="cs-sub">Tersimpan sementara pada sesi lokal browser</div>
            </div>
            <span class="cs-tag">{len(riwayat)} pasien</span>
          </div>
          <div class="cs-table-wrap">
            <table class="cs-table" style="min-width:560px;">
              <thead>
                <tr>
                  <th style="text-align:left;">No</th>
                  <th style="text-align:left;">Jam</th>
                  <th style="text-align:left;">Profil Pasien</th>
                  <th style="text-align:right;">Skor</th>
                  <th style="text-align:center;">Zona</th>
                  <th style="text-align:left;">Faktor Utama</th>
                </tr>
              </thead>
              <tbody>{baris_tabel}</tbody>
            </table>
          </div>
        </div>
        """
    )


def buat_html_ringkasan_kalibrasi(
    metrik_kalibrasi: list[dict[str, Any]],
    brier_mlp: float,
    brier_rf: float,
) -> str:
    """Merender ringkasan kalibrasi dan rincian 4 sel confusion matrix data uji."""
    pemisah_em_dash = " \u2014 "
    baris_cm = "".join(
        f'<tr class="{"cs-row-hi" if row.get("aktif") else ""}">'
        f'<td>{html.escape(str(row["skenario"]).replace(pemisah_em_dash, " - "))}</td>'
        f'<td class="num-val" style="text-align:right;">{int(row["tn"]):,}</td>'
        f'<td class="num-val" style="text-align:right; color:{WARNA_SEKUNDER};">{int(row["fp"]):,}</td>'
        f'<td class="num-val" style="text-align:right; color:{WARNA_SEKUNDER};">{int(row["fn"]):,}</td>'
        f'<td class="num-val" style="text-align:right; font-weight:700;">{int(row["tp"]):,}</td>'
        "</tr>"
        for row in metrik_kalibrasi
    )

    aktif = next((r for r in metrik_kalibrasi if r.get("aktif")), metrik_kalibrasi[1])
    tn, fp, fn, tp = int(aktif["tn"]), int(aktif["fp"]), int(aktif["fn"]), int(aktif["tp"])
    spec_pct = (tn / max(tn + fp, 1)) * 100.0
    npv_pct = (tn / max(tn + fn, 1)) * 100.0
    prev_pct = ((tp + fn) / max(tn + fp + fn + tp, 1)) * 100.0
    selisih = brier_rf - brier_mlp

    return rapikan_html(
        f"""
        <div style="display:flex; flex-direction:column; gap:12px;">
          <div class="cs-card-head" style="margin-bottom:0;">
            <div>
              <div class="cs-title">Ringkasan Kalibrasi dan Deteksi Data Uji</div>
              <div class="cs-sub">Rincian TN, FP, FN, dan TP pada 49,203 responden uji</div>
            </div>
            <span class="cs-tag">Brier {brier_mlp:.4f}</span>
          </div>
          <div class="cs-table-wrap">
            <table class="cs-table">
              <thead>
                <tr>
                  <th style="text-align:left;">Titik Operasi</th>
                  <th style="text-align:right;">TN</th>
                  <th style="text-align:right;">FP</th>
                  <th style="text-align:right;">FN</th>
                  <th style="text-align:right;">TP</th>
                </tr>
              </thead>
              <tbody>{baris_cm}</tbody>
            </table>
          </div>
          <div class="cs-grid-3" style="gap:8px;">
            <div class="cs-muted" style="padding:9px 11px;">
              <div style="font-size:0.76rem;">Spesifisitas</div>
              <div class="num-val" style="font-size:1.05rem; font-weight:700; color:{WARNA_TEKS};">{spec_pct:.1f}%</div>
            </div>
            <div class="cs-muted" style="padding:9px 11px;">
              <div style="font-size:0.76rem;">Nilai Prediktif Negatif</div>
              <div class="num-val" style="font-size:1.05rem; font-weight:700; color:{WARNA_TEKS};">{npv_pct:.1f}%</div>
            </div>
            <div class="cs-muted" style="padding:9px 11px;">
              <div style="font-size:0.76rem;">Prevalensi Uji</div>
              <div class="num-val" style="font-size:1.05rem; font-weight:700; color:{WARNA_TEKS};">{prev_pct:.2f}%</div>
            </div>
          </div>
          <div class="cs-muted">
            <strong style="color:{WARNA_TEKS}; display:block; margin-bottom:2px;">Interpretasi Kalibrasi</strong>
            MLP Tuned mencatat Brier Score lebih rendah di angka
            <strong class="num-val" style="color:{WARNA_TEKS};">{brier_mlp:.4f}</strong> dibanding Random Forest
            <strong class="num-val" style="color:{WARNA_TEKS};">{brier_rf:.4f}</strong>, selisih {selisih:.4f}.
            Ambang skrining <strong class="num-val" style="color:{WARNA_TEKS};">0.37</strong> mendeteksi
            <strong class="num-val" style="color:{WARNA_TEKS};">{tp:,}</strong> dari
            <strong class="num-val" style="color:{WARNA_TEKS};">{tp + fn:,}</strong> kasus positif nyata.
          </div>
        </div>
        """
    )


def buat_tabel_html_publikasi(
    df: pd.DataFrame,
    kolom_angka: list[str],
    indeks_sorotan: set[int] | None = None,
    format_desimal: dict[str, str] | None = None,
) -> str:
    """Merender tabel evaluasi bersih dengan sorotan aksen teal lembut."""
    sorotan = indeks_sorotan or set()
    fmt_map = format_desimal or {}
    thead = "".join(
        f'<th style="text-align:{"right" if kol in kolom_angka else "left"};">{html.escape(str(kol))}</th>'
        for kol in df.columns
    )
    tbody_rows = []
    for idx, (_, row) in enumerate(df.iterrows()):
        cls = ' class="cs-row-hi"' if idx in sorotan else ""
        cells = []
        for kol in df.columns:
            val = row[kol]
            if kol in kolom_angka:
                teks = fmt_map.get(kol, "{:.4f}").format(val) if pd.notna(val) else "-"
                cells.append(f'<td class="num-val" style="text-align:right; white-space:nowrap;">{teks}</td>')
            else:
                teks = (
                    str(val)
                    .replace(" \u2014 ", " - ")
                    .replace(" (t = ", ", ambang ")
                    .replace(")", "")
                )
                cells.append(f"<td>{html.escape(teks)}</td>")
        tbody_rows.append(f"<tr{cls}>{''.join(cells)}</tr>")

    return rapikan_html(
        f'<div class="cs-table-wrap"><table class="cs-table">'
        f'<thead><tr>{thead}</tr></thead><tbody>{"".join(tbody_rows)}</tbody></table></div>'
    )


def buat_altair_shap_global(
    df_shap: pd.DataFrame,
    jumlah: int = 10,
    warna: str = WARNA_TEAL,
) -> alt.Chart:
    """Grafik bar horizontal SHAP global interaktif (hover tooltip, zoom, pan)."""
    df_plot = df_shap.head(jumlah).copy().reset_index(drop=True)
    df_plot["Peringkat"] = df_plot.index + 1
    df_plot["Label"] = df_plot["Fitur"].astype(str).map(format_nama_fitur_global)
    df_plot["Nilai"] = df_plot["Mean_Abs_SHAP"].astype(float)
    tinggi = max(270, min(680, len(df_plot) * 28 + 40))

    return (
        alt.Chart(df_plot)
        .mark_bar(color=warna)
        .encode(
            x=alt.X("Nilai:Q", title="Mean |SHAP|"),
            y=alt.Y("Label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=210)),
            tooltip=[
                alt.Tooltip("Peringkat:O", title="Peringkat"),
                alt.Tooltip("Label:N", title="Indikator"),
                alt.Tooltip("Fitur:N", title="Kode Fitur"),
                alt.Tooltip("Nilai:Q", title="Mean |SHAP|", format=".5f"),
            ],
        )
        .properties(height=tinggi)
        .interactive(bind_y=False)
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor=WARNA_TEKS, titleColor=WARNA_SEKUNDER, gridColor=WARNA_BORDER)
    )


def buat_altair_evaluasi_metrik(df_eval: pd.DataFrame) -> alt.Chart:
    """Grafik perbandingan 6 metrik evaluasi antar-skenario yang interaktif."""
    metrik_cols = [
        c for c in ("Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC", "PR-AUC")
        if c in df_eval.columns
    ]
    df_src = df_eval.copy()
    df_src["Skenario"] = (
        df_src["Model_Skenario"]
        .astype(str)
        .str.replace(" \u2014 ", " - ", regex=False)
        .str.replace(" (t = ", ", ", regex=False)
        .str.replace(")", "", regex=False)
    )
    df_melt = df_src.melt(
        id_vars=["Skenario"],
        value_vars=metrik_cols,
        var_name="Metrik",
        value_name="Skor",
    )
    palet = [WARNA_TEAL, "#14B8A6", "#F59E0B", WARNA_RISIKO, "#475569", "#0EA5E9"]

    return (
        alt.Chart(df_melt)
        .mark_bar()
        .encode(
            x=alt.X("Metrik:N", sort=metrik_cols, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Skenario:N"),
            y=alt.Y("Skor:Q", title="Skor Metrik", scale=alt.Scale(domain=[0, 1.0])),
            color=alt.Color(
                "Skenario:N",
                scale=alt.Scale(range=palet),
                legend=alt.Legend(orient="bottom", columns=2, title=None, labelLimit=260),
            ),
            tooltip=[
                alt.Tooltip("Skenario:N", title="Skenario"),
                alt.Tooltip("Metrik:N", title="Metrik"),
                alt.Tooltip("Skor:Q", title="Skor", format=".4f"),
            ],
        )
        .properties(height=310)
        .interactive(bind_x=False)
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor=WARNA_TEKS, titleColor=WARNA_SEKUNDER, gridColor=WARNA_BORDER)
    )


def buat_altair_confusion_matrix(skenario: dict[str, Any]) -> alt.Chart:
    """Heatmap Confusion Matrix 2x2 interaktif dengan tooltip jumlah dan persentase."""
    tn, fp, fn, tp = int(skenario["tn"]), int(skenario["fp"]), int(skenario["fn"]), int(skenario["tp"])
    total = max(tn + fp + fn + tp, 1)
    df_cm = pd.DataFrame(
        [
            {"Aktual": "Sehat", "Prediksi": "Sehat", "Sel": "True Negative", "Jumlah": tn, "Persen": tn / total},
            {"Aktual": "Sehat", "Prediksi": "Berisiko", "Sel": "False Positive", "Jumlah": fp, "Persen": fp / total},
            {"Aktual": "Berisiko", "Prediksi": "Sehat", "Sel": "False Negative", "Jumlah": fn, "Persen": fn / total},
            {"Aktual": "Berisiko", "Prediksi": "Berisiko", "Sel": "True Positive", "Jumlah": tp, "Persen": tp / total},
        ]
    )
    df_cm["Label_Teks"] = df_cm.apply(lambda r: f"{int(r['Jumlah']):,} ({r['Persen'] * 100:.1f}%)", axis=1)

    base = alt.Chart(df_cm).encode(
        x=alt.X("Prediksi:N", sort=["Sehat", "Berisiko"], title="Prediksi Model", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Aktual:N", sort=["Sehat", "Berisiko"], title="Kondisi Aktual"),
    )
    rect = base.mark_rect(cornerRadius=6, stroke="#FFFFFF", strokeWidth=3).encode(
        color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="tealblues"), legend=None),
        tooltip=[
            alt.Tooltip("Sel:N", title="Kategori"),
            alt.Tooltip("Aktual:N", title="Aktual"),
            alt.Tooltip("Prediksi:N", title="Prediksi"),
            alt.Tooltip("Jumlah:Q", title="Jumlah Kasus", format=","),
            alt.Tooltip("Persen:Q", title="Proporsi Uji", format=".2%"),
        ],
    )
    teks = base.mark_text(fontSize=13, fontWeight="bold").encode(
        text="Label_Teks:N",
        color=alt.condition(alt.datum.Jumlah > total * 0.4, alt.value("#FFFFFF"), alt.value(WARNA_TEKS)),
    )
    return (
        (rect + teks)
        .properties(height=250)
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor=WARNA_TEKS, titleColor=WARNA_SEKUNDER)
    )


def buat_altair_riwayat_sesi(riwayat: list[dict[str, Any]]) -> alt.Chart:
    """Grafik interaktif skor risiko pasien sesi terhadap ambang 0.37 dan 0.49."""
    df_r = pd.DataFrame(
        [
            {
                "Pasien": f"#{item['nomor']}",
                "Urutan": int(item["nomor"]),
                "Jam": str(item["waktu"]),
                "Profil": str(item["profil_ringkas"]),
                "Skor": float(item["skor_risiko"]),
                "Zona": str(item["zona_label"]),
                "Faktor": str(item["pendorong_utama"]),
            }
            for item in reversed(riwayat)
        ]
    )
    skala_warna = alt.Scale(
        domain=["Risiko Rendah", "Risiko Sedang", "Risiko Tinggi"],
        range=["#059669", "#D97706", WARNA_RISIKO],
    )
    bars = (
        alt.Chart(df_r)
        .mark_bar(size=34)
        .encode(
            x=alt.X("Pasien:N", sort=alt.EncodingSortField(field="Urutan"), title="Urutan Pemeriksaan", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Skor:Q", title="Indeks Risiko", scale=alt.Scale(domain=[0, 0.75])),
            color=alt.Color("Zona:N", scale=skala_warna, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[
                alt.Tooltip("Pasien:N", title="Pasien"),
                alt.Tooltip("Jam:N", title="Waktu"),
                alt.Tooltip("Profil:N", title="Profil"),
                alt.Tooltip("Skor:Q", title="Skor Risiko", format=".4f"),
                alt.Tooltip("Zona:N", title="Zona"),
                alt.Tooltip("Faktor:N", title="Faktor Utama"),
            ],
        )
    )
    garis_s = alt.Chart(pd.DataFrame({"y": [0.37]})).mark_rule(color="#D97706", strokeDash=[5, 4], strokeWidth=1.5).encode(y="y:Q")
    garis_t = alt.Chart(pd.DataFrame({"y": [0.49]})).mark_rule(color=WARNA_RISIKO, strokeDash=[5, 4], strokeWidth=1.5).encode(y="y:Q")
    return (
        (bars + garis_s + garis_t)
        .properties(height=250)
        .interactive(bind_x=False)
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor=WARNA_TEKS, titleColor=WARNA_SEKUNDER, gridColor=WARNA_BORDER)
    )


def buat_altair_shap_lokal(df_shap_top: pd.DataFrame) -> alt.Chart:
    """Diverging bar SHAP lokal kiri (-) biru vs kanan (+) merah dengan sumbu 0 di tengah."""
    df_p = df_shap_top.copy().reset_index(drop=True)
    df_p["Nilai"] = df_p["Nilai_SHAP"].astype(float)
    df_p["Arah"] = np.where(df_p["Nilai"] >= 0, "Risiko (+)", "Protektif (-)")
    df_p["Teks_Nilai"] = df_p["Nilai"].map(lambda v: f"{v:+.4f}")

    batas = max(float(df_p["Nilai"].abs().max()), 0.01) * 1.52
    urutan_y = df_p.sort_values("Nilai", ascending=False)["Label_Fitur"].tolist()
    y_enc = alt.Y(
        "Label_Fitur:N",
        sort=urutan_y,
        title=None,
        axis=alt.Axis(labelLimit=155, labelOverlap=False, labelFontSize=11),
    )
    x_enc = alt.X(
        "Nilai:Q",
        title="Kiri (-) Turun  |  Kanan (+) Naik",
        scale=alt.Scale(domain=[-batas, batas]),
    )

    bars = (
        alt.Chart(df_p)
        .mark_bar(size=17)
        .encode(
            x=x_enc,
            y=y_enc,
            color=alt.Color(
                "Arah:N",
                scale=alt.Scale(
                    domain=["Risiko (+)", "Protektif (-)"],
                    range=["#DC2626", "#2563EB"],
                ),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=[
                alt.Tooltip("Label_Fitur:N", title="Indikator"),
                alt.Tooltip("Arah:N", title="Arah Dampak"),
                alt.Tooltip("Nilai:Q", title="Nilai SHAP", format="+.4f"),
            ],
        )
    )
    teks_pos = (
        alt.Chart(df_p[df_p["Nilai"] >= 0])
        .mark_text(align="left", dx=5, fontSize=11, fontWeight="bold", color="#DC2626")
        .encode(x=x_enc, y=y_enc, text="Teks_Nilai:N")
    )
    teks_neg = (
        alt.Chart(df_p[df_p["Nilai"] < 0])
        .mark_text(align="right", dx=-5, fontSize=11, fontWeight="bold", color="#2563EB")
        .encode(x=x_enc, y=y_enc, text="Teks_Nilai:N")
    )
    garis_nol = (
        alt.Chart(pd.DataFrame({"x": [0.0]}))
        .mark_rule(color="#334155", strokeWidth=1.6)
        .encode(x="x:Q")
    )
    return (
        (bars + garis_nol + teks_pos + teks_neg)
        .properties(height=340)
        .interactive(bind_y=False)
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor=WARNA_TEKS, titleColor=WARNA_SEKUNDER, gridColor=WARNA_BORDER)
    )
